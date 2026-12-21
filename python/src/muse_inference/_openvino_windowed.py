# SPDX-License-Identifier: Apache-2.0
"""Single-sequence Glimmer 1.5 prefill on OpenVINO GPU with bounded local KV."""

from __future__ import annotations

import math
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# The Intel GPU paged-attention kernel uses 16-token blocks. XAttention,
# which has a different layout, is not used by this path.
BLOCK = 16
# OpenVINO 2026.5.1 partitions attention reductions at 256 tokens for
# 128-wide Glimmer heads. Realigning a reduction on every 16-token page
# changes its rounding, which can propagate through the U4 caches.
PARTITION = 256
CHUNK = 2048
WINDOW = 2048
MAX_CONTEXT = 1 << 20
VOCAB = 202048


@dataclass(frozen=True)
class BlockTable:
    capacity: int
    window: int = 0

    def span(self, past: int, length: int) -> tuple[int, int]:
        """Half-open interval of logical blocks touched by all queries in one call."""
        # The earliest query at 'past' needs its most recent window - 1 keys.
        # Drop whole partitions. The window mask filters older keys within the first one.
        oldest = max(0, past + 1 - self.window) if self.window else 0
        first = oldest // PARTITION * (PARTITION // BLOCK)
        end = (past + length + BLOCK - 1) // BLOCK
        if not (past >= 0 and length > 0 and 0 < end - first <= self.capacity):
            raise ValueError("Invalid OpenVINO KV block range")
        return first, end

    def bindings(self, past: int, length: int, prefix: str = "") -> dict:
        import numpy as np

        first, end = self.span(past, length)
        retained = past - first * BLOCK
        return {
            prefix + "past_lens": np.array([retained], np.int32),
            prefix + "block_indices": np.arange(first, end, dtype=np.int32) % self.capacity,
            prefix + "block_indices_begins": np.array([0, end - first], np.int32),
            prefix + "max_context_len": np.array(retained + length, np.int32),
        }


def _tables(context: int) -> tuple[BlockTable, BlockTable]:
    if not 1 < context <= MAX_CONTEXT:
        raise ValueError("Invalid windowed context")
    full = BlockTable((context + BLOCK - 1) // BLOCK)
    # Keep the previous WINDOW - 1 keys plus the entire incoming chunk.
    # The oldest retained key can be at the end of a partially used partition.
    slots = WINDOW - 1 + CHUNK + PARTITION - 1
    local = BlockTable(min(full.capacity, (slots + BLOCK - 1) // BLOCK), WINDOW)
    return full, local


def _window(node) -> int:
    """Read the scalar window in the 2026.5.1 paged-attention transformation."""
    kind = node.get_type_name()
    if kind == "Constant":
        return int(node.get_vector()[0])
    if kind == "Multiply":
        return math.prod(_window(edge.get_source_output().get_node()) for edge in node.inputs())
    if kind in {"Convert", "Reshape", "Squeeze"}:
        return _window(node.input_value(0).get_node())
    raise ValueError(f"Unsupported OpenVINO attention window expression: {kind}")


def _split_tables(model, layer_types: list[str]) -> set[int]:
    """Separate local page addressing from global positions, leaving the masks intact."""
    from openvino import opset13 as ops
    from openvino._offline_transformations import paged_attention_transformation

    paged_attention_transformation(model)
    model.validate_nodes_and_infer_types()
    layers = [op for op in model.get_ordered_ops() if "PagedAttention" in op.get_type_name()]
    if len(layers) != 52 or len(layer_types) != 52:
        raise ValueError("Expected 52 Glimmer 1.5 paged attention layers")
    local = set()
    params = {}
    # Ports of PagedAttentionExtension in the pinned runtime. Check each
    # name before rewiring, since the transformation is an internal API.
    ports = {5: "past_lens", 7: "block_indices", 8: "block_indices_begins", 12: "max_context_len"}
    for i, op in enumerate(layers):
        if (
            op.input_value(3).get_any_name() != f"key_cache.{i}"
            or op.input_value(4).get_any_name() != f"value_cache.{i}"
        ):
            raise ValueError("Unexpected OpenVINO cache order")
        window = _window(op.input_value(10).get_node())
        expected = {"full_attention": 0, "sliding_attention": WINDOW}.get(layer_types[i])
        if window != expected:
            raise ValueError(f"OpenVINO graph and config disagree at layer {i}")
        if not window:
            continue
        local.add(i)
        for port, key in ports.items():
            source = op.input_value(port)
            if source.get_any_name() != key:
                raise ValueError(f"Missing {key} on attention layer {i}")
            if key not in params:
                name = "local_" + key
                parameter = ops.parameter(source.partial_shape, source.element_type, name=name)
                parameter.output(0).get_tensor().set_names({name})
                params[key] = parameter
            op.input(port).replace_source_output(params[key].output(0))
    if len(local) != 39:
        raise ValueError("Expected 39 sliding and 13 full attention layers")
    model.add_parameters(list(params.values()))
    model.validate_nodes_and_infer_types()
    return local


def _last_logits(model):
    """As in GenAI, select the row for sampling before the vocabulary projection."""
    from openvino import opset13 as ops

    # Glimmer's logit soft cap is elementwise. Slicing after it would still
    # allocate 2,048 x 202,048 float32 outputs during each full prefill step.
    head = model.output("logits").get_node().input_value(0).get_node()
    while head.get_type_name() in {"Convert", "Multiply", "Divide", "Tanh"}:
        head = head.input_value(0).get_node()
    if head.get_type_name() != "MatMul" or head.output(0).partial_shape[-1].get_length() != VOCAB:
        raise ValueError("Unexpected Glimmer language model head")
    source = head.input_value(0)
    # After the paged-attention pass, tokens occupy axis zero.
    shape = source.partial_shape
    if shape.rank.get_length() != 3 or shape[1].get_length() != 1 or shape[2].get_length() != 6656:
        raise ValueError("Expected [tokens, 1, hidden] input to Glimmer language model head")
    last = ops.slice(
        source, ops.constant([-1]), ops.constant([-2]), ops.constant([-1]), ops.constant([0])
    )
    head.input(0).replace_source_output(last.output(0))
    model.validate_nodes_and_infer_types()


def _sample(logits, config, rng) -> int:
    import numpy as np

    if not np.isfinite(logits).all():
        raise RuntimeError("Non-finite OpenVINO logits")
    if not config.do_sample:
        return int(logits.argmax())
    k = config.top_k
    if 0 < k < len(logits):
        keep = np.argpartition(logits, -k)[-k:]
    else:
        keep = np.arange(len(logits))
    keep = keep[np.argsort(-logits[keep], kind="stable")]
    scores = logits[keep].astype(np.float64)
    weights = np.exp((scores - scores[0]) / config.temperature)
    cumulative = weights.cumsum()
    end = np.searchsorted(cumulative, config.top_p * cumulative[-1]) + 1
    return int(rng.choice(keep[:end], p=weights[:end] / weights[:end].sum()))


class WindowedModel:
    """Keep all page buffers private to one worker. Each request starts at position zero."""

    chunk_size = CHUNK

    def __init__(self, target: Path, config: dict, context: int):
        import openvino as ov

        if (
            config.get("max_position_embeddings") != MAX_CONTEXT
            or config.get("sliding_window") != WINDOW
            or config.get("vocab_size") != VOCAB
            or config.get("hidden_size") != 6656
        ):
            raise ValueError(
                "Windowed prefill requires a Glimmer 1.5 export with a 2,048-token window"
            )
        self.context = context
        self.full, self.local = _tables(context)
        self.verbose = os.environ.get("OPENVINO_LOG_LEVEL") == "2"
        core = ov.Core()
        model = core.read_model(target / "openvino_language_model.xml")
        local_layers = _split_tables(model, config.get("layer_types", []))
        _last_logits(model)
        compiled = core.compile_model(
            model,
            "GPU",
            {
                "ACTIVATIONS_SCALE_FACTOR": 32.0,
                "KV_CACHE_PRECISION": "u4",
                "PERFORMANCE_HINT": "LATENCY",
            },
        )
        del model
        self.language = compiled.create_infer_request()
        self.embeddings = core.compile_model(
            target / "openvino_text_embeddings_model.xml", "GPU", {"PERFORMANCE_HINT": "LATENCY"}
        ).create_infer_request()
        gpu = core.get_default_context("GPU")
        self.buffers = {}
        sizes = Counter()
        shapes = {"key_cache": (2, 128, 12), "value_cache": (2, 16, 68)}
        for i in range(52):
            short = i in local_layers
            blocks = self.local.capacity if short else self.full.capacity
            for name, tail in shapes.items():
                key = f"{name}.{i}"
                port = compiled.input(key)
                dims = tuple(d.get_length() for d in list(port.partial_shape)[1:])
                if port.element_type != ov.Type.u8 or dims != tail:
                    raise ValueError(f"Unexpected GPU U4 cache layout for {key}")
                shape = ov.Shape([blocks, *dims])
                sizes["local" if short else "full"] += blocks * math.prod(dims)
                tensor = gpu.create_tensor(port.element_type, shape, {})
                self.buffers[key] = tensor
                self.language.set_tensor(key, tensor)
        print(
            f"OpenVINO windowed prefill, chunk {CHUNK}, 39 local layers ({sizes['local']} bytes), "
            f"13 full layers ({sizes['full']} bytes)",
            file=sys.stderr,
            flush=True,
        )

    def _step(self, ids: list[int], past: int):
        import numpy as np

        n = len(ids)
        if not (0 < n <= CHUNK and 0 <= past <= self.context - n):
            raise ValueError("Chunk exceeds context")
        self.embeddings.infer({0: np.asarray(ids, np.int64).reshape(1, n)}, share_outputs=True)
        embeddings = self.embeddings.get_output_tensor().data.reshape(n, -1)
        # Only address the retained blocks in local layers. RoPE and all
        # full-attention layers continue to see absolute token positions.
        inputs = {
            "position_ids": np.arange(past, past + n, dtype=np.int64),
            "inputs_embeds": embeddings,
            "subsequence_begins": np.array([0, n], np.int32),
            **self.full.bindings(past, n),
            **self.local.bindings(past, n, "local_"),
        }
        self.language.infer(inputs, share_inputs=True, share_outputs=True)
        return self.language.get_output_tensor().data.reshape(VOCAB)

    def generate(self, ids: list[int], config):
        """Yield once per forward, including empty prefill steps so cancellation can run."""
        import numpy as np

        if not ids or not 1 <= config.max_new_tokens <= self.context - len(ids):
            raise ValueError("Invalid token budget")
        rng = np.random.default_rng(config.rng_seed) if config.do_sample else None
        past = 0
        while past < len(ids):
            chunk = ids[past : past + CHUNK]
            logits = self._step(chunk, past)
            past += len(chunk)
            if self.verbose and (past % 32768 == 0 or past == len(ids)):
                print(f"Prefill {past}/{len(ids)}", file=sys.stderr, flush=True)
            if past < len(ids):
                yield None
        token = _sample(logits, config, rng)
        yield token
        for _ in range(1, config.max_new_tokens):
            logits = self._step([token], past)
            past += 1
            token = _sample(logits, config, rng)
            yield token
