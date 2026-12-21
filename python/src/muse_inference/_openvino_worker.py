# SPDX-License-Identifier: Apache-2.0
"""One OpenVINO GenAI pipeline behind the Muse multiplexed JSONL worker protocol."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import select
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._openvino_ir import stage_ir

EOS = {200001, 200008}  # end of text and end of turn. EOM separates reasoning and tool messages.


@dataclass
class Generation:
    handle: Any
    decoder: Any
    started: float
    prompt_tokens: int
    session: str | None
    ignore_eos: bool = False
    first: float | None = None
    ids: list[int] = field(default_factory=list)
    reason: str = "stop"
    cancelled: bool = False


def image_tensor(image: dict):
    import numpy as np
    import openvino as ov
    from PIL import Image

    data = base64.b64decode(image["data"], validate=True)
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as source:
        if source.width * source.height > 32 * 1024 * 1024:
            raise ValueError("Image exceeds 32 megapixels")
        pixels = np.asarray(source.convert("RGB"), dtype=np.uint8)
        return ov.Tensor(pixels[None, ...], shared_memory=False)


def image_positions(width: int, height: int, processor: dict) -> int:
    """Count positions after GenAI expands the image sentinel to a patch grid."""
    patch = processor["patch_size"] * processor["merge_size"]
    limit = processor["max_image_tokens"]
    rows, cols = height / patch, width / patch
    if rows * cols > limit:
        rows = math.sqrt(limit * height / width)
        cols = rows * width / height
    grids = [
        (h, w)
        for h in (math.floor(rows), math.ceil(rows))
        for w in (math.floor(cols), math.ceil(cols))
        if h >= 1 and w >= 1 and h * w <= limit
    ]
    if not grids:
        raise ValueError("Image aspect ratio is outside the Glimmer patch budget")
    h, w = min(grids, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return h * w + 2  # One start and one end marker.


def render(request, tokenizer):
    """The parent already rendered the Glimmer template, including tool and reasoning markers."""
    images, parts = [], ["<|begin_of_text|>"]
    if "prompt" in request:
        parts.append(request["prompt"])
    else:
        for segment in request["prompt_segments"]:
            if "text" in segment:
                parts.append(segment["text"])
            elif "ids" in segment:
                parts.append(tokenizer.decode(segment["ids"], skip_special_tokens=False))
            elif "image" in segment:
                images.append(image_tensor(segment["image"]))
                parts.append("<|image|>")
            else:
                raise ValueError("Unsupported Glimmer prompt segment")
    return "".join(parts), images


def sampling(genai, request: dict, limit: int, width: int):
    config = genai.GenerationConfig()
    config.apply_chat_template = False
    config.max_new_tokens = limit
    config.ignore_eos = request.get("ignore_eos", False)
    if not config.ignore_eos:
        config.stop_token_ids = EOS
    if request.get("stop"):
        config.stop_strings = set(request["stop"])
    if width:
        config.num_assistant_tokens = width
    config.do_sample = request["temperature"] > 0
    if config.do_sample:
        config.temperature = request["temperature"]
        config.top_p = request["top_p"]
        config.top_k = request["top_k"]
        config.rng_seed = request["seed"]
    return config


class Worker:
    def __init__(self, pipeline, tokenizer, args, output):
        self.pipeline = pipeline
        self.tokenizer = tokenizer
        self.args = args
        self.output = output
        self.processor = json.loads((args.target / "preprocessor_config.json").read_text())
        self.active: dict[int, Generation] = {}
        self.sessions: set[str] = set()

    def send(self, **message):
        print(
            json.dumps(message, ensure_ascii=False, separators=(",", ":")),
            file=self.output,
            flush=True,
        )

    def session(self, request):
        rid, op, name = request["request_id"], request["op"], request["session_id"]
        if any(g.session == name for g in self.active.values()):
            self.send(request_id=rid, error="Session is active", code="session_busy")
        elif op == "close":
            existed = name in self.sessions
            self.sessions.discard(name)
            self.send(request_id=rid, closed=True, existed=existed)
        elif op == "reset":
            # The parent owns the transcript. GenAI caches by prompt, never by session ID.
            if name in self.sessions:
                self.send(request_id=rid, reset=True)
            else:
                self.send(request_id=rid, error="Unknown session", code="session_not_found")
        elif name not in self.sessions and len(self.sessions) >= self.args.concurrency:
            self.send(request_id=rid, error="No free sessions", code="session_capacity_exhausted")
        else:
            self.sessions.add(name)
            self.send(request_id=rid, opened=True)

    def submit(self, request):
        import openvino_genai as genai
        from tokenizers.decoders import DecodeStream

        started = time.monotonic()
        rid, session = request["request_id"], request.get("session_id")
        if len(self.active) >= self.args.concurrency:
            self.send(request_id=rid, error="No free requests", code="session_capacity_exhausted")
            return
        # A chat can begin with generate. Only the admission preflight sends an explicit open.
        if session and session not in self.sessions and len(self.sessions) >= self.args.concurrency:
            self.send(
                request_id=rid,
                error="No free sessions",
                code="session_capacity_exhausted",
                admitted=False,
            )
            return
        if session and any(g.session == session for g in self.active.values()):
            self.send(request_id=rid, error="Session is active", code="session_busy")
            return
        try:
            prompt, images = render(request, self.tokenizer)
            # The VLM adds one pair of markers around each image's visual tokens.
            extra = sum(image_positions(t.shape[2], t.shape[1], self.processor) - 1 for t in images)
        except (OSError, ValueError) as error:
            self.send(request_id=rid, error=str(error), code="invalid_image")
            return
        count = len(self.tokenizer.encode(prompt, add_special_tokens=False).ids) + extra
        room = self.args.context - count
        limit = request["max_new_tokens"]
        if limit < 0 or request.get("max_new_tokens_is_default"):
            limit = max(0, room) if limit < 0 else min(limit, max(0, room))
        if room <= 0 or limit > room:
            self.send(
                request_id=rid,
                error="Context length exceeded",
                code="context_length_exceeded",
                context_overflow=dict(
                    prompt_tokens=count, completion_tokens=limit, context_length=self.args.context
                ),
            )
            return
        config = sampling(genai, request, limit, self.args.width)
        handle = self.pipeline.add_request(rid, prompt, images, config)
        if session:
            self.sessions.add(session)
        self.active[rid] = Generation(
            handle,
            DecodeStream(skip_special_tokens=False),
            started,
            count,
            session,
            config.ignore_eos,
        )

    def command(self, request):
        rid, op = request["request_id"], request["op"]
        if op in ("open", "reset", "close"):
            self.session(request)
        elif op == "cancel":
            pending = self.active.get(request["target_request_id"])
            if pending:
                pending.cancelled = True
                pending.handle.cancel()
            self.send(request_id=rid, cancelled=True)
        elif op == "generate":
            try:
                self.submit(request)
            except (ValueError, RuntimeError, OverflowError) as error:
                self.send(request_id=rid, error=str(error), code="generation_failed")
        else:
            self.send(request_id=rid, error="Unknown worker operation")

    def finish(self, rid, gen):
        now = time.monotonic()
        first = gen.first or now
        decode = now - first
        count = len(gen.ids)
        self.send(
            request_id=rid,
            done=True,
            cancelled=gen.cancelled,
            finish_reason="stop" if gen.cancelled else gen.reason,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=count,
            generated_token_ids=gen.ids,
            total_ms=(now - gen.started) * 1000,
            prefill_ms=(first - gen.started) * 1000,
            decode_ms=decode * 1000,
            decode_tok_s=max(0, count - 1) / decode if decode else 0,
        )

    def drain(self, rid, gen):
        # A failed handle can throw on read. Other streams share the pipeline.
        try:
            self._read(rid, gen)
        except (RuntimeError, ValueError, OverflowError) as error:
            del self.active[rid]
            if gen.handle.get_status().name == "RUNNING":
                gen.handle.cancel()
            self.send(request_id=rid, error=str(error), code="generation_failed")

    def _read(self, rid, gen):
        handle = gen.handle
        while handle.can_read():
            for result in handle.read().values():
                if gen.cancelled:
                    continue
                chunk = []
                for token in result.generated_ids:
                    gen.ids.append(token)
                    if gen.ignore_eos or token not in EOS:
                        chunk.append(gen.decoder.step(self.tokenizer, token) or "")
                if result.finish_reason.name == "LENGTH":
                    gen.reason = "length"
                if any(chunk):
                    gen.first = gen.first or time.monotonic()
                    self.send(request_id=rid, token="".join(chunk))
        status = handle.get_status().name
        if status != "RUNNING":
            if status in ("IGNORED", "FAILED"):
                self.send(
                    request_id=rid,
                    error=f"OpenVINO request {status.lower()}",
                    code="generation_failed",
                )
            else:
                if not gen.cancelled:
                    gen.prompt_tokens = (
                        handle.get_perf_metrics().get_num_input_tokens() or gen.prompt_tokens
                    )
                self.finish(rid, gen)
            del self.active[rid]

    def run(self):
        self.send(
            ready=True,
            multiplexed=True,
            supports_image=True,
            supports_video=False,
            supports_ignore_eos=True,
            default_stop_strings=["<|end_of_text|>", "<|eot|>"],
            max_named_sessions=self.args.concurrency,
            max_inflight_requests=self.args.concurrency,
        )
        # Run all GenAI mutations on one thread. A partial image upload must not block decode.
        pending = bytearray()
        while True:
            busy = self.active or self.pipeline.has_non_finished_requests()
            if select.select([0], [], [], 0 if busy else None)[0]:
                chunk = os.read(0, 65536)
                if not chunk:
                    return
                parts = chunk.split(b"\n")
                pending.extend(parts[0])
                for part in parts[1:]:
                    self.command(json.loads(pending))
                    pending = bytearray(part)
            if self.active or self.pipeline.has_non_finished_requests():
                self.pipeline.step()
                for rid, gen in list(self.active.items()):
                    self.drain(rid, gen)


def scheduler_config(genai, args):
    scheduler = genai.SchedulerConfig()
    scheduler.max_num_seqs = args.concurrency
    scheduler.cache_size = 3
    scheduler.enable_prefix_caching = args.prefix_cache
    if args.draft is None:
        # With GenAI 2026.5.1's 256-token batches, an image arriving after
        # three text prompts can generate only token 0 on the target-only path.
        scheduler.max_num_batched_tokens = 2048
    return scheduler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--prefix-cache", action="store_true")
    args = parser.parse_args()
    # GenAI's native logger can write to fd 1. Reserve the original pipe for JSONL.
    output = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    import openvino as ov
    import openvino_genai as genai

    from tokenizers import Tokenizer

    print(
        "OpenVINO GenAI",
        genai.__version__,
        ov.Core().get_property("GPU", "FULL_DEVICE_NAME"),
        file=sys.stderr,
    )
    scheduler = scheduler_config(genai, args)
    with tempfile.TemporaryDirectory(prefix="muse-openvino-") as directory:
        stage_ir(Path(directory), args.target, args.draft, args.width)
        properties = {}
        if args.draft:
            properties["draft_model"] = genai.draft_model(args.draft, "GPU")
        pipeline = genai.ContinuousBatchingPipeline(directory, scheduler, "GPU", properties)
        tokenizer = Tokenizer.from_file(str(args.target / "tokenizer.json"))
        Worker(pipeline, tokenizer, args, output).run()


if __name__ == "__main__":
    main()
