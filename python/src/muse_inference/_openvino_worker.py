# SPDX-License-Identifier: Apache-2.0
"""Serve an OpenVINO pipeline behind the Muse multiplexed JSONL worker protocol."""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._openvino_ir import RELEASE_BY_CONTEXT, stage_ir
from ._openvino_media import image_positions, image_tensor, video_processor, video_tensor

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
    limit: int = 0
    stops: tuple[str, ...] = ()
    suffix: str = ""


def render(request, tokenizer, processor=None):
    """The parent already rendered the Glimmer template, including tool and reasoning markers."""
    images, videos, parts = [], [], ["<|begin_of_text|>"]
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
            elif "video" in segment:
                if processor is None or videos:
                    raise ValueError("Expected one MP4 video with a Glimmer 1.5 video export")
                videos.append(video_tensor(segment["video"], processor, tokenizer))
                parts.append("<|video|>")
            else:
                raise ValueError("Unsupported Glimmer prompt segment")
    return "".join(parts), images, videos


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


def host_headroom(meminfo=Path("/proc/meminfo"), cgroup=Path("/sys/fs/cgroup")):
    """Estimate bytes available for prompt embeddings, including a container's cgroup v2 limit."""
    limits = []
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    try:
        limit = int((cgroup / "memory.max").read_text())
        used = int((cgroup / "memory.current").read_text())
        # Model pages in the inactive file cache can be reclaimed.
        for line in (cgroup / "memory.stat").read_text().splitlines():
            if line.startswith("inactive_file "):
                used -= int(line.split()[1])
                break
        limits.append(limit - max(0, used))
    except (OSError, ValueError, IndexError):
        pass  # No visible memory controller or memory.max is "max".
    return min(limits, default=None)


class Worker:
    def __init__(self, pipeline, tokenizer, args, output, config):
        self.pipeline = pipeline
        self.tokenizer = tokenizer
        self.args = args
        self.output = output
        self.windowed = getattr(args, "windowed", False)
        self.processor = json.loads((args.target / "preprocessor_config.json").read_text())
        self.video_processor = None if self.windowed else video_processor(args.target, config)
        self.hidden_size = config["text_config"]["hidden_size"]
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
            if self.windowed and any(
                "image" in part or "video" in part for part in request.get("prompt_segments", ())
            ):
                raise ValueError("OpenVINO windowed prefill accepts text only")
            prompt, images, videos = render(request, self.tokenizer, self.video_processor)
            # The prompt already contains one token per media sentinel.
            extra = sum(image_positions(t.shape[2], t.shape[1], self.processor) - 1 for t in images)
            extra += sum(v.positions - 1 for v in videos)
        except (OSError, ValueError) as error:
            self.send(request_id=rid, error=str(error), code="invalid_argument")
            return
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        count = len(ids) + extra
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
        # Before chunked GPU prefill, GenAI's Glimmer embedder and SequenceGroup
        # can hold three full [prompt, hidden] float32 buffers in host RAM.
        # The windowed runtime only embeds one chunk at a time.
        rows = min(count, self.pipeline.chunk_size) if self.windowed else count
        required = 3 * rows * self.hidden_size * 4
        available = host_headroom()
        if available is not None and required + 512 * 1024**2 > available:
            self.send(
                request_id=rid,
                error="Insufficient host memory for Glimmer prompt embeddings. "
                "Shorten the prompt or reduce concurrency.",
                code="invalid_argument",
            )
            return
        config = sampling(genai, request, limit, self.args.width)
        if self.windowed:
            handle = self.pipeline.generate(ids, config)
        elif videos:
            handle = self.pipeline.add_request(
                rid,
                prompt,
                images,
                [v.tensor for v in videos],
                [],
                config,
                videos_metadata=[v.metadata for v in videos],
            )
        else:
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
            limit=limit,
            stops=tuple(request.get("stop") or ()),
        )

    def command(self, request):
        rid, op = request["request_id"], request["op"]
        if op in ("open", "reset", "close"):
            self.session(request)
        elif op == "cancel":
            pending = self.active.get(request["target_request_id"])
            if pending:
                pending.cancelled = True
                if not self.windowed:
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
        prefill = first - gen.started
        decode = now - first
        count = len(gen.ids)
        reused = 0
        prefilled = 0 if gen.cancelled else gen.prompt_tokens
        if not self.windowed and not gen.cancelled:
            metrics = gen.handle.get_perf_metrics()
            gen.prompt_tokens = metrics.get_num_input_tokens() or gen.prompt_tokens
            reused = min(metrics.get_num_prefix_cache_hit_tokens(), gen.prompt_tokens)
            prefilled = gen.prompt_tokens - reused
        self.send(
            request_id=rid,
            done=True,
            cancelled=gen.cancelled,
            finish_reason="stop" if gen.cancelled else gen.reason,
            prompt_tokens=gen.prompt_tokens,
            reused_prompt_tokens=reused,
            prefilled_prompt_tokens=prefilled,
            completion_tokens=count,
            generated_token_ids=gen.ids,
            total_ms=(now - gen.started) * 1000,
            prefill_ms=prefill * 1000,
            prefill_tok_s=prefilled / prefill if prefill else 0,
            decode_ms=decode * 1000,
            decode_tok_s=max(0, count - 1) / decode if decode else 0,
        )

    def drain(self, rid, gen):
        # A failed handle can throw on read. Other streams share the pipeline.
        try:
            if self.windowed:
                self._advance_windowed(rid, gen)
            else:
                self._read(rid, gen)
        except (RuntimeError, ValueError, OverflowError) as error:
            del self.active[rid]
            if not self.windowed and gen.handle.get_status().name == "RUNNING":
                gen.handle.cancel()
            self.send(request_id=rid, error=str(error), code="generation_failed")

    def _advance_windowed(self, rid, gen):
        # Each call advances at most one prefill chunk or one decoded token.
        # The control pipe is polled between calls, including before first output.
        if not gen.cancelled:
            try:
                token = next(gen.handle)
            except StopIteration as exc:
                raise RuntimeError("OpenVINO stopped before the token limit") from exc
            if token is None:
                return
            if gen.ignore_eos or token not in EOS:
                gen.ids.append(token)
                text = gen.decoder.step(self.tokenizer, token) or ""
                if text:
                    gen.first = gen.first or time.monotonic()
                    self.send(request_id=rid, token=text)
                tail = gen.suffix + text
                if not any(stop in tail for stop in gen.stops):
                    if gen.stops:
                        gen.suffix = tail[-max(map(len, gen.stops)):]
                    if len(gen.ids) < gen.limit:
                        return
                    gen.reason = "length"
        self.finish(rid, gen)
        del self.active[rid]

    def _read(self, rid, gen):
        handle = gen.handle
        while handle.can_read():
            for result in handle.read().values():
                if gen.cancelled:
                    continue
                chunk = []
                for token in result.generated_ids:
                    # As in the native worker, the terminal EOS is not part
                    # of the assistant span that Muse replays on the next turn.
                    if gen.ignore_eos or token not in EOS:
                        gen.ids.append(token)
                        chunk.append(gen.decoder.step(self.tokenizer, token) or "")
                if result.finish_reason.name == "LENGTH":
                    gen.reason = "length"
                if any(chunk):
                    gen.first = gen.first or time.monotonic()
                    self.send(request_id=rid, token="".join(chunk))
        status = handle.get_status().name
        if status != "RUNNING":
            if status == "IGNORED":
                # GenAI marks a request ignored when the scheduler runs out of KV blocks.
                self.send(
                    request_id=rid,
                    error="OpenVINO KV cache exhausted. Shorten the prompt or reduce concurrency.",
                    code="device_memory_exhausted",
                )
            elif status == "FAILED":
                self.send(
                    request_id=rid,
                    error=f"OpenVINO request {status.lower()}",
                    code="generation_failed",
                )
            else:
                self.finish(rid, gen)
            del self.active[rid]

    def busy(self) -> bool:
        return bool(self.active) or (not self.windowed and self.pipeline.has_non_finished_requests())

    def run(self):
        self.send(
            ready=True,
            multiplexed=True,
            supports_image=not self.windowed,
            supports_video=self.video_processor is not None,
            supports_ignore_eos=True,
            default_stop_strings=["<|end_of_text|>", "<|eot|>"],
            max_named_sessions=self.args.concurrency,
            max_inflight_requests=self.args.concurrency,
        )
        # Run all GenAI mutations on one thread. A partial image upload must not block decode.
        pending = bytearray()
        while True:
            busy = self.busy()
            if select.select([0], [], [], 0 if busy else None)[0]:
                chunk = os.read(0, 65536)
                if not chunk:
                    return
                parts = chunk.split(b"\n")
                pending.extend(parts[0])
                for part in parts[1:]:
                    self.command(json.loads(pending))
                    pending = bytearray(part)
            if self.busy():
                if not self.windowed:
                    self.pipeline.step()
                for rid, gen in list(self.active.items()):
                    self.drain(rid, gen)


def scheduler_config(genai, args):
    scheduler = genai.SchedulerConfig()
    scheduler.max_num_seqs = args.concurrency
    # GenAI shares the cache across clients and splits it between target
    # and draft. With 3 GB, a single 128K DFlash2 request exhausts its share.
    scheduler.cache_size = 5 if args.context * args.concurrency > 65536 else 3
    scheduler.enable_prefix_caching = args.prefix_cache
    # If generation ends on the first token, DFlash can reuse only chunks
    # processed before the final prefill step. Keep GenAI's smaller budget
    # for cached drafting at short contexts. Larger batches speed up long inputs.
    short_draft = args.width and args.prefix_cache and args.context <= 8192
    scheduler.max_num_batched_tokens = 256 if short_draft else 2048
    return scheduler


def pipeline_properties(genai, draft, config):
    properties = {}
    # With the export's activation scale, GenAI 2026.5.1 on GPU can emit
    # only token 0 for cached images and images split across prefill steps.
    positions = config["text_config"]["max_position_embeddings"]
    if RELEASE_BY_CONTEXT[positions] == "glimmer_1_5":
        properties["ACTIVATIONS_SCALE_FACTOR"] = 32.0
    if draft:
        properties["draft_model"] = genai.draft_model(draft, "GPU")
    return properties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--prefix-cache", action="store_true")
    parser.add_argument("--windowed", action="store_true")
    args = parser.parse_args()
    if args.windowed and (args.draft or args.width or args.prefix_cache or args.concurrency != 1):
        parser.error("Windowed prefill requires one slot, no prefix reuse and no assistant")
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
    if args.windowed:
        from ._openvino_windowed import WindowedModel

        config = json.loads((args.target / "config.json").read_text())
        pipeline = WindowedModel(args.target, config["text_config"], args.context)
        tokenizer = Tokenizer.from_file(str(args.target / "tokenizer.json"))
        Worker(pipeline, tokenizer, args, output, config).run()
        return
    scheduler = scheduler_config(genai, args)
    with tempfile.TemporaryDirectory(prefix="muse-openvino-") as directory:
        config = stage_ir(Path(directory), args.target, args.draft, args.width)
        properties = pipeline_properties(genai, args.draft, config)
        pipeline = genai.ContinuousBatchingPipeline(directory, scheduler, "GPU", properties)
        tokenizer = Tokenizer.from_file(str(args.target / "tokenizer.json"))
        Worker(pipeline, tokenizer, args, output, config).run()


if __name__ == "__main__":
    main()
