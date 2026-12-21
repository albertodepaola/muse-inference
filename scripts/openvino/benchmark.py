#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the B70 forced-length test. Emit one JSON object per serial run set or batch."""

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT = (
    "Explain how a write-ahead log protects a database after power loss, with a recovery example."
)

VARIED_PROMPTS = (
    PROMPT,
    "Implement an LRU cache in Python and explain its running time.",
    "Explain why the sky looks blue in three concise paragraphs.",
    "Calculate 17 times 23, then verify with a second approach.",
)


def request(url: str, payload: dict, start: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    first = usage = finish = None
    begin = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    raise RuntimeError(obj["error"])
                usage = obj.get("usage") or usage
                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    if first is None and any(
                        delta.get(k)
                        for k in ("content", "reasoning_content", "reasoning", "tool_calls")
                    ):
                        first = time.perf_counter()
                    finish = choice.get("finish_reason") or finish
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} {exc.read(512)!r}") from exc
    end = time.perf_counter()
    if (
        first is None
        or not usage
        or usage["completion_tokens"] != payload["max_tokens"]
        or finish != "length"
    ):
        raise RuntimeError(f"Incomplete stream, usage={usage}, finish={finish}")
    tokens = usage["completion_tokens"]
    return dict(
        start=begin - start,
        ttft=first - begin,
        seconds=end - begin,
        completion_tokens=tokens,
        decode_tok_s=(tokens - 1) / (end - first),
        finish_reason=finish,
    )


def summarize(rows: list[dict], streams: int, elapsed: float) -> dict:
    overlap = 0
    if streams > 1:
        # All streams must deliver at least one token before the earliest completion.
        overlap = min(r["start"] + r["seconds"] for r in rows) - max(
            r["start"] + r["ttft"] for r in rows
        )
        if overlap <= 0:
            raise RuntimeError("No interval with all output streams active")
    return dict(
        rows=rows,
        wall=elapsed,
        overlap=overlap,
        aggregate_tok_s=sum(r["completion_tokens"] for r in rows) / elapsed,
        mean_decode_tok_s=statistics.fmean(r["decode_tok_s"] for r in rows),
    )


def benchmark(
    url: str, model: str, repeats: int = 1, *, varied: bool = False
) -> None:
    payload = dict(
        model=model,
        temperature=0,
        top_p=1,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"reasoning_strength": "low", "reasoning_effort": "low"},
    )
    schedule = [
        ("warmup", 1),
        ("serial", 1),
        ("warm-c2", 2),
        *[("timed-c2", 2)] * repeats,
        ("warm-c4", 4),
        *[("timed-c4", 4)] * repeats,
    ]
    for label, streams in schedule:
        payload["max_tokens"] = 64 if label == "warmup" else 256
        barrier = threading.Barrier(streams)

        def submit(index):
            prompt = VARIED_PROMPTS[index] if varied else PROMPT
            body = dict(payload, messages=[{"role": "user", "content": prompt}])
            barrier.wait(10)
            row = request(url, body, start)
            if varied:
                row["prompt_index"] = index
            return row

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=streams) as pool:
            rows = list(pool.map(submit, range(3 if label == "serial" else streams)))
        summary = summarize(rows, streams, time.perf_counter() - start)
        print(json.dumps(dict(test=label, model=model, width=None, **summary)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8082")
    parser.add_argument("--model", default="glimmer")
    parser.add_argument(
        "--varied", action="store_true", help="Use different fixed questions within each batch"
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="Timed batches per concurrency level"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected a positive repeat count")
    benchmark(
        args.base.rstrip("/") + "/v1/chat/completions",
        args.model,
        args.repeats,
        varied=args.varied,
    )


if __name__ == "__main__":
    main()
