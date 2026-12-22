#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Time single-request Glimmer prefill and decode on a dedicated local server.

Start serve with --concurrency 1 --prefix-cache-entries 0. Redirect stdout to a
JSONL file for per-request data. Diagnostics and medians go to stderr.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
import time

from muse_inference import Client

TASKS = (
    "Implement a Python LRU cache with type hints, docstrings and unit tests.",
    "Explain write-ahead logging, crash recovery and checkpoints with worked examples.",
    "Write a Python CSV streaming parser with tests for quoted fields and line breaks.",
)


def prompt(task: str, padding: int) -> str:
    # Calibrate the rendered length with the server so the template counts too.
    return "Ignore this padding:" + " pad" * padding + "\n\n" + task


def request(client: Client, task: str, padding: int, limit: int) -> dict:
    start = time.monotonic()
    result = client.chat(
        [{"role": "user", "content": prompt(task, padding)}],
        max_tokens=limit, reasoning_effort="low", temperature=0,
    )
    elapsed = time.monotonic() - start
    usage = result["usage"]
    if usage["prompt_tokens_details"]["cached_tokens"] != 0:
        raise ValueError("Prompt reuse detected. Restart with --prefix-cache-entries 0.")
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "finish_reason": result["choices"][0]["finish_reason"],
        "wall_s": round(elapsed, 4),
        **result.get("timings", {}),
    }


def measure(client: Client, lengths: list[int], limit: int, runs: int) -> None:
    # A warm-up exercises both phases before measuring any request.
    # One-token calibration has no meaningful decode rate.
    with contextlib.redirect_stderr(io.StringIO()):
        request(client, TASKS[0], 16, min(64, limit))
        offsets = [request(client, task, 4, 1)["prompt_tokens"] - 4 for task in TASKS]
    for length in lengths:
        if length <= max(offsets):
            raise ValueError(f"Choose a prompt length above {max(offsets)} tokens")
        rows = []
        for i in range(runs):
            task = i % len(TASKS)
            row = request(client, TASKS[task], length - offsets[task], limit)
            if row["prompt_tokens"] != length or row["completion_tokens"] != limit:
                raise ValueError(f"Unexpected token counts for {length} in, {limit} out: {row}")
            if any(not math.isfinite(row.get(k, 0)) or row.get(k, 0) <= 0
                   for k in ("decode_tok_s", "prefill_tok_s", "ttft_ms")):
                raise ValueError(f"Missing or invalid timing: {row}")
            print(json.dumps({"model": client.model, "task": task, "run": i + 1, **row}), flush=True)
            rows.append(row)
        summary = {k: round(statistics.median(row[k] for row in rows), 2)
                   for k in ("prefill_tok_s", "decode_tok_s", "ttft_ms")}
        print(f"{length} input tokens, median of {runs} {summary}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Defaults to the client environment or localhost:8000/v1")
    parser.add_argument("--model", default="glimmer_1_5", help="Served model ID, e.g. muse-glimmer-30B for 1.0")
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 2048, 8192])
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1 or args.output_tokens < 2 or min(args.lengths) < 1:
        parser.error("Use positive runs and lengths, and at least two output tokens.")
    client = Client(base_url=args.base_url, model=args.model, timings=True, timeout=1800)
    measure(client, args.lengths, args.output_tokens, args.runs)


if __name__ == "__main__":
    main()
