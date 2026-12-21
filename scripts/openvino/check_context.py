# SPDX-License-Identifier: Apache-2.0
"""Test a local Muse wheel with windowed prefill and a real near-limit text prompt."""

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from long_prompts import make_prompt, make_scattered_prompt
from muse_inference import _openvino_windowed

from tokenizers import Tokenizer

PORT = 8124
ROOT = f"http://127.0.0.1:{PORT}"
MODEL = "glimmer_1_5"
MAX_NEW = 256
START = time.monotonic()


def report(event, **values):
    print(
        json.dumps(
            {"event": event, "seconds": round(time.monotonic() - START, 3), **values}
        ),
        flush=True,
    )


def payload(text, limit=MAX_NEW, **options):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": limit,
        "temperature": 0,
        "top_p": 1,
        "chat_template_kwargs": {
            "reasoning_effort": "low",
            "reasoning_strength": "low",
        },
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body.update(options)
    return json.dumps(body).encode()


def stream(text, limit=MAX_NEW, **options):
    request = urllib.request.Request(
        ROOT + "/v1/chat/completions",
        data=payload(text, limit, **options),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    first = finish = usage = None
    done = False
    answer = []
    try:
        with urllib.request.urlopen(request, timeout=18000) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    return {
                        "error": "server streaming error",
                        "elapsed": time.monotonic() - start,
                    }
                usage = obj.get("usage") or usage
                for choice in obj.get("choices", ()):
                    delta = choice.get("delta") or {}
                    if first is None and any(
                        delta.get(key)
                        for key in ("content", "reasoning", "reasoning_content")
                    ):
                        first = time.monotonic()
                    # Persist only the visible answer. Never record reasoning or the prompt.
                    if delta.get("content"):
                        answer.append(delta["content"])
                    finish = choice.get("finish_reason") or finish
    except urllib.error.HTTPError as exc:
        result = {"status": exc.code, "elapsed": time.monotonic() - start}
        try:
            error = json.load(exc)["error"]
            result["code"] = error.get("code") or error.get("type")
            result["context_error"] = "context" in str(error).lower()
        except (TypeError, ValueError, AttributeError, KeyError):
            pass
        return result
    except (OSError, RuntimeError, ValueError) as exc:
        return {"error": type(exc).__name__, "elapsed": time.monotonic() - start}
    end = time.monotonic()
    if not done or not usage:
        return {"error": "missing usage or DONE", "elapsed": end - start}
    n = usage["completion_tokens"]
    return {
        "status": 200,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": n,
        "ttft": first - start if first is not None else None,
        "decode_tok_s": (n - 1) / (end - first) if n > 1 and first else None,
        "elapsed": end - start,
        "finish": finish,
        "answer": "".join(answer).strip()[:120],
    }


def ready(process, path):
    for _ in range(420):
        if process.poll() is not None:
            raise RuntimeError(f"Muse exited {process.returncode}. See {path}")
        try:
            with urllib.request.urlopen(ROOT + "/v1/models", timeout=2) as response:
                model = json.load(response)["data"][0]["id"]
                if model != MODEL:
                    raise RuntimeError(f"Unexpected model {model}")
                if "OpenVINO windowed prefill" not in path.read_text():
                    raise RuntimeError("Missing windowed worker banner")
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("Startup timeout")


def disconnect(text, budget, path):
    offset = path.stat().st_size
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    start = time.monotonic()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=payload(text),
        headers={"Content-Type": "application/json"},
    )
    try:
        for _ in range(1200):
            if f"Prefill 32768/{budget}" in path.read_text()[offset:]:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("No prefill progress before disconnect")
    finally:
        conn.close()
    closed = time.monotonic()
    # The server checks disconnects between GPU calls. Allow transient busy responses.
    while True:
        follow = stream("What is 7 plus 8? Answer with only the number.", 128)
        if follow.get("status") not in (429, 503) or time.monotonic() - closed > 25:
            break
        time.sleep(0.3)
    completed = f"Prefill {budget}/{budget}" in path.read_text()[offset:]
    correct = follow.get("answer", "").strip(" .") == "15" and not completed
    report(
        "disconnect",
        prompt=budget,
        closed_after=closed - start,
        completed_prefill=completed,
        recovery=time.monotonic() - closed,
        correct=correct,
        **follow,
    )
    return correct


def run(args):
    target = args.target.resolve(strict=True)
    tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
    module = Path(_openvino_windowed.__file__)
    report(
        "start",
        module_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256((target / "config.json").read_bytes()).hexdigest(),
        context=args.context,
        windows=args.windows,
        single=args.single,
        offset=args.offset,
    )
    cmd = [
        sys.executable,
        "-m",
        "muse_inference",
        "serve",
        "--model",
        str(target),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--context",
        str(args.context),
        "--openvino-windowed",
        "--no-dflash",
    ]
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", PORT))
    ok = True
    with args.server_log.open("x") as log:
        process = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "OPENVINO_LOG_LEVEL": "2"},
        )
        try:
            ready(process, args.server_log)
            warm = "What is 3 plus 4? Reply with the number only."
            row = stream(warm, 128)
            report("warmup", **row)
            if row.get("answer", "").strip(" .") != "7":
                raise RuntimeError("Unexpected warmup result")
            overhead = row["prompt_tokens"] - len(
                tokenizer.encode(warm, add_special_tokens=False).ids
            )
            if args.checks:
                result = stream(
                    "What is 5 plus 4? Reply with the number only.",
                    128,
                    temperature=0.25,
                    top_p=0.9,
                    top_k=32,
                    seed=42,
                )
                report("sample", **result)
                ok &= result.get("answer", "").strip(" .") == "9"
                result = stream(warm, 16, ignore_eos=True)
                report("length", **result)
                ok &= (
                    result.get("completion_tokens") == 16
                    and result.get("finish") == "length"
                )
            make = make_prompt if args.single else make_scattered_prompt
            for window in args.windows:
                seed = 1000 * (window // 1024) + args.offset
                budget = window - MAX_NEW
                text, expected = make(tokenizer, budget - overhead, seed)
                report(
                    "request",
                    window=window,
                    prompt=budget,
                    expected=expected,
                    overhead=overhead,
                    input_bytes=len(text.encode()),
                    text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                )
                if args.disconnect and window >= 65536:
                    ok &= disconnect(text, budget, args.server_log)
                    args.disconnect = False
                if args.overflow and window == args.context:
                    reject = stream(text, MAX_NEW + 1)
                    report("overflow", prompt=budget, max_new=MAX_NEW + 1, **reject)
                    ok &= reject.get("status") == 400 and bool(
                        reject.get("context_error")
                    )
                row = stream(text)
                answer = " ".join(re.findall(r"\d+", row.get("answer", "")))
                correct = (
                    answer == expected
                    and row.get("finish") == "stop"
                    and row.get("prompt_tokens") == budget
                    and row.get("ttft") is not None
                    and 0 < row.get("completion_tokens", 0) <= MAX_NEW
                )
                ok &= correct
                report(
                    "retrieval",
                    window=window,
                    correct=correct,
                    expected=expected,
                    **row,
                )
                if "error" in row or process.poll() is not None:
                    break
            if args.fill and process.poll() is None:
                # Exercise the final available position and measure exact usage.
                budget = args.context - MAX_NEW
                text, _ = make_prompt(tokenizer, budget - overhead, args.offset + 1717)
                report("fill_request", prompt=budget, max_new=MAX_NEW, ignore_eos=True)
                row = stream(text, MAX_NEW, ignore_eos=True)
                row.pop("answer", None)
                correct = (
                    row.get("prompt_tokens") == budget
                    and row.get("completion_tokens") == MAX_NEW
                    and row.get("finish") == "length"
                )
                ok &= correct
                report("fill", correct=correct, **row)
            if process.poll() is None:
                follow = stream("What is 4 plus 7? Answer with only the number.", 128)
                report("post", **follow)
                ok &= follow.get("answer", "").strip(" .") == "11"
            else:
                ok = False
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    report("finished", ok=ok)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "windows",
        type=int,
        nargs="*",
        help="Total positions, including 256 reserved for output",
    )
    parser.add_argument("--target", type=Path, default=Path("/models/target15"))
    parser.add_argument("--context", type=int, default=1048576)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument(
        "--single", action="store_true", help="Place a single code near the first token"
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Change the deterministic synthetic document",
    )
    parser.add_argument(
        "--overflow",
        action="store_true",
        help="Check one-token overflow before the largest request",
    )
    parser.add_argument(
        "--checks",
        action="store_true",
        help="Check seeded sampling and a fixed output budget",
    )
    parser.add_argument(
        "--disconnect",
        action="store_true",
        help="Close a request during prefill then verify service",
    )
    parser.add_argument(
        "--fill",
        action="store_true",
        help="Run an additional generation to the final position",
    )
    args = parser.parse_args()
    if not 8192 <= args.context <= 1048576 or any(
        not 8192 <= n <= args.context for n in args.windows
    ):
        parser.error("Require 8192 <= window <= context <= 1048576")
    if not args.windows and not args.fill:
        parser.error("Specify a window or --fill")
    if args.disconnect and not any(n >= 65536 for n in args.windows):
        parser.error("--disconnect requires a window of at least 65536")
    if args.overflow and args.context not in args.windows:
        parser.error("--overflow requires a retrieval at the full context")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
