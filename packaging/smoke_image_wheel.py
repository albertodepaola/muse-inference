# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Live image smoke for native GPUs, CUDA and Metal. Use the installed wheel's python -I."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import sysconfig
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

from muse_inference import Client, download, runtime

VARIANTS = {f"muse-glimmer-k-quant-{q}-128K-text-image-dflash2-metal" for q in ("17G", "dynamic")}
SYSTEM = "Reasoning strength: low. Follow the instructions in the question."
QUESTION = "What color fills the image? Answer with exactly one word."
PREFIX = "This entry belongs to the catalog. " * 32
# With this prompt and the packaged tokenizer, the 448×448 image occupies [256, 512).
IMAGE_START = 256
IMAGE_END = IMAGE_START + 256


def verify_install(wheel: Path) -> dict:
    """Reject editable installs and same-version wheels with a swapped server or worker."""
    package = Path(runtime.__file__).resolve().parent
    if not sys.flags.isolated or package.parent not in {
        Path(sysconfig.get_path(k)).resolve() for k in ("purelib", "platlib")
    }:
        raise ValueError("install the wheel in a clean environment and use its python -I")
    worker = runtime.native_dir() / "muse_glimmer_batching_worker"
    native = "muse_inference/_native/muse_glimmer_batching_worker"
    # Even a wheel of the same version may contain a different native worker.
    # Compare installed bytes, not just metadata or a recorded install URL.
    with ZipFile(wheel) as archive:
        payload = {}
        for name in archive.namelist():
            rel = name
            match = re.fullmatch(r"[^/]+\.data/(?:purelib|platlib)/(.+)", name)
            if match:
                rel = match[1]
            if rel.startswith("muse_inference/") and not rel.endswith("/"):
                if rel in payload or ".." in Path(rel).parts:
                    raise ValueError(f"invalid or duplicate package path: {rel}")
                payload[rel] = name
        metadata = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if (
            len(metadata) != 1
            or native not in payload
            or worker.resolve() != (package.parent / native).resolve()
        ):
            raise ValueError("expected a muse-inference wheel with its own native worker")
        for name in [*payload, metadata[0], str(Path(metadata[0]).with_name("WHEEL"))]:
            with archive.open(payload.get(name, name)) as original, (package.parent / name).open("rb") as installed:
                digest = hashlib.file_digest(original, "sha256").hexdigest()
                if digest != hashlib.file_digest(installed, "sha256").hexdigest():
                    raise ValueError(f"installed file differs from {wheel.name}: {name}")
                if name == native:
                    worker_sha = digest
    with wheel.open("rb") as f:
        return {
            "wheel": str(wheel),
            "wheel_sha256": hashlib.file_digest(f, "sha256").hexdigest(),
            "version": version("muse-inference"),
            "worker": str(worker),
            "worker_sha256": worker_sha,
        }


def png(rgb: tuple[int, int, int], level: int = 6) -> bytes:
    def chunk(kind, data):
        return (
            struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data))
        )

    header = struct.pack("!2I5B", 448, 448, 8, 2, 0, 0, 0)
    rows = (b"\0" + bytes(rgb) * 448) * 448
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, level))
        + chunk(b"IEND", b"")
    )


def server_command(model: Path | None, entries: int | None, port: int, *, native: bool = False) -> list[str]:
    serve = [sys.executable, "-I", "-m", "muse_inference", "serve"]
    if native:
        return [*serve, "--port", str(port), "--native-device", "gpu", "--concurrency", "1", "--context", "8192"]
    if model is None:
        return [*serve, "--port", str(port)]
    if sys.platform == "linux":
        if not (model.parent / "aoti_cuda_blob.ptd").is_file():
            raise ValueError("CUDA solo image export requires aoti_cuda_blob.ptd beside the PTE")
        mode = ["--no-dflash", "--dflash-n-draft", "0", "--context", "2048"]
    elif sys.platform == "darwin":
        if model.stem not in VARIANTS:
            raise ValueError("expected a named Metal image DFlash2 export")
        mode = ["--dflash", "--dflash-n-draft", "7", "--context", "4096"]
    else:
        raise ValueError("expected Linux/CUDA or macOS/Metal")
    if not runtime.supports_images(model):
        raise ValueError("expected a vision-enabled PTE with its sibling pos_embed.bin")
    return [
        *serve,
        "--model",
        str(model),
        # The local vision fixtures and image token offsets are for Glimmer 1.0.
        "--tokenizer",
        "tokenizers/glimmer_1_0",
        *mode,
        "--concurrency",
        "4",
        "--prefix-cache-entries",
        str(entries),
        "--prefix-checkpoint-prompt-end",
        "initial",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


@contextmanager
def dedicated_server(model: Path | None, entries: int | None, out: Path, *, native: bool = False):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = server_command(model, entries, port, native=native)
    (out / "command.json").write_text(json.dumps(command, indent=2))
    log_path = out / "server.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            command,
            cwd=out,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 180
            # The CLI binds before starting uvicorn. Wait for *this child's* readiness,
            # not a successful connection to a potentially unrelated listener.
            with log_path.open("rb") as reader:
                pending = b""
                while proc.poll() is None and time.monotonic() < deadline:
                    pending += reader.read()
                    if b"Application startup complete" in pending:
                        break
                    pending = pending[-64:]
                    time.sleep(0.25)
                else:
                    raise RuntimeError(f"server did not start (exit={proc.poll()}); see {log_path}")
            if model is None and not native:
                worker = (runtime.native_dir() / "muse_glimmer_batching_worker").resolve()
                pids = subprocess.check_output(["ps", "-s", str(proc.pid), "-o", "pid="], text=True).split()
                workers = [Path("/proc") / pid for pid in pids if (Path("/proc") / pid / "exe").resolve() == worker]
                if len(workers) != 1:
                    raise RuntimeError(f"expected one installed worker in the test server session, got {workers}")
                argv = (workers[0] / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
                (out / "worker.json").write_text(json.dumps(argv, indent=2))
                check_default_worker(argv)
            yield port
            if proc.poll() is not None:
                raise RuntimeError(f"server exited during trial; see {log_path}")
        finally:
            # Stop only the new process group, even if the CLI died before its worker.
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def check_default_worker(argv: list[str]) -> None:
    selected = download.default_model()
    if selected is None or selected.path.stem != "muse-glimmer-k-quant-17G-131056-text-image-dflash2-cuda":
        raise ValueError("pull glimmer_1_0 did not select the 17G CUDA image-text DFlash2 checkpoint")
    expected = {
        "--backend=cuda", "--dflash=true", "--dflash_n_draft=15", "--max_session_tokens=131056",
        f"--pte={selected.path}", f"--data_path={selected.path.with_name('aoti_cuda_blob.ptd')}",
        f"--pos_embed_path={selected.path.with_name('pos_embed.bin')}",
    }
    if missing := expected.difference(argv):
        raise ValueError(f"unexpected CUDA default worker; missing {sorted(missing)}")


def cuda_default_trial(out: Path) -> None:
    # Isolate the selection without discarding the runner's Hugging Face download cache.
    os.environ["XDG_DATA_HOME"] = str(out / "data")
    with (out / "pull.log").open("wb") as log:
        subprocess.run([sys.executable, "-I", "-m", "muse_inference", "pull", "glimmer_1_0"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    with dedicated_server(None, None, out) as port, (out / "answers.jsonl").open("w") as log:
        client = Client(base_url=f"http://127.0.0.1:{port}/v1", timeout=200)
        for color, rgb in (("red", (240, 8, 9)), ("blue", (8, 11, 242))):
            answer = client.generate(QUESTION, image=png(rgb), system=SYSTEM, temperature=0, max_tokens=128)
            print(json.dumps({"expected": color, "answer": answer}), file=log, flush=True)
            check_color(answer, color)


def native_selected_trial(out: Path) -> None:
    selected = download.default_model()
    if selected is None or selected.path.suffix != ".ptn" or not selected.vision:
        raise ValueError("pull a native Glimmer export with vision before running --native-selected")
    with dedicated_server(None, None, out, native=True) as port, (out / "answers.jsonl").open("w") as log:
        client = Client(base_url=f"http://127.0.0.1:{port}/v1", model=selected.model_id, timeout=200)
        for color, rgb in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
            content = [client.image_part(png(rgb)), {"type": "text", "text": QUESTION}]
            result = client.chat(
                [{"role": "user", "content": content}], temperature=0, reasoning_effort="low", max_tokens=512
            )
            choice = result["choices"][0]
            answer = choice["message"].get("content") or ""
            finish = choice["finish_reason"]
            print(json.dumps({"model": selected.model_id, "expected": color, "answer": answer,
                              "finish_reason": finish, "usage": result["usage"]}), file=log, flush=True)
            if finish != "stop":
                raise ValueError(f"expected complete answer for {color}, got finish_reason={finish}")
            check_color(answer, color)


def check_color(answer: str, expected: str) -> None:
    if not re.fullmatch(r"[\s\W]*" + expected + r"[\s\W]*", answer, re.I):
        raise ValueError(f"expected {expected!r}, got {answer!r}")


def check_cache(rows: dict, entries: int) -> None:
    cold, exact, reencoded, shared, changed = (
        rows[k] for k in ("seed", "exact", "reencoded", "shared", "changed")
    )
    if cold["cached"] != 0 or not all(
        r["prompt"] == cold["prompt"] for r in (exact, reencoded, changed)
    ):
        raise ValueError(f"expected a cold start and equal-length image replays: {rows}")
    if not entries:
        if any(r["cached"] != 0 for r in rows.values()):
            raise ValueError(f"unexpected cache hit with cache off: {rows}")
        return
    if not all(r["cached"] == cold["prompt"] - 1 for r in (exact, reencoded)):
        raise ValueError(f"fresh sessions did not reuse the exact/re-encoded image: {rows}")
    if not 0 < changed["cached"] <= IMAGE_START:
        raise ValueError(
            f"changed pixels must reuse only the preceding text, not the image: {rows}"
        )
    if shared["cached"] < IMAGE_END:
        raise ValueError(
            f"changing only the short final question should retain the image prefix: {rows}"
        )


def trial(port: int, entries: int, out: Path) -> str:
    client = Client(base_url=f"http://127.0.0.1:{port}/v1", timeout=200)
    red = png((240, 8, 9))
    red2 = png((240, 8, 9), 1)
    blue = png((8, 11, 242))
    if red2 == red:
        raise ValueError("re-encoded fixture is not distinct")
    log_lock = Lock()

    def ask(sid: str, image: bytes, question: str, color: str) -> dict:
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PREFIX},
                    client.image_part(image),
                    {"type": "text", "text": question},
                ],
            },
        ]
        row = {"session": sid, "expected": color, "started": time.monotonic()}
        try:
            reply = client.chat(messages, session_id=sid, temperature=0, max_tokens=128)
            row["finished"] = time.monotonic()
            choice = reply["choices"][0]
            row["answer"] = choice["message"]["content"]
            row["finish"] = choice["finish_reason"]
            row["prompt"] = reply["usage"]["prompt_tokens"]
            row["cached"] = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
        except Exception as exc:
            row.setdefault("finished", time.monotonic())
            row["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # Persist each result before validation, even if a sibling request fails.
            with log_lock, (out / "sessions.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
        if row["finish"] != "stop" or not 0 <= row["cached"] < row["prompt"]:
            raise ValueError(f"incomplete response or invalid cached token count: {row}")
        check_color(row["answer"], color)
        return row

    def close_session(sid: str) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request("DELETE", f"/v1/sessions/{sid}")
            response = conn.getresponse()
            if response.status != 200 or json.load(response).get("closed") is not True:
                raise RuntimeError(f"could not close {sid} (HTTP {response.status})")
        finally:
            conn.close()

    rows = {"seed": ask("seed", red, QUESTION, "red")}
    # Close the source session before any new request can hit its prefix.
    close_session("seed")
    cases = [
        ("exact", red, QUESTION, "red"),
        ("reencoded", red2, QUESTION, "red"),
        ("shared", red, "Name the predominant color in one word.", "red"),
        ("changed", blue, QUESTION, "blue"),
    ]
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        pending = {case[0]: pool.submit(ask, *case) for case in cases}
        rows.update({sid: future.result() for sid, future in pending.items()})
    # These are client call intervals: the worker may still process the requests serially.
    if max(rows[sid]["started"] for sid in pending) >= min(rows[sid]["finished"] for sid in pending):
        raise ValueError("expected four client requests in flight at the same time")
    check_cache(rows, entries)
    for sid in pending:
        close_session(sid)
    # Also cover the public image= convenience interface without warming the seed.
    answer = client.generate(QUESTION, image=blue, system=SYSTEM, temperature=0, max_tokens=128)
    check_color(answer, "blue")
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel", required=True, type=Path, help="exact wheel installed in this environment"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="local CUDA solo or Metal DFlash2 image export")
    source.add_argument("--cuda-default", action="store_true", help="pull glimmer_1_0 and serve the CUDA default")
    source.add_argument("--native-selected", action="store_true", help="serve the selected .ptn on a native GPU")
    parser.add_argument(
        "--output", required=True, type=Path, help="new directory for logs and results"
    )
    parser.add_argument(
        "--also-cache-off",
        action="store_true",
        help="repeat workload on a second fresh worker with 0 entries",
    )
    args = parser.parse_args()
    if args.cuda_default and (sys.platform != "linux" or args.also_cache_off):
        parser.error("--cuda-default requires Linux and tests unmodified serving defaults")
    if args.native_selected and (sys.platform != "linux" or args.also_cache_off):
        parser.error("--native-selected requires Linux and tests the selected profile with caching enabled")
    provenance = verify_install(args.wheel.resolve())
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    if args.native_selected:
        (output / "install.json").write_text(json.dumps(provenance, indent=2))
        native_selected_trial(output)
        print(f"PASS: native GPU, red and blue images; logs: {output}", flush=True)
        return
    if args.cuda_default:
        (output / "install.json").write_text(json.dumps(provenance, indent=2))
        cuda_default_trial(output)
        print(f"PASS: default CUDA image-text DFlash2, red and blue images; logs: {output}", flush=True)
        return
    # Do not resolve the PTE symlink: it may be in an HF snapshot beside pos_embed.bin.
    model = runtime.resolve_model(args.model.expanduser().absolute())
    (output / "install.json").write_text(json.dumps({**provenance, "model": str(model)}, indent=2))
    for entries in [8, 0] if args.also_cache_off else [8]:
        out = output / f"cache-{entries}"
        out.mkdir()
        with dedicated_server(model, entries, out) as port:
            answer = trial(port, entries, out)
        (out / "pass.json").write_text(
            json.dumps(
                {"passed": True, "cache_entries": entries, "image_smoke_answer": answer}, indent=2
            )
        )
        print(f"PASS: {model.stem}, {entries} cache entries; logs: {out}", flush=True)


if __name__ == "__main__":

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    main()
