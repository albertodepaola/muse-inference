# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Run the live smoke test against the installed wheel, using an isolated server."""

from __future__ import annotations

import argparse
import ast
import os
import runpy
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]


def _catalog_rules() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The server's model suffixes and DFlash draft names, read from its source: the build runner
    checks the model before the package and its dependencies are installed."""
    tree = ast.parse((ROOT / "python/src/muse_inference/catalog.py").read_text())
    values = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
              for target in node.targets if isinstance(target, ast.Name)}
    return ast.literal_eval(values["MODEL_SUFFIXES"]), ast.literal_eval(values["DFLASH_DRAFTS"])


MODEL_SUFFIXES, DFLASH_DRAFTS = _catalog_rules()


def check_model(model: Path, model_format: str) -> Path:
    """Validate on the runner before building; keep HF snapshot symlinks intact.

    model_format is the export the wheel being built serves: .ptn for ROCm and Intel Vulkan, .pte for CUDA and Metal.
    """
    if model_format not in MODEL_SUFFIXES:
        raise ValueError(f"Unknown model format {model_format!r}; expected one of {', '.join(MODEL_SUFFIXES)}")
    if not model.is_absolute():
        raise ValueError(f"--model must be an absolute path to a local {model_format} or export directory")
    if model.is_dir():
        # A .ptn's DFlash drafts sit beside it but are not models; another format's export is not this wheel's.
        programs = [file for file in model.iterdir() if file.is_file() and file.suffix == model_format
                    and file.name not in DFLASH_DRAFTS]
        if len(programs) != 1:
            raise ValueError(f"Expected one {model_format} directly in {model}, found {len(programs)}; specify the file instead")
        model = programs[0]
    if model.suffix != model_format or model.name in DFLASH_DRAFTS or not model.is_file() or not model.stat().st_size:
        raise ValueError(f"Expected a non-empty local {model_format} model file: {model}")
    if sys.platform == "linux" and model.suffix == ".pte":
        data = model.with_name("aoti_cuda_blob.ptd")
        if not data.is_file() or not data.stat().st_size:
            raise ValueError(f"CUDA export requires a non-empty {data} beside the PTE")
    return model


def bundled_tokenizer(value: str) -> str:
    """A tokenizer profile the package bundles, such as tokenizers/glimmer_1_5; nothing else."""
    path = Path(value)
    if (path.is_absolute() or len(path.parts) != 2 or path.parts[0] != "tokenizers"
            or not (ROOT / path / "tokenizer.json").is_file()):
        raise argparse.ArgumentTypeError(f"expected a bundled tokenizer profile such as tokenizers/glimmer_1_5, not {value!r}")
    return value


# The smoke script validates its own --token-budget-scale; check the value the same way up front.
positive_int = runpy.run_path(str(ROOT / "scripts/smoke_test.py"))["positive_int"]


def smoke_command(url: str, output: Path, budget_scale: int = 1) -> list[str]:
    return [sys.executable, "-I", str(ROOT / "scripts/smoke_test.py"),
            "--base-url", url, "--requests", "8", "--concurrency", "4", "--output", str(output / "smoke.json"),
            *(["--token-budget-scale", str(budget_scale)] if budget_scale != 1 else [])]


def run(output: Path, model: Path, native_device: str | None = None, tokenizer: str | None = None,
        budget_scale: int = 1, *, model_format: str) -> None:
    import muse_inference

    model = check_model(model, model_format)
    if not Path(muse_inference.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Install the built wheel first; do not use an editable installation.")
    output.mkdir(parents=True, exist_ok=True)
    output = output.resolve()
    with tempfile.TemporaryDirectory(prefix="muse-inference-smoke-") as temporary:
        home = Path(temporary)
        env = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(name, None)
        env.update(HOME=str(home), NO_COLOR="1")
        # The live client talks to our loopback server, never to an outbound HTTP proxy.
        env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (
            env.get("no_proxy"), env.get("NO_PROXY"), "localhost,127.0.0.1,::1",
        )))
        command = [sys.executable, "-I", "-m", "muse_inference.cli"]
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        log_path = output / "server.log"
        with log_path.open("w") as log:
            server = subprocess.Popen(
                [*command, "serve", "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
                 "--context", "4096", "--concurrency", "4", "--prefix-cache-entries", "8",
                 "--prefix-checkpoint-prompt-end", "every",
                 *(["--native-device", native_device] if native_device else []),
                 *(["--tokenizer", tokenizer] if tokenizer else [])],
                cwd=home, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                opener = build_opener(ProxyHandler({}))
                deadline = time.monotonic() + 180
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"Server exited during startup ({server.returncode})")
                    try:
                        with opener.open(url + "/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError):
                        pass
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Server did not become ready within 180 seconds")
                    time.sleep(0.5)
                subprocess.run(smoke_command(url, output, budget_scale), cwd=home, env=env, check=True, timeout=600)
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited during the smoke test ({server.returncode})")
            except BaseException:
                print(log_path.read_text(errors="replace")[-16000:], file=sys.stderr)
                raise
            finally:
                # Include the native worker, including after a Python server crash.
                try:
                    os.killpg(server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    try:
                        os.killpg(server.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    server.wait()
        print(f"Live wheel smoke passed. Report and server log: {output}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/live"))
    parser.add_argument("--model", required=True, type=Path, help="absolute path to a local .pte, .ptn or export directory")
    parser.add_argument("--format", required=True, choices=[suffix.removeprefix(".") for suffix in MODEL_SUFFIXES],
                        help="the export the wheel serves: ptn for ROCm and Intel Vulkan, pte for CUDA and Metal")
    parser.add_argument("--check-model-only", action="store_true", help="validate the local export before building the wheel")
    parser.add_argument("--native-device", choices=["auto", "gpu", "cpu"],
                        help="device for a .ptn; gpu fails the smoke when the GPU backend does not load")
    parser.add_argument("--tokenizer", type=bundled_tokenizer,
                        help="bundled tokenizer profile for a model other than the default, e.g. tokenizers/glimmer_1_0")
    parser.add_argument("--token-budget-scale", type=positive_int, default=1,
                        help="multiply each smoke turn's token budget above 1, for models that reason longer")
    args = parser.parse_args(argv)
    if args.check_model_only:
        try:
            print(check_model(args.model, f".{args.format}"))
        except ValueError as error:
            parser.error(str(error))
        raise SystemExit(0)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    run(args.output, args.model, args.native_device, args.tokenizer, args.token_budget_scale, model_format=f".{args.format}")


if __name__ == "__main__":
    main()
