# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Package the serving sources and artifacts produced by the ExecuTorch build."""

from __future__ import annotations

import ast
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "python/src/muse_inference"
REWRITES = {
    "executorch.examples.llm_server.python": "muse_inference._vendor.llm_server",
    "executorch.examples.models.muse_glimmer.serving": "muse_inference._vendor.glimmer",
}


def gcc_runtime_notices(openmp: bool, share: Path = Path("/usr/share")) -> list[str]:
    components = "libstdc++, libgcc" + (", libgomp" if openmp else "")
    # GCC's runtime libraries share GPLv3 with the GCC Runtime Library Exception.
    # RPMs can install the complete license pair with libgcc instead of libgomp.
    files = [ROOT / "packaging/licenses" / name for name in ("GCC-COPYING3", "GCC-RUNTIME-EXCEPTION")]
    if openmp:
        for package in ("libgomp", "libgcc", "gcc"):
            directory = share / "licenses" / package
            pair = [directory / name for name in ("COPYING3", "COPYING.RUNTIME")]
            if all(path.is_file() for path in pair):
                files = pair
                break
        debian_notice = share / "doc/libgomp1/copyright"
        if debian_notice.is_file():
            files.append(debian_notice)
    return [f"--- GNU runtime ({components})/{path.name} ---\n\n{path.read_text()}\n" for path in files]


def _inject_serving_factories(source: str) -> str:
    """Expose per-app constructors and worker environment in the pinned bootstrap without forking its worker lifecycle."""
    for old, new in (
        ("def build_app_from_args(args):", "def build_app_from_args(args, *, template_factory=ChatTemplate, "
         "chat_factory=legacy.MuseGlimmerServingChat, worker_env=None):"),
        ("                _worker_command(args),\n", "                _worker_command(args),\n                env=worker_env,\n"),
        ("    template = ChatTemplate(\n", "    template = template_factory(\n"),
        ("                yield legacy.MuseGlimmerServingChat(\n", "                yield chat_factory(\n"),
    ):
        if source.count(old) != 1:
            raise ValueError(f"ExecuTorch serve_batching.py changed; review serving factory integration: {old.strip()}")
        source = source.replace(old, new)
    return source


def license_files(directory: Path) -> list[Path]:
    """A dependency's license and notice files, whatever their exact names."""
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE"))
    )


def stb_directory(build: Path) -> Path:
    """The STB headers a native build compiled in, as it was configured."""
    stb = Path(os.environ.get("MUSE_INFERENCE_STB_INCLUDE_DIR", build / "_deps/stb-src"))
    cache = build / "CMakeCache.txt"
    if "MUSE_INFERENCE_STB_INCLUDE_DIR" not in os.environ and cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("MUSE_GLIMMER_STB_INCLUDE_DIR:"):
                value = line.split("=", 1)[1]
                if value:
                    stb = Path(value)
                break
    return stb


def stage(
    source: Path, worker_dir: Path, *, editable: bool = False, ffmpeg_prefix: Path | None = None,
    intel_patches: dict[str, str] | None = None,
) -> None:
    # Validate the entire replacement before touching an existing editable install.
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=PACKAGE) as temporary:
        staged = Path(temporary)
        revision = _stage(
            source, worker_dir, staged, editable=editable, ffmpeg_prefix=ffmpeg_prefix,
            intel_patches=intel_patches,
        )
        for name in ("_vendor", "_native"):
            destination = PACKAGE / name
            if destination.exists():
                shutil.rmtree(destination)
            (staged / name).rename(destination)
    print(f"Packaged {platform.system()} runtime from ExecuTorch {revision}")


def rocm_provenance(payload: Path) -> dict:
    """Read and check what ExecuTorch's native build recorded about a ROCm payload."""
    rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
    manifest = payload / "payload.json"
    if not manifest.is_file():
        raise ValueError(f"ROCm payload has no payload.json: {payload}")
    recorded = json.loads(manifest.read_text())
    if not (
        isinstance(recorded.get("repository"), str)
        and re.fullmatch(r"[0-9a-f]{40}", str(recorded.get("revision")))
        and recorded.get("rocm_version") == rocm["ROCM_VERSION"]
        and re.fullmatch(r"gfx[0-9a-z]+(?:;gfx[0-9a-z]+)*", str(recorded.get("gpu_targets")))
        and recorded.get("ggml_backend_dl") is True
    ):
        raise ValueError(
            f"ROCm payload must record repository, revision, rocm_version {rocm['ROCM_VERSION']}, "
            "gpu_targets and ggml_backend_dl"
        )
    missing = [name for name in rocm["REQUIRED_MODULES"] if not (payload / name).is_file()]
    if missing:
        raise ValueError(f"ROCm payload misses runtime-loaded modules: {', '.join(missing)}")
    unlicensed = [name for name in rocm["PAYLOAD_LICENSES"] if not any((payload / "licenses" / name).glob("*"))]
    if unlicensed:
        raise ValueError(f"ROCm payload misses licenses/ for: {', '.join(unlicensed)}")
    metadata = {key: recorded[key] for key in ("repository", "revision")}
    metadata.update(backend="rocm", rocm_version=recorded["rocm_version"], gpu_targets=recorded["gpu_targets"], ggml_backend_dl=True)
    for key in ("distribution", "local_changes"):
        if key in recorded:
            metadata[key] = str(recorded[key])
    return metadata


def _stage(
    source: Path, worker_dir: Path, package: Path, *, editable: bool, ffmpeg_prefix: Path | None = None,
    intel_patches: dict[str, str] | None = None,
) -> str:
    acquisition = runpy.run_path(str(ROOT / "packaging/source.py"))
    linux = platform.system() == "Linux"
    rocm = linux and os.environ.get("MUSE_INFERENCE_NATIVE_BACKEND") == "rocm"
    intel = linux and os.environ.get("MUSE_INFERENCE_NATIVE_BACKEND") == "intel"
    cuda = linux and not (rocm or intel)
    if rocm:
        metadata = rocm_provenance(worker_dir)
        revision = metadata["revision"]
        if "MUSE_INFERENCE_EXECUTORCH_SOURCE" not in os.environ:
            pinned = acquisition["source_metadata"]()["revision"]
            if pinned != revision:
                raise ValueError(f"The ROCm payload was built from ExecuTorch {revision}, not the pinned {pinned}")
        # The launcher comes from this checkout, any checkout: it must hold what the payload records.
        acquisition["validate_checkout"](source, revision, editable=editable)
        if editable and acquisition["local_source_hash"](source) != metadata.get("local_changes", ""):
            raise ValueError(f"ExecuTorch at {source} has other local changes than the ROCm payload was built with")
    else:
        metadata = acquisition["source_metadata"]()
        revision = metadata["revision"]
        acquisition["validate_checkout"](source, revision, editable=editable)
        if editable:
            local_changes = acquisition["local_source_hash"](source)
            if local_changes:
                metadata["local_changes"] = local_changes
    worker = worker_dir / "muse_glimmer_batching_worker"
    if intel:
        metadata.update(backend="intel", ggml_backend_dl=True, gpu_backend="vulkan")
        if intel_patches:
            metadata["intel_patch_sha256"] = intel_patches
    if cuda:
        metadata["backend"] = "cuda"
        metadata["cuda_version"] = "13.2"
        metadata["cuda_architectures"] = os.environ.get("TORCH_CUDA_ARCH_LIST", "native")
        if ffmpeg_prefix is not None:
            ffmpeg = runpy.run_path(str(ROOT / "packaging/ffmpeg.py"))
            metadata["ffmpeg_version"] = ffmpeg["VERSION"]
    artifacts = [worker] if linux else [worker, worker_dir / "mlx.metallib"]
    for path in artifacts:
        if not path.is_file():
            raise ValueError(f"Missing native artifact: {path}")
    if not linux:
        architecture = subprocess.check_output(["lipo", "-archs", str(worker)], text=True).strip()
        if architecture != "arm64":
            raise ValueError(f"Expected an arm64 worker, found {architecture}")
        links = subprocess.check_output(["otool", "-L", str(worker)], text=True)
        for line in links.splitlines()[1:]:
            dependency = line.strip().split(" (", 1)[0]
            if not dependency.startswith(("/System/Library/", "/usr/lib/")):
                raise ValueError(
                    f"Worker depends on an unbundled library: {dependency}. Build a self-contained worker first."
                )
    vendor = package / "_vendor"
    vendor.mkdir(parents=True)
    (vendor / "__init__.py").write_text(
        '"""Generated from the pinned ExecuTorch source; do not edit here."""\n'
    )
    for original, destination in [
        ("examples/llm_server/python", "llm_server"),
        ("examples/models/muse-glimmer/serving", "glimmer"),
    ]:
        for path in sorted((source / original).rglob("*")):
            relative = path.relative_to(source / original)
            if "tests" in relative.parts or path.suffix not in (".py", ".jinja"):
                continue
            output = vendor / destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            text = path.read_text()
            for old, new in REWRITES.items():
                text = text.replace(old, new)
            if destination == "glimmer" and relative == Path("serve_batching.py"):
                text = _inject_serving_factories(text)
            if path.suffix == ".py":
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    names = (
                        [node.module or ""]
                        if isinstance(node, ast.ImportFrom)
                        else [a.name for a in node.names]
                        if isinstance(node, ast.Import)
                        else []
                    )
                    if any(
                        name == "executorch" or name.startswith("executorch.") for name in names
                    ):
                        raise ValueError(f"Unpackaged upstream dependency in {path}")
            output.write_text(text)
    shutil.copy2(source / "LICENSE", vendor / "LICENSE")
    (vendor / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    native = package / "_native"
    native.mkdir()
    if linux:
        bundler = runpy.run_path(str(ROOT / "packaging/linux.py"))
    if intel:
        backends = bundler["ggml_backend_dir"](worker_dir.parents[2])
        modules = bundler["intel_modules"](backends)
        bundler["bundle"](worker, native, modules=modules, system=bundler["INTEL_SYSTEM_LIBRARIES"])
    elif rocm:
        patterns = runpy.run_path(str(ROOT / "packaging/rocm.py"))["MODULE_PATTERNS"]
        modules = sorted({path for pattern in patterns for path in worker_dir.glob(pattern)})
        # The ROCm runtime and the GCC runtime that manylinux_2_34 provides stay on the system.
        system = bundler["rocm_runtime_libraries"](metadata["rocm_version"]) | bundler["CXX_RUNTIME_LIBRARIES"]
        bundler["bundle"](worker, native, modules=modules, system=system)
    elif cuda:
        bundler["bundle"](worker, native)
    else:
        for path in artifacts:
            shutil.copy2(path, native / path.name)
    notices = []
    license_roots = [
        *(acquisition["required_submodules"]() if linux else acquisition["MLX_SUBMODULES"]),
        "extension/llm/tokenizers/third-party/abseil-cpp",
        "extension/llm/tokenizers/third-party/sentencepiece",
        "extension/llm/tokenizers/third-party/re2",
        "extension/llm/tokenizers/third-party/pcre2",
    ]
    if rocm:
        # A ROCm payload carries the licenses of everything from outside ExecuTorch's tree,
        # labelled by name, so it stages from anywhere.
        rocm_build = runpy.run_path(str(ROOT / "packaging/rocm.py"))
        license_roots = list(rocm_build["LICENSE_ROOTS"])
        fetched = [worker_dir / "licenses" / name for name in rocm_build["PAYLOAD_LICENSES"]]
    else:
        build = worker_dir.parents[2]
        stb = stb_directory(build)
        fmt = build / "executorch/backends/mlx/mlx/_deps/fmt-src"
        fetched = [stb] if linux else [stb, fmt]
        if intel:
            license_roots.append("extension/llm/tokenizers/third-party/json")
    for directory in [*(source / relative for relative in license_roots), *fetched]:
        relative = (
            str(directory.relative_to(source))
            if directory.is_relative_to(source)
            else directory.name.removesuffix("-src")
        )
        paths = license_files(directory)
        if not paths:
            raise ValueError(f"Missing native dependency license: {directory}")
        for path in paths:
            text = path.read_text()
            if not text.strip():
                raise ValueError(f"Empty native dependency license: {path}")
            notices.append(f"--- {relative}/{path.name} ---\n\n{text}\n")
    if cuda:
        toolkit = Path(shutil.which("nvcc")).resolve().parents[1]
        eula = toolkit / "EULA.txt"
        if not eula.is_file():
            raise ValueError(f"Missing CUDA redistribution license: {eula}")
        notices.append(f"--- CUDA Toolkit EULA ---\n\n{eula.read_text()}\n")
        notices.extend(gcc_runtime_notices((native / "libgomp.so.1").is_file()))
        if ffmpeg_prefix is not None:
            shutil.copy2(ffmpeg_prefix / ffmpeg["ARCHIVE"], native)
            notices.extend(ffmpeg["notices"](ffmpeg_prefix))
    (native / "THIRD_PARTY_NOTICES").write_text("\n".join(notices))
    return revision
