# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Bundle the Linux worker's ELF dependencies with paths relative to the wheel."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

SYSTEM_LIBRARIES = {
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "ld-linux-x86-64.so.2",
}
# The NVIDIA driver provides libcuda; only a CUDA wheel may load it from the system.
CUDA_DRIVER_LIBRARIES = frozenset({"libcuda.so.1"})
# The ROCm runtime comes from the system or AMD's runtime wheels and is never bundled.
# Its sonames follow the release line; ROCm 10.0's runtime packages keep the 7.x sonames.
ROCM_RUNTIME_LIBRARIES = {
    "6": frozenset({"libamdhip64.so.6", "libhipblas.so.2", "librocblas.so.4"}),
    "7": frozenset({"libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"}),
}
ROCM_SONAMES = {"6": "6", "7": "7", "10": "7"}
CXX_RUNTIME_LIBRARIES = {"libstdc++.so.6", "libgcc_s.so.1"}
# Source-built Intel wheels use the distribution's shared libzip and Vulkan loader.
INTEL_SYSTEM_LIBRARIES = frozenset({"libvulkan.so.1", "libzip.so.5", "libz.so.1"}) | CXX_RUNTIME_LIBRARIES
VULKAN_MODULE = "libggml-vulkan.so"
CXX_RUNTIME_VERSION = "GLIBCXX_3.4.30"


def readelf(*args: str) -> str:
    """readelf output in the C locale: its labels, which we parse, are translated otherwise."""
    return subprocess.check_output(["readelf", *args], text=True, env={**os.environ, "LC_ALL": "C"})


def provides_cxx_runtime(library: Path) -> bool:
    versions = readelf("--version-info", str(library))
    return CXX_RUNTIME_VERSION in versions


def check_cxx_runtime(library: Path) -> None:
    if not provides_cxx_runtime(library):
        raise ValueError(
            f"CUDA AOTI models require {CXX_RUNTIME_VERSION}; {library} does not provide it. "
            "Set MUSE_INFERENCE_CXX_RUNTIME_DIR to a GCC 12+ runtime directory."
        )


def rocm_runtime_libraries(version: str) -> frozenset[str]:
    line = ROCM_SONAMES.get(version.split(".")[0])
    if line is None:
        raise ValueError(f"Unknown runtime library names for ROCm {version}")
    return ROCM_RUNTIME_LIBRARIES[line]


def needed(binary: Path) -> list[str]:
    dynamic = readelf("-d", str(binary))
    return re.findall(r"\(NEEDED\)\s+Shared library: \[(.+?)\]", dynamic)


def dependencies(
    binary: Path, *, isolated: bool = False, system: set[str] | frozenset[str] = frozenset()
) -> dict[str, Path]:
    """Where the loader finds the libraries this binary needs directly, except system ones.

    Bundling and checks follow these edges file by file, never into a system library, so
    the libraries a system ROCm or CUDA install pulls in never count as the wheel's own.
    """
    system = SYSTEM_LIBRARIES | system
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env.pop("LD_PRELOAD", None)
    if isolated:
        env.pop("LD_LIBRARY_PATH", None)
    result = subprocess.run(
        ["ldd", str(binary)], env=env, capture_output=True, text=True, check=True
    )
    home = binary.resolve().parent
    for line in (result.stdout + "\n" + result.stderr).splitlines():
        if re.search(r"\bversion .+? not found\b", line):
            found = re.search(r"(\S+): version .+? not found \(required by (.+?)\)", line)
            # A system library's own requirements are the system's, unless the library that
            # fails them is one we bundle: the loader shares one copy of each soname.
            if found and Path(found[2]).resolve().parent != home and not (
                "/" in found[1] and Path(found[1]).resolve().parent == home
            ):
                continue
            raise ValueError(f"Unresolved native symbol version for {binary}: {line.strip()}")
    resolved = dict(re.findall(r"^\s*(\S+) => (/.+?) \(0x", result.stdout, re.MULTILINE))
    libraries = {}
    for name in needed(binary):
        if name in system:
            continue
        if name not in resolved:
            raise ValueError(f"Unresolved native dependency: {name} ({binary})")
        libraries[name] = Path(resolved[name])
    return libraries


# The CPU variant ggml falls back to on any x86-64 CPU, which must keep to the baseline.
BASELINE_CPU_VARIANT = "libggml-cpu-x64.so"


def ggml_backend_dir(build: Path) -> Path:
    """Find the loadable modules produced by ExecuTorch's ggml build."""
    backends = None
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("NATIVE_GGML_BACKEND_DIR:"):
            backends = Path(line.split("=", 1)[1])
    if backends is None or not backends.is_dir():
        raise RuntimeError("The ExecuTorch build did not collect its ggml backend modules")
    return backends


def intel_modules(directory: Path) -> list[Path]:
    modules = [directory / VULKAN_MODULE, *sorted(directory.glob("libggml-cpu-*.so"))]
    for name in (BASELINE_CPU_VARIANT, VULKAN_MODULE):
        if not (directory / name).is_file():
            raise ValueError(f"Intel build missing ggml module: {name}")
    return modules


def check_intel_runtime(dependencies: list[str]) -> None:
    if "libvulkan.so.1" not in dependencies:
        raise ValueError("Intel ggml module does not link the Vulkan loader")
    if {"libdnnl.so.3", "libOpenCL.so.1"}.intersection(dependencies):
        raise ValueError("Intel wheels require a standalone Vulkan module")


def cpu_variant(binary: Path) -> bool:
    """ggml loads an optimized CPU variant only on CPUs that support it, so it may exceed the baseline."""
    return re.fullmatch(r"libggml-cpu-[a-z0-9_]+\.so", binary.name) is not None and binary.name != BASELINE_CPU_VARIANT


def check_elf(
    binary: Path, *, bundled: bool = False, system: set[str] | frozenset[str] = frozenset()
) -> None:
    header = readelf("-h", str(binary))
    if "Advanced Micro Devices X86-64" not in header or "ELF64" not in header:
        raise ValueError(f"Expected an x86_64 ELF binary: {binary}")
    notes = "" if cpu_variant(binary) else readelf("--notes", str(binary))
    isa = re.findall(r"x86 ISA needed: ([^\n]+)", notes)
    if any(re.search(r"x86-64-v[3-9]", value) for value in isa):
        raise ValueError(f"Native payload exceeds the x86-64-v2 CPU baseline: {binary}")
    # Older readelf versions print GNU_PROPERTY_X86_ISA_1_NEEDED as raw bytes.
    for value in re.findall(r"type 0xc0008002 data: ([0-9a-fA-F ]+)", notes):
        if int.from_bytes(bytes.fromhex(value), "little") & ~3:
            raise ValueError(f"Native payload exceeds the x86-64-v2 CPU baseline: {binary}")
    libraries = dependencies(binary, isolated=bundled, system=system)
    if bundled:
        for name, path in libraries.items():
            if path.resolve().parent != binary.resolve().parent:
                raise ValueError(f"Unbundled native dependency: {name} => {path}")
        dynamic = readelf("-d", str(binary))
        paths = re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", dynamic)
        if paths != ["$ORIGIN"]:
            raise ValueError(f"Native runtime must use only $ORIGIN: {binary} ({paths})")


def bundle(
    worker: Path,
    native: Path,
    *,
    modules: list[Path] | tuple[Path, ...] = (),
    system: set[str] | frozenset[str] = CUDA_DRIVER_LIBRARIES,
) -> list[Path]:
    """Copy the worker, the modules it loads at run time and their dependencies."""
    check_elf(worker, system=system)
    native.mkdir(parents=True, exist_ok=True)
    pending = {worker.name: worker, **{module.name: module for module in modules}, **dependencies(worker, system=system)}
    runtime = os.environ.get("MUSE_INFERENCE_CXX_RUNTIME_DIR")
    runtime = Path(runtime).expanduser().resolve() if runtime else None
    copied = {}
    while pending:
        name, original = pending.popitem()
        if runtime and name in CXX_RUNTIME_LIBRARIES:
            original = runtime / name
            if not original.is_file():
                raise ValueError(f"Missing C++ runtime library: {original}")
        if name in copied:
            if copied[name].resolve() != original.resolve():
                raise ValueError(f"Conflicting native libraries named {name}")
            continue
        if name.startswith(("libtorch", "libc10", "libpython")):
            raise ValueError(f"Worker must run without PyTorch or Python shared libraries: {name}")
        if name == "libstdc++.so.6":
            check_cxx_runtime(original)
        copied[name] = original
        shutil.copy2(original, native / name)
        pending.update(dependencies(original, system=system))
    for name in copied:
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", str(native / name)], check=True)
    for name in copied:
        check_elf(native / name, bundled=True, system=system)
    return list(copied.values())
