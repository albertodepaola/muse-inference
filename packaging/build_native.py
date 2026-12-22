# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Build the upstream batching worker and its native dependencies."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(argv: list[str], cwd: Path) -> None:
    print("+ " + " ".join(argv), flush=True)
    subprocess.run(argv, cwd=cwd, check=True)


def cuda_compiler() -> tuple[Path, str, str]:
    """Choose one nvcc for both CMake's CUDA language and Torch's FindCUDA."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    alternate = os.environ.get("CUDA_PATH")
    if home and alternate and Path(home).expanduser().resolve() != Path(alternate).expanduser().resolve():
        raise RuntimeError(f"CUDA_HOME={home} conflicts with CUDA_PATH={alternate}")
    setting = os.environ.get("CUDACXX")
    args = shlex.split(setting) if setting else []
    if setting and Path(setting).is_file():
        args = [setting]  # An unquoted executable path can contain spaces.
    if setting and not args:
        raise RuntimeError("CUDACXX must name a CUDA compiler")
    if home:
        home_nvcc = (Path(home).expanduser() / "bin/nvcc").resolve()
        if args:
            explicit = shutil.which(args[0])
            if explicit is None or Path(explicit).resolve() != home_nvcc:
                raise RuntimeError(f"CUDACXX={setting} conflicts with CUDA toolkit {home}")
        compiler = home_nvcc
    elif args:
        compiler = Path(shutil.which(args[0]) or args[0]).resolve()
    else:
        compiler = Path("/usr/local/cuda-13.2/bin/nvcc")
        if not compiler.is_file():
            compiler = Path(shutil.which("nvcc") or compiler)
    compiler = compiler.resolve()
    if not compiler.is_file() or not os.access(compiler, os.X_OK):
        raise RuntimeError(f"CUDA 13.2 compiler not found: {compiler}")
    version = subprocess.check_output([str(compiler), "--version"], text=True)
    if "release 13.2," not in version:
        raise RuntimeError(f"The Linux wheel requires the CUDA 13.2 toolkit. Checked {compiler}.")
    return compiler, shlex.join(args[1:]), version


def check_metal() -> None:
    # `xcrun --find metal` succeeds even when Xcode 26+ lacks its separately downloaded
    # Metal toolchain, so run the compiler to fail before the long native build starts.
    argv = ["xcrun", "-sdk", "macosx", "metal", "--version"]
    print("+ " + " ".join(argv), flush=True)
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"The Metal compiler is not usable: {detail}\n"
            "Accept the Xcode license with `sudo xcodebuild -license accept` and install "
            "the Metal toolchain with `xcodebuild -downloadComponent MetalToolchain`."
        )


def check_macos(minimum: str) -> None:
    target = tuple(map(int, minimum.split(".")))
    host = platform.mac_ver()[0]
    sdk = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-version"],
        text=True,
    ).strip()
    for name, version in (("build host", host), ("SDK", sdk)):
        if tuple(map(int, version.split(".")[:2])) < target:
            raise RuntimeError(
                f"Building muse-inference requires macOS {minimum}+ {name}; found {version}."
            )


def rocm_toolchain() -> dict:
    """Locate the ROCm that builds the HIP backend: a system ROCm or AMD's rocm-sdk-devel package."""
    rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
    expected = rocm["ROCM_VERSION"]
    root = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    if not root:
        raise RuntimeError(
            f"The ROCm wheel builds with ROCm {expected}. Set ROCM_PATH to its root: a system "
            "ROCm, or AMD's rocm-sdk-devel package (rocm-sdk path --root)."
        )
    root = Path(root).expanduser().resolve()
    hip = os.environ.get("HIP_PATH")
    if hip and Path(hip).expanduser().resolve() != root:
        raise RuntimeError(f"HIP_PATH={hip} conflicts with ROCM_PATH={root}")
    clang = root / "llvm/bin/clang++"
    if not clang.is_file() or not os.access(clang, os.X_OK):
        raise RuntimeError(f"ROCm's HIP compiler not found: {clang}")
    # HIP has its own version (ROCm 10.0 ships HIP 7.15); rocm-core has ROCm's.
    header = root / "include/rocm-core/rocm_version.h"
    if not header.is_file():
        raise RuntimeError(f"ROCm's version header not found: {header}")
    found = dict(re.findall(r"#define ROCM_VERSION_(MAJOR|MINOR)\s+(\d+)", header.read_text()))
    version = f"{found.get('MAJOR')}.{found.get('MINOR')}"
    if version != expected:
        raise RuntimeError(f"The ROCm wheel requires ROCm {expected}; {root} is ROCm {version}.")
    targets = os.environ.get("MUSE_INFERENCE_GPU_TARGETS") or rocm["GPU_TARGETS"]
    if not re.fullmatch(r"gfx[0-9a-z]+(?:;gfx[0-9a-z]+)*", targets):
        raise RuntimeError(f"MUSE_INFERENCE_GPU_TARGETS must be a ;-separated gfx list, not {targets!r}")
    builtins = sorted((root / "llvm/lib/clang").glob("*/lib/linux/libclang_rt.builtins-x86_64.a"))
    return dict(root=root, clang=clang, version=version, targets=targets, flags=rocm["HIP_FLAGS"],
                builtins=builtins[-1] if builtins else None)


def rocm_libzip() -> Path:
    """The CMake package of a static libzip build, which the worker links."""
    setting = os.environ.get("MUSE_INFERENCE_LIBZIP_DIR")
    if not setting:
        raise RuntimeError(
            "The ROCm worker links libzip statically. Set MUSE_INFERENCE_LIBZIP_DIR to the "
            "CMake package directory of a static libzip build (<prefix>/lib64/cmake/libzip)."
        )
    package = Path(setting).expanduser().resolve()
    if not any((package / name).is_file() for name in ("libzip-config.cmake", "libzipConfig.cmake")):
        raise RuntimeError(f"No libzip CMake package in {package}")
    libraries = package.parents[1]
    if not (libraries / "libzip.a").is_file() or any(libraries.glob("libzip.so*")):
        raise RuntimeError(f"libzip in {libraries} must be a static build only (libzip.a, no libzip.so)")
    return package


def rocm_licenses() -> dict[str, Path]:
    """The licenses of the libraries the ROCm wheel carries from outside ExecuTorch's tree."""
    licenses = {}
    for name in runpy.run_path(str(ROOT / "packaging/rocm.py"))["LICENSE_INPUTS"]:
        variable = f"MUSE_INFERENCE_{name.upper()}_LICENSE"
        setting = os.environ.get(variable)
        if not setting or not Path(setting).expanduser().is_file():
            raise RuntimeError(f"Set {variable} to the license file of the {name} the ROCm wheel carries.")
        if not Path(setting).expanduser().read_text(errors="replace").strip():
            raise RuntimeError(f"{variable} names an empty license file: {setting}")
        licenses[name] = Path(setting).expanduser().resolve()
    return licenses


def native_options(snapshot: Path) -> list[str]:
    """Build the .ptn worker with loadable ggml backends and a portable CPU fallback."""
    return [
        f"-DEXECUTORCH_BUILD_PRESET_FILE={snapshot / 'tools/cmake/preset/linux.cmake'}",
        "-DEXECUTORCH_BUILD_CUDA=OFF",
        "-DEXECUTORCH_BUILD_MLX=OFF",
        "-DEXECUTORCH_BUILD_XNNPACK=OFF",
        "-DEXECUTORCH_BUILD_NATIVE=ON",
        "-DEXECUTORCH_BUILD_NATIVE_GGML=ON",
        "-DGGML_BACKEND_DL=ON",
        "-DGGML_CPU_ALL_VARIANTS=ON",
        "-DGGML_NATIVE=OFF",
        "-DGGML_OPENMP=OFF",
        # Keep the modules loadable until the wheel bundler rewrites their paths.
        "-DCMAKE_BUILD_RPATH_USE_ORIGIN=OFF",
    ]


def intel_options(snapshot: Path) -> list[str]:
    """Use ggml's Vulkan compute backend with the system Vulkan loader and libzip."""
    return [*native_options(snapshot), "-DGGML_VULKAN=ON"]


def rocm_options(toolchain: dict, libzip: Path, snapshot: Path) -> list[str]:
    """Configure ExecuTorch's native ggml engine with runtime-loaded CPU and HIP backends."""
    options = [
        *native_options(snapshot),
        "-DGGML_HIP=ON",
        f"-DGPU_TARGETS={toolchain['targets']}",
        f"-DCMAKE_HIP_COMPILER:FILEPATH={toolchain['clang']}",
        f"-DCMAKE_HIP_FLAGS={toolchain['flags']}",
        f"-Dlibzip_DIR:PATH={libzip}",
        f"-DCMAKE_PREFIX_PATH={libzip.parents[2]};{toolchain['root']}",
    ]
    host = os.environ.get("MUSE_INFERENCE_HOST_COMPILER", "")
    if host not in ("", "rocm-clang"):
        raise RuntimeError(f"MUSE_INFERENCE_HOST_COMPILER must be rocm-clang or unset, not {host!r}")
    if host == "rocm-clang":
        # For a system GCC whose assembler predates AVX-VNNI; clang then needs its builtins.
        if toolchain["builtins"] is None:
            raise RuntimeError(f"ROCm's clang runtime builtins not found under {toolchain['root']}")
        options += [
            f"-DCMAKE_C_COMPILER:FILEPATH={toolchain['root'] / 'llvm/bin/clang'}",
            f"-DCMAKE_CXX_COMPILER:FILEPATH={toolchain['clang']}",
            f"-DCMAKE_C_STANDARD_LIBRARIES={toolchain['builtins']}",
            f"-DCMAKE_CXX_STANDARD_LIBRARIES={toolchain['builtins']}",
        ]
    return options


def collect_rocm_payload(build: Path, worker: Path, payload: Path, metadata: dict, licenses: dict[str, Path]) -> None:
    """Gather the worker, its backend modules, their provenance and licenses, as stage expects."""
    rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
    backends = runpy.run_path(str(ROOT / "packaging/linux.py"))["ggml_backend_dir"](build)
    if payload.exists():
        shutil.rmtree(payload)
    payload.mkdir(parents=True)
    shutil.copy2(worker, payload / worker.name)
    for module in sorted({path for pattern in rocm["MODULE_PATTERNS"] for path in backends.glob(pattern)}):
        shutil.copy2(module, payload / module.name)
    missing = [name for name in rocm["REQUIRED_MODULES"] if not (payload / name).is_file()]
    if missing:
        raise RuntimeError(f"The ExecuTorch build did not produce {', '.join(missing)} in {backends}")
    for name, license_file in licenses.items():
        # Stage reads LICENSE*, COPYING* or NOTICE* files, whatever the input was called.
        (payload / "licenses" / name).mkdir(parents=True)
        shutil.copy2(license_file, payload / "licenses" / name / "LICENSE")
    # The worker compiles in stb's headers; the payload keeps their license wherever it is staged.
    staging = runpy.run_path(str(ROOT / "packaging/stage.py"))
    stb = staging["stb_directory"](build)
    stb_licenses = staging["license_files"](stb)
    if not stb_licenses:
        raise RuntimeError(f"The STB headers the build compiled in have no license file: {stb}")
    (payload / "licenses/stb").mkdir(parents=True)
    for path in stb_licenses:
        shutil.copy2(path, payload / "licenses/stb" / path.name)
    (payload / "payload.json").write_text(json.dumps(metadata, indent=2) + "\n")


def package_rocm(*, editable: bool) -> None:
    """Package a prebuilt ROCm worker and its ggml modules, named by MUSE_INFERENCE_NATIVE_PAYLOAD."""
    payload = os.environ["MUSE_INFERENCE_NATIVE_PAYLOAD"]
    for tool in ("patchelf", "readelf", "ldd"):
        if not shutil.which(tool):
            raise RuntimeError(f"Missing build tool: {tool}. Install the platform toolchain.")
    source = os.environ.get("MUSE_INFERENCE_EXECUTORCH_SOURCE")
    if not source:
        source = runpy.run_path(str(ROOT / "packaging/source.py"))["source_checkout"](editable=editable)
    staging = runpy.run_path(str(ROOT / "packaging/stage.py"))
    staging["stage"](Path(source), Path(payload).resolve(), editable=editable)


# Helion attention kernels for the worker's off-graph KV cache, pinned for the
# Apple M5 Max and the Apple M4 Max (BF16 and 4-bit K/V). The runtime registers
# each source for the GPU it was generated on only and runs them when
# ET_MLX_ENABLE_HELION_CACHE_KERNELS=1, which the server sets by default; every
# other call keeps MLX's attention.
HELION_CACHE_KERNELS = (
    "examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_bf16_kernels.cpp",
    "examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_q4_kernels.cpp",
    "examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_bf16_kernels.cpp",
    "examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_q4_kernels.cpp",
)


def helion_cache_kernel_sources(executorch: Path) -> str:
    """The ET_MLX_CACHE_KERNEL_SOURCES list the Mac worker builds in."""
    sources = [executorch / name for name in HELION_CACHE_KERNELS]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise RuntimeError(f"ExecuTorch checkout lacks the Helion attention kernels: {', '.join(missing)}")
    return ";".join(str(path) for path in sources)


def main(*, editable: bool = False) -> None:
    target = (platform.system(), platform.machine())
    if target not in {("Darwin", "arm64"), ("Linux", "x86_64")}:
        raise RuntimeError(
            "Source installation supports Apple silicon macOS or Linux x86_64 with CUDA, ROCm or Intel Vulkan."
        )
    backend = os.environ.get("MUSE_INFERENCE_NATIVE_BACKEND", "cuda")
    if target[0] == "Linux" and backend not in {"cuda", "rocm", "intel"}:
        raise RuntimeError(f"MUSE_INFERENCE_NATIVE_BACKEND must be cuda, rocm or intel, not {backend!r}")
    if target[0] == "Linux" and backend == "rocm" and os.environ.get("MUSE_INFERENCE_NATIVE_PAYLOAD"):
        package_rocm(editable=editable)
        return
    rocm = target[0] == "Linux" and backend == "rocm"
    intel = target[0] == "Linux" and backend == "intel"
    cuda = target[0] == "Linux" and backend == "cuda"
    linux = target[0] == "Linux"
    toolchain_cache_key = ":intel:vulkan" if intel else ""
    if rocm:
        toolchain = rocm_toolchain()
        libzip = rocm_libzip()
        licenses = rocm_licenses()
        os.environ.update(ROCM_PATH=str(toolchain["root"]), HIP_PATH=str(toolchain["root"]), HIP_PLATFORM="amd")
        toolchain_cache_key = (
            f":rocm:{toolchain['root']}:{toolchain['version']}:{toolchain['targets']}:{toolchain['flags']}"
            f":{os.environ.get('MUSE_INFERENCE_HOST_COMPILER', '')}:{libzip}"
        )
    if cuda:
        nvcc, nvcc_args, version = cuda_compiler()
        toolkit = nvcc.parents[1]
        os.environ["CUDA_HOME"] = str(toolkit)
        os.environ["PATH"] = str(nvcc.parent) + os.pathsep + os.environ["PATH"]
        toolchain_cache_key = f":{nvcc}:{nvcc_args}:{version}"
    tools = ["git", "cmake", "make"]
    if linux:
        tools.extend(["patchelf", "readelf", "ldd"])
        if cuda:
            tools.append("nvcc")
        elif intel:
            tools.append("glslc")
    else:
        tools.append("xcrun")
    for tool in tools:
        if not shutil.which(tool):
            raise RuntimeError(
                f"Missing build tool: {tool}. Install the platform toolchain and Python build requirements."
            )
    minimum = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["muse-inference"][
        "macos-deployment-target"
    ]
    if cuda:
        import torch

        if torch.version.cuda != "13.2":
            raise RuntimeError("Building the CUDA worker requires PyTorch built with CUDA 13.2.")
    elif not linux:
        check_macos(minimum)
        check_metal()
    acquisition = runpy.run_path(str(ROOT / "packaging/source.py"))
    source = acquisition["source_checkout"](editable=editable)
    revision = acquisition["source_metadata"]()["revision"]
    overlays = acquisition["intel_patches"]() if intel else {}
    overlay_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in overlays.items()}
    if intel:
        toolchain_cache_key += ":" + json.dumps(overlay_hashes, sort_keys=True)
    torch_version = "mlx"
    if rocm or intel:
        # ExecuTorch's kernel code generation reads torchgen from the installed torch
        # package; neither native build imports torch.
        expected_torch = runpy.run_path(str(source / "torch_pin.py"))["TORCH_VERSION"]
        try:
            torch_version = installed_version("torch")
        except PackageNotFoundError:
            raise RuntimeError(f"ExecuTorch's code generation requires torch {expected_torch}") from None
        if torch_version.split("+")[0] != expected_torch:
            raise RuntimeError(f"ExecuTorch requires torch {expected_torch}; found {torch_version}")
    if cuda:
        torch_version = torch.__version__
        expected_torch = runpy.run_path(str(source / "torch_pin.py"))["TORCH_VERSION"]
        if torch.__version__.split("+")[0] != expected_torch:
            raise RuntimeError(
                f"ExecuTorch requires torch {expected_torch}; found {torch.__version__}"
            )
        linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
        runtime = os.environ.get("MUSE_INFERENCE_CXX_RUNTIME_DIR")
        if not runtime:
            compiler = shlex.split(os.environ.get("CXX", "c++"))
            library = subprocess.check_output(
                [*compiler, "-print-file-name=libstdc++.so.6"], text=True
            ).strip()
            runtime = Path(library).resolve().parent
            # A venv can use a Conda Python whose own C++ runtime is newer
            # than the system compiler's (e.g. GCC 11 on RHEL 9).
            for candidate in dict.fromkeys((runtime, Path(sys.prefix) / "lib", Path(sys.base_prefix) / "lib")):
                lib = candidate / "libstdc++.so.6"
                if lib.is_file() and (candidate / "libgcc_s.so.1").is_file():
                    if linux["provides_cxx_runtime"](lib):
                        runtime = candidate
                        break
        runtime = Path(runtime).expanduser().resolve()
        for name in ("libstdc++.so.6", "libgcc_s.so.1"):
            if not (runtime / name).is_file():
                raise RuntimeError(f"Missing GNU runtime library: {runtime / name}")
        linux["check_cxx_runtime"](runtime / "libstdc++.so.6")
        os.environ["MUSE_INFERENCE_CXX_RUNTIME_DIR"] = str(runtime)
    local_changes = acquisition["local_source_hash"](source) if editable else ""
    source_id = f"{revision}-{local_changes}" if local_changes else revision
    key = hashlib.sha256(
        f"clean-worker:{target}:{source}:{source_id}:{minimum}:{sys.version_info[:2]}:{torch_version}:{os.environ.get('TORCH_CUDA_ARCH_LIST', '')}{toolchain_cache_key}".encode()
    ).hexdigest()[:16]
    # Release builds supply a private scratch cache; local builds stay incremental.
    cache = os.environ.get(
        "MUSE_INFERENCE_BUILD_CACHE",
        Path.home()
        / (".cache/muse-inference/build" if linux else "Library/Caches/muse-inference/build"),
    )
    build = Path(cache).expanduser() / key
    build.mkdir(parents=True, exist_ok=True)
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", str(os.cpu_count() or 1))
    if not jobs.isdigit() or int(jobs) < 1:
        raise RuntimeError("CMAKE_BUILD_PARALLEL_LEVEL must be a positive integer")
    # Both pip and editable installs can share the incremental build cache.
    import fcntl

    with (build / ".muse-inference.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Upstream's normal build adjusts MLX sources. Use a disposable snapshot
        # so the registered submodule stays clean before and after compilation.
        snapshot = build / "sources" / source_id / "executorch"
        if not snapshot.is_dir():
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=snapshot.parent) as temporary:
                staged = Path(temporary) / "executorch"
                acquisition["copy_sources"](source, staged, editable=editable)
                if intel:
                    acquisition["apply_intel_patches"](staged, overlays)
                staged.rename(snapshot)
        ffmpeg_prefix = None
        if cuda:
            backend_options = [
                f"-DEXECUTORCH_BUILD_PRESET_FILE={snapshot / 'tools/cmake/preset/linux.cmake'}",
                "-DEXECUTORCH_BUILD_CUDA=ON",
                f"-DCMAKE_CUDA_COMPILER:FILEPATH={nvcc}",
                f"-DCMAKE_CUDA_COMPILER_ARG1:STRING={nvcc_args}",
                f"-DCUDA_NVCC_EXECUTABLE:FILEPATH={nvcc}",
                f"-DCUDA_TOOLKIT_ROOT_DIR:PATH={toolkit}",
                f"-DCUDAToolkit_ROOT:PATH={toolkit}",
                "-DEXECUTORCH_BUILD_MLX=OFF",
                "-DEXECUTORCH_BUILD_XNNPACK=OFF",
                "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON",
                "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            ]
            ffmpeg = runpy.run_path(str(ROOT / "packaging/ffmpeg.py"))
            if ffmpeg["supports_mp4"](snapshot):
                ffmpeg_prefix = ffmpeg["build_ffmpeg"](build, jobs)
                backend_options.extend(ffmpeg["cmake_options"](ffmpeg_prefix))
        elif intel:
            backend_options = intel_options(snapshot)
        elif rocm:
            backend_options = rocm_options(toolchain, libzip, snapshot)
        else:
            backend_options = [
                f"-DEXECUTORCH_BUILD_PRESET_FILE={snapshot / 'tools/cmake/preset/mlx.cmake'}",
                f"-DCMAKE_OSX_DEPLOYMENT_TARGET={minimum}",
                "-DCMAKE_OSX_ARCHITECTURES=arm64",
                "-DEXECUTORCH_BUILD_CUDA=OFF",
                f"-DET_MLX_CACHE_KERNEL_SOURCES={helion_cache_kernel_sources(snapshot)}",
            ]
        run(
            [
                "cmake",
                "-S",
                str(ROOT / "packaging/native"),
                "-B",
                str(build),
                f"-DEXECUTORCH_SOURCE_DIR={snapshot}",
                *backend_options,
                *(
                    [f"-DMUSE_GLIMMER_STB_INCLUDE_DIR={os.environ['MUSE_INFERENCE_STB_INCLUDE_DIR']}"]
                    if os.environ.get("MUSE_INFERENCE_STB_INCLUDE_DIR")
                    else []
                ),
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DPYTHON_EXECUTABLE={sys.executable}",
                f"-DPython3_EXECUTABLE={sys.executable}",
                "-DEXECUTORCH_BUILD_PYBIND=OFF",
                "-DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF",
                "-DEXECUTORCH_BUILD_EXTENSION_ASR_RUNNER=OFF",
                "-DEXECUTORCH_BUILD_KERNELS_LLM=ON",
                "-DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON",
                "-DEXECUTORCH_ENABLE_LOGGING=ON",
                "-DET_MLX_ENABLE_OP_LOGGING=OFF",
                "-DET_MIN_LOG_LEVEL=Error",
                "-DBUILD_TESTING=OFF",
                "-DMUSE_GLIMMER_BUILD_BATCHING=ON",
                "-DMUSE_GLIMMER_BUILD_BATCHING_TESTS=OFF",
            ],
            snapshot,
        )
        run(
            [
                "cmake",
                "--build",
                str(build),
                "--target",
                "muse_glimmer_batching_worker",
                "--parallel",
                jobs,
            ],
            snapshot,
        )
        worker = build / "examples/models/muse-glimmer-batching"
        if rocm:
            metadata = acquisition["source_metadata"]()
            metadata.update(rocm_version=toolchain["version"], gpu_targets=toolchain["targets"], ggml_backend_dl=True)
            if local_changes:
                metadata["local_changes"] = local_changes
            payload = build / "examples/models/muse-glimmer-rocm"
            collect_rocm_payload(build, worker / "muse_glimmer_batching_worker", payload, metadata, licenses)
            worker = payload
        # Upstream's copy helper only registers a copy if the Metal library
        # already exists at configure time. Fresh builds need this copy too.
        if not linux:
            for line in (build / "CMakeCache.txt").read_text().splitlines():
                if line.startswith("MLX_METALLIB_PATH:INTERNAL="):
                    shutil.copy2(Path(line.split("=", 1)[1]), worker / "mlx.metallib")
                    break
            else:
                raise RuntimeError("The ExecuTorch build did not provide MLX_METALLIB_PATH")
        staging = runpy.run_path(str(ROOT / "packaging/stage.py"))
        staging["stage"](
            source, worker, editable=editable, ffmpeg_prefix=ffmpeg_prefix, intel_patches=overlay_hashes
        )


if __name__ == "__main__":
    main()
