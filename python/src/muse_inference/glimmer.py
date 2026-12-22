# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Serve exports compatible with the Muse Glimmer batching worker."""

from __future__ import annotations

import contextlib
import functools
import io
import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

from ._pte import has_vision_encoder
from .catalog import DFLASH_DRAFTS
from .config import Settings
from .resources import (
    NATIVE_BACKENDS,
    installed_backend,
    installed_rocm_version,
    native_dir,
    resource_path,
)


def supports_images(model: Path) -> bool:
    """Match the selected program, preserving its snapshot path for sibling lookup."""
    try:
        if not (model.parent / "pos_embed.bin").is_file() or not model.is_file():
            return False
        with model.open("rb") as file:
            return has_vision_encoder(file)
    except (OSError, ValueError):
        # An unavailable or unrecognized export must not enable vision or block text startup.
        return False


def accepts_images(model: Path, settings: Settings) -> bool:
    """Whether serve takes images for this model: a .pte with its vision program, or a .ptn with a vision package."""
    return supports_images(model) or (model.suffix == ".ptn" and bool(settings.native_vision_ptn))


NVIDIA_DRIVER = Path("/proc/driver/nvidia/version")
AMD_DRIVER = Path("/dev/kfd")


def _hidden(*names: str) -> str | None:
    """The first variable that hides every GPU: an empty list or -1."""
    return next((name for name in names if os.environ.get(name, "unset").strip() in ("", "-1")), None)


def _amd_hidden() -> str | None:
    """ROCr filters AMD GPUs first; HIP then follows HIP_VISIBLE_DEVICES, or CUDA_VISIBLE_DEVICES when that is unset."""
    hip = "HIP_VISIBLE_DEVICES" if "HIP_VISIBLE_DEVICES" in os.environ else "CUDA_VISIBLE_DEVICES"
    return _hidden("ROCR_VISIBLE_DEVICES", hip)


def gpu_available() -> bool:
    # NVIDIA or ROCm drivers; the worker exits if it then finds no ggml GPU device.
    nvidia = NVIDIA_DRIVER.is_file() and not _hidden("CUDA_VISIBLE_DEVICES")
    amd = AMD_DRIVER.exists() and not _amd_hidden()
    return nvidia or amd


def native_device(settings: Settings) -> str:
    if settings.native_device != "auto":
        return settings.native_device
    if gpu_available():
        return "gpu"
    if NVIDIA_DRIVER.is_file() or AMD_DRIVER.exists():
        print("The visible-device settings hide every GPU; serving on the CPU.", file=sys.stderr)
    return "cpu"


def available_cpus() -> int:
    """CPUs this process may run on: its CPU affinity where the platform has one, else the CPU count."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def default_cpu_threads() -> tuple[int, str]:
    """Half the CPUs this process may run on, at least one; and the line to log."""
    cpus = available_cpus()
    threads = max(1, cpus // 2)
    return threads, (f"Serving on the CPU with {threads} threads, half of the {cpus} CPUs this process may use; "
                     "--native-cpu-threads overrides it.")


def native_options(settings: Settings, device: str) -> list[str]:
    # Unquantized KV is the launcher's own choice per device: F16 on a GPU, F32 on the CPU.
    options = ["--native-device", device]
    threads = settings.native_cpu_threads
    if not threads and device == "cpu":
        # Without a count the engine keeps ggml's 4 threads, several times slower on a many-core host.
        threads, line = default_cpu_threads()
        print(line, file=sys.stderr)
    if threads:
        options.extend(["--native-cpu-threads", str(threads)])
    if settings.native_kv_storage == "q4_1":
        supported = native_kv_q4_1_supported()
        if supported is not True:
            reason = ("refuses --kv-storage for the native backend" if supported is False
                      else "could not be checked for --kv-storage with the native backend")
            raise ValueError(
                "--native-kv-storage q4_1 needs an ExecuTorch launcher that stores a .ptn model's KV cache in Q4_1; "
                f"this installation's launcher {reason}."
            )
        options.extend(["--kv-storage", "q4_1"])
    return options


@contextlib.contextmanager
def _uncolored():
    """Python 3.14's argparse colors help and errors when the environment forces color, even into a buffer."""
    saved = {name: os.environ.get(name) for name in ("NO_COLOR", "PYTHON_COLORS")}
    os.environ.update(NO_COLOR="1", PYTHON_COLORS="0")
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def dflash_draft(model: Path, settings: Settings) -> Path | None:
    if settings.dflash_draft:
        draft = Path(settings.dflash_draft).expanduser()
        if draft.suffix != ".ptn":
            raise ValueError(f"A DFlash draft is a .ptn package: {draft}")
        if not draft.is_file():
            raise ValueError(f"DFlash draft not found: {draft}")
        return draft
    for name in DFLASH_DRAFTS:
        draft = model.with_name(name)
        if draft.is_file():
            return draft
    return None


@functools.cache
def launcher_help() -> str:
    """The packaged launcher's help text."""
    text = io.StringIO()
    try:
        from ._vendor.glimmer import serve_batching

        with _uncolored(), contextlib.redirect_stdout(text), contextlib.suppress(SystemExit):
            serve_batching._parse_args(["--help"])
    except Exception:  # An unusable launcher serves no .ptn.
        return ""
    return text.getvalue()


# Backends whose wheel builds the worker with ExecuTorch's native backend. Every launcher
# lists native, so only the wheel's provenance says what its worker can load.
def native_serving_supported() -> bool:
    if installed_backend() not in NATIVE_BACKENDS:
        return False
    choices = re.search(r"--backend \{([^}]*)\}", launcher_help())
    return choices is not None and "native" in choices[1].split(",")


def native_dflash_supported() -> bool:
    """Whether the packaged worker serves .ptn models and its launcher takes a .ptn draft."""
    return native_serving_supported() and "--dflash-draft" in launcher_help()


def native_dflash_options(model: Path, settings: Settings, device: str) -> list[str]:
    if not settings.dflash:
        return []
    draft = dflash_draft(model, settings)
    reason = None
    if draft is None:
        reason = f"DFlash needs {' or '.join(DFLASH_DRAFTS)} next to {model.name}, or --dflash-draft"
    elif device == "cpu" and not settings.native_dflash_on_cpu:
        reason = "DFlash is off on the CPU, where it can be slower; --native-dflash-on-cpu enables it"
    elif not native_dflash_supported():
        reason = "This installation cannot run DFlash with .ptn models"
    if reason is not None:
        print(f"{reason}; serving without it.", file=sys.stderr)
        return []
    options = ["--dflash", "--dflash-n-draft", str(settings.dflash_n_draft), "--dflash-draft", str(draft)]
    if device == "cpu":
        options.append("--dflash-on-cpu")
    if settings.native_dflash_max_verify_rows is not None:
        options.extend(["--dflash-max-verify-rows", str(settings.native_dflash_max_verify_rows)])
    if settings.native_dflash_stats:
        options.append("--dflash-stats")
    return options


def native_vision_options(settings: Settings) -> list[str]:
    """Image prompts for a .ptn model: a vision package exported from the same model.

    The launcher compares the sources both packages record and the worker checks the vision package's
    contract, so serve only checks that the package exists.
    """
    if not settings.native_vision_ptn:
        return []
    if "--native-vision-ptn" not in launcher_help():
        raise ValueError("This installation cannot serve images with .ptn models: its launcher has no native vision support.")
    vision = Path(settings.native_vision_ptn).expanduser().resolve()
    if not vision.is_file():
        raise ValueError(f"Native vision package not found: {vision}")
    return ["--native-vision-ptn", str(vision)]


VISION_DFLASH_REFUSAL = "Native vision does not support --dflash"


def _launcher_refusal(*options: str) -> str | None:
    """The packaged launcher's argument error for a native .ptn command line with these options.

    The paths are placeholders: the launcher checks option combinations before any path, so a later
    path error still shows the options were accepted. None means the probe could not run, which callers
    count as a refusal.
    """
    try:
        from ._vendor.glimmer import serve_batching

        parse = serve_batching._parse_args
    except (ImportError, AttributeError):
        return None
    absent = "/nonexistent/muse-inference-probe"
    probe = ["--worker-bin", absent, "--model-path", f"{absent}.ptn", "--tokenizer-path", f"{absent}.json",
             "--hf-tokenizer", absent, "--max-context", "4096", "--backend", "native", *options]
    errors = io.StringIO()
    try:
        with _uncolored(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
            parse(probe)
    except SystemExit:
        pass
    except Exception:  # A probe that cannot run is not an accept.
        return None
    # Only the error line: the usage printed before it names every option.
    return "\n".join(line for line in errors.getvalue().splitlines() if "error:" in line)


# What a probe that reached the launcher's path checks can complain about: its placeholder paths.
PROBE_PATH_OPTIONS = ("--worker-bin", "--model-path", "--tokenizer-path", "--hf-tokenizer")


def _launcher_accepts(*options: str) -> bool | None:
    """True if the launcher parses a native command line with these options up to its path checks, False if its
    error names the first option, None if the probe cannot tell: it did not run, or stopped for another reason."""
    errors = _launcher_refusal(*options)
    if errors is None:
        return None
    if options and options[0] in errors:
        return False
    if not errors or any(name in errors for name in PROBE_PATH_OPTIONS):
        return True
    return None


@functools.cache
def native_vision_dflash_supported() -> bool:
    """Whether the packaged launcher serves images with DFlash: earlier image launchers refuse the pair."""
    absent = "/nonexistent/muse-inference-probe"
    errors = _launcher_refusal("--native-vision-ptn", f"{absent}-vision.ptn", "--dflash", "--dflash-draft", f"{absent}-draft.ptn")
    return errors is not None and VISION_DFLASH_REFUSAL not in errors


@functools.cache
def launcher_default_max_tokens_supported() -> bool:
    """Whether the packaged launcher takes --default-max-tokens."""
    return _launcher_accepts("--default-max-tokens", "1") is True


@functools.cache
def native_kv_q4_1_supported() -> bool | None:
    """Whether the packaged launcher stores a .ptn model's KV cache in Q4_1: launchers without native Q4_1 KV
    refuse --kv-storage for the native backend, later ones accept it. None when the launcher could not be
    checked, which serve treats as unsupported."""
    return _launcher_accepts("--kv-storage", "q4_1")


def default_max_tokens_options(settings: Settings) -> list[str]:
    """The reply limit for requests that set none, when the installed launcher takes one."""
    if settings.default_max_tokens == 0 or not launcher_default_max_tokens_supported():
        # An older launcher keeps its own limit: the room left in the context.
        return []
    return ["--default-max-tokens", str(settings.default_max_tokens)]


#: The image patch limit the release was tested with. serve passes it to every launch so the worker keeps
#: it even if the launcher's own default changes; the worker clips it to what the model's program allows.
MAX_VISION_PATCHES = 4096


def server_options(model: Path, settings: Settings) -> list[str]:
    tokenizer = resource_path(settings.tokenizer)
    native = model.suffix == ".ptn"
    build = installed_backend()
    if not native and build in NATIVE_BACKENDS:
        raise ValueError(f"This {NATIVE_BACKENDS[build]} build serves .ptn models only; {model.name} is an export for the CUDA or Metal build.")
    backend = "native" if native else "cuda" if platform.system() == "Linux" else "mlx"
    options = [
        "--worker-bin",
        str(native_dir() / settings.worker),
        "--model-path",
        str(model),
        "--tokenizer-path",
        str(tokenizer / "tokenizer.json"),
        "--hf-tokenizer",
        str(tokenizer),
        "--backend",
        backend,
        "--model-id",
        settings.model_id,
        "--max-context",
        str(settings.context),
        "--max-sessions",
        str(settings.concurrency),
        "--max-decode-sequences",
        str(settings.concurrency),
        "--max-inflight-requests",
        str(settings.concurrency),
        "--prefix-cache-entries",
        str(settings.prefix_cache_entries),
        "--max-vision-patches",
        str(MAX_VISION_PATCHES),
        "--tool-parser",
        settings.tool_parser,
        "--host",
        settings.host,
        "--port",
        str(settings.port),
    ]
    if settings.prefix_cache_entries > 0 and settings.prefix_checkpoint_prompt_end == "every":
        options.extend(["--prefix-checkpoint-prompt-end", "every"])
    options.extend(default_max_tokens_options(settings))
    if native:
        # The .ptn holds every weight; a DFlash draft and a vision package are packages of their own.
        device = native_device(settings)
        vision = native_vision_options(settings)
        if vision and settings.dflash and not native_vision_dflash_supported():
            print("DFlash is off: this installation's launcher does not serve images with DFlash.", file=sys.stderr)
            settings = settings.model_copy(update={"dflash": False})
        return options + native_options(settings, device) + vision + native_dflash_options(model, settings, device)
    if settings.dflash_draft:
        # Refused whether DFlash is on or off, so the same flags behave alike on every platform.
        raise ValueError("--dflash-draft is for .ptn models; a .pte carries its own DFlash program.")
    if settings.native_vision_ptn:
        raise ValueError("--native-vision-ptn is for .ptn models; a .pte carries its own vision encoder.")
    if platform.system() == "Linux":
        data = model.with_name("aoti_cuda_blob.ptd")
        if not data.is_file():
            raise ValueError(f"CUDA export data missing: {data}. Keep the .pte and .ptd together.")
        options.extend(["--data-path", str(data)])
    if supports_images(model):
        options.extend(["--pos-embed-path", str(model.with_name("pos_embed.bin"))])
    if settings.dflash:
        options.extend(["--dflash", "--dflash-n-draft", str(settings.dflash_n_draft)])
    if settings.kv_storage is not None:
        options.extend(["--kv-storage", settings.kv_storage])
    return options


#: The Mac worker runs its built-in Helion attention kernels only with this set
#: to 1. Each app starts its worker with it set from its helion_attention setting.
HELION_CACHE_KERNELS_ENV = "ET_MLX_ENABLE_HELION_CACHE_KERNELS"
#: A model exported with Helion linear kernels runs them unless this is 0, and
#: the operator's linears it carries beside them otherwise. Each app starts its
#: worker with it set from its device_optimized_linears setting.
HELION_LINEAR_KERNELS_ENV = "ET_MLX_ENABLE_HELION_LINEAR_KERNELS"
#: The CUDA worker selects one prefill method for attention and any Helion GEMMs.
CUDA_HELION_KERNELS_ENV = "ET_CUDA_ENABLE_HELION_ATTENTION"


def worker_environment(settings: Settings) -> dict[str, str] | None:
    """Set kernel options for this worker without changing the server environment."""
    if platform.system() == "Linux":
        return {**os.environ, CUDA_HELION_KERNELS_ENV: "1" if settings.helion_kernels else "0"}
    if platform.system() != "Darwin":
        return None
    return {
        **os.environ,
        HELION_CACHE_KERNELS_ENV: "1" if settings.helion_attention else "0",
        HELION_LINEAR_KERNELS_ENV: "1" if settings.device_optimized_linears else "0",
    }


# The HIP runtime and BLAS libraries a ROCm worker links, by its release line, as packaging/linux.py
# builds the wheel against them; ROCm 10.0 keeps the 7.x sonames.
ROCM_RUNTIME_LIBRARIES = {
    "6": ("libamdhip64.so.6", "libhipblas.so.2", "librocblas.so.4"),
    "7": ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"),
}
ROCM_SONAMES = {"6": "6", "7": "7", "10": "7"}
DEFAULT_ROCM = Path("/opt/rocm")


class RocmRuntime(NamedTuple):
    libraries: dict[str, Path]  # the directory of each library the worker links
    wheels: bool  # AMD's runtime wheels, not a system ROCm
    version: str = ""  # the runtime wheels' version, which their device packages must match


def _release(version: str | None) -> str | None:
    """A ROCm version's release line, its major version ("10.0.0" -> "10"); None if it has none."""
    match = re.match(r"\s*(\d+)", version or "")
    return str(int(match.group(1))) if match else None


def _wheel_libraries(names: tuple[str, ...], release: str) -> dict[str, Path]:
    """Where AMD's runtime wheels (rocm-sdk-*) of a ROCm release hold these libraries, from their
    installed file lists.

    Every distribution on sys.path counts, user-site installs included; the first to list a
    library wins, as for imports. Wheels of another release, whose libraries can have the same
    names (ROCm 7 and 10), or of no release a version shows, do not count."""
    found: dict[str, Path] = {}
    for distribution in metadata.distributions():
        if not re.sub(r"[-_.]+", "-", distribution.metadata.get("Name") or "").lower().startswith("rocm-sdk-"):
            continue
        if _release(distribution.version) != release:
            continue
        for file in distribution.files or ():
            if file.name in names and file.name not in found and (path := Path(distribution.locate_file(file))).is_file():
                found[file.name] = path.parent
    return found


def rocm_runtime_libraries() -> tuple[str, ...]:
    """The ROCm libraries the packaged worker links, by its wheel's rocm_version; empty if unknown."""
    version = installed_rocm_version()
    line = ROCM_SONAMES.get(version.split(".")[0]) if version else None
    return ROCM_RUNTIME_LIBRARIES[line] if line else ()


def system_rocm_release(root: Path) -> str | None:
    """The release line of the ROCm installed at root, from rocm-core's version header, else its
    .info/version; None if neither shows one."""
    try:
        header = (root / "include/rocm-core/rocm_version.h").read_text(errors="replace")
    except OSError:
        header = ""
    if match := re.search(r"^\s*#\s*define\s+ROCM_VERSION_MAJOR\s+(\d+)\b", header, re.MULTILINE):
        return str(int(match.group(1)))
    try:
        return _release((root / ".info/version").read_text(errors="replace"))
    except OSError:
        return None


def rocm_runtime() -> RocmRuntime | None:
    """The ROCm runtime for the native worker: AMD's runtime wheels if they supply every library it
    links, else the lib directory of $ROCM_PATH or /opt/rocm that does; None if neither does, or
    for a worker of no ROCm release this knows. Either must be of the worker's ROCm release, as
    ROCm 7 and 10 share library names."""
    names = rocm_runtime_libraries()
    if not names:
        return None
    release = _release(installed_rocm_version())
    wheels = _wheel_libraries(names, release)
    if len(wheels) == len(names):
        version = next((distribution.version for distribution in metadata.distributions()
                        if re.sub(r"[-_.]+", "-", distribution.metadata.get("Name") or "").lower() == "rocm-sdk-core"
                        and _release(distribution.version) == release), "")
        return RocmRuntime({name: wheels[name] for name in names}, wheels=True, version=version)
    roots = [Path(root) for root in (os.environ.get("ROCM_PATH"),) if root] + [DEFAULT_ROCM]
    for root in roots:
        if all((root / "lib" / name).is_file() for name in names) and system_rocm_release(root) == release:
            return RocmRuntime(dict.fromkeys(names, root / "lib"), wheels=False)
    return None


def rocm_library_dirs() -> list[Path]:
    """The ROCm runtime's library directories, the HIP runtime's first; empty without one."""
    runtime = rocm_runtime()
    return list(dict.fromkeys(runtime.libraries.values())) if runtime else []


def use_rocm_runtime(env: dict[str, str] | None) -> dict[str, str] | None:
    """The native worker's environment env (None: this process's) with the ROCm runtime first on
    LD_LIBRARY_PATH unless it already leads there, else env itself; this process's is unchanged."""
    base = os.environ if env is None else env
    paths = [entry for entry in base.get("LD_LIBRARY_PATH", "").split(os.pathsep) if entry]
    libraries = rocm_library_dirs()
    selected = {library.resolve() for library in libraries}
    leading = set()
    for entry in paths:
        if Path(entry).resolve() not in selected:
            break
        leading.add(Path(entry).resolve())
    if leading == selected:
        return env
    # The whole runtime goes first, so the worker never loads one install's HIP beside another's BLAS,
    # nor an earlier directory's copy of its libraries.
    rest = [entry for entry in paths if Path(entry).resolve() not in selected]
    print(f"ROCm runtime: {', '.join(map(str, libraries))}", file=sys.stderr)
    return {**base, "LD_LIBRARY_PATH": os.pathsep.join([*map(str, libraries), *rest])}


KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")


def _visible(gpus: list[tuple[str, str]], value: str | None) -> list[tuple[str, str]]:
    """The GPUs a *_VISIBLE_DEVICES list keeps, in its order: indices or GPU-<unique id> names.

    The list ends at its first entry that names no GPU, as the ROCm runtime reads it."""
    if value is None:
        return gpus
    kept = []
    for entry in value.split(","):
        entry = entry.strip()
        if entry.isdigit() and int(entry) < len(gpus):
            kept.append(gpus[int(entry)])
        elif match := next((gpu for gpu in gpus if gpu[0] == entry.lower()), None):
            kept.append(match)
        else:
            break
    return kept


def gpu_architectures() -> set[str]:
    """The distinct AMD GPU architectures of the GPUs this process can see, from KFD topology; empty if none.

    ROCR_VISIBLE_DEVICES selects among the GPUs, then HIP_VISIBLE_DEVICES (else CUDA_VISIBLE_DEVICES)
    among those, as the HIP runtime does."""
    gpus = []
    try:
        nodes = sorted(KFD_TOPOLOGY.glob("*/properties"), key=lambda node: int(node.parent.name) if node.parent.name.isdigit() else -1)
    except OSError:
        return set()
    for node in nodes:
        try:
            text = node.read_text()
        except OSError:
            continue  # A container refuses the nodes of GPUs not assigned to it (EPERM).
        fields = dict(line.split(None, 1) for line in text.splitlines() if " " in line)
        try:
            version = int(fields.get("gfx_target_version", "0"))
            unique_id = int(fields.get("unique_id", "0"))
        except ValueError:
            continue
        if version:
            # 90402 -> gfx942, 90010 -> gfx90a: major, then minor and stepping in hex.
            gpus.append((f"gpu-{unique_id:016x}", f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"))
    gpus = _visible(gpus, os.environ.get("ROCR_VISIBLE_DEVICES"))
    hip = os.environ.get("HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    return {architecture for _, architecture in _visible(gpus, hip)}


# The files rocBLAS loads GPU kernels from: Tensile libraries and code objects.
ROCBLAS_KERNEL_SUFFIXES = (".co", ".dat", ".hsaco", ".yaml")


def has_rocblas_kernels(directory: Path, architecture: str) -> bool:
    """Whether rocBLAS has GPU kernel files for an architecture, in a per-arch folder or by file name.

    A folder this process cannot read has none, as rocBLAS cannot load them either."""
    def kernels(folder: Path) -> list[Path]:
        try:
            if not folder.is_dir():
                return []
            return [path for path in folder.iterdir() if path.suffix in ROCBLAS_KERNEL_SUFFIXES and path.is_file()]
        except OSError:
            return []

    named = re.compile(rf"[-_]{re.escape(architecture)}\.")
    return bool(kernels(directory / architecture)) or any(named.search(path.name) for path in kernels(directory))


def missing_rocm_kernels() -> str:
    """Why rocBLAS lacks kernels for this host's GPUs, or "": in ROCBLAS_TENSILE_LIBPATH, which
    rocBLAS reads instead when it is set, else beside the runtime wheels' rocBLAS. A system ROCm's
    rocBLAS comes with its own."""
    if override := os.environ.get("ROCBLAS_TENSILE_LIBPATH"):
        directory = Path(override)
    elif (runtime := rocm_runtime()) is not None and runtime.wheels:
        rocblas = next(path for name, path in runtime.libraries.items() if name.startswith("librocblas."))
        directory = rocblas / "rocblas" / "library"
    else:
        return ""  # A system ROCm, or no ROCm: nothing to check.
    missing = sorted(arch for arch in gpu_architectures() if not has_rocblas_kernels(directory, arch))
    if not missing:
        return ""
    if override:
        return f"ROCBLAS_TENSILE_LIBPATH ({override}) has no rocBLAS kernels for {', '.join(missing)}"
    # The device packages must match the selected runtime wheels, not another release's beside them.
    pin = "==" + runtime.version if runtime.version else ""
    packages = " and ".join(f"rocm-sdk-device-{arch}{pin}" for arch in missing)
    return f"the ROCm runtime has no rocBLAS kernels for {', '.join(missing)}; install {packages} from AMD's package index"


# Device types the worker serves on as a GPU; it reports integrated GPUs as igpu.
GPU_DEVICE_TYPES = {"gpu", "igpu"}


class DeviceReport(NamedTuple):
    """A worker's schema-1 device report."""
    types: frozenset[str]  # the device types its loaded backends found
    issues: str  # why the other backend modules did not load
    returncode: int  # non-zero: the worker cannot serve, as without its CPU backend


def probe_native_devices(worker: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess | None:
    """The worker's device listing, in the environment it serves with (None: this process's); None
    if it could not run or did not finish."""
    try:
        return subprocess.run(
            [str(worker), "--backend=native", "--native_list_devices"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def parse_device_report(result: subprocess.CompletedProcess) -> DeviceReport | None:
    """The worker's device report, or None for a worker that cannot list its devices."""
    if result.returncode != 0 and "this build has no native backend" in result.stderr:
        raise ValueError("This installation cannot serve .ptn models: its worker lacks ExecuTorch's native backend.")
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    try:
        report = json.loads(lines[-1]) if lines else None
    except ValueError:
        return None
    if not isinstance(report, dict) or report.get("schema") != 1:
        return None
    devices, issues = report.get("devices", []), report.get("issues", [])
    if not (isinstance(devices, list) and isinstance(issues, list)
            and all(isinstance(entry, dict) for entry in [*devices, *issues])):
        return None
    types = frozenset(kind for device in devices if isinstance(kind := device.get("type"), str))
    reasons = "; ".join(f"{issue.get('module')}: {issue.get('reason')}" for issue in issues)
    if installed_backend() == "intel":
        # The launcher passes "gpu", which always opens ggml GPU index zero.
        # Never count a second Intel card or a software Vulkan ICD as that GPU.
        first = next((d for d in devices if d.get("gpu_index") == 0), {})
        description = str(first.get("description", ""))
        if (first.get("backend") != "Vulkan" or "intel" not in description.lower()
                or first.get("type") not in ("gpu", "igpu")):
            types = types - GPU_DEVICE_TYPES
            reason = f"expected an Intel Vulkan GPU at index 0, found {description or 'none'}. Check the Vulkan driver and render device access"
            reasons = f"{reason}; {reasons}" if reasons else reason
    return DeviceReport(types, reasons, result.returncode)


def choose_native_device(settings: Settings, report: DeviceReport | None) -> Settings:
    """The GPU or the CPU, from the worker's device report; a worker without one keeps the setting."""
    if report is None:
        return settings
    issues = report.issues or "no reason reported"
    if "cpu" not in report.types:
        # The worker needs its CPU backend on every device, the GPU included.
        raise ValueError(f"The native worker cannot serve: its CPU backend did not load: {issues}")
    if report.returncode != 0:
        raise ValueError(f"The native worker's device check failed with exit code {report.returncode}: {issues}")
    if report.types & GPU_DEVICE_TYPES:
        # The GPU loads without rocBLAS's kernels for its architecture, but its first GEMM aborts.
        missing_kernels = "" if installed_backend() == "intel" else missing_rocm_kernels()
        if not missing_kernels:
            return settings.model_copy(update={"native_device": "gpu"})
        if settings.native_device == "gpu":
            raise ValueError(f"The native worker cannot use the GPU: {missing_kernels}")
        print(f"muse-inference: no GPU for the native worker ({missing_kernels}); serving on the CPU.", file=sys.stderr)
        return settings.model_copy(update={"native_device": "cpu"})
    if settings.native_device == "gpu":
        raise ValueError(f"The native worker found no GPU: {issues}")
    print(f"muse-inference: no GPU for the native worker ({report.issues or 'none found'}); serving on the CPU.", file=sys.stderr)
    return settings.model_copy(update={"native_device": "cpu"})


def resolve_native_device(settings: Settings, env: dict[str, str] | None = None) -> Settings:
    """Choose the GPU or the CPU from the devices the worker can load in its environment env."""
    if settings.native_device == "cpu":
        return settings
    result = probe_native_devices(native_dir() / settings.worker, env)
    report = None if result is None else parse_device_report(result)
    if report is None and installed_backend() == "intel":
        detail = result.stderr.strip() if result is not None else "could not run worker or timed out"
        raise ValueError(f"Intel Vulkan device probe failed: {detail or 'invalid worker response'}")
    return choose_native_device(settings, report)


def intel_worker_environment() -> dict[str, str]:
    """Prefer Intel's Mesa ICD on mixed-vendor systems. Respect explicit loader settings."""
    env = os.environ.copy()
    if not any(key in env for key in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES")):
        env.setdefault("VK_LOADER_DRIVERS_SELECT", "intel*")
    return env


def _linux_native_worker(settings: Settings) -> tuple[Settings, dict[str, str] | None]:
    intel = installed_backend() == "intel"
    env = intel_worker_environment() if intel else use_rocm_runtime(None)
    settings = resolve_native_device(settings, env)
    if intel and env is not None and settings.native_device == "gpu" and settings.concurrency > 1:
        # Only the first batch after idle waits up to 2 ms for other sessions.
        env.setdefault("MUSE_INTEL_BATCH_WAIT", "1")
        # Multiple owners can leave entire tiles of the attention mask empty.
        env.setdefault("GGML_VK_XE2_SKIP_MASKED", "1")
    return settings, env


def build_app(model: Path, settings: Settings, *, api_dialect: str, evict_idle_sessions: bool):
    from ._vendor.glimmer import serve_batching as serving

    if model.suffix == ".ptn" and not native_serving_supported():
        raise ValueError("This installation cannot serve .ptn models: its worker lacks ExecuTorch's native backend.")
    if model.suffix == ".ptn" and platform.system() == "Linux":
        settings, worker_env = _linux_native_worker(settings)
    else:
        worker_env = worker_environment(settings)
    options = [*server_options(model, settings), "--api-dialect", api_dialect]
    if evict_idle_sessions:
        options.append("--evict-idle-sessions")
    args = serving._parse_args(options)
    # The released 1.0 server used ExecuTorch's patched template (not the HF file).
    # Keep that exact renderer and normalization only for the bundled 1.0 directory.
    if Path(args.hf_tokenizer).resolve() == resource_path("tokenizers/glimmer_1_0").resolve():
        return serving.build_app_from_args(args, worker_env=worker_env)
    from ._glimmer_chat import SelectedTemplate, SelectedTemplateChat

    return serving.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=SelectedTemplateChat, worker_env=worker_env
    )
