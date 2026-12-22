# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Intel Vulkan source builds, Glimmer selection and GPU discovery."""

import json
import os
import platform
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest
from muse_inference import cli, download, glimmer, resources
from muse_inference.config import load_settings

PACKAGING = Path(__file__).resolve().parents[1] / "packaging"


@pytest.mark.parametrize("case", ["check_windowed", "check_shared"])
def test_batched_sliding_windows(tmp_path, case):
    """Exercise the patched cache and batching code without a model or Vulkan."""
    upstream = PACKAGING.parent / "third-party/executorch"
    cache = Path("extension/llm/cache")
    if not (upstream / cache / "cell_cache.cpp").is_file():
        pytest.skip("requires the pinned ExecuTorch checkout")
    if platform.system() != "Linux" or not shutil.which("c++") or not shutil.which("git"):
        pytest.skip("requires Linux, Git and a C++17 compiler")
    snapshot = tmp_path / "executorch"
    shutil.copytree(upstream / cache, snapshot / cache)
    batching = Path("extension/llm/batching")
    (snapshot / batching).mkdir()
    for name in ["types.h", "scheduler.h", "decode_first_scheduler.h"]:
        shutil.copy(upstream / batching / name, snapshot / batching)
    platform_dir = Path("runtime/platform")
    (snapshot / platform_dir).mkdir(parents=True)
    shutil.copy(upstream / platform_dir / "compiler.h", snapshot / platform_dir)
    patch = PACKAGING / "native/intel/executorch.patch"
    subprocess.run([
        "git", "apply", "--include=extension/llm/cache/*",
        "--include=extension/llm/batching/decode_first_scheduler.h",
        "--include=extension/llm/batching/shared_prefill.h", patch,
    ], cwd=snapshot, check=True)
    binary = tmp_path / case
    subprocess.run([
        "c++", "-std=c++17", "-O2", "-Wno-deprecated-declarations", "-I", tmp_path,
        Path(__file__).parent / "intel" / f"{case}.cpp", snapshot / cache / "cell_cache.cpp",
        "-o", binary,
    ], check=True)
    subprocess.run([binary], check=True)


def test_intel_worker_uses_vulkan_and_runtime_loaded_backends(tmp_path):
    build = runpy.run_path(str(PACKAGING / "build_native.py"))
    options = build["intel_options"](tmp_path)
    assert {"-DEXECUTORCH_BUILD_NATIVE=ON", "-DEXECUTORCH_BUILD_NATIVE_GGML=ON",
            "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON", "-DGGML_VULKAN=ON",
            "-DEXECUTORCH_BUILD_CUDA=OFF"}.issubset(options)
    assert "-DGGML_HIP=ON" not in options


def test_intel_wheel_requires_both_modules_and_the_correct_tag(tmp_path):
    linux = runpy.run_path(str(PACKAGING / "linux.py"))
    wheel = runpy.run_path(str(PACKAGING / "check_wheel.py"))
    metadata = {"backend": "intel", "gpu_backend": "vulkan", "ggml_backend_dl": True}
    system = wheel["linux_runtime"](metadata, "intel", linux)
    assert "libvulkan.so.1" in system and "libzip.so.5" in system
    assert "libvulkan.so.1" not in wheel["file_runtime"](tmp_path / "worker", metadata, system, linux)
    with pytest.raises(ValueError, match="Intel wheels"):
        wheel["linux_runtime"](metadata, None, linux)
    with pytest.raises(ValueError, match="Intel wheels"):
        wheel["linux_runtime"]({**metadata, "gpu_backend": "hip"}, "intel", linux)
    for name in ("libggml-cpu-x64.so", "libggml-vulkan.so"):
        with pytest.raises(ValueError, match=name):
            linux["intel_modules"](tmp_path)
        (tmp_path / name).touch()
    (tmp_path / "libggml-hip.so").touch()
    assert {path.name for path in linux["intel_modules"](tmp_path)} == {
        "libggml-cpu-x64.so", "libggml-vulkan.so"
    }


@pytest.fixture
def intel(monkeypatch):
    for module in (cli, glimmer, resources, download):
        monkeypatch.setattr(module, "installed_backend", lambda: "intel")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "cuda_sm", lambda: pytest.fail("CUDA probe"))
    monkeypatch.setattr(glimmer, "missing_rocm_kernels", lambda: pytest.fail("ROCm probe"))


@pytest.mark.parametrize("name", ["1.0", "glimmer_1_0"])
def test_intel_pulls_native_glimmer_1_0(intel, name):
    source = download._model_source(name)
    assert source.model_id == "muse-glimmer-30B"
    assert source.tokenizer == "tokenizers/glimmer_1_0"
    assert source.files == ["muse-glimmer-k-quant-17G-128K-native.ptn", "vision.ptn", "dflash.ptn"]
    assert source.vision == "vision.ptn"
    assert source.dflash_draft == "dflash.ptn" and source.dflash_n_draft == 7
    assert source.native_kv_storage is None
    assert "xhigh" not in source.reasoning_efforts


@pytest.mark.parametrize("version", ["1.0", "1.5"])
def test_intel_and_rocm_select_identical_native_exports(intel, monkeypatch, version):
    selected = download._model_source(version)
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    monkeypatch.setattr(resources, "installed_backend", lambda: "rocm")
    assert selected == download._model_source(version)


@pytest.mark.parametrize("name", ["glimmer", "1.5", "glimmer_1_5"])
def test_intel_pulls_native_glimmer_1_5(intel, name):
    source = download._model_source(name)
    assert source.directory == "native-int4"
    assert source.model_id == "glimmer_1_5"
    assert source.tokenizer == "tokenizers/glimmer_1_5"
    assert source.files == ["model.ptn", "dflash2.ptn", "vision/vision.ptn"]
    assert source.vision and source.dflash_draft and source.native_kv_storage == "q4_1"
    assert resources.served_model_suffix() == ".ptn"
    assert "model.ptn" in download.missing_model_hint()
    with pytest.raises(ValueError, match="Intel Vulkan build serves .ptn"):
        download._model_source(name, "cuda-int4-text")
    with pytest.raises(ValueError, match="Intel Vulkan build serves .ptn"):
        glimmer.server_options(Path("model.pte"), load_settings({}))


def test_intel_loader_settings_are_scoped_to_the_worker(intel, monkeypatch):
    for name in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT"):
        monkeypatch.delenv(name, raising=False)
    assert glimmer.intel_worker_environment()["VK_LOADER_DRIVERS_SELECT"] == "intel*"
    assert "VK_LOADER_DRIVERS_SELECT" not in os.environ
    monkeypatch.setenv("VK_DRIVER_FILES", "/opt/custom.json")
    assert "VK_LOADER_DRIVERS_SELECT" not in glimmer.intel_worker_environment()
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "1")
    assert glimmer.intel_worker_environment()["GGML_VK_VISIBLE_DEVICES"] == "1"


@pytest.mark.parametrize("device,clients,enabled", [("gpu", 4, True), ("gpu", 1, False), ("cpu", 4, False)])
@pytest.mark.parametrize("key", ["MUSE_INTEL_BATCH_WAIT", "GGML_VK_XE2_SKIP_MASKED"])
def test_concurrent_gpu_settings_are_scoped_to_worker(intel, monkeypatch, device, clients, enabled, key):
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(glimmer, "probe_native_devices", lambda *args: devices(("gpu", "Intel(R) Graphics")))
    settings = load_settings({}).model_copy(update={"native_device": device, "concurrency": clients})
    _, env = glimmer._linux_native_worker(settings)
    assert env.get(key) == ("1" if enabled else None)
    assert key not in os.environ
    monkeypatch.setenv(key, "0")
    assert glimmer._linux_native_worker(settings)[1][key] == "0"


def test_intel_prefill_controls_are_independent(intel, monkeypatch):
    monkeypatch.setattr(glimmer, "probe_native_devices", lambda *args: devices(("gpu", "Intel(R) Graphics")))
    settings = load_settings({}).model_copy(update={"native_device": "gpu", "concurrency": 4})
    controls = {f"GGML_VK_DISABLE_XE2_PREFILL_{op}" for op in ("MM", "GLU", "NARROW", "SHORT")}
    for key in controls:
        monkeypatch.delenv(key, raising=False)
    assert controls.isdisjoint(glimmer._linux_native_worker(settings)[1])
    for key in sorted(controls):
        monkeypatch.setenv(key, "1")
        _, env = glimmer._linux_native_worker(settings)
        assert {k: env[k] for k in controls & env.keys()} == {key: "1"}
        monkeypatch.delenv(key)


def devices(*descriptions):
    entries = [{"type": "cpu", "gpu_index": -1}]
    for index, (kind, name) in enumerate(descriptions):
        entries.append({"type": kind, "gpu_index": index, "backend": "Vulkan", "description": name})
    return subprocess.CompletedProcess([], 0, json.dumps({"schema": 1, "devices": entries}), "")


@pytest.mark.parametrize("kind", ["igpu", "gpu"])
def test_intel_device_probe(intel, monkeypatch, kind):
    monkeypatch.setattr(glimmer, "probe_native_devices", lambda *args: devices((kind, "Intel(R) Graphics")))
    assert glimmer.resolve_native_device(load_settings({})).native_device == "gpu"


@pytest.mark.parametrize("first", ["AMD Radeon", "llvmpipe"])
def test_gpu_must_be_an_intel_device_at_index_zero(intel, monkeypatch, first, capsys):
    result = devices(("gpu", first), ("gpu", "Intel(R) Arc"))
    monkeypatch.setattr(glimmer, "probe_native_devices", lambda *args: result)
    with pytest.raises(ValueError, match="expected an Intel Vulkan GPU"):
        glimmer.resolve_native_device(load_settings({"native_device": "gpu"}))
    assert glimmer.resolve_native_device(load_settings({})).native_device == "cpu"
    assert first in capsys.readouterr().err


def test_intel_probe_error_does_not_silently_select_another_gpu(intel, monkeypatch):
    monkeypatch.setattr(glimmer, "probe_native_devices", lambda *args: None)
    with pytest.raises(ValueError, match="Intel Vulkan device probe failed"):
        glimmer.resolve_native_device(load_settings({}))
    assert glimmer.resolve_native_device(load_settings({"native_device": "cpu"})).native_device == "cpu"


@pytest.mark.parametrize(("flags", "config", "expected"), [
    ([], "", 3),
    (["--dflash-n-draft", "0"], "", 0),
    ([], "dflash_n_draft = 7", 7),
    (["--dflash-n-draft", "1"], "dflash_n_draft = 7", 1),
])
def test_intel_proposals_respect_user_settings(tmp_path, monkeypatch, intel, flags, config, expected):
    from muse_inference import runtime

    model = tmp_path / "model.ptn"
    model.write_bytes(b"ptn")
    (tmp_path / "dflash2.ptn").write_bytes(b"draft")
    options = tmp_path / "options.toml"
    options.write_text(config)
    seen = []
    monkeypatch.setattr(runtime, "serve", lambda path, settings: seen.append(settings))
    assert cli.main(["serve", "--model", str(model), "--config", str(options), "--dflash", *flags]) == 0
    assert seen[0].dflash and seen[0].dflash_n_draft == expected


def test_intel_patches_affect_only_private_sources(tmp_path):
    source = runpy.run_path(str(PACKAGING / "source.py"))
    assert set(source["intel_patches"]()) == {"executorch.patch", "ggml.patch"}
    base = tmp_path / "upstream"
    inner = Path("backends/native/third-party/llama.cpp")
    (base / inner).mkdir(parents=True)
    for path in (base, base / inner):
        (path / "source").write_text("original\n")
    copy = tmp_path / "build" / "copy"
    source["copy_sources"](base, copy)
    patch = b"--- a/source\n+++ b/source\n@@ -1 +1 @@\n-original\n+intel\n"
    apply = source["apply_intel_patches"]
    apply(copy, {"executorch.patch": patch, "ggml.patch": patch})
    for path in (Path("."), inner):
        assert (base / path / "source").read_text() == "original\n"
        assert (copy / path / "source").read_text() == "intel\n"
    for path, name in [(base, "executorch.patch"), (base / inner, "ggml.patch")]:
        (path / ".git").touch()
        with pytest.raises(ValueError, match="unversioned"):
            apply(base, {name: patch})
