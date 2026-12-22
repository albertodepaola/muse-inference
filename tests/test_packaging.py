# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Build and install real wheels in isolation; native compilation is not exercised."""

import importlib.util
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import sysconfig
import tomllib
import venv
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest
from packaging.tags import mac_platforms


@pytest.mark.parametrize("prefix", ["", "muse_inference.data/purelib/", "muse_inference.data/platlib/"])
def test_wheel_checker_rejects_legacy_package(tmp_path, prefix):
    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text())
    version = metadata["project"]["version"]
    wheel = tmp_path / f"muse_inference-{version}-py3-none-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(prefix + "muse_glimmer/__init__.py", "")
    check = runpy.run_path(str(root / "packaging/check_wheel.py"))["check_wheel"]
    with pytest.raises(ValueError, match="obsolete muse_glimmer"):
        check(wheel)


@pytest.mark.parametrize(("suffix", "accepted"), [
    ("+rocm10.0-py3-none-manylinux_2_34_x86_64", True),
    ("-py3-none-manylinux_2_34_x86_64", True),
    ("+rocm10.0-py3-none-macosx_26_0_arm64", False),
    ("+ROCm10.0-py3-none-manylinux_2_34_x86_64", False),
    ("+rocm10.0.-py3-none-manylinux_2_34_x86_64", False),
])
def test_wheel_checker_accepts_local_versions_only_on_linux(tmp_path, suffix, accepted):
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    wheel = tmp_path / f"muse_inference-{version}{suffix}.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        # The legacy package stops the check right after the name.
        archive.writestr("muse_glimmer/__init__.py", "")
    check = runpy.run_path(str(root / "packaging/check_wheel.py"))["check_wheel"]
    with pytest.raises(ValueError, match="obsolete muse_glimmer" if accepted else "Expected muse-inference"):
        check(wheel)


ROCM_PROVENANCE = {"backend": "rocm", "rocm_version": "10.0", "gpu_targets": "gfx942;gfx950;gfx1100"}


@pytest.mark.parametrize(("provenance", "local", "error"), [
    ({"backend": "cuda", "cuda_version": "13.2"}, None, None),
    (ROCM_PROVENANCE, "rocm10.0", None),
    ({**ROCM_PROVENANCE, "rocm_version": "6.4", "gpu_targets": "gfx942"}, "rocm6.4", None),
    ({"backend": "cuda", "cuda_version": "13.2"}, "rocm10.0", "CUDA wheels must not carry a local version"),
    ({"backend": "cuda", "cuda_version": "12.8"}, None, "CUDA 13.2 provenance"),
    ({"backend": "metal"}, None, "CUDA 13.2 provenance"),
    ({"backend": "rocm", "gpu_targets": "gfx942"}, "rocm10.0", "rocm_version and gpu_targets"),
    ({**ROCM_PROVENANCE, "rocm_version": "10"}, "rocm10", "rocm_version and gpu_targets"),
    ({**ROCM_PROVENANCE, "gpu_targets": ""}, "rocm10.0", "rocm_version and gpu_targets"),
    ({**ROCM_PROVENANCE, "gpu_targets": "sm_90"}, "rocm10.0", "rocm_version and gpu_targets"),
    (ROCM_PROVENANCE, None, "local version rocm10.0"),
    (ROCM_PROVENANCE, "rocm6.4", "local version rocm10.0"),
    ({**ROCM_PROVENANCE, "rocm_version": "9.0"}, "rocm9.0", "Unknown runtime library names"),
])
def test_linux_wheels_need_complete_backend_provenance(provenance, local, error):
    root = Path(__file__).resolve().parents[1]
    runtime = runpy.run_path(str(root / "packaging/check_wheel.py"))["linux_runtime"]
    linux = runpy.run_path(str(root / "packaging/linux.py"))
    if error:
        with pytest.raises(ValueError, match=error):
            runtime(provenance, local, linux)
        return
    # A CUDA wheel may load the NVIDIA driver from the system; a ROCm wheel only AMD's runtime.
    expected = linux["CUDA_DRIVER_LIBRARIES"]
    if provenance["backend"] == "rocm":
        expected = linux["rocm_runtime_libraries"](provenance["rocm_version"]) | linux["CXX_RUNTIME_LIBRARIES"]
    assert runtime(provenance, local, linux) == expected


ROCM_PAYLOAD = {
    "repository": "https://example.invalid/executorch.git", "revision": "c" * 40, "rocm_version": "10.0",
    "gpu_targets": "gfx942", "ggml_backend_dl": True,
}


@pytest.mark.parametrize(("change", "error"), [
    ({}, None),
    ({"distribution": "local test build"}, None),
    ({"rocm_version": "6.4"}, "rocm_version 10.0"),
    ({"revision": "main"}, "repository, revision"),
    ({"gpu_targets": ""}, "gpu_targets"),
    ({"ggml_backend_dl": False}, "ggml_backend_dl"),
    ("no manifest", "no payload.json"),
    ("no hip module", "misses runtime-loaded modules: libggml-hip.so"),
    ("no zlib license", "misses licenses/ for: zlib"),
    ("no stb license", "misses licenses/ for: stb"),
])
def test_rocm_payload_records_its_build(tmp_path, change, error):
    import json

    root = Path(__file__).resolve().parents[1]
    provenance = runpy.run_path(str(root / "packaging/stage.py"))["rocm_provenance"]
    for name in ("libggml-cpu-x64.so", "libggml-hip.so"):
        (tmp_path / name).write_bytes(b"module")
    for name in ("libzip", "stb", "zlib"):
        if change != f"no {name} license":
            (tmp_path / "licenses" / name).mkdir(parents=True)
            (tmp_path / "licenses" / name / "LICENSE").write_text(name)
    if change == "no hip module":
        (tmp_path / "libggml-hip.so").unlink()
    if change != "no manifest":
        (tmp_path / "payload.json").write_text(json.dumps({**ROCM_PAYLOAD, **(change if isinstance(change, dict) else {})}))
    if error:
        with pytest.raises(ValueError, match=error):
            provenance(tmp_path)
        return
    recorded = provenance(tmp_path)
    assert recorded == {key: value for key, value in {**ROCM_PAYLOAD, "backend": "rocm", **change}.items()}


@pytest.mark.parametrize(("modules", "provenance", "error"), [
    (["libggml-cpu-x64.so", "libggml-hip.so"], {"backend": "rocm", "ggml_backend_dl": True}, None),
    (["libggml-cpu-x64.so"], {"backend": "rocm", "ggml_backend_dl": True}, "libggml-hip.so"),
    (["libggml-hip.so", "libggml-cpu-haswell.so"], {"backend": "rocm", "ggml_backend_dl": True}, "libggml-cpu-x64.so"),
    (["libggml-cpu-x64.so", "libggml-hip.so"], {"backend": "rocm"}, "ggml_backend_dl"),
    ([], {"backend": "cuda", "cuda_version": "13.2"}, None),
])
def test_rocm_wheels_carry_their_runtime_loaded_modules(tmp_path, modules, provenance, error):
    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "packaging/check_wheel.py"))["check_modules"]
    for name in modules:
        (tmp_path / name).write_bytes(b"module")
    if error:
        with pytest.raises(ValueError, match=error):
            check(tmp_path, provenance)
    else:
        check(tmp_path, provenance)


def rocm_notices(roots):
    return "\n".join(f"--- {root}/LICENSE ---\n\nlicense text\n" for root in roots)


@pytest.mark.parametrize(("change", "error"), [
    (None, None),
    ("missing", r"missing \['third-party/gflags'\], extra \[\]"),
    ("extra", r"missing \[\], extra \['third-party/flatcc'\]"),
    ("no libzip", r"missing \['libzip'\]"),
    ("empty libzip", r"empty license texts: libzip/LICENSE$"),
    ("blank libzip", r"empty license texts: libzip/LICENSE$"),
])
def test_rocm_notices_cover_exactly_the_linked_code(change, error):
    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "packaging/check_wheel.py"))["check_notices"]
    rocm = runpy.run_path(str(root / "packaging/rocm.py"))
    roots = [*rocm["LICENSE_ROOTS"], *rocm["PAYLOAD_LICENSES"]]
    if change == "missing":
        roots.remove("third-party/gflags")
    elif change == "extra":
        roots.append("third-party/flatcc")
    elif change == "no libzip":
        roots.remove("libzip")
    notices = rocm_notices(roots) + "\n--- extension/llm/tokenizers/third-party/pcre2/LICENCE.md ---\n\ntext\n"
    if change in ("empty libzip", "blank libzip"):
        body = "" if change == "empty libzip" else " \n\t\n"
        notices = notices.replace("--- libzip/LICENSE ---\n\nlicense text\n", f"--- libzip/LICENSE ---\n\n{body}\n")
    if error:
        with pytest.raises(ValueError, match=error):
            check(notices, {"backend": "rocm"})
    else:
        check(notices, {"backend": "rocm"})
    # Other backends keep their own license rules.
    check(rocm_notices(["third-party/flatcc"]), {"backend": "cuda", "cuda_version": "13.2"})


@pytest.mark.parametrize("checkout", ["recorded", "other revision", "other local changes"])
def test_a_named_executorch_checkout_must_be_the_payloads(tmp_path, monkeypatch, checkout):
    import json

    # The wheel records the payload's revision and ships the launcher from this checkout.
    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    source = tmp_path / "executorch"
    source.mkdir()
    git("init", "-q")
    (source / "CMakePresets.json").write_text("{}\n")
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    git("add", ".")
    git(*identity, "commit", "-qm", "recorded")
    recorded = git("rev-parse", "HEAD")
    if checkout == "other revision":
        (source / "launcher.py").write_text("OTHER = True\n")
        git("add", ".")
        git(*identity, "commit", "-qm", "other")
    if checkout == "other local changes":
        (source / "CMakePresets.json").write_text('{"local": true}\n')
    payload = tmp_path / "payload"
    for name in ("libggml-cpu-x64.so", "libggml-hip.so", "licenses/libzip/LICENSE", "licenses/stb/LICENSE",
                 "licenses/zlib/LICENSE"):
        (payload / name).parent.mkdir(parents=True, exist_ok=True)
        (payload / name).write_text(name)
    (payload / "payload.json").write_text(json.dumps({
        "repository": "https://example.invalid/executorch.git", "revision": recorded, "rocm_version": "10.0",
        "gpu_targets": "gfx942", "ggml_backend_dl": True}))
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_BACKEND", "rocm")
    monkeypatch.setenv("MUSE_INFERENCE_EXECUTORCH_SOURCE", str(source))
    stage = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/stage.py"))["_stage"]
    error = {"recorded": "Missing native artifact", "other revision": f"differs from the submodule pin {recorded}",
             "other local changes": "other local changes than the ROCm payload"}[checkout]
    # Past the checks, the payload without a worker fails.
    with pytest.raises((ValueError, RuntimeError), match=error):
        stage(source, payload, tmp_path / "package", editable=checkout == "other local changes")


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_a_prebuilt_rocm_payload_stages_from_anywhere(tmp_path, monkeypatch):
    """A payload away from its build tree carries every license, stb's included, under its own name."""
    import json

    for tool in ("gcc", "patchelf", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    root = Path(__file__).resolve().parents[1]
    rocm = runpy.run_path(str(root / "packaging/rocm.py"))
    source = tmp_path / "executorch"
    files = {
        "CMakePresets.json": "{}\n", "LICENSE": "ExecuTorch license\n",
        "examples/llm_server/python/server.py": "READY = True\n",
        # The four lines stage rewrites to inject its serving factories.
        "examples/models/muse-glimmer/serving/serve_batching.py": (
            "def build_app_from_args(args):\n    def chats():\n        if args:\n            if args:\n"
            "                yield legacy.MuseGlimmerServingChat(\n                    args)\n"
            "    template = ChatTemplate(\n        args)\n    return launch(\n                _worker_command(args),\n    )\n"),
        **{f"{relative}/LICENSE": f"{relative} license\n" for relative in rocm["LICENSE_ROOTS"]},
    }
    for name, text in files.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(text)
    subprocess.run(["git", "-C", str(source), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], check=True)
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    payload = tmp_path / "payload"
    payload.mkdir()
    (tmp_path / "main.c").write_text("int main(void) { return 0; }\n")
    (tmp_path / "module.c").write_text("int answer(void) { return 42; }\n")
    subprocess.run(["gcc", str(tmp_path / "main.c"), "-o", str(payload / "muse_glimmer_batching_worker")], check=True)
    for name in ("libggml-cpu-x64.so", "libggml-cpu-haswell.so", "libggml-hip.so"):
        subprocess.run(["gcc", "-shared", "-fPIC", str(tmp_path / "module.c"), "-o", str(payload / name)], check=True)
    for name in rocm["PAYLOAD_LICENSES"]:
        (payload / "licenses" / name).mkdir(parents=True)
        (payload / "licenses" / name / "LICENSE").write_text(f"{name} license\n")
    (payload / "payload.json").write_text(json.dumps({
        "repository": "https://example.invalid/executorch.git", "revision": revision, "rocm_version": "10.0",
        "gpu_targets": "gfx942", "ggml_backend_dl": True}))
    # A differently named STB directory configured for builds neither replaces nor relabels stb's notice.
    (tmp_path / "stb-headers").mkdir()
    (tmp_path / "stb-headers" / "LICENSE").write_text("unrelated\n")
    monkeypatch.setenv("MUSE_INFERENCE_STB_INCLUDE_DIR", str(tmp_path / "stb-headers"))
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_BACKEND", "rocm")
    monkeypatch.setenv("MUSE_INFERENCE_EXECUTORCH_SOURCE", str(source))
    stage = runpy.run_path(str(root / "packaging/stage.py"))["stage"]
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.setitem(stage.__globals__, "PACKAGE", package)
    stage(source, payload)
    native = package / "_native"
    assert {"muse_glimmer_batching_worker", "libggml-cpu-x64.so", "libggml-cpu-haswell.so", "libggml-hip.so"} <= {
        path.name for path in native.iterdir()}
    notices = (native / "THIRD_PARTY_NOTICES").read_text()
    assert "--- stb/LICENSE ---\n\nstb license\n" in notices and "unrelated" not in notices
    runpy.run_path(str(root / "packaging/check_wheel.py"))["check_notices"](notices, {"backend": "rocm"})
    assert json.loads((package / "_vendor/provenance.json").read_text())["revision"] == revision
    # An empty license file stages no notice.
    (payload / "licenses/zlib/LICENSE").write_text(" \n")
    with pytest.raises(ValueError, match="Empty native dependency license: .*licenses/zlib/LICENSE"):
        stage(source, payload)


def test_linux_backend_must_be_known(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    build = runpy.run_path(str(root / "packaging/build_native.py"))
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_BACKEND", "hip")
    with pytest.raises(RuntimeError, match="must be cuda, rocm or intel"):
        build["main"]()


def test_cuda_video_is_enabled_only_with_the_ffmpeg_decoder(tmp_path):
    root = Path(__file__).resolve().parents[1]
    ffmpeg = runpy.run_path(str(root / "packaging/ffmpeg.py"))
    decoder = tmp_path / "examples/models/muse-glimmer/runtime/engine/muse_glimmer_video_ffmpeg.cpp"
    assert not ffmpeg["supports_mp4"](tmp_path)
    decoder.parent.mkdir(parents=True)
    decoder.touch()
    assert ffmpeg["supports_mp4"](tmp_path)
    options = ffmpeg["cmake_options"](tmp_path / "ffmpeg")
    assert "-DMUSE_GLIMMER_USE_FFMPEG=ON" in options
    assert options[-4:] == [
        f"-DFFMPEG_{name}_LIBRARY:FILEPATH={tmp_path}/ffmpeg/lib/lib{name}.so"
        for name in ("avformat", "avcodec", "swscale", "avutil")
    ]


def test_cuda_video_wheel_must_link_ffmpeg_and_include_its_source_notice(tmp_path):
    root = Path(__file__).resolve().parents[1]
    ffmpeg = runpy.run_path(str(root / "packaging/ffmpeg.py"))
    check = runpy.run_path(str(root / "packaging/check_wheel.py"))["check_cuda_ffmpeg"]
    worker = tmp_path / "muse_glimmer_batching_worker"
    provenance = {"backend": "cuda", "ffmpeg_version": ffmpeg["VERSION"]}
    libs = ["libavformat.so.62", "libavcodec-aaaa1234.so.62", "libswscale.so.9", "libavutil.so.60"]
    linux = {"needed": lambda _: libs}
    with pytest.raises(ValueError, match="corresponding FFmpeg source archive"):
        check(worker, provenance, ffmpeg["URL"], linux)
    (tmp_path / ffmpeg["ARCHIVE"]).write_bytes(b"source")
    check(worker, provenance, ffmpeg["URL"], linux)
    with pytest.raises(ValueError, match="third-party notices"):
        check(worker, provenance, "", linux)
    libs.pop()
    with pytest.raises(ValueError, match="does not link libavutil"):
        check(worker, provenance, ffmpeg["URL"], linux)


@pytest.mark.parametrize(("backend", "system", "suffix"), [
    ("intel", "Linux", "+intel"), ("rocm", "Linux", "+rocm10.0"), ("cuda", "Linux", ""), (None, "Linux", ""),
    # Only Linux builds read the backend variable; a Mac build stays the Metal wheel.
    ("rocm", "Darwin", ""),
])
def test_linux_build_labels_its_version(tmp_path, monkeypatch, backend, system, suffix):
    pytest.importorskip("setuptools")
    root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key != "MUSE_INFERENCE_NATIVE_BACKEND"}
    if backend:
        env["MUSE_INFERENCE_NATIVE_BACKEND"] = backend
    script = (f"import platform, runpy, sys; platform.system = lambda: {system!r}; "
              "sys.argv = ['setup.py', '-q', 'egg_info', '--egg-base', sys.argv[1]]; "
              "runpy.run_path('setup.py', run_name='__main__')")
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=root, env=env, check=True, capture_output=True)
    info = Parser().parsestr(next(tmp_path.glob("*.egg-info/PKG-INFO")).read_text())
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    assert info["Version"] == version + suffix
    # All backend wheels link to the same public source tag.
    assert f"Source, https://github.com/meta-models/muse-inference/tree/v{version}" in info.get_all("Project-URL")


BASE_VERSION = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]["version"]


@pytest.mark.parametrize(("installed", "expected"), [
    (f"{BASE_VERSION}+rocm10.0", f"{BASE_VERSION}+rocm10.0"), (BASE_VERSION, BASE_VERSION),
    ("9.9", BASE_VERSION), (None, BASE_VERSION),
])
def test_version_includes_the_installed_local_label(monkeypatch, installed, expected):
    import importlib
    import importlib.metadata

    import muse_inference

    def version(name):
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(importlib.metadata, "version", version)
    try:
        assert importlib.reload(muse_inference).__version__ == expected
    finally:
        monkeypatch.undo()
        importlib.reload(muse_inference)


@pytest.mark.parametrize("backend", ["rocm", "intel", "cuda"])
def test_the_install_check_covers_what_the_installation_serves(tmp_path, monkeypatch, backend):
    # Native workers refuse the catalog's CUDA exports, so their checks must not try them.
    if importlib.util.find_spec("muse_inference._vendor") is None:
        pytest.skip("Unstaged source checkout: the install check parses options with the staged launcher")
    from muse_inference import download, glimmer, resources

    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "packaging/check_wheel.py"))["INSTALLED_MODELS_CHECK"]
    for module in (download, glimmer, resources):
        monkeypatch.setattr(module, "installed_backend", lambda: backend)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    from muse_inference.catalog import load_catalog

    native = tmp_path / "native"
    native.mkdir()
    catalog = load_catalog()
    profiles = [model.serving for model in catalog.models.values()]
    profiles += [source for model in catalog.models.values() for sources in model.variants.values() for source in sources.values()]
    for name in {profile.worker for profile in profiles if profile.worker}:
        (native / name).write_bytes(b"")
        (native / name).chmod(0o755)
    monkeypatch.setattr(glimmer, "native_dir", lambda: native)
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(check, scope)
    assert scope["tokenizers"] and scope["workers"]


def test_the_install_check_reads_each_exports_model_not_its_neighbours(tmp_path, monkeypatch):
    # A .pte with a DFlash draft beside it is a CUDA export, which the ROCm worker cannot check.
    if importlib.util.find_spec("muse_inference._vendor") is None:
        pytest.skip("Unstaged source checkout: the install check parses options with the staged launcher")
    from muse_inference import catalog, download, glimmer, resources

    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "packaging/check_wheel.py"))["INSTALLED_MODELS_CHECK"]
    for module in (download, glimmer, resources):
        monkeypatch.setattr(module, "installed_backend", lambda: "rocm")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    loaded = catalog.load_catalog()
    name = loaded.resolve("glimmer")
    drafted = catalog.ModelSource(repo_id="owner/repo", revision="abc123", directory="drafted",
                                  files=["target.pte", "dflash.ptn"], worker="cuda_only_worker")
    loaded.models[name].variants["drafted"] = {"linux-x86_64": drafted}
    monkeypatch.setattr(catalog, "load_catalog", lambda: loaded)
    native = tmp_path / "native"
    native.mkdir()
    for worker in ("muse_glimmer_batching_worker", "cuda_only_worker"):
        (native / worker).write_bytes(b"")
        (native / worker).chmod(0o755)
    monkeypatch.setattr(glimmer, "native_dir", lambda: native)
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(check, scope)
    assert scope["workers"] and "cuda_only_worker" not in scope["workers"]


@pytest.mark.parametrize("mode", ["wheel", "editable"])
def test_installed_package_uses_its_own_shared_resources(tmp_path, mode):
    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "project"
    project.mkdir()
    for name in [
        "setup.py",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "MANIFEST.in",
        "default_config.toml",
        "models.yaml",
    ]:
        shutil.copy2(root / name, project / name)
    shutil.copytree(
        root / "python",
        project / "python",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "_native", "_vendor"),
    )
    shutil.copytree(root / "tokenizers", project / "tokenizers")
    shared = project / "default_config.toml"
    shared.write_text(shared.read_text().replace("port = 8000", "port = 8082"))
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

    def run(arguments, cwd=tmp_path):
        result = subprocess.run(arguments, cwd=cwd, env=environment, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    command = "bdist_wheel" if mode == "wheel" else "editable_wheel"
    arguments = [sys.executable, "setup.py", command, "--dist-dir", str(tmp_path / "dist")]
    if mode == "wheel":
        removed = project / "python/src/muse_inference/removed_module.py"
        removed.write_text("OLD = True\n")
        run(arguments, cwd=project)
        # Rebuilding a checkout that previously built muse-glimmer leaves a sibling package.
        build_lib = next((project / "build").glob("lib*/muse_inference")).parent
        legacy = build_lib / "muse_glimmer"
        legacy.mkdir()
        (legacy / "__init__.py").write_text("OLD = True\n")
        removed.unlink()
    run(arguments, cwd=project)

    # An existing editable installation must not satisfy imports for the test wheel.
    installed = tmp_path / "venv"
    venv.EnvBuilder(with_pip=True).create(installed)
    python = installed / "bin/python"
    wheel = next((tmp_path / "dist").glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        assert not any(name.endswith("/removed_module.py") for name in archive.namelist())
        assert not any("muse_glimmer" in Path(name).parts for name in archive.namelist())
        metadata_name = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = Parser().parsestr(archive.read(metadata_name).decode())
        description = metadata.get_payload()
        repository = "https://github.com/meta-models/muse-inference"
        assert description.startswith("# muse-inference\n")
        assert metadata["Version"].partition("+")[0] == BASE_VERSION
        assert f"{repository}/blob/v{BASE_VERSION}/docs/rocm.md#building-from-source" in description
        if platform.system() == "Linux":
            assert wheel.name.endswith("-py3-none-linux_x86_64.whl")
        else:
            assert wheel.name.endswith("-py3-none-macosx_26_0_arm64.whl")
            tag = wheel.stem.rsplit("-", 1)[1]
            assert tag in set(mac_platforms((26, 2), "arm64"))
            assert tag in set(mac_platforms((27, 0), "arm64"))
            assert tag not in set(mac_platforms((15, 0), "arm64"))
        source_url = f"{repository}/tree/v{BASE_VERSION}"
        assert f"Repository, {repository}" in metadata.get_all("Project-URL")
        assert f"Source, {source_url}" in metadata.get_all("Project-URL")
        assert f"/blob/v{BASE_VERSION}/default_config.toml" in description
    run([str(python), "-I", "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)])
    if mode == "wheel":
        shutil.rmtree(project)
        expected_root, expected_port = installed, "8082"
    else:
        shared.write_text(shared.read_text().replace("port = 8082", "port = 9091"))
        expected_root, expected_port = project, "9091"

    run(
        [
            str(python),
            "-I",
            "-c",
            """
import sys
from pathlib import Path
# Reuse dependencies without processing the parent environment's editable .pth files.
sys.path.extend(sys.argv[4:])
from muse_inference.config import load_settings
from muse_inference.resources import resource_path
import muse_inference
for extension in ('pi.mjs', 'omp.mjs', 'opencode/index.js'):
    assert (Path(muse_inference.__file__).parent / extension).read_bytes() == (Path(sys.argv[3]) / 'python/src/muse_inference' / extension).read_bytes()
assert resource_path('default_config.toml').resolve().is_relative_to(Path(sys.argv[1]))
assert load_settings({}).port == int(sys.argv[2])
assert resource_path('models.yaml').resolve().is_relative_to(Path(sys.argv[1]))
assert resource_path('models.yaml').read_bytes() == (Path(sys.argv[3]) / 'models.yaml').read_bytes()
for version in ('glimmer_1_0', 'glimmer_1_5'):
    directory = 'tokenizers/' + version
    bundled = resource_path(directory)
    assert bundled.resolve().is_relative_to(Path(sys.argv[1]))
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'README.md'):
        assert (bundled / name).read_bytes() == (Path(sys.argv[3]) / directory / name).read_bytes()
""",
            str(expected_root),
            expected_port,
            str(root),
            sysconfig.get_path("purelib"),
            sysconfig.get_path("platlib"),
        ]
    )


@pytest.mark.parametrize("failure", ["import", "license"])
def test_failed_staging_preserves_installed_runtime(tmp_path, monkeypatch, failure):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    stage = runpy.run_path(str(root / "packaging/stage.py"))["stage"]
    package = tmp_path / "package"
    for name in ("_vendor", "_native"):
        (package / name).mkdir(parents=True)
        (package / name / "previous").write_bytes(b"working install")
    monkeypatch.setitem(stage.__globals__, "PACKAGE", package)
    source = tmp_path / "source"
    sources = source / "examples/llm_server/python"
    sources.mkdir(parents=True)
    (sources / "server.py").write_text(
        "import executorch.unbundled_dependency\n" if failure == "import" else "READY = True\n"
    )
    (source / "LICENSE").write_text("fixture license\n")
    worker = tmp_path / "build/examples/models/worker"
    worker.mkdir(parents=True)
    for name in ("muse_glimmer_batching_worker", "mlx.metallib"):
        (worker / name).write_bytes(b"new artifact")
    monkeypatch.setattr(
        runpy,
        "run_path",
        lambda _: {
            "source_metadata": lambda: {"revision": "a" * 40},
            "validate_checkout": lambda *args, **kwargs: None,
            "MLX_SUBMODULES": [],
        },
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **kwargs: "arm64\n" if args[0] == "lipo" else "worker:\n",
    )
    message = (
        "Unpackaged upstream dependency"
        if failure == "import"
        else "Missing native dependency license"
    )
    with pytest.raises(ValueError, match=message):
        stage(source, worker)
    for name in ("_vendor", "_native"):
        assert (package / name / "previous").read_bytes() == b"working install"
        assert len(list((package / name).iterdir())) == 1
    assert sorted(path.name for path in package.iterdir()) == ["_native", "_vendor"]


def test_missing_metal_toolchain_fails_before_native_build(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    check_metal = runpy.run_path(str(root / "packaging/build_native.py"))["check_metal"]
    calls = []

    def missing_toolchain(argv, **kwargs):
        calls.append(argv)
        # Xcode 26+ resolves `xcrun --find metal` but cannot run it without the component.
        return subprocess.CompletedProcess(
            argv,
            72,
            "",
            "error: error: cannot execute tool 'metal' due to missing Metal Toolchain; "
            "use: xcodebuild -downloadComponent MetalToolchain\n",
        )

    monkeypatch.setattr(subprocess, "run", missing_toolchain)
    with pytest.raises(RuntimeError, match="sudo xcodebuild -license accept") as error:
        check_metal()
    assert "missing Metal Toolchain" in str(error.value)
    assert calls == [["xcrun", "-sdk", "macosx", "metal", "--version"]]


@pytest.mark.parametrize(("host", "sdk", "error"), [
    ("26.1", "27.0", "build host"),
    ("27.0", "26.1", "SDK"),
    ("26.2", "26.2", None),
    ("27.2", "27.0", None),
])
def test_source_build_requires_supported_host_and_sdk(monkeypatch, host, sdk, error):
    import platform

    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/build_native.py"))["check_macos"]
    monkeypatch.setattr(platform, "mac_ver", lambda: (host, (), ""))
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: sdk + "\n")
    if error:
        with pytest.raises(RuntimeError, match=f"macOS 26.2.*{error}"):
            check("26.2")
    else:
        check("26.2")


def test_the_install_check_script_has_no_unused_or_shadowed_names():
    # The script is a string, so the repository's own lint never sees it.
    ruff = shutil.which("ruff")
    if ruff is None:
        pytest.skip("ruff (a dev dependency) lints the embedded script")
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/check_wheel.py"))["INSTALL_CHECK"]
    result = subprocess.run([ruff, "check", "--isolated", "--no-cache", "--select", "F", "--stdin-filename", "install_check.py", "-"],
                            input=script, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_install_check_ignores_a_local_catalog(tmp_path, monkeypatch):
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/check_wheel.py"))
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(tmp_path / "models.yaml"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    env = check["install_environment"](tmp_path / "venv", tmp_path)
    assert "MUSE_INFERENCE_CATALOG" not in env and "PYTHONPATH" not in env
    assert env["PATH"] == str(tmp_path / "venv/bin")


def test_the_package_description_links_resolve_outside_the_repository(tmp_path):
    pytest.importorskip("setuptools")
    root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key != "MUSE_INFERENCE_NATIVE_BACKEND"}
    script = ("import runpy, sys; sys.argv = ['setup.py', '-q', 'egg_info', '--egg-base', sys.argv[1]]; "
              "runpy.run_path('setup.py', run_name='__main__')")
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=root, env=env, check=True, capture_output=True)
    description = Parser().parsestr(next(tmp_path.glob("*.egg-info/PKG-INFO")).read_text()).get_payload()
    # Every Markdown link and image source is absolute or an in-page anchor, as PyPI shows the text alone.
    targets = re.findall(r"\]\(([^)\s]+)\)", description) + re.findall(r'src="([^"]+)"', description)
    assert targets and not [t for t in targets if not t.startswith(("https://", "http://", "#"))]
