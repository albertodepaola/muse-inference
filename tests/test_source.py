# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real Git submodule initialization and clean source distributions."""

import importlib.util
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
import tomllib
from email.parser import Parser
from pathlib import Path

import pytest


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def commit(path):
    git(path, "add", ".")
    git(
        path,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )
    return git(path, "rev-parse", "HEAD")


@pytest.fixture
def acquisition(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "muse_source", Path(__file__).resolve().parents[1] / "packaging/source.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "package"
    root.mkdir()
    git(root, "init", "-q")
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q")
    (origin / "CMakePresets.json").write_text("{}\n")
    (origin / ".gitignore").write_text("*.pte\nbuild/\n")
    pin = commit(origin)
    (origin / "later.txt").write_text("not part of the pinned revision\n")
    commit(origin)
    git(root, "submodule", "add", str(origin), module.SUBMODULE)
    git(root / module.SUBMODULE, "checkout", "-q", "--detach", pin)
    git(root, "add", module.SUBMODULE)
    git(root, "submodule", "deinit", "-f", "--", module.SUBMODULE)
    return module, origin, pin


def test_initializes_pinned_submodule_and_reuses_without_fetch(acquisition):
    module, origin, pin = acquisition
    assert module.source_metadata() == {"repository": str(origin), "revision": pin}
    source = module.source_checkout()
    assert source == module.ROOT / module.SUBMODULE
    assert (source / ".git").is_file()
    assert git(source, "rev-parse", "HEAD") == pin
    assert not (source / "later.txt").exists()
    origin.rename(origin.with_name("unavailable"))
    assert module.source_checkout() == source
    assert not git(source, "status", "--porcelain")


def test_missing_gitlink_is_rejected(acquisition):
    module, _, _ = acquisition
    git(module.ROOT, "update-index", "--force-remove", module.SUBMODULE)
    with pytest.raises(RuntimeError, match="gitlink"):
        module.source_checkout()


def test_unresolved_gitlink_is_rejected(acquisition):
    module, _, pin = acquisition
    git(module.ROOT, "update-index", "--force-remove", module.SUBMODULE)
    subprocess.run(
        ["git", "-C", str(module.ROOT), "update-index", "--index-info"],
        input=f"160000 {pin} 1\t{module.SUBMODULE}\n",
        text=True,
        check=True,
    )
    with pytest.raises(RuntimeError, match="resolved submodule gitlink"):
        module.source_checkout()


def test_existing_files_are_preserved(acquisition):
    module, _, _ = acquisition
    source = module.ROOT / module.SUBMODULE
    source.mkdir(parents=True, exist_ok=True)
    (source / "notes.txt").write_text("keep me")
    with pytest.raises(RuntimeError, match="preserved"):
        module.source_checkout()
    assert (source / "notes.txt").read_text() == "keep me"


def test_dirty_checkout_is_preserved(acquisition):
    module, _, _ = acquisition
    source = module.source_checkout()
    (source / "CMakePresets.json").write_text('{"local": true}\n')
    with pytest.raises(RuntimeError, match="must be clean"):
        module.source_checkout()
    assert (source / "CMakePresets.json").read_text() == '{"local": true}\n'


@pytest.mark.parametrize("editable", [False, True])
def test_wrong_revision_is_preserved(acquisition, editable):
    module, _, _ = acquisition
    source = module.source_checkout()
    (source / "local.txt").write_text("local work")
    local_revision = commit(source)
    with pytest.raises(RuntimeError, match="differs from the submodule pin"):
        module.source_checkout(editable=editable)
    assert git(source, "rev-parse", "HEAD") == local_revision


def test_editable_snapshot_includes_local_changes_and_excludes_builds(acquisition, tmp_path):
    module, _, pin = acquisition
    source = module.source_checkout(editable=True)
    assert module.local_source_hash(source) == ""
    (source / "CMakePresets.json").write_text('{"local": true}\n')
    hud = source / "examples/hud.py"
    hud.parent.mkdir()
    hud.write_text("LOCAL_HUD = True\n")
    fingerprint = module.local_source_hash(source)
    (source / "model.pte").write_bytes(b"ignored weights")
    (source / "build").mkdir()
    (source / "build/worker").write_bytes(b"ignored executable")
    assert module.source_checkout(editable=True) == source
    assert module.local_source_hash(source) == fingerprint
    snapshot = tmp_path / "snapshot"
    module.copy_sources(source, snapshot, editable=True)
    assert (snapshot / "CMakePresets.json").read_text() == '{"local": true}\n'
    assert (snapshot / "examples/hud.py").read_text() == hud.read_text()
    assert not (snapshot / "model.pte").exists()
    assert not (snapshot / "build").exists()
    assert not (snapshot / ".git").exists()
    git(source, "add", "examples/hud.py")
    assert module.local_source_hash(source) == fingerprint
    hud.write_text("LOCAL_HUD = False\n")
    assert module.local_source_hash(source) != fingerprint
    fingerprint = module.local_source_hash(source)
    hud.unlink()
    assert module.local_source_hash(source) != fingerprint
    assert git(source, "rev-parse", "HEAD") == pin
    with pytest.raises(RuntimeError, match="must be clean"):
        module.source_checkout()


def copy_project(destination):
    """The files of this project that build a source distribution."""
    root = Path(__file__).resolve().parents[1]
    for name in [
        "setup.py",
        "pyproject.toml",
        "MANIFEST.in",
        "README.md",
        "LICENSE",
        "default_config.toml",
        "models.yaml",
    ]:
        shutil.copy2(root / name, destination / name)
    for name in ["packaging", "build_backend", "python", "tokenizers"]:
        shutil.copytree(
            root / name,
            destination / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "_native", "_vendor"),
        )


@pytest.mark.parametrize("offline_cuda", [False, True])
def test_sdist_roundtrip_without_git(acquisition, tmp_path, offline_cuda):
    module, origin, pin = acquisition
    root = Path(__file__).resolve().parents[1]
    copy_project(module.ROOT)
    (module.source_checkout() / "model.pte").write_bytes(b"ignored weights")
    expected = {"repository": str(origin), "revision": pin}
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    project = module.ROOT
    stb = tmp_path / "stb"
    stb.mkdir()
    (stb / "stb_image.h").write_text("prepared header")
    for iteration in range(2):
        output = tmp_path / f"dist-{iteration}"
        result = subprocess.run(
            [sys.executable, "setup.py", "sdist", "--dist-dir", str(output),
             *(["--cuda-stb-dir", str(stb)] if offline_cuda else [])],
            cwd=project,
            env=environment,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        extracted = tmp_path / f"extracted-{iteration}"
        with tarfile.open(next(output.glob("*.tar.gz"))) as archive:
            archive.extractall(extracted, filter="data")
        project = next(extracted.iterdir())
        assert not (project / ".git").exists()
        assert not (project / module.SUBMODULE / ".git").exists()
        assert not (project / module.SUBMODULE / "model.pte").exists()
        assert (project / "models.yaml").read_bytes() == (root / "models.yaml").read_bytes()
        assert json.loads((project / "third-party/executorch-source.json").read_text()) == expected
        if offline_cuda:
            stb = project / "third-party/stb"
            assert (stb / "stb_image.h").read_text() == "prepared header"
        acquisition_from_archive = runpy.run_path(str(project / "packaging/source.py"))
        assert acquisition_from_archive["source_checkout"]() == project / module.SUBMODULE
    (project / "third-party/executorch-source.json").unlink()
    with pytest.raises(RuntimeError, match="pin is missing"):
        acquisition_from_archive["source_checkout"]()


def test_only_required_dependencies_are_initialized(acquisition, monkeypatch, tmp_path):
    module, origin, _ = acquisition
    monkeypatch.setattr(module, "MLX_SUBMODULES", ["deps/needed"])
    dependency = tmp_path / "dependency"
    dependency.mkdir()
    git(dependency, "init", "-q")
    (dependency / "file.txt").write_text("dependency")
    commit(dependency)
    for name in ["needed", "unused"]:
        git(origin, "submodule", "add", str(dependency), f"deps/{name}")
    pin = commit(origin)
    source = module.ROOT / module.SUBMODULE
    git(module.ROOT, "submodule", "update", "--init", "--", module.SUBMODULE)
    git(source, "fetch", "origin")
    git(source, "checkout", "-q", "--detach", pin)
    git(module.ROOT, "add", module.SUBMODULE)
    assert module.source_checkout() == source
    assert module.source_metadata()["revision"] == pin
    assert (source / "deps/needed/file.txt").read_text() == "dependency"
    assert not (source / "deps/unused/file.txt").exists()
    (source / "deps/needed/file.txt").write_text("local changes")
    with pytest.raises(RuntimeError, match="clean"):
        module.source_checkout()
    assert module.source_checkout(editable=True) == source
    fingerprint = module.local_source_hash(source)
    (source / "deps/needed/new.cpp").write_text("// new source\n")
    assert module.local_source_hash(source) != fingerprint
    snapshot = tmp_path / "snapshot"
    module.copy_sources(source, snapshot, editable=True)
    assert (snapshot / "deps/needed/file.txt").read_text() == "local changes"
    assert (snapshot / "deps/needed/new.cpp").read_text() == "// new source\n"


@pytest.mark.parametrize("backend", ["rocm", "intel", "cuda"])
def test_build_initializes_native_engine_sources_when_needed(acquisition, monkeypatch, tmp_path, backend):
    module, origin, _ = acquisition
    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(module, "CUDA_SUBMODULES", [])
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_BACKEND", backend)
    ggml = tmp_path / "ggml"
    ggml.mkdir()
    git(ggml, "init", "-q")
    (ggml / "CMakeLists.txt").write_text("project(ggml)\n")
    commit(ggml)
    git(origin, "submodule", "add", str(ggml), "backends/native/third-party/llama.cpp")
    pin = commit(origin)
    source = module.ROOT / module.SUBMODULE
    git(module.ROOT, "submodule", "update", "--init", "--", module.SUBMODULE)
    git(source, "fetch", "origin")
    git(source, "checkout", "-q", "--detach", pin)
    git(module.ROOT, "add", module.SUBMODULE)
    assert module.source_checkout() == source
    initialized = (source / "backends/native/third-party/llama.cpp/CMakeLists.txt").is_file()
    assert initialized is (backend in {"rocm", "intel"})


def test_editable_cache_key_tracks_staged_dependency_revisions(acquisition, monkeypatch, tmp_path):
    module, origin, _ = acquisition
    monkeypatch.setattr(module, "MLX_SUBMODULES", ["deps/ggml"])
    dependency = tmp_path / "ggml"
    dependency.mkdir()
    git(dependency, "init", "-q")
    (dependency / "kernel.cpp").write_text("base\n")
    commit(dependency)
    git(origin, "submodule", "add", str(dependency), "deps/ggml")
    pin = commit(origin)
    source = module.ROOT / module.SUBMODULE
    git(module.ROOT, "submodule", "update", "--init", "--", module.SUBMODULE)
    git(source, "fetch", "origin")
    git(source, "checkout", "-q", "--detach", pin)
    git(module.ROOT, "add", module.SUBMODULE)
    assert module.source_checkout() == source
    assert module.local_source_hash(source) == ""

    child = source / "deps/ggml"
    fingerprints = set()
    for version in ("upstream", "candidate"):
        (child / "kernel.cpp").write_text(version + "\n")
        commit(child)
        with pytest.raises(RuntimeError, match="pinned revisions"):
            module.source_checkout(editable=True)
        git(source, "add", "deps/ggml")
        assert module.source_checkout(editable=True) == source
        with pytest.raises(RuntimeError, match="clean"):
            module.source_checkout()
        fingerprints.add(module.local_source_hash(source))
    assert "" not in fingerprints
    assert len(fingerprints) == 2


def test_the_source_archive_carries_the_rocm_builds_native_engine_sources(acquisition, tmp_path):
    # A fresh checkout's sdist must build the ROCm wheel, whose CMake needs ggml's sources.
    module, origin, _ = acquisition
    ggml = tmp_path / "ggml"
    ggml.mkdir()
    git(ggml, "init", "-q")
    (ggml / "CMakeLists.txt").write_text("project(ggml)\n")
    commit(ggml)
    git(origin, "submodule", "add", str(ggml), "backends/native/third-party/llama.cpp")
    pin = commit(origin)
    source = module.ROOT / module.SUBMODULE
    git(module.ROOT, "submodule", "update", "--init", "--", module.SUBMODULE)
    git(source, "fetch", "origin")
    git(source, "checkout", "-q", "--detach", pin)
    git(module.ROOT, "add", module.SUBMODULE)
    git(module.ROOT, "submodule", "deinit", "-f", "--", module.SUBMODULE)
    copy_project(module.ROOT)
    output = tmp_path / "dist"
    environment = {key: value for key, value in os.environ.items() if key != "MUSE_INFERENCE_NATIVE_BACKEND"}
    result = subprocess.run([sys.executable, "setup.py", "sdist", "--dist-dir", str(output)], cwd=module.ROOT,
                            env=dict(environment, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    with tarfile.open(next(output.glob("*.tar.gz"))) as archive:
        names = {name.split("/", 1)[1] for name in archive.getnames() if "/" in name}
    assert f"{module.SUBMODULE}/backends/native/third-party/llama.cpp/CMakeLists.txt" in names


def test_offline_archive_rejects_changed_muse_sources_and_damaged_bytes(acquisition, tmp_path, monkeypatch):
    module, _, _ = acquisition
    root = module.ROOT
    package = Path(__file__).resolve().parents[1]
    (root / "packaging").mkdir()
    shutil.copy2(package / "packaging/source.py", root / "packaging/source.py")
    (root / "pyproject.toml").write_text('[project]\nversion = "1.0"\n')
    path = root / "setup.py"
    path.write_text("# source at preparation\n")
    commit(root)
    builder = runpy.run_path(str(package / "packaging/build_manylinux.py"))
    build = builder["build"]
    monkeypatch.setitem(build.__globals__, "ROOT", root)
    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    wheelhouse = root / "local-wheelhouse"
    source_id = builder["package_source_id"](root, wheelhouse)
    archive = builder["source_archive"](wheelhouse, source_id)
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"prepared source distribution")
    (archive.parent / "source.json").write_text(json.dumps(builder["archive_record"](archive, source_id)))
    (wheelhouse / "torch-fixture.whl").touch()
    output = tmp_path / "output"

    path.write_text("# changed without a version or ExecuTorch pin bump\n")
    with pytest.raises(RuntimeError, match="prepare-only"):
        build("unused", wheelhouse, output)
    path.write_text("# source at preparation\n")
    assert builder["package_source_id"](root, wheelhouse) == source_id
    extra = root / "packaging/new_module.py"
    extra.write_text("# new build input\n")
    with pytest.raises(RuntimeError, match="prepare-only"):
        build("unused", wheelhouse, output)
    extra.unlink()
    archive.write_bytes(b"substituted source archive")
    with pytest.raises(RuntimeError, match="checksum"):
        build("unused", wheelhouse, output)

    # A new commit with the same tree still identifies a different release.
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "next release candidate", "--allow-empty")
    with pytest.raises(RuntimeError, match="prepare-only"):
        build("unused", wheelhouse, output)


def linux_setup(project, environment, *arguments):
    """Run setup.py as on a Linux build host."""
    script = ("import platform, runpy, sys; platform.system = lambda: 'Linux'; "
              "sys.argv = ['setup.py', '-q', *sys.argv[1:]]; runpy.run_path('setup.py', run_name='__main__')")
    result = subprocess.run([sys.executable, "-c", script, *arguments], cwd=project,
                            env=dict(environment, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_build_environment_alone_decides_the_rocm_local_version(acquisition, tmp_path):
    # Setuptools saves egg_info's tag in an sdist's setup.cfg, where it would decide every wheel built from it.
    module, _, _ = acquisition
    copy_project(module.ROOT)
    version = tomllib.loads((module.ROOT / "pyproject.toml").read_text())["project"]["version"]
    plain = {key: value for key, value in os.environ.items() if key != "MUSE_INFERENCE_NATIVE_BACKEND"}
    rocm = dict(plain, MUSE_INFERENCE_NATIVE_BACKEND="rocm")
    output = tmp_path / "dist"
    linux_setup(module.ROOT, rocm, "sdist", "--dist-dir", str(output))
    archive_path = next(output.glob("*.tar.gz"))
    assert archive_path.name == f"muse_inference-{version}.tar.gz"
    with tarfile.open(archive_path) as archive:
        archive.extractall(tmp_path / "extracted", filter="data")
    project = next((tmp_path / "extracted").iterdir())
    for info in (project / "PKG-INFO", next(project.glob("**/*.egg-info/PKG-INFO"))):
        assert Parser().parsestr(info.read_text())["Version"] == version
    config = project / "setup.cfg"
    assert "+rocm" not in config.read_text()
    # Whatever tag a setup.cfg saved, the environment of the build from the archive decides.
    for saved in ("", "+rocm10.0"):
        config.write_text(f"[egg_info]\ntag_build = {saved}\ntag_date = 0\n")
        for environment, suffix in ((rocm, "+rocm10.0"), (plain, "")):
            base = tmp_path / f"egg-base-{len(saved)}-{len(suffix)}"
            base.mkdir()
            linux_setup(project, environment, "egg_info", "--egg-base", str(base))
            info = Parser().parsestr(next(base.glob("*.egg-info/PKG-INFO")).read_text())
            assert info["Version"] == version + suffix


PATCHED = "ExecuTorch with patches, based on https://github.com/pytorch/executorch"


@pytest.mark.parametrize(("url", "published"), [
    ("org-1234@github.com:someorg/executorch_fork.git", PATCHED),
    ("git@github.com:someorg/executorch.git", PATCHED),
    ("ssh://git@github.com/someorg/executorch.git", PATCHED),
    ("https://github.com/pytorch/executorch.git", "https://github.com/pytorch/executorch.git"),
    ("/local/checkout/executorch", "/local/checkout/executorch"),
])
def test_released_metadata_names_a_public_repository(acquisition, url, published):
    module, _, _ = acquisition
    assert module.published_repository(url) == published
    # The fork's address never reaches released metadata.
    assert "someorg" not in module.published_repository(url)


def test_an_ssh_submodule_url_is_recorded_as_the_public_project(acquisition):
    module, _, pin = acquisition
    git(module.ROOT, "config", "--file", ".gitmodules", f"submodule.{module.SUBMODULE}.url", "org-1234@github.com:someorg/executorch_fork.git")
    assert module.source_metadata() == {"repository": PATCHED, "revision": pin}
