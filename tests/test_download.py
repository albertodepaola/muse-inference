# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""CLI download behavior with mocked Hub calls; no model weights are transferred."""

import hashlib
import importlib
import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import httpx
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from muse_inference import catalog as model_catalog
from muse_inference import download, glimmer, runtime
from muse_inference.cli import main


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setattr(download.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(download.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(download.platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    state = tmp_path / "data" / "default-model"
    monkeypatch.setattr(download, "default_model_file", lambda: state)
    snapshot = tmp_path / "cache" / "snapshots" / ("a" * 40)
    monkeypatch.setattr(download, "snapshot_download", Mock(side_effect=LocalEntryNotFoundError("not cached")))
    # Nothing is cached file by file either, so no test reads the real Hub cache.
    monkeypatch.setattr(download, "try_to_load_from_cache", lambda *args, **kwargs: None)

    payloads = {}

    def fetch(repo_id, filename, revision, force_download=False):
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads.get(filename, b"downloaded"))
        return str(path)

    api = Mock()
    info = SimpleNamespace(sha="a" * 40, siblings=[])
    api.model_info.return_value = info
    monkeypatch.setattr(download, "HfApi", lambda: api)
    fetch = Mock(side_effect=fetch)
    monkeypatch.setattr(download, "hf_hub_download", fetch)
    return SimpleNamespace(state=state, snapshot=snapshot, api=api, info=info, fetch=fetch, payloads=payloads)


def files(hub, *names):
    hub.info.siblings = [SimpleNamespace(rfilename=name, size=100) for name in names]


@pytest.fixture
def publish_snapshot(hub, tmp_path):
    """Publish a tiny main revision; only an online snapshot fetch advances the cached ref."""
    repo_id = "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch"
    repo = tmp_path / "hub" / ("models--" + repo_id.replace("/", "--"))
    ref = repo / "refs/main"
    blob_ids = {}

    def publish(*names, commit="a" * 40, payloads=None):
        hub.snapshot = repo / "snapshots" / commit
        hub.info.sha = commit
        hub.info.siblings = []
        hub.payloads.clear()
        for name in names:
            data = hub.payloads[name] = (payloads or {}).get(name, f"{commit}:{name}".encode())
            digest = blob_ids[name] = hashlib.sha256(data).hexdigest()
            hub.info.siblings.append(SimpleNamespace(rfilename=name, size=len(data), lfs=SimpleNamespace(sha256=digest)))

    def snapshot(requested_repo, *, revision, local_files_only=False, allow_patterns=None, force_download=False):
        if local_files_only:
            if requested_repo != repo_id or revision != "main" or not ref.is_file():
                raise LocalEntryNotFoundError("not cached")
            return str(repo / "snapshots" / ref.read_text())
        assert (requested_repo, revision) == (repo_id, "main")
        for name in allow_patterns:
            if name not in hub.payloads:  # HF ignores unmatched patterns.
                continue
            path = hub.snapshot / name
            blob = repo / "blobs" / blob_ids[name]
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(hub.payloads[name])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
            path.symlink_to(os.path.relpath(blob, path.parent))
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(hub.snapshot.name)
        return str(hub.snapshot)

    download.snapshot_download.side_effect = snapshot
    hub.fetch.side_effect = AssertionError("main pulls must use the snapshot, not fetch individual files")
    return publish


def assert_snapshot_pull(hub, source, names, *, force=False):
    online = [c for c in download.snapshot_download.call_args_list if not c.kwargs.get("local_files_only")]
    assert online == [call(source.repo_id, revision="main", allow_patterns=names, force_download=force)]
    hub.api.model_info.assert_called_once_with(source.repo_id, revision=hub.snapshot.name, files_metadata=True)
    hub.fetch.assert_not_called()


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    path = tmp_path / "models.yaml"
    path.write_text("""
"2.0":
  default_variant: text-solo
  variants:
    text-solo:
      darwin-arm64:
        repo_id: owner/repo
        revision: v2
        directory: "."
    text-image:
      darwin-arm64:
        repo_id: owner/repo
        revision: v2
        directory: "./vision/"
""")
    monkeypatch.setattr(model_catalog, "resource_path", lambda name: path)


@pytest.mark.parametrize(
    ("variant", "dflash"),
    [
        (f"muse-glimmer-k-quant-{quant}-128K-text-{mode}-metal", mode != "solo")
        for quant in ("17G", "dynamic")
        for mode in ("dflash2", "dflash", "solo")
    ],
)
def test_pull_then_serve_uses_downloaded_model(hub, monkeypatch, capsys, variant, dflash):
    folder = variant
    filename = f"{folder}/{folder}.pte"
    files(hub, filename, "other/model.pte", "README.md", "tokenizer.json")
    assert main(["pull", "glimmer_1_0", "--variant", variant]) == 0
    output = capsys.readouterr().out
    assert f"Selected artifact: {folder}.pte" in output
    assert f"Location: {hub.snapshot / filename}" in output
    assert "Run muse-inference serve" in output
    assert "SocialLocalMobile" not in output
    model = hub.snapshot / filename
    assert download.default_model().path == model
    assert download.default_model().dflash is dflash
    hub.api.model_info.assert_called_once()
    assert hub.api.model_info.call_args.args == (
        "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE",
    )
    # Catalog entries must pin an immutable snapshot, not a moving branch.
    revision = hub.api.model_info.call_args.kwargs["revision"]
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
    hub.fetch.assert_called_once_with(
        "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE",
        filename,
        revision=hub.info.sha,
        force_download=False,
    )

    # A new invocation serves offline, without fetching metadata or downloading.
    hub.api.model_info.side_effect = AssertionError("serve must not contact the Hub")
    hub.fetch.side_effect = AssertionError("serve must not download")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    assert serve.call_args.args[0] == model
    assert serve.call_args.args[1].dflash is dflash


@pytest.mark.parametrize("quant,explicit", [("17G", False), ("17G", True), ("dynamic", True)])
def test_image_dflash2_metal_pull_and_offline_serve(hub, monkeypatch, capsys, quant, explicit, vision_pte):
    # Intentionally use the shipped catalog, not the synthetic 'vision' catalog.
    variant = f"muse-glimmer-k-quant-{quant}-128K-text-image-dflash2-metal"
    repo = "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE"
    source = download._model_source("1.0", variant)
    revision = source.revision
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
    assert source.files == [f"{variant}.pte", "pos_embed.bin"]
    names = [f"{variant}/{name}" for name in source.files]
    hub.payloads[names[0]] = vision_pte
    hub.info.sha = revision
    files(hub, *names, "other/export.pte", "other/pos_embed.bin", f"{variant}/provenance.json")

    pull = ["pull", "glimmer_1_0"]
    if explicit:
        pull.extend(["--variant", variant])
    assert main(pull) == 0
    hub.api.model_info.assert_called_once_with(repo, revision=revision, files_metadata=True)
    assert hub.fetch.call_args_list == [
        call(repo, name, revision=revision, force_download=False) for name in names
    ]
    model = hub.snapshot / names[0]
    assert download.default_model() == download.PulledModel(
        path=model, dflash=True, files=source.files, model_id="muse-glimmer-30B",
        tokenizer="tokenizers/glimmer_1_0", worker="muse_glimmer_batching_worker", tool_parser="atem",
        reasoning_efforts=["low", "medium", "high"],
    )

    hub.state.unlink()  # Fresh offline selection, not just the previous default.
    download.snapshot_download.side_effect = None
    download.snapshot_download.return_value = str(hub.snapshot)
    hub.api.model_info.side_effect = AssertionError("cached selection must be offline")
    hub.fetch.side_effect = AssertionError("must not re-download either file")
    assert main(pull) == 0
    download.snapshot_download.assert_called_with(repo, revision=revision, local_files_only=True)
    assert main(["pull", "glimmer_1_0", "--list"]) == 0
    listing = capsys.readouterr().out
    recommended = " [recommended]" if quant == "17G" else ""
    assert f"{variant}{recommended} [downloaded] [selected]" in listing
    assert "muse-glimmer-k-quant-17G-128K-text-image-dflash2-metal [recommended]" in listing

    # Metal's global fallback is already True. Set it False so ignoring the
    # catalog's saved decoding mode cannot accidentally pass this check.
    from muse_inference import config

    defaults = config.load_defaults() | {"dflash": False}
    monkeypatch.setattr(config, "load_defaults", lambda: defaults.copy())
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    chosen, settings = serve.call_args.args
    assert chosen == model and settings.dflash
    options = runtime.server_options(chosen, settings)
    assert "--dflash" in options
    assert options[options.index("--pos-embed-path") + 1] == str(model.with_name("pos_embed.bin"))

    model.with_name("pos_embed.bin").unlink()
    assert main(["pull", "glimmer_1_0", "--list"]) == 0
    assert f"{variant}{recommended} [incomplete]" in capsys.readouterr().out


@pytest.mark.parametrize("quant,mode", [
    ("17G", "131056-text-image-dflash2"),
    ("17G", "131056-text-dflash2"), ("dynamic", "131056-text-dflash2"),
    ("17G", "128K-text-solo"), ("dynamic", "128K-text-solo"),
])
def test_linux_1_0_pull_then_serve(hub, monkeypatch, capsys, quant, mode, vision_pte):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    image = mode == "131056-text-image-dflash2"
    dflash = mode.endswith("-dflash2")
    folder = f"muse-glimmer-k-quant-{quant}-{mode}-cuda"
    filenames = [f"{folder}/{folder}.pte", f"{folder}/aoti_cuda_blob.ptd"]
    if image:
        filenames.append(f"{folder}/pos_embed.bin")
        hub.payloads[filenames[0]] = vision_pte
    files(hub, *filenames)
    assert main(["pull", "--list", "1.0"]) == 0
    listing = capsys.readouterr().out
    assert "muse-glimmer-k-quant-17G-131056-text-image-dflash2-cuda [recommended]" in listing
    assert listing.count("[recommended]") == 1 and "-metal" not in listing
    args = ["pull", "glimmer_1_0"] if image else ["pull", "glimmer_1_0", "--variant", folder]
    assert main(args) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == filenames
    hub.api.model_info.assert_called_once_with(
        "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE",
        revision="e3435c6b16020247c7b49f40527392b3667851e8" if image else "59b51f6dac8f13920ef8fef494210dc1da2339bc",
        files_metadata=True,
    )
    model = hub.snapshot / filenames[0]
    selected = download.PulledModel(
        path=model, dflash=dflash, context=131056 if dflash else None, files=[name.split("/")[-1] for name in filenames],
        model_id="muse-glimmer-30B", tokenizer="tokenizers/glimmer_1_0", worker="muse_glimmer_batching_worker", tool_parser="atem",
        reasoning_efforts=["low", "medium", "high"],
    )
    assert download.default_model() == selected

    hub.state.unlink()
    download.snapshot_download.side_effect = None
    download.snapshot_download.return_value = str(hub.snapshot)
    hub.api.model_info.side_effect = AssertionError("offline pull must use the cached export")
    hub.fetch.side_effect = AssertionError("offline pull must not redownload model files")
    assert main(args) == 0
    assert download.default_model() == selected
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    chosen, settings = serve.call_args.args
    options = runtime.server_options(chosen, settings)
    assert chosen == model
    assert ("--dflash" in options) is dflash
    if dflash:
        assert options[options.index("--dflash-n-draft") + 1] == "15"
    assert options[options.index("--max-context") + 1] == ("131056" if dflash else "131072")
    assert options[options.index("--data-path") + 1] == str(model.with_name("aoti_cuda_blob.ptd"))
    assert ("--pos-embed-path" in options) is image
    if image:
        position_table = model.with_name("pos_embed.bin")
        assert options[options.index("--pos-embed-path") + 1] == str(position_table)
        position_table.unlink()
        assert main(["pull", "glimmer_1_0", "--list"]) == 0
        assert f"{folder} [recommended] [incomplete]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("system", "machine", "variant", "repo", "directory"),
    [
        ("Darwin", "arm64", None, "vision", "vision-metal"),
        ("Darwin", "arm64", "text-solo", "mac", "apple-metal"),
        ("Linux", "x86_64", None, "linux", "cpu"),
        ("Linux", "x86_64", "text-solo", "linux", "cpu"),
    ],
)
def test_model_catalog_selects_variant_and_platform_location(
    hub, monkeypatch, tmp_path, system, machine, variant, repo, directory
):
    catalog = tmp_path / "models.yaml"
    catalog.write_text("""
"2.0":
  backends:
    metal:
      platform: darwin-arm64
      default_variant: text-image
      variants:
        text-solo: {repo_id: owner/mac, revision: mac-v2, directory: apple-metal}
        text-image: {repo_id: owner/vision, revision: vision-v2, directory: vision-metal}
    cuda:
      platform: linux-x86_64
      default_variant: text-solo
      variants:
        text-solo: {repo_id: owner/linux, revision: linux-v2, directory: cpu}
""")
    monkeypatch.setattr(model_catalog, "resource_path", lambda name: catalog)
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)
    files(
        hub,
        "apple-metal/model.pte",
        "cpu/model.pte",
        "cpu/aoti_cuda_blob.ptd",
        "vision-metal/model.pte",
        "vision-metal/pos_embed.bin",
    )

    args = ["pull", "2.0"]
    if variant is not None:
        args.extend(["--variant", variant])
    assert main(args) == 0
    hub.api.model_info.assert_called_once_with(
        f"owner/{repo}", revision=f"{repo}-v2", files_metadata=True
    )
    assert download.default_model().path == hub.snapshot / directory / "model.pte"
    expected = [
        call(f"owner/{repo}", f"{directory}/model.pte", revision=hub.info.sha, force_download=False)
    ]
    if directory in {"cpu", "vision-metal"}:
        companion = "aoti_cuda_blob.ptd" if directory == "cpu" else "pos_embed.bin"
        expected.append(
            call(
                f"owner/{repo}", f"{directory}/{companion}",
                revision=hub.info.sha, force_download=False,
            )
        )
    assert hub.fetch.call_args_list == expected
    if system == "Linux" and variant is None:
        serve = Mock()
        monkeypatch.setattr(runtime, "serve", serve)
        hub.api.model_info.side_effect = AssertionError("serve must use the selected snapshot offline")
        assert main(["serve"]) == 0
        model, settings = serve.call_args.args
        assert model == hub.snapshot / "cpu/model.pte"
        assert settings.dflash is False
        options = runtime.server_options(model, settings)
        assert options[options.index("--backend") + 1] == "cuda"
        assert options[options.index("--data-path") + 1] == str(model.with_name("aoti_cuda_blob.ptd"))


@pytest.mark.parametrize(
    ("version", "system", "machine", "message"),
    [
        ("9.9", "Darwin", "arm64", "Unknown model '9.9'. Available models: glimmer_1_0"),
        ("1.0", "Darwin", "x86_64", "not supported on this platform (darwin-x86_64)"),
        ("1.0", "Linux", "aarch64", "not supported on this platform (linux-aarch64)"),
        ("1.0", "Windows", "AMD64", "not supported on this platform (windows-amd64)"),
    ],
)
def test_invalid_model_version_does_not_contact_hub_or_change_default(
    hub, monkeypatch, capsys, version, system, machine, message
):
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    assert main(["pull", version]) == 1
    assert message in capsys.readouterr().err
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize(
    "repo_id", ["owner/repo", "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE"]
)
@pytest.mark.parametrize("variant", [None, "text-solo"])
def test_repository_id_is_rejected_before_contacting_hub(hub, capsys, repo_id, variant):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    args = ["pull", repo_id]
    if variant is not None:
        args.extend(["--variant", variant])
    assert main(args) == 1
    error = capsys.readouterr().err
    assert f"Unknown model {repo_id!r}" in error
    assert "Available models: glimmer_1_0" in error
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("variant", ["missing", "unknown-folder"])
def test_invalid_model_version_variant_lists_folder_names_without_downloading(hub, capsys, variant):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    assert main(["pull", "glimmer_1_0", "--variant", variant]) == 1
    error = capsys.readouterr().err
    assert f"Unknown variant {variant!r}" in error
    assert "Available variants: " in error
    assert "muse-glimmer-k-quant-17G-128K-text-dflash-metal" in error
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("entrypoint", ["api", "cli"])
def test_pull_forces_selected_export_only_when_requested(hub, catalog, force, entrypoint):
    files(hub, "solo/model.pte", "vision/model.pte", "vision/pos_embed.bin", "other.bin")
    if entrypoint == "api":
        if force:
            model = download.pull("2.0", "text-image", force=True)
        else:
            model = download.pull("2.0", "text-image")
        assert model == hub.snapshot / "vision/model.pte"
    else:
        args = ["pull", "2.0", "--variant", "text-image"]
        if force:
            args.append("--force")
        assert main(args) == 0
    assert download.default_model().path == hub.snapshot / "vision/model.pte"
    assert hub.fetch.call_args_list == [
        call("owner/repo", "vision/model.pte", revision=hub.info.sha, force_download=force),
        call("owner/repo", "vision/pos_embed.bin", revision=hub.info.sha, force_download=force),
    ]


@pytest.mark.parametrize(("backend", "chosen"), [(None, "a.pte"), ("rocm", "a.ptn"), ("intel", "a.ptn")])
def test_an_export_directory_with_both_formats_gives_each_build_its_own(monkeypatch, backend, chosen):
    from muse_inference import resources

    monkeypatch.setattr(resources, "installed_backend", lambda: backend)
    files = {"a.pte": 1, "a.ptn": 2, "aoti_cuda_blob.ptd": 4}
    assert download._select_model(files, ".") == chosen


@pytest.mark.parametrize(
    ("names", "variant", "message"),
    [
        (["README.md"], None, "No .pte or .ptn files"),
        (["a/model.pte", "b/model.pte"], None, "No .pte or .ptn files"),
        (["model.pte"], "text-image", "No .pte or .ptn files"),
        (["a.pte", "b.pte"], None, "multiple .pte or .ptn files"),
        (["a.pte", "b.pte", "a.ptn", "b.ptn"], None, "multiple .pte or .ptn files"),
        (["vision/first.pte", "vision/second.pte"], "text-image", "multiple .pte or .ptn files"),
    ],
)
def test_invalid_selection_does_not_download_or_change_default(
    hub, catalog, names, variant, message
):
    files(hub, *names)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    with pytest.raises(ValueError, match=message):
        download.pull("2.0", variant)
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("failure_at", ["metadata", "model", "positions"])
@pytest.mark.parametrize("transport", ["httpx", "httpx2"])
def test_download_failure_preserves_previous_default(hub, catalog, failure_at, capsys, transport):
    if importlib.util.find_spec(transport) is None:
        pytest.skip(f"{transport} is not installed with this Hub version")
    files(hub, "model.pte", "pos_embed.bin")
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    error = importlib.import_module(transport).ConnectError("connection lost")
    if failure_at == "metadata":
        hub.api.model_info.side_effect = error
    elif failure_at == "model":
        hub.fetch.side_effect = error
    else:
        hub.fetch.side_effect = [str(hub.snapshot / "model.pte"), error]
    assert main(["pull", "2.0"]) == 1
    assert "connection lost" in capsys.readouterr().err
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("failure_at", ["model", "positions"])
def test_forced_download_reports_underlying_hub_error(hub, catalog, failure_at, capsys):
    files(hub, "model.pte", "pos_embed.bin")
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    error = ValueError("Force download failed due to the above error.")
    error.__cause__ = HfHubHTTPError(
        "403 Forbidden: access denied",
        response=httpx.Response(403, request=httpx.Request("HEAD", "https://example.com/model.pte")),
    )
    hub.fetch.side_effect = (
        error if failure_at == "model" else [str(hub.snapshot / "model.pte"), error]
    )

    assert main(["pull", "2.0", "--force"]) == 1
    message = capsys.readouterr().err
    assert "Could not download 2.0: 403 Forbidden: access denied" in message
    assert "above error" not in message
    assert hub.state.read_text() == "/previous/model.pte\n"
    assert list(hub.state.parent.iterdir()) == [hub.state]


def test_cancelled_pull_preserves_previous_default(hub, catalog):
    files(hub, "model.pte")
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    hub.fetch.side_effect = KeyboardInterrupt
    assert main(["pull", "2.0"]) == 130
    assert hub.state.read_text() == "/previous/model.pte\n"


def test_latest_pull_replaces_default(hub, catalog):
    files(hub, "first.pte")
    download.pull("2.0")
    files(hub, "vision/second.pte")
    selected = download.pull("2.0", "text-image")
    assert download.default_model().path == selected
    assert list(hub.state.parent.iterdir()) == [hub.state]


@pytest.mark.parametrize(("source", "kind"), [("cli", "file"), ("config", "directory")])
def test_explicit_model_overrides_pulled_default(hub, catalog, tmp_path, monkeypatch, source, kind):
    files(hub, "model.pte")
    downloaded = download.pull("2.0")
    hub.state.write_text(download.PulledModel(path=downloaded, dflash=False).model_dump_json())
    selected = tmp_path / "local.pte"
    selected.write_bytes(b"local")
    path = selected if kind == "file" else selected.parent
    args = ["serve"]
    if source == "cli":
        args.extend(["--model", str(path)])
    else:
        config = tmp_path / "config.toml"
        config.write_text(f'model = "{path}"\n')
        args.extend(["--config", str(config)])
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(args) == 0
    assert serve.call_args.args[0] == selected
    assert serve.call_args.args[1].dflash is True
    assert download.default_model().path == downloaded


def test_deleted_download_has_recovery_hint(hub, catalog, capsys):
    files(hub, "model.pte")
    download.pull("2.0").unlink()
    assert main(["serve"]) == 1
    error = capsys.readouterr().err
    assert "muse-inference pull --list" in error
    assert "--model /path/to/model.pte" in error


def test_snapshot_symlink_is_preserved_for_vision(hub, catalog, tmp_path):
    files(hub, "model.pte", "pos_embed.bin")
    hub.snapshot.mkdir(parents=True)
    blob = tmp_path / "blob"
    blob.write_bytes(b"model")
    model = hub.snapshot / "model.pte"
    model.symlink_to(blob)
    positions = hub.snapshot / "pos_embed.bin"
    positions.write_bytes(b"positions")
    hub.fetch.side_effect = [str(model), str(positions)]
    download.pull("2.0")
    assert download.default_model().path == model
    assert runtime.resolve_model(hub.snapshot) == model
    assert download.default_model().path.with_name("pos_embed.bin").is_file()


def test_download_size_includes_only_selected_export_and_companions(hub, catalog, capsys):
    hub.info.siblings = [
        SimpleNamespace(rfilename=name, size=size)
        for name, size in {
            "model.pte": 18_000_000_000,
            "vision/model.pte": 19_000_000_000,
            "vision/pos_embed.bin": 100_000_000,
            "tokenizer.json": 28_000_000,
        }.items()
    ]
    assert main(["pull", "2.0", "--variant", "text-image"]) == 0
    assert "Downloading ./vision/ (19.1 GB)" in capsys.readouterr().out
    assert hub.fetch.call_count == 2


@pytest.mark.parametrize("variant", ["text-solo", "text-image"])
def test_root_and_nested_catalog_paths(hub, catalog, variant):
    files(hub, "root.pte", "vision/model.pte")
    model = download.pull("2.0", variant)
    expected = "root.pte" if variant == "text-solo" else "vision/model.pte"
    assert model == hub.snapshot / expected
    hub.fetch.assert_called_once_with("owner/repo", expected, revision=hub.info.sha, force_download=False)


def test_missing_file_sizes_are_not_reported_as_zero(hub, catalog, capsys):
    hub.info.siblings = [
        SimpleNamespace(rfilename="model.pte", size=None),
        SimpleNamespace(rfilename="vision/model.pte", size=100),
    ]
    assert main(["pull", "2.0"]) == 0
    assert "Downloading . (size unknown)" in capsys.readouterr().out
    hub.fetch.assert_called_once_with("owner/repo", "model.pte", revision=hub.info.sha, force_download=False)


def test_empty_default_does_not_select_current_directory(hub, monkeypatch, capsys):
    hub.state.parent.mkdir()
    hub.state.write_text("\n")
    monkeypatch.chdir(hub.state.parent)
    (hub.state.parent / "unselected.pte").write_bytes(b"model")
    assert main(["serve"]) == 1
    assert "muse-inference pull" in capsys.readouterr().err


@pytest.mark.parametrize("override", [None, "cli", "config"])
def test_pulled_dflash_setting_and_explicit_overrides(hub, monkeypatch, tmp_path, override):
    source = download.ModelSource(repo_id="owner/repo", revision="v1", directory=".", dflash=True, context=8192)
    monkeypatch.setattr(download, "_model_source", lambda *args: source)
    files(hub, "model.pte")
    download.pull("1.0")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    args = ["serve"]
    if override == "cli":
        args.extend(["--no-dflash", "--context", "4096"])
    elif override == "config":
        config = tmp_path / "settings.toml"
        config.write_text("dflash = false\ncontext = 4096\n")
        args.extend(["--config", str(config)])
    assert main(args) == 0
    assert serve.call_args.args[1].dflash is (override is None)
    assert serve.call_args.args[1].context == (8192 if override is None else 4096)

    # Pulling a solo checkpoint must reset the mode saved by a previous pull.
    source.dflash = False
    source.context = None
    download.pull("1.0")
    assert main(["serve"]) == 0
    assert serve.call_args.args[1].dflash is False
    assert serve.call_args.args[1].context == 131072


@pytest.mark.parametrize("path_only", [True, False])
def test_legacy_default_keeps_glimmer_1_0_profile(hub, monkeypatch, path_only):
    model = hub.snapshot / "old.pte"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"old model")
    hub.state.parent.mkdir()
    saved = str(model) if path_only else download.PulledModel(path=model).model_dump_json(exclude_none=True)
    hub.state.write_text(saved + "\n")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    assert serve.call_args.args[0] == model
    settings = serve.call_args.args[1]
    assert settings.dflash is False
    assert settings.model_id == "muse-glimmer-30B"
    assert settings.tokenizer == "tokenizers/glimmer_1_0"
    assert settings.reasoning_efforts == ["low", "medium", "high"]


@pytest.mark.parametrize("args", [
    [], ["--force"], ["--variant", "text-solo"],
    ["--list", "--remove"], ["--list", "--force"], ["--remove", "--force"],
    ["--list", "--variant", "text-solo"],
    ["--r"], ["--remove", "--variant", "text-solo"],
])
def test_invalid_pull_options_do_not_download_or_remove(hub, args):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    with pytest.raises(SystemExit) as error:
        main(["pull", *args])
    assert error.value.code == 2
    assert hub.state.read_text() == "/previous/model.pte\n"
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()


@pytest.mark.parametrize("args", [["--help"], ["pull", "--help"], ["serve", "--help"]])
def test_help_is_offline_and_leaves_default_unchanged(hub, capsys, args):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 0
    output = capsys.readouterr().out
    if args[0] == "pull":
        assert all(option in output for option in ("--force", "--list", "--remove", "--variant"))
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("version", [None, "2.0", "missing"])
def test_list_is_offline_and_can_filter_model_version(hub, tmp_path, monkeypatch, capsys, version):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text('''
"2.0":
  default_variant: text
  variants:
    text:
      darwin-arm64: {repo_id: owner/repo, revision: v2, directory: text}
    cuda-only:
      linux-x86_64: {repo_id: owner/repo, revision: v2, directory: cuda}
"3.0":
  default_variant: vision
  variants:
    vision:
      darwin-arm64: {repo_id: owner/repo, revision: v3, directory: vision}
''')
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    assert main(["pull", "--list", *([version] if version else [])]) == (1 if version == "missing" else 0)
    output = capsys.readouterr()
    if version == "missing":
        assert "Unknown model" in output.err
        assert not output.out
    else:
        assert "text [recommended]" in output.out
        assert "cuda-only" not in output.out
        assert ("vision [recommended]" in output.out) is (version is None)
        assert output.out.startswith("SELECTED MODEL\n")
        assert "Artifact: model.pte [missing]" in output.out
        assert "Location: /previous/model.pte" in output.out
        assert output.out.index("Location:") < output.out.index("Available models")
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


def test_list_on_unsupported_platform(hub, catalog, monkeypatch, capsys):
    monkeypatch.setattr(download.platform, "system", lambda: "Windows")
    assert main(["pull", "--list"]) == 0
    output = capsys.readouterr().out
    assert "No models available for this platform" in output
    assert "text-solo" not in output
    assert "Artifact: none" in output
    assert not hub.state.exists()
    hub.api.model_info.assert_not_called()


@pytest.mark.parametrize("args", [["--list"], ["2.0"]])
def test_invalid_catalog_reports_error_without_traceback(hub, tmp_path, monkeypatch, capsys, args):
    catalog = tmp_path / "bad.yaml"
    catalog.write_text("invalid: [")
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    assert main(["pull", *args]) == 1
    assert "Invalid model catalog" in capsys.readouterr().err
    hub.api.model_info.assert_not_called()


@pytest.mark.parametrize(("version", "directory"), [("1.1", "base"), ("1.1-small", "small")])
def test_model_versions_are_exact_catalog_identifiers(hub, tmp_path, monkeypatch, capsys, version, directory):
    catalog = tmp_path / "models.yaml"
    catalog.write_text('''
"1.1":
  default_variant: text
  variants:
    text:
      darwin-arm64: {repo_id: owner/base, revision: v1, directory: base}
"1.1-small":
  default_variant: text
  variants:
    text:
      darwin-arm64: {repo_id: owner/small, revision: v1, directory: small}
''')
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    files(hub, "base/model.pte", "small/model.pte")
    assert main(["pull", version]) == 0
    hub.api.model_info.assert_called_once_with(f"owner/{directory}", revision="v1", files_metadata=True)
    assert download.default_model().path == hub.snapshot / directory / "model.pte"
    capsys.readouterr()
    assert main(["pull", version, "--list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.strip() for line in lines if line.startswith("  ") and not line.startswith("    ")] == [version]


@pytest.fixture
def cached_export(tmp_path, monkeypatch):
    # Real Hub cache layout, using only tiny files under pytest's temporary directory.
    repo = tmp_path / "cache" / "models--owner--repo"
    snapshot = repo / "snapshots" / ("a" * 40)
    state = tmp_path / "default-model"
    monkeypatch.setattr(download, "default_model_file", lambda: state)

    def add(name, blob_name, revision=snapshot.name, symlink=True):
        path = repo / "snapshots" / revision / name
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = repo / "blobs" / blob_name if symlink else path
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(blob_name.encode())
        if symlink:
            path.symlink_to(blob)
        return path, blob

    return SimpleNamespace(repo=repo, snapshot=snapshot, state=state, add=add)


@pytest.mark.parametrize("symlink", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("companion", ["pos_embed.bin", "aoti_cuda_blob.ptd"])
def test_remove_deletes_export_but_preserves_other_variants_and_shared_blobs(cached_export, legacy, symlink, companion, capsys):
    cache = cached_export
    model, model_blob = cache.add("vision/model.pte", "model", symlink=symlink)
    positions, positions_blob = cache.add(f"vision/{companion}", "positions", symlink=symlink)
    other, other_blob = cache.add("solo/model.pte", "other")
    readme, _ = cache.add("vision/README.md", "readme")
    if symlink:
        shared, _ = cache.add(f"vision/{companion}", "positions", revision="b" * 40)
    cache.state.write_text(str(model) if legacy else download.PulledModel(path=model).model_dump_json())

    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: model.pte" in capsys.readouterr().out
    assert not cache.state.exists()
    assert not model.exists() and not model.is_symlink()
    assert not positions.exists() and not positions.is_symlink()
    assert not model_blob.exists()
    assert other.read_bytes() == other_blob.read_bytes() == b"other"
    assert readme.read_bytes() == b"readme"
    if symlink:
        assert shared.read_bytes() == positions_blob.read_bytes() == b"positions"
    else:
        assert not positions_blob.exists()


def test_remove_does_not_delete_local_model_outside_cache(cached_export, tmp_path, capsys):
    model = tmp_path / "local.pte"
    model.write_bytes(b"local weights")
    cached_export.state.write_text(str(model))
    assert main(["pull", "--remove"]) == 1
    assert "not in a Hugging Face model cache" in capsys.readouterr().err
    assert model.read_bytes() == b"local weights"
    assert cached_export.state.read_text() == str(model)


def test_remove_rejects_cache_link_to_external_file(cached_export, tmp_path, capsys):
    cache = cached_export
    model, _ = cache.add("model.pte", "model")
    outside = tmp_path / "outside.pte"
    outside.write_bytes(b"unrelated weights")
    model.unlink()
    model.symlink_to(outside)
    cache.state.write_text(str(model))
    assert main(["pull", "--remove"]) == 1
    assert "outside its blob directory" in capsys.readouterr().err
    assert outside.read_bytes() == b"unrelated weights"
    assert model.is_symlink() and cache.state.exists()


def test_remove_failure_keeps_default(cached_export, monkeypatch, capsys):
    from huggingface_hub import DeleteCacheStrategy

    model, _ = cached_export.add("model.pte", "model")
    cached_export.state.write_text(str(model))
    monkeypatch.setattr(DeleteCacheStrategy, "execute", Mock(side_effect=PermissionError("denied")))
    assert main(["pull", "--remove"]) == 1
    assert "denied" in capsys.readouterr().err
    assert model.exists() and cached_export.state.read_text() == str(model)


def test_remove_without_default_has_nothing_to_do(hub, capsys):
    assert main(["pull", "--remove"]) == 0
    assert "Nothing to remove" in capsys.readouterr().out
    assert not hub.state.exists()
    hub.api.model_info.assert_not_called()


def test_remove_clears_stale_selection_when_cache_was_deleted(cached_export):
    cache = cached_export
    cache.state.write_text(str(cache.snapshot / "missing.pte"))
    assert main(["pull", "--remove"]) == 0
    assert not cache.state.exists()


def test_remove_preserves_a_new_default_selected_during_deletion(cached_export, monkeypatch):
    from huggingface_hub import DeleteCacheStrategy

    cache = cached_export
    model, _ = cache.add("model.pte", "model")
    other, _ = cache.add("other/model.pte", "other")
    cache.state.write_text(str(model))
    execute = DeleteCacheStrategy.execute

    def select_another_model(strategy):
        cache.state.write_text(str(other))
        execute(strategy)

    monkeypatch.setattr(DeleteCacheStrategy, "execute", select_another_model)
    assert main(["pull", "--remove"]) == 0
    assert not model.exists()
    assert other.exists() and download.default_model().path == other


@pytest.fixture
def local_models(cached_export, monkeypatch):
    cache = cached_export
    catalog = cache.state.with_name("models.yaml")
    catalog.write_text(f'''
"1.1-small":
  default_variant: solo
  variants:
    solo:
      darwin-arm64:
        repo_id: owner/repo
        revision: {'a' * 40}
        directory: solo
        files: [model.pte]
    vision:
      darwin-arm64:
        repo_id: owner/repo
        revision: {'a' * 40}
        directory: vision
        files: [model.pte, pos_embed.bin]
''')
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    monkeypatch.setattr(download.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(download.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(download.platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    cache.solo, cache.solo_blob = cache.add("solo/model.pte", "solo")
    cache.vision, _ = cache.add("vision/model.pte", "vision")
    cache.positions, _ = cache.add("vision/pos_embed.bin", "positions")
    cache.local = Mock(return_value=str(cache.snapshot))
    monkeypatch.setattr(download, "snapshot_download", cache.local)
    cache.api = Mock()
    cache.api.model_info.side_effect = httpx.ConnectError("offline")
    monkeypatch.setattr(download, "HfApi", lambda: cache.api)
    cache.fetch = Mock(side_effect=AssertionError("must not download cached files"))
    monkeypatch.setattr(download, "hf_hub_download", cache.fetch)
    return cache


def test_switch_list_and_targeted_remove_work_offline(local_models, capsys):
    cache = local_models
    assert main(["pull", "1.1-small"]) == 0
    assert download.default_model().path == cache.solo
    assert main(["pull", "1.1-small", "--variant", "vision"]) == 0
    assert download.default_model().path == cache.vision
    capsys.readouterr()
    assert main(["pull", "--list"]) == 0
    output = capsys.readouterr().out
    assert "solo [recommended] [downloaded]" in output
    assert "vision [downloaded] [selected]" in output
    assert str(cache.solo) in output and str(cache.vision) in output
    assert main(["pull", "1.1-small", "--variant", "solo", "--remove"]) == 0
    assert not cache.solo.exists() and not cache.solo_blob.exists()
    assert download.default_model().path == cache.vision
    assert cache.vision.exists() and cache.positions.exists()
    assert main(["pull", "--remove"]) == 0
    assert not cache.vision.exists() and not cache.positions.exists()
    assert download.default_model() is None
    cache.api.model_info.assert_not_called()
    cache.fetch.assert_not_called()
    assert all(call.kwargs["local_files_only"] for call in cache.local.call_args_list)


@pytest.mark.parametrize("force", [False, True])
def test_incomplete_or_forced_download_needs_network_and_preserves_selection(local_models, capsys, force):
    cache = local_models
    assert main(["pull", "1.1-small"]) == 0
    if not force:
        cache.positions.unlink()
        assert main(["pull", "--list"]) == 0
        assert "vision [incomplete]" in capsys.readouterr().out
    args = ["pull", "1.1-small", "--variant", "vision"] + (["--force"] if force else [])
    assert main(args) == 1
    assert "offline" in capsys.readouterr().err
    assert download.default_model().path == cache.solo
    cache.api.model_info.assert_called_once()


def test_partial_removal_can_be_retried_without_leaking_payload(cached_export, monkeypatch, capsys):
    cache = cached_export
    model, blob = cache.add("model.pte", "weights")
    cache.state.write_text(str(model))
    original = os.remove

    def denied(path, *args, **kwargs):
        if path == blob:
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "remove", denied)
        assert main(["pull", "--remove"]) == 1
    assert "retry removal" in capsys.readouterr().err
    assert blob.exists() and model.is_symlink() and cache.state.exists()
    assert main(["pull", "--remove"]) == 0
    assert not blob.exists() and not model.is_symlink() and not cache.state.exists()


def test_removal_handles_aliases_without_deleting_shared_data(cached_export, tmp_path):
    cache = cached_export
    model, blob = cache.add("model.pte", "weights")
    other, _ = cache.add("other/model.pte", "weights")
    alias = tmp_path / "cache-alias"
    alias.symlink_to(cache.repo.parent, target_is_directory=True)
    model.unlink()
    model.symlink_to(alias / cache.repo.name / "blobs" / blob.name)
    cache.state.write_text(str(alias / cache.repo.name / "snapshots" / cache.snapshot.name / "model.pte"))
    assert main(["pull", "--remove"]) == 0
    assert not model.is_symlink()
    assert other.read_bytes() == blob.read_bytes() == b"weights"


def test_remove_cleans_broken_snapshot_link(cached_export):
    model, blob = cached_export.add("model.pte", "weights")
    cached_export.state.write_text(str(model))
    blob.unlink()
    assert main(["pull", "--remove"]) == 0
    assert not model.is_symlink() and not cached_export.state.exists()


def test_corrupt_selection_can_be_listed_and_reset_without_deleting_models(local_models, capsys):
    cache = local_models
    cache.state.write_text("{broken")
    assert main(["pull", "--list"]) == 0
    output = capsys.readouterr().out
    assert "selection is invalid" in output
    assert "solo [recommended] [downloaded]" in output
    assert main(["pull", "--remove"]) == 0
    assert "No model files were removed" in capsys.readouterr().out
    assert cache.solo.exists() and cache.vision.exists() and not cache.state.exists()


def test_pull_follows_explicit_alias_target(local_models, capsys, monkeypatch):
    import yaml

    cache = local_models
    catalog = cache.state.with_name("models.yaml")
    variant = yaml.safe_load(catalog.read_text())["1.1-small"]
    releases = {"glimmer": "glimmer_1_0", "glimmer_1_0": variant}
    catalog.write_text(yaml.safe_dump(releases))
    assert main(["pull", "glimmer"]) == 0
    assert download.default_model().model_id == "glimmer_1_0"

    releases["glimmer_1_5"] = {
        **variant, "default_variant": "vision",
        "serving": {"tokenizer": "tokenizers/fixture", "tool_parser": "fixture", "worker": "fixture_worker"},
    }
    catalog.write_text(yaml.safe_dump(releases))
    assert main(["pull", "glimmer"]) == 0
    assert download.default_model().model_id == "glimmer_1_0"

    releases["glimmer"] = "glimmer_1_5"
    catalog.write_text(yaml.safe_dump(releases))
    assert download.default_model().path == cache.solo
    capsys.readouterr()
    assert main(["pull", "glimmer", "--list"]) == 0
    listing = capsys.readouterr().out
    assert "glimmer_1_5 (aliases: glimmer)" in listing and "glimmer_1_0" not in listing
    assert download.default_model().model_id == "glimmer_1_0"
    assert main(["pull", "glimmer"]) == 0
    selected = download.default_model()
    assert (selected.path, selected.model_id, selected.tokenizer, selected.tool_parser) == (
        cache.vision, "glimmer_1_5", "tokenizers/fixture", "fixture",
    )
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    options = runtime.server_options(*serve.call_args.args)
    assert options[options.index("--model-id") + 1] == "glimmer_1_5"
    assert options[options.index("--tool-parser") + 1] == "fixture"
    assert options[options.index("--hf-tokenizer") + 1].endswith("/tokenizers/fixture")
    assert options[options.index("--worker-bin") + 1].endswith("/_native/fixture_worker")
    assert main(["pull", "glimmer_1_0"]) == 0
    assert download.default_model().path == cache.solo
    assert main(["pull", "glimmer", "--remove"]) == 0
    assert cache.solo.exists() and not cache.vision.exists()
    assert download.default_model().model_id == "glimmer_1_0"
    cache.api.model_info.assert_not_called()
    cache.fetch.assert_not_called()


@pytest.mark.parametrize(("backend", "system", "machine"), [("metal", "Darwin", "arm64"), ("cuda", "Linux", "x86_64")])
def test_staged_glimmer_profile_survives_release_cutover(local_models, monkeypatch, capsys, backend, system, machine):
    import yaml
    from muse_inference.resources import resource_path

    cache = local_models
    path = cache.state.with_name("models.yaml")  # fixture copy only; use the actual packaged profiles
    data = yaml.safe_load(resource_path("models.yaml").read_text())
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)

    def export(folder):
        names = ["model.pte"]
        if backend == "cuda":
            names.append("aoti_cuda_blob.ptd")
            cache.add(f"{folder}/aoti_cuda_blob.ptd", f"weights-{folder}")
        return {backend: {"platform": f"{system.lower()}-{machine}", "default_variant": folder, "variants": {
            folder: {"repo_id": "owner/repo", "revision": cache.snapshot.name, "directory": folder, "files": names},
        }}}

    data["glimmer"] = "glimmer_1_0"
    data["glimmer_1_0"]["backends"] = export("solo")
    data["glimmer_1_5"]["backends"] = {}
    path.write_text(yaml.safe_dump(data))
    assert main(["pull", "glimmer"]) == 0
    saved = cache.state.read_bytes()
    cache.local.reset_mock()
    assert main(["pull", "1.5"]) == 1
    assert "No downloadable checkpoint exports" in capsys.readouterr().err
    assert cache.state.read_bytes() == saved
    cache.local.assert_not_called()
    assert main(["pull", "--list"]) == 0
    assert "glimmer_1_5" not in capsys.readouterr().out

    data["glimmer_1_5"]["backends"] = export("vision")
    data["glimmer"] = "glimmer_1_5"
    path.write_text(yaml.safe_dump(data))
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0  # Installing the new catalog alone must not change the selected tokenizer.
    assert serve.call_args.args[0] == cache.solo
    assert serve.call_args.args[1].tokenizer == "tokenizers/glimmer_1_0"
    assert main(["pull", "glimmer"]) == 0
    assert download.default_model().tokenizer == "tokenizers/glimmer_1_5"
    assert main(["serve"]) == 0
    chosen, settings = serve.call_args.args
    assert (chosen, settings.model_id) == (cache.vision, "glimmer_1_5")
    assert settings.reasoning_efforts == ["low", "medium", "high", "xhigh"]
    folder = resource_path("tokenizers/glimmer_1_5")
    options = runtime.server_options(chosen, settings)
    assert options[options.index("--tokenizer-path") + 1] == str(folder / "tokenizer.json")
    assert options[options.index("--hf-tokenizer") + 1] == str(folder)
    assert main(["pull", "1.0"]) == 0 and download.default_model().tokenizer == "tokenizers/glimmer_1_0"
    cache.api.model_info.assert_not_called()
    cache.fetch.assert_not_called()


def test_unknown_alias_target_reports_catalog_error(local_models, capsys):
    catalog = local_models.state.with_name("models.yaml")
    catalog.write_text(catalog.read_text() + "\nglimmer: missing_release\n")
    assert main(["pull", "glimmer"]) == 1
    assert "Model alias 'glimmer' points to unknown model 'missing_release'" in capsys.readouterr().err
    local_models.api.model_info.assert_not_called()


def test_variant_serving_overrides_inherit_release_defaults(local_models):
    import yaml

    catalog = local_models.state.with_name("models.yaml")
    releases = yaml.safe_load(catalog.read_text())
    model = releases["1.1-small"]
    model["serving"] = {
        "worker": "release_worker", "tokenizer": "release_tokenizer",
        "tool_parser": "atem", "reasoning_efforts": ["low"],
    }
    model["variants"]["solo"]["darwin-arm64"].update(
        model_id="solo-model", worker="solo_worker", tool_parser="none", reasoning_efforts=[],
    )
    catalog.write_text(yaml.safe_dump(releases))

    assert main(["pull", "1.1-small", "--variant", "solo"]) == 0
    selected = download.default_model()
    assert selected.model_id == "solo-model"
    assert selected.worker == "solo_worker"
    assert selected.tokenizer == "release_tokenizer"
    assert selected.tool_parser == "none"
    assert selected.reasoning_efforts == []
    assert "solo-model" in download.load_catalog().serving_ids()


@pytest.mark.parametrize("system,machine", [("Darwin", "arm64"), ("Linux", "x86_64")])
def test_glimmer_selects_1_5_and_keeps_1_0_available(hub, monkeypatch, capsys, system, machine):
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)
    monkeypatch.setattr(download, "cuda_sm", lambda: 90)
    pinned = download._model_source("glimmer_1_0")
    assert download._model_source("1.0") == pinned
    assert pinned.repo_id == "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE"
    current = download._model_source("glimmer")
    assert current == download._model_source("1.5") == download._model_source("glimmer_1_5")
    assert current.repo_id == "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch"
    assert main(["pull", "glimmer", "--list"]) == 0
    listing = capsys.readouterr().out
    assert "glimmer_1_5 (aliases: 1.5, glimmer)" in listing
    assert f"{current.directory} [recommended]" in listing


@pytest.mark.parametrize("sm,expected", [
    (None, "int4"), (80, "int4"), (89, "int4"), (100, "int4"), (119, "int4"),
    (120, "nvfp4"),
])
def test_cuda_glimmer_recommends_pulls_and_serves_the_device_variant(hub, publish_snapshot, monkeypatch, capsys, sm, expected):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
    probe = Mock(return_value=sm)
    monkeypatch.setattr(download, "cuda_sm", probe)
    variant = f"cuda-{expected}-text"
    assert main(["pull", "glimmer", "--list"]) == 0
    listing = capsys.readouterr().out
    assert listing.count("[recommended]") == 1 and f"{variant} [recommended]" in listing
    probe.assert_called_once_with()

    source = download._model_source("1.5")
    assert source.directory == variant
    assert download._model_source("glimmer", variant) == source
    assert download._model_source("glimmer", "cuda-int4-text").directory == "cuda-int4-text"
    assert source.files == ["model.pte", "aoti_cuda_blob.ptd"]
    names = [f"{variant}/{file}" for file in source.files]
    publish_snapshot(*names, f"{variant}/provenance/provenance.json")
    assert main(["pull", "glimmer"]) == 0
    assert_snapshot_pull(hub, source, names)
    probe.side_effect = AssertionError("offline serve must not probe the GPU")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    model, settings = serve.call_args.args
    assert model == hub.snapshot / names[0]
    assert settings.model_id == "glimmer_1_5" and settings.tokenizer == "tokenizers/glimmer_1_5"
    assert settings.dflash and settings.dflash_n_draft == 15
    assert settings.context == (876544 if expected == "nvfp4" else 1048560)
    options = runtime.server_options(model, settings)
    assert options[options.index("--data-path") + 1] == str(hub.snapshot / names[1])


@pytest.mark.parametrize("sm,options,variant,minimum", [
    (75, [], "cuda-int4-text", 80),
    (79, ["--variant", "cuda-int4-text"], "cuda-int4-text", 80),
    (75, ["--variant", "cuda-nvfp4-text"], "cuda-nvfp4-text", 120),
    (80, ["--variant", "cuda-nvfp4-text"], "cuda-nvfp4-text", 120),
    (119, ["--variant", "cuda-nvfp4-text", "--force"], "cuda-nvfp4-text", 120),
    (79, ["--variant", "cuda-int4-text-vision"], "cuda-int4-text-vision", 80),
    (119, ["--variant", "cuda-nvfp4-text-vision"], "cuda-nvfp4-text-vision", 120),
])
def test_cuda_minimum_sm_applies_to_pulls_and_listing(hub, monkeypatch, capsys, sm, options, variant, minimum):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
    probe = Mock(return_value=sm)
    monkeypatch.setattr(download, "cuda_sm", probe)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte")
    assert main(["pull", "glimmer", *options]) == 1
    error = capsys.readouterr().err
    assert f"{variant} does not support SM{sm} (minimum SM{minimum})" in error
    assert ("pull glimmer --variant cuda-int4-text" in error) is (sm >= 80)
    probe.assert_called_once_with()
    download.snapshot_download.assert_not_called()
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte"
    assert main(["pull", "glimmer", "--list"]) == 0
    listing = capsys.readouterr().out
    assert f"cuda-nvfp4-text [unsupported on SM{sm}]" in listing
    if sm < 80:
        assert f"cuda-int4-text [unsupported on SM{sm}]" in listing and "[recommended]" not in listing
    else:
        assert "cuda-int4-text [recommended]" in listing


def test_cuda_catalog_refuses_inverted_sm_bounds():
    with pytest.raises(ValueError, match="min_sm cannot exceed max_sm"):
        model_catalog.ModelSource(repo_id="owner/repo", revision="abc", directory="export", min_sm=121, max_sm=120)


@pytest.mark.parametrize("sm", [121, 130])
@pytest.mark.parametrize("name,options", [
    ("glimmer", []), ("1.5", ["--force"]), ("glimmer_1_5", ["--variant", "cuda-nvfp4-text"]),
    ("glimmer_1_5", ["--variant", "cuda-nvfp4-text-vision"]),
])
def test_cuda_refuses_unsupported_nvfp4_before_cache_or_hub(hub, monkeypatch, capsys, sm, name, options):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
    probe = Mock(return_value=sm)
    monkeypatch.setattr(download, "cuda_sm", probe)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte")
    assert main(["pull", name, *options]) == 1
    error = capsys.readouterr().err
    variant = options[1] if "--variant" in options else "cuda-nvfp4-text"
    assert f"{variant} does not support SM{sm}" in error
    assert f"muse-inference pull {name} --variant cuda-int4-text" in error
    probe.assert_called_once_with()
    download.snapshot_download.assert_not_called()
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte"


def test_sm121_listing_explicit_int4_and_nvfp4_removal(hub, publish_snapshot, monkeypatch, capsys):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
    monkeypatch.setattr(download, "cuda_sm", lambda: 121)
    assert main(["pull", "glimmer", "--list"]) == 0
    listing = capsys.readouterr().out
    assert "cuda-nvfp4-text [unsupported on SM121]" in listing
    assert "[recommended]" not in listing
    assert main(["pull", "glimmer", "--variant", "cuda-nvfp4-text", "--remove"]) == 0
    assert "Nothing to remove" in capsys.readouterr().out
    source = download._model_source("glimmer", "cuda-int4-text")
    publish_snapshot(*(f"{source.directory}/{name}" for name in source.files))
    assert main(["pull", "glimmer", "--variant", "cuda-int4-text"]) == 0
    assert download.default_model().path == hub.snapshot / "cuda-int4-text/model.pte"


@pytest.fixture
def cuda_cache(cached_export, monkeypatch):
    cache = cached_export
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
    monkeypatch.setattr(download, "cuda_sm", Mock(side_effect=AssertionError("removal must not probe CUDA")))
    monkeypatch.setattr(download, "snapshot_download", Mock(return_value=str(cache.snapshot)))

    def add(variant, *, select=False, complete=True):
        source = download._model_source("glimmer", variant, servable=False)
        paths = [cache.add(f"{variant}/{name}", f"{variant}-{name}")[0]
                 for name in (source.files if complete else source.files[:1])]
        if select:
            download._save_default(paths[0], source)
        return paths

    return add


@pytest.mark.parametrize("selected,other", [
    ("cuda-int4-text", "cuda-nvfp4-text"), ("cuda-nvfp4-text", "cuda-int4-text"),
])
def test_named_cuda_removal_follows_selection_without_a_device(cuda_cache, selected, other):
    removed = cuda_cache(selected, select=True)
    kept = cuda_cache(other)
    assert main(["pull", "glimmer", "--remove"]) == 0
    assert not any(p.exists() for p in removed)
    assert all(p.exists() for p in kept)
    assert download.default_model() is None


def test_named_cuda_removal_uses_only_complete_download(cuda_cache):
    partial = cuda_cache("cuda-int4-text", complete=False)
    complete = cuda_cache("cuda-nvfp4-text")
    assert main(["pull", "1.5", "--remove"]) == 0
    assert not any(p.exists() for p in complete)
    assert all(p.exists() for p in partial)


@pytest.mark.parametrize("snapshot_returned", [True, False])
def test_named_cuda_removal_keeps_the_other_download_when_selection_is_incomplete(
    cuda_cache, cached_export, capsys, monkeypatch, snapshot_returned,
):
    selected = cuda_cache("cuda-int4-text", select=True, complete=False)
    other = cuda_cache("cuda-nvfp4-text")
    if not snapshot_returned:
        download.snapshot_download.side_effect = LocalEntryNotFoundError("partial snapshot")
        cached = {str(p.relative_to(cached_export.snapshot)): str(p) for p in selected + other}
        monkeypatch.setattr(download, "try_to_load_from_cache", lambda repo, name, revision: cached.get(name))
    assert main(["pull", "glimmer", "--remove"]) == 0
    assert "Nothing to remove" in capsys.readouterr().out
    assert all(p.exists() for p in selected + other)
    assert download.default_model().path == selected[0]


@pytest.mark.parametrize("unrelated", [False, True])
def test_named_cuda_removal_requires_variant_when_ambiguous(cuda_cache, cached_export, capsys, unrelated):
    int4 = cuda_cache("cuda-int4-text")
    nvfp4 = cuda_cache("cuda-nvfp4-text")
    if unrelated:
        cached_export.state.write_text("/other/model.pte")
    previous = download.default_model()
    assert main(["pull", "glimmer_1_5", "--remove"]) == 1
    error = capsys.readouterr().err
    assert "--variant" in error and "cuda-int4-text" in error and "cuda-nvfp4-text" in error
    assert all(p.exists() for p in int4 + nvfp4)
    assert main(["pull", "glimmer", "--variant", "cuda-nvfp4-text", "--remove"]) == 0
    assert not any(p.exists() for p in nvfp4)
    assert all(p.exists() for p in int4)
    assert download.default_model() == previous


def test_cuda_sm_uses_driver_device_zero_and_tolerates_unavailable_cuda(monkeypatch):
    import ctypes

    driver = Mock()
    driver.cuInit.return_value = 0

    def get_device(device, ordinal):
        assert ordinal == 0
        device._obj.value = 3
        return 0

    def get_attribute(result, attribute, device):
        assert device.value == 3
        result._obj.value = {75: 12, 76: 1}[attribute]
        return 0

    driver.cuDeviceGet.side_effect = get_device
    driver.cuDeviceGetAttribute.side_effect = get_attribute
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=driver))
    assert download.cuda_sm() == 121
    driver.cuDeviceGetAttribute.side_effect = lambda *_: 1
    assert download.cuda_sm() is None
    driver.cuInit.return_value = 100
    assert download.cuda_sm() is None
    monkeypatch.setattr(ctypes, "CDLL", Mock(side_effect=OSError))
    assert download.cuda_sm() is None


def test_metal_glimmer_pulls_and_serves_the_1_5_snapshot(hub, publish_snapshot, monkeypatch):
    source = download._model_source("glimmer_1_5")
    assert source.repo_id == "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch"
    assert source.files == ["model.pte"]
    filename = "metal-int4-text/model.pte"
    publish_snapshot(filename, "metal-int4-text/provenance/provenance.json")
    assert main(["pull", "glimmer"]) == 0
    assert_snapshot_pull(hub, source, [filename])
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    model, settings = serve.call_args.args
    assert model == hub.snapshot / filename
    assert settings.model_id == "glimmer_1_5" and settings.dflash
    assert settings.tokenizer == "tokenizers/glimmer_1_5"
    assert settings.reasoning_efforts == ["low", "medium", "high", "xhigh"]


@pytest.mark.parametrize("variant,sm,context", [
    ("metal-int4-text-vision", None, None),
    ("cuda-int4-text-vision", 80, 1048560),
    ("cuda-int4-text-vision", 120, 1048560),
    ("cuda-nvfp4-text-vision", 120, 876544),
])
def test_1_5_vision_variant_pulls_sidecars_and_serves_offline(
    hub, publish_snapshot, monkeypatch, vision_pte, variant, sm, context,
):
    names = [f"{variant}/model.pte"]
    if sm is not None:
        monkeypatch.setattr(download.platform, "system", lambda: "Linux")
        monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
        monkeypatch.setattr(download, "cuda_sm", lambda: sm)
        names.append(f"{variant}/aoti_cuda_blob.ptd")
    names.append(f"{variant}/pos_embed.bin")
    source = download._model_source("glimmer_1_5", variant)
    assert source.repo_id == "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch"
    text_variant = variant.removesuffix("-vision")
    publish_snapshot(*names, f"{variant}/provenance/provenance.json", f"{text_variant}/model.pte",
                     payloads={names[0]: vision_pte})
    pull = ["pull", "glimmer_1_5", "--variant", variant]
    assert main(pull) == 0
    assert_snapshot_pull(hub, source, names)

    hub.api.model_info.side_effect = AssertionError("offline selection must not contact the Hub")
    assert main(pull) == 0
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    model, settings = serve.call_args.args
    assert model == hub.snapshot / names[0]
    assert settings.model_id == "glimmer_1_5" and settings.dflash
    options = runtime.server_options(model, settings)
    assert options[options.index("--pos-embed-path") + 1] == str(model.with_name("pos_embed.bin"))
    if sm is not None:
        assert settings.context == context and settings.dflash_n_draft == 15
        assert options[options.index("--data-path") + 1] == str(model.with_name("aoti_cuda_blob.ptd"))
    else:
        assert "--data-path" not in options
    assert_snapshot_pull(hub, source, names)


def test_main_cache_stays_offline_until_force_resolves_the_new_tip(hub, publish_snapshot):
    source = download._model_source("1.5")
    name = "metal-int4-text/model.pte"
    publish_snapshot(name)
    old_model = download.pull("1.5")
    publish_snapshot(name, commit="b" * 40)
    hub.state.unlink()  # A cache hit does not depend on a previous selection.
    download.snapshot_download.reset_mock()
    hub.api.model_info.reset_mock()

    assert download.pull("1.5") == old_model
    hub.api.model_info.assert_not_called()
    assert all(c.kwargs.get("local_files_only") for c in download.snapshot_download.call_args_list)
    assert main(["pull", "1.5", "--force"]) == 0
    assert_snapshot_pull(hub, source, [name], force=True)
    assert download.default_model().path == hub.snapshot / name != old_model


def test_verified_main_snapshot_with_plain_files_is_reusable_offline(hub, publish_snapshot):
    name = "metal-int4-text/model.pte"
    publish_snapshot(name)
    model = download.pull("glimmer")
    contents = model.read_bytes()
    model.unlink()
    model.write_bytes(contents)  # Hub caches need not support symlinks.
    hub.state.unlink()
    hub.api.model_info.side_effect = AssertionError("verified cache must not contact the Hub")
    assert download.pull("glimmer") == model
    assert download.default_model().sha256 == {"model.pte": hashlib.sha256(contents).hexdigest()}


@pytest.mark.parametrize("pinned", [False, True], ids=["directory-only", "catalog-digest"])
def test_main_keeps_file_downloads_for_discovered_or_explicitly_pinned_exports(hub, monkeypatch, pinned):
    name = "export/model.pte"
    hub.payloads[name] = b"pinned model"
    source = download.ModelSource(
        repo_id="meta-models/Muse-Glimmer-1.5-30B-ExecuTorch", revision="main", directory="export",
        files=["model.pte"] if pinned else None,
        sha256={"model.pte": hashlib.sha256(hub.payloads[name]).hexdigest()} if pinned else None,
    )
    monkeypatch.setattr(download, "_model_source", lambda *args: source)
    files(hub, name)  # No LFS record is needed for these legacy routes.
    assert download.pull("local") == hub.snapshot / name
    hub.api.model_info.assert_called_once_with(source.repo_id, revision="main", files_metadata=True)
    hub.fetch.assert_called_once_with(source.repo_id, name, revision=hub.info.sha, force_download=False)


@pytest.mark.parametrize("extra", ["pos_embed.bin", "second.pte"])
def test_main_rejects_an_export_that_no_longer_matches_the_catalog(hub, publish_snapshot, extra, capsys):
    # allow_patterns filters the snapshot, not the commit metadata: don't hide an unlisted companion or model.
    publish_snapshot("metal-int4-text/model.pte", f"metal-int4-text/{extra}")
    assert main(["pull", "1.5"]) == 1
    error = "files do not match export" if extra == "pos_embed.bin" else "multiple .pte or .ptn files"
    assert error in capsys.readouterr().err
    assert not hub.state.exists()
    # The Hub cached the model before we rejected its manifest. Its presence on disk isn't a verified pull.
    assert main(["pull", "1.5"]) == 1
    assert not hub.state.exists()


def test_remove_selected_export_uses_its_declared_companions(local_models):
    cache = local_models
    extra, _ = cache.add("vision/extra.ptd", "extra")
    catalog = cache.state.with_name("models.yaml")
    catalog.write_text(catalog.read_text().replace("model.pte, pos_embed.bin]", "model.pte, pos_embed.bin, extra.ptd]"))
    assert main(["pull", "1.1-small", "--variant", "vision"]) == 0
    assert main(["pull", "--remove"]) == 0
    assert not extra.exists() and not cache.positions.exists() and not cache.vision.exists()
    assert cache.solo.exists()


@pytest.fixture
def ptn_catalog(tmp_path, monkeypatch):
    path = tmp_path / "ptn-models.yaml"
    path.write_text("""
local:
  backends:
    cuda:
      platform: linux-x86_64
      default_variant: glimmer-cuda
      variants:
        glimmer-cuda: {repo_id: owner/pte, revision: abc123, directory: glimmer-cuda}
    native:
      platform: linux-x86_64
      default_variant: glimmer-native
      variants:
        glimmer-native: {repo_id: owner/ptn, revision: abc123, directory: glimmer-native, files: [glimmer-native.ptn]}
    metal:
      platform: darwin-arm64
      default_variant: glimmer-native
      variants:
        glimmer-native: {repo_id: owner/ptn, revision: abc123, directory: glimmer-native, files: [glimmer-native.ptn]}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    # These exports are .ptn: pull them as the ROCm build, whose worker runs the native engine.
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    return path


@pytest.mark.parametrize("linux", [False, True])
def test_pull_then_serve_ptn_export_from_catalog_override(hub, ptn_catalog, monkeypatch, capsys, linux):
    if linux:
        monkeypatch.setattr(download.platform, "system", lambda: "Linux")
        monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    filename = "glimmer-native/glimmer-native.ptn"
    files(hub, filename, "glimmer-cuda/glimmer-cuda.pte", "README.md")
    assert main(["pull", "local", "--variant", "glimmer-native"]) == 0
    assert "Selected artifact: glimmer-native.ptn" in capsys.readouterr().out
    hub.api.model_info.assert_called_once_with("owner/ptn", revision="abc123", files_metadata=True)
    hub.fetch.assert_called_once_with("owner/ptn", filename, revision=hub.info.sha, force_download=False)
    model = hub.snapshot / filename
    assert download.default_model().path == model
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    assert serve.call_args.args[0] == model


def test_a_ptn_export_ignores_pte_companions_beside_it(hub, ptn_catalog):
    # A CUDA blob or position table next to a .ptn belongs to a .pte export, not to this one.
    filename = "glimmer-native/glimmer-native.ptn"
    files(hub, filename, "glimmer-native/aoti_cuda_blob.ptd", "glimmer-native/pos_embed.bin")
    assert main(["pull", "local", "--variant", "glimmer-native"]) == 0
    hub.fetch.assert_called_once_with("owner/ptn", filename, revision=hub.info.sha, force_download=False)
    assert download.default_model().path == hub.snapshot / filename


@pytest.mark.parametrize(("backend", "default", "refused", "error"), [
    # The ROCm worker runs only the native engine: pull takes the .ptn group's default.
    ("rocm", "glimmer-native/glimmer-native.ptn", "glimmer-cuda",
     "This ROCm build serves .ptn exports, and 'local' variant 'glimmer-cuda' for linux-x86_64 is not one"),
    # The CUDA wheel keeps the .pte, and a .ptn is refused before anything downloads.
    ("cuda", "glimmer-cuda/glimmer-cuda.pte", "glimmer-native",
     "This installation cannot serve 'local' variant 'glimmer-native' for linux-x86_64: it is a .ptn export"),
    (None, "glimmer-cuda/glimmer-cuda.pte", "glimmer-native", "Install the +rocm10.0 wheel from GitHub Releases"),
])
def test_pull_takes_the_default_the_installation_can_serve(hub, ptn_catalog, monkeypatch, capsys, backend, default, refused, error):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: backend)
    files(hub, "glimmer-native/glimmer-native.ptn", "glimmer-cuda/glimmer-cuda.pte", "README.md")
    assert main(["pull", "local"]) == 0
    assert hub.fetch.call_args_list[0].args[1] == default
    hub.fetch.reset_mock()
    hub.api.model_info.reset_mock()
    assert main(["pull", "local", "--variant", refused]) == 1
    assert error in capsys.readouterr().err
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()


def test_no_servable_default_is_refused_before_download(hub, ptn_catalog, monkeypatch, capsys):
    # The Mac worker runs .pte exports; this catalog offers it only a .ptn.
    monkeypatch.setattr(download.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(download.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(download, "installed_backend", lambda: None)
    assert main(["pull", "local"]) == 1
    assert "it is a .ptn export, and this worker lacks ExecuTorch's native backend" in capsys.readouterr().err
    hub.api.model_info.assert_not_called()


@pytest.mark.parametrize(("backend", "labels"), [
    ("rocm", {"glimmer-native": "[recommended]", "glimmer-cuda": "[needs a .pte backend]"}),
    ("cuda", {"glimmer-cuda": "[recommended]", "glimmer-native": "[needs the native backend]"}),
])
def test_list_marks_what_this_installation_serves(hub, ptn_catalog, monkeypatch, capsys, backend, labels):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: backend)
    assert main(["pull", "--list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    for variant, label in labels.items():
        assert any(line.strip() == f"{variant} {label}" for line in lines), lines


@pytest.mark.parametrize(("backends", "error"), [
    ("""
    cuda: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.pte]}}}
    native: {platform: linux-x86_64, default_variant: b, variants: {b: {repo_id: o/r, revision: x, directory: b, files: [b.ptn]}}}
""", None),
    ("""
    one: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.ptn]}}}
    two: {platform: linux-x86_64, default_variant: b, variants: {b: {repo_id: o/r, revision: x, directory: b, files: [b.ptn]}}}
""", "Multiple native backends configured for linux-x86_64"),
    ("""
    cuda: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.pte]}, b: {repo_id: o/r, revision: x, directory: b, files: [b.ptn]}}}
""", "mixes .pte and .ptn exports"),
    ("""
    cuda: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.pte]}}}
    native: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.ptn]}}}
""", "Variant 'a' appears in two backends for linux-x86_64"),
    ("""
    native: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.ptn], sha256: {a.ptn: ABC}}}}
""", "sha256 must map declared export files"),
    ("""
    native: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.ptn, dflash.ptn], dflash: true, dflash_draft: dflash2.ptn}}}
""", "dflash_draft must be one of"),
    ("""
    native: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.ptn, dflash2.ptn], dflash_draft: dflash2.ptn}}}
""", "dflash_draft must be one of"),
    ("""
    native: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, dflash: true, dflash_draft: other.ptn}}}
""", "dflash_draft must be one of"),
    ("""
    native: {platform: linux-x86_64, default_variant: a, variants: {a: {repo_id: o/r, revision: x, directory: a, files: [a.ptn], sha256: {b.ptn: '""" + "0" * 64 + """'}}}}
""", "sha256 must map declared export files"),
])
def test_backend_groups_are_one_per_platform_and_engine(tmp_path, monkeypatch, backends, error):
    path = tmp_path / "models.yaml"
    path.write_text("local:\n  backends:" + backends)
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    if error:
        with pytest.raises(ValueError, match=error):
            model_catalog.load_catalog()
    else:
        model = model_catalog.load_catalog().models["local"]
        assert model.defaults_for("linux-x86_64") == ["a", "b"]
        assert model.default_for("linux-x86_64", {"native"}) == "b"


def test_only_official_1_5_exports_follow_main():
    floating = {
        "metal-int4-text", "metal-int4-text-vision", "cuda-int4-text", "cuda-int4-text-vision",
        "cuda-nvfp4-text", "cuda-nvfp4-text-vision", "native-int4",
    }
    for version, model in model_catalog.load_catalog().models.items():
        for variant, sources in model.variants.items():
            for source in sources.values():
                if version == "glimmer_1_5" and variant in floating:
                    assert source.revision == "main" and source.sha256 is None, source
                else:
                    assert len(source.revision) == 40 and all(c in "0123456789abcdef" for c in source.revision), source


def test_the_cuda_build_refuses_a_ptn_export_before_saving_it(hub, ptn_catalog, monkeypatch, capsys):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
    files(hub, "glimmer-native/glimmer-native.ptn", "glimmer-cuda/glimmer-cuda.pte")
    hub.state.parent.mkdir(parents=True, exist_ok=True)
    hub.state.write_text("/previous/model.pte\n")
    assert main(["pull", "local", "--variant", "glimmer-native"]) == 1
    assert "This installation cannot serve 'local' variant 'glimmer-native' for linux-x86_64: it is a .ptn export" in capsys.readouterr().err
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


def test_the_rocm_build_removes_a_cached_pte_export_by_name(local_models, monkeypatch):
    # The ROCm build cannot serve it, but can still delete it from the cache.
    cache = local_models
    assert main(["pull", "1.1-small", "--variant", "vision"]) == 0
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    assert main(["pull", "--remove", "1.1-small", "--variant", "vision"]) == 0
    assert not cache.vision.exists() and not cache.positions.exists()
    assert cache.solo.exists()


def test_the_rocm_build_checks_the_exports_model_not_its_neighbours(hub, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    path = tmp_path / "rocm-models.yaml"
    path.write_text("""
local:
  backends:
    cuda:
      platform: linux-x86_64
      default_variant: drafted
      variants:
        drafted: {repo_id: owner/repo, revision: abc123, directory: drafted, files: [target.pte, dflash.ptn]}
    native:
      platform: linux-x86_64
      default_variant: listed
      variants:
        listed: {repo_id: owner/repo, revision: abc123, directory: listed}
        # A group's engine comes from the variants that declare files; listed takes the native engine.
        pinned: {repo_id: owner/repo, revision: abc123, directory: listed, files: [glimmer.ptn]}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    files(hub, "listed/glimmer.ptn", "listed/dflash.ptn", "drafted/target.pte", "drafted/dflash.ptn")
    # A directory-only entry whose model is a .ptn is servable, though it lists no files.
    assert main(["pull", "local", "--variant", "listed"]) == 0
    assert "Selected artifact: glimmer.ptn" in capsys.readouterr().out
    # A .pte stays a .pte with a DFlash draft beside it.
    assert main(["pull", "local", "--variant", "drafted"]) == 1
    assert "'local' variant 'drafted' for linux-x86_64 is not one" in capsys.readouterr().err
    assert all(call.args[1].startswith("listed/") for call in hub.fetch.call_args_list)


def test_missing_catalog_override_is_reported(hub, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(tmp_path / "missing.yaml"))
    assert main(["pull", "local"]) == 1
    assert "MUSE_INFERENCE_CATALOG names a missing file" in capsys.readouterr().err
    hub.api.model_info.assert_not_called()


@pytest.mark.parametrize(("failure", "status", "expected", "absent"), [
    (RevisionNotFoundError, 404, "export 'glimmer-native' is not available: owner/ptn has no revision abc123", "hf auth login"),
    (RepositoryNotFoundError, 401, "If owner/ptn is private or gated, log in with `hf auth login`", "has no revision"),
    (GatedRepoError, 403, "owner/ptn is gated: request access on its Hugging Face page", "has no revision"),
])
def test_hub_lookup_failures_keep_the_hub_reason(hub, ptn_catalog, capsys, failure, status, expected, absent):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    hub.api.model_info.side_effect = failure(
        f"{status} Client Error: make sure you are authenticated",
        response=httpx.Response(status, request=httpx.Request("GET", "https://example.com/api/models/owner/ptn")),
    )
    assert main(["pull", "local", "--variant", "glimmer-native"]) == 1
    error = capsys.readouterr().err
    assert expected in error
    assert f"{status} Client Error: make sure you are authenticated" in error
    assert absent not in error
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


def test_remove_deletes_a_ptn_export(cached_export, capsys):
    model, blob = cached_export.add("native/model.ptn", "model")
    other, _ = cached_export.add("cuda/model.pte", "other")
    cached_export.state.write_text(download.PulledModel(path=model).model_dump_json())
    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: model.ptn" in capsys.readouterr().out
    assert not model.exists() and not model.is_symlink() and not blob.exists()
    assert other.read_bytes() == b"other"


@pytest.fixture
def dflash_catalog(tmp_path, monkeypatch):
    path = tmp_path / "dflash-models.yaml"
    path.write_text("""
local:
  backends:
    metal:
      platform: darwin-arm64
      default_variant: glimmer-dflash
      variants:
        glimmer-dflash: {repo_id: owner/ptn, revision: abc123, directory: glimmer-dflash, dflash: true, dflash_n_draft: 0, files: [glimmer.ptn, dflash.ptn]}
        glimmer-dflash2: {repo_id: owner/ptn, revision: abc123, directory: glimmer-dflash2, dflash: true, dflash_n_draft: 0}
        glimmer-solo: {repo_id: owner/ptn, revision: abc123, directory: glimmer-solo, files: [glimmer.ptn]}
        glimmer-plain: {repo_id: owner/ptn, revision: abc123, directory: glimmer-plain}
        glimmer-declared2: {repo_id: owner/ptn, revision: abc123, directory: glimmer-declared2, dflash: true, files: [glimmer.ptn, dflash2.ptn]}
        glimmer-pick2: {repo_id: owner/ptn, revision: abc123, directory: glimmer-pick2, dflash: true, dflash_draft: dflash2.ptn}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    return path


@pytest.mark.parametrize(("variant", "fetched"), [
    # A DFlash variant fetches the one draft serve uses, preferring DFlash over DFlash2.
    ("glimmer-dflash2", ["glimmer.ptn", "dflash.ptn"]),
    # A variant without DFlash fetches no draft.
    ("glimmer-plain", ["glimmer.ptn"]),
    # A declared list wins: drafts next to the export that it does not name are ignored.
    ("glimmer-solo", ["glimmer.ptn"]),
    ("glimmer-declared2", ["glimmer.ptn", "dflash2.ptn"]),
    # A variant that names its draft fetches that one, whatever else sits next to the export.
    ("glimmer-pick2", ["glimmer.ptn", "dflash2.ptn"]),
])
def test_pull_fetches_only_the_draft_serve_uses(hub, dflash_catalog, variant, fetched):
    files(hub, *(f"{variant}/{name}" for name in ("glimmer.ptn", "dflash.ptn", "dflash2.ptn")))
    assert main(["pull", "local", "--variant", variant]) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == [f"{variant}/{name}" for name in fetched]


def test_pull_fetches_the_dflash_draft_and_serves_with_it(hub, dflash_catalog, monkeypatch):
    files(hub, "glimmer-dflash/glimmer.ptn", "glimmer-dflash/dflash.ptn", "glimmer-solo/glimmer.ptn")
    assert main(["pull", "local"]) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == [
        "glimmer-dflash/glimmer.ptn",
        "glimmer-dflash/dflash.ptn",
    ]
    model = hub.snapshot / "glimmer-dflash/glimmer.ptn"
    selected = download.default_model()
    assert (selected.path, selected.dflash, selected.dflash_n_draft) == (model, True, 0)
    assert selected.files == ["glimmer.ptn", "dflash.ptn"]
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: True)
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    served, settings = serve.call_args.args[:2]
    assert served == model and settings.dflash and settings.dflash_n_draft == 0
    options = glimmer.server_options(served, settings)
    assert options[options.index("--dflash-draft") + 1] == str(model.with_name("dflash.ptn"))


def test_list_marks_only_the_variant_serve_uses_when_variants_share_a_model(hub, tmp_path, monkeypatch, capsys):
    path = tmp_path / "shared-models.yaml"
    path.write_text("""
local:
  backends:
    metal:
      platform: darwin-arm64
      default_variant: drafted
      variants:
        drafted: {repo_id: owner/ptn, revision: abc123, directory: shared, files: [glimmer.ptn, dflash.ptn], dflash: true, dflash_draft: dflash.ptn}
        drafted2: {repo_id: owner/ptn, revision: abc123, directory: shared, files: [glimmer.ptn, dflash2.ptn], dflash: true, dflash_draft: dflash2.ptn}
        plain: {repo_id: owner/ptn, revision: abc123, directory: shared, files: [glimmer.ptn]}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    files(hub, "shared/glimmer.ptn", "shared/dflash.ptn", "shared/dflash2.ptn")
    download.snapshot_download.side_effect = None
    download.snapshot_download.return_value = str(hub.snapshot)
    for variant in ("drafted", "drafted2", "plain", "drafted"):
        assert main(["pull", "local", "--variant", variant]) == 0
        capsys.readouterr()
        assert main(["pull", "--list"]) == 0
        lines = [line.split() for line in capsys.readouterr().out.splitlines()]
        assert [line[0] for line in lines if line and line[-1] == "[selected]"] == [variant], lines


def test_discovered_variant_selects_the_model_and_fetches_its_draft(hub, dflash_catalog):
    files(hub, "glimmer-dflash2/glimmer.ptn", "glimmer-dflash2/dflash2.ptn", "glimmer-dflash2/README.md")
    assert main(["pull", "local", "--variant", "glimmer-dflash2"]) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == [
        "glimmer-dflash2/glimmer.ptn",
        "glimmer-dflash2/dflash2.ptn",
    ]
    assert download.default_model().path == hub.snapshot / "glimmer-dflash2/glimmer.ptn"


def test_catalog_needs_a_model_besides_its_draft(hub, tmp_path, monkeypatch, capsys):
    path = tmp_path / "draft-only.yaml"
    path.write_text("""
local:
  default_variant: draft
  variants:
    draft:
      darwin-arm64: {repo_id: owner/ptn, revision: abc123, directory: d, files: [dflash.ptn]}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    assert main(["pull", "local"]) == 1
    assert "exactly one .pte or .ptn" in capsys.readouterr().err
    hub.api.model_info.assert_not_called()


def test_remove_deletes_the_draft_with_its_model(cached_export, capsys):
    model, blob = cached_export.add("native/model.ptn", "model")
    draft, draft_blob = cached_export.add("native/dflash.ptn", "draft")
    other, _ = cached_export.add("solo/model.ptn", "other")
    # Pull records the files it fetched; removal takes exactly those.
    selection = download.PulledModel(path=model, dflash=True, files=["model.ptn", "dflash.ptn"])
    cached_export.state.write_text(selection.model_dump_json())
    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: model.ptn" in capsys.readouterr().out
    for path in (model, blob, draft, draft_blob):
        assert not path.exists() and not path.is_symlink()
    assert other.read_bytes() == b"other"


@pytest.mark.parametrize("legacy", [True, False])
def test_remove_without_a_file_list_keeps_a_separately_cached_draft(cached_export, legacy, capsys):
    # A selection that names only its model removes a .pte's own sidecars, never a draft beside it.
    model, blob = cached_export.add("export/model.pte", "model")
    sidecar, sidecar_blob = cached_export.add("export/aoti_cuda_blob.ptd", "sidecar")
    draft, draft_blob = cached_export.add("export/dflash.ptn", "draft")
    cached_export.state.write_text(str(model) if legacy else download.PulledModel(path=model).model_dump_json())
    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: model.pte" in capsys.readouterr().out
    for path in (model, blob, sidecar, sidecar_blob):
        assert not path.exists() and not path.is_symlink()
    assert draft.read_bytes() == draft_blob.read_bytes() == b"draft"


@pytest.mark.parametrize("legacy", [True, False])
def test_remove_without_a_file_list_keeps_the_pte_sidecars_beside_a_ptn(cached_export, legacy, capsys):
    # A .ptn has no sidecars: removing one by its path alone leaves a .pte's files and a draft beside it.
    model, blob = cached_export.add("export/glimmer.ptn", "model")
    kept = [cached_export.add(f"export/{name}", name) for name in ("pos_embed.bin", "aoti_cuda_blob.ptd", "dflash.ptn")]
    cached_export.state.write_text(str(model) if legacy else download.PulledModel(path=model).model_dump_json())
    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: glimmer.ptn" in capsys.readouterr().out
    assert not model.exists() and not model.is_symlink() and not blob.exists()
    for path, payload in kept:
        assert path.read_bytes() == payload.read_bytes()


def test_pull_records_exactly_the_files_it_fetched(hub, dflash_catalog):
    # A variant without a file list discovers its files; the selection keeps only those fetched.
    files(hub, *(f"glimmer-dflash2/{name}" for name in ("glimmer.ptn", "dflash.ptn", "dflash2.ptn")))
    assert main(["pull", "local", "--variant", "glimmer-dflash2"]) == 0
    assert download.default_model().files == ["glimmer.ptn", "dflash.ptn"]


def test_serve_uses_the_draft_the_selection_fetched(hub, monkeypatch, tmp_path):
    model = hub.snapshot / "export/glimmer.ptn"
    model.parent.mkdir(parents=True)
    for name in ("glimmer.ptn", "dflash.ptn", "dflash2.ptn"):
        (model.parent / name).write_bytes(b"ptn")
    hub.state.parent.mkdir(parents=True)
    hub.state.write_text(download.PulledModel(path=model, dflash=True, files=["glimmer.ptn", "dflash2.ptn"]).model_dump_json())
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: True)
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    options = glimmer.server_options(*serve.call_args.args[:2])
    assert options[options.index("--dflash-draft") + 1] == str(model.with_name("dflash2.ptn"))
    # An explicit --dflash-draft still wins.
    explicit = tmp_path / "other.ptn"
    explicit.write_bytes(b"ptn")
    assert main(["serve", "--dflash-draft", str(explicit)]) == 0
    options = glimmer.server_options(*serve.call_args.args[:2])
    assert options[options.index("--dflash-draft") + 1] == str(explicit)


def pinned_catalog(tmp_path, monkeypatch, payload, repo="owner/ptn", backend="rocm"):
    """A local catalog whose one native variant pins pinned/pinned.ptn to the SHA-256 of payload."""
    import hashlib

    path = tmp_path / "pinned.yaml"
    path.write_text(f"""
local:
  backends:
    native:
      platform: linux-x86_64
      default_variant: pinned
      variants:
        pinned: {{repo_id: {repo}, revision: {"a" * 40}, directory: pinned, files: [pinned.ptn], sha256: {{pinned.ptn: {hashlib.sha256(payload).hexdigest()}}}}}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: backend)
    return hashlib.sha256(payload).hexdigest()


def test_a_mismatched_download_is_removed_and_downloaded_again(hub, tmp_path, monkeypatch, capsys):
    good = b"native export"
    digest = pinned_catalog(tmp_path, monkeypatch, good)
    hub.info.siblings = [SimpleNamespace(rfilename="pinned/pinned.ptn", size=len(good), lfs=SimpleNamespace(sha256=digest))]
    hub.payloads["pinned/pinned.ptn"] = b"corrupted in transit"
    assert main(["pull", "local"]) == 1
    err = capsys.readouterr().err
    assert "the copy was removed. Run pull again" in err and "--force" not in err
    assert not (hub.snapshot / "pinned/pinned.ptn").exists()
    # The snapshot is in the cache now, so a plain pull checks it before using it.
    download.snapshot_download.side_effect = None
    download.snapshot_download.return_value = str(hub.snapshot)
    hub.payloads["pinned/pinned.ptn"] = good
    assert main(["pull", "local"]) == 0
    assert hub.fetch.call_count == 2
    assert (hub.snapshot / "pinned/pinned.ptn").read_bytes() == good
    assert download.default_model().path == hub.snapshot / "pinned/pinned.ptn"


def test_a_cached_file_that_no_longer_matches_is_downloaded_again(hub, tmp_path, monkeypatch, capsys):
    good = b"native export"
    digest = pinned_catalog(tmp_path, monkeypatch, good)
    hub.info.siblings = [SimpleNamespace(rfilename="pinned/pinned.ptn", size=len(good), lfs=SimpleNamespace(sha256=digest))]
    hub.payloads["pinned/pinned.ptn"] = good
    assert main(["pull", "local"]) == 0
    (hub.snapshot / "pinned/pinned.ptn").write_bytes(b"changed on disk")
    download.snapshot_download.side_effect = None
    download.snapshot_download.return_value = str(hub.snapshot)
    assert main(["pull", "local"]) == 0
    assert "Cached pinned.ptn does not match the model catalog's SHA-256" in capsys.readouterr().out
    assert hub.fetch.call_count == 2
    assert (hub.snapshot / "pinned/pinned.ptn").read_bytes() == good


def test_a_forced_pull_that_still_mismatches_points_at_the_pin(hub, tmp_path, monkeypatch, capsys):
    good = b"native export"
    digest = pinned_catalog(tmp_path, monkeypatch, good)
    hub.info.siblings = [SimpleNamespace(rfilename="pinned/pinned.ptn", size=len(good), lfs=SimpleNamespace(sha256=digest))]
    hub.payloads["pinned/pinned.ptn"] = b"wrong upload"
    assert main(["pull", "local", "--force"]) == 1
    err = capsys.readouterr().err
    assert "Check the model catalog's pin for this file." in err and "Run pull again" not in err


def test_an_export_this_installation_cannot_serve_is_still_removed_by_name(cached_export, tmp_path, monkeypatch, capsys):
    # A .ptn pulled with the ROCm wheel stays removable after switching to a CUDA or Mac installation.
    pinned_catalog(tmp_path, monkeypatch, b"ptn", repo="owner/repo", backend=None)
    model, blob = cached_export.add("pinned/pinned.ptn", "ptn")
    monkeypatch.setattr(download, "snapshot_download", lambda *args, **kwargs: str(cached_export.snapshot))
    assert main(["pull", "local", "--variant", "pinned", "--remove"]) == 0
    assert not model.exists() and not model.is_symlink() and not blob.exists()


@pytest.mark.parametrize("damage", [None, "hub record", "downloaded bytes"])
def test_pull_checks_the_catalogs_sha256(hub, tmp_path, monkeypatch, capsys, damage):
    import hashlib

    good = b"native export"
    digest = hashlib.sha256(good).hexdigest()
    path = tmp_path / "pinned.yaml"
    path.write_text(f"""
local:
  backends:
    native:
      platform: linux-x86_64
      default_variant: pinned
      variants:
        pinned: {{repo_id: owner/ptn, revision: {"a" * 40}, directory: pinned, files: [pinned.ptn], sha256: {{pinned.ptn: {digest}}}}}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    recorded = "0" * 64 if damage == "hub record" else digest
    hub.info.siblings = [SimpleNamespace(rfilename="pinned/pinned.ptn", size=len(good), lfs=SimpleNamespace(sha256=recorded))]
    hub.payloads["pinned/pinned.ptn"] = b"tampered" if damage == "downloaded bytes" else good
    result = main(["pull", "local"])
    output = capsys.readouterr()
    if damage is None:
        assert result == 0 and "Verifying pinned.ptn" in output.out
        assert download.default_model().path == hub.snapshot / "pinned/pinned.ptn"
        # The digests stay with the download: serve starts from the pinned selection.
        serve = Mock()
        monkeypatch.setattr(runtime, "serve", serve)
        assert main(["serve"]) == 0
        assert serve.call_args.args[0] == hub.snapshot / "pinned/pinned.ptn"
        return
    assert result == 1 and "does not match the model catalog's SHA-256" in output.err
    assert download.default_model() is None
    if damage == "hub record":
        hub.fetch.assert_not_called()


@pytest.fixture
def rocm_glimmer(monkeypatch):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    monkeypatch.setattr(download, "cuda_sm", Mock(side_effect=AssertionError("ROCm must not probe CUDA")))
    return download._model_source("glimmer")


def test_rocm_glimmer_pulls_1_5_with_vision_and_dflash2(hub, publish_snapshot, rocm_glimmer, monkeypatch, capsys):
    source = rocm_glimmer
    assert source == download._model_source("1.5") == download._model_source("glimmer_1_5", "native-int4")
    assert source.repo_id == "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch"
    assert source.directory == "native-int4"
    assert source.files == ["model.ptn", "dflash2.ptn", "vision/vision.ptn"]
    names = [f"native-int4/{name}" for name in source.files]
    publish_snapshot(*names, "native-int4/provenance/provenance.json", "cuda-int4-text/model.pte")
    directory = hub.snapshot / "native-int4"
    assert main(["pull", "glimmer"]) == 0
    assert_snapshot_pull(hub, source, names)
    saved = download.default_model()
    assert saved.files == source.files and saved.path == directory / "model.ptn"
    assert saved.vision == "vision/vision.ptn" and saved.dflash_draft == "dflash2.ptn"
    assert saved.native_kv_storage == "q4_1"

    hub.api.model_info.side_effect = AssertionError("must reuse the cached export offline")
    assert main(["pull", "1.5"]) == 0
    assert download.default_model() == saved
    assert main(["pull", "glimmer", "--list"]) == 0
    listing = capsys.readouterr().out
    assert "native-int4 [recommended] [downloaded] [selected]" in listing
    assert listing.count("[recommended]") == 1
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    model, settings = serve.call_args.args
    assert model == saved.path and settings.model_id == "glimmer_1_5"
    assert settings.tokenizer == "tokenizers/glimmer_1_5"
    assert settings.native_vision_ptn == str(directory / "vision/vision.ptn")
    assert settings.dflash and settings.dflash_draft == str(directory / "dflash2.ptn")
    assert settings.dflash_n_draft == 7
    assert settings.native_kv_storage == "q4_1" and settings.context == 131072
    assert main(["serve", "--native-kv-storage", "fp16", "--no-dflash"]) == 0
    assert serve.call_args.args[1].native_kv_storage == "fp16" and not serve.call_args.args[1].dflash


@pytest.mark.parametrize("name,damage,error", [
    ("model.ptn", "wrong digest", "does not match the Hub SHA-256"),
    ("dflash2.ptn", "no LFS metadata", "No Hub SHA-256"),
    ("vision/vision.ptn", "bad bytes", "does not match the Hub SHA-256"),
    ("vision/vision.ptn", "missing from commit", "files do not match export"),
    ("vision/vision.ptn", "missing from snapshot", "missing"),
])
def test_main_rejects_a_missing_or_unverified_required_file(hub, publish_snapshot, rocm_glimmer, capsys, name, damage, error):
    source = rocm_glimmer
    names = [f"{source.directory}/{file}" for file in source.files]
    publish_snapshot(*names)
    path = f"{source.directory}/{name}"
    entry = next(file for file in hub.info.siblings if file.rfilename == path)
    if damage == "wrong digest":
        entry.lfs.sha256 = hashlib.sha256(b"different upload").hexdigest()
    elif damage == "no LFS metadata":
        entry.lfs = None
    elif damage == "bad bytes":
        hub.payloads[path] = b"changed bytes under the correct blob ID"
    elif damage == "missing from commit":
        hub.info.siblings.remove(entry)
    else:
        del hub.payloads[path]
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.ptn\n")
    assert main(["pull", "1.5"]) == 1
    assert error in capsys.readouterr().err
    assert_snapshot_pull(hub, source, names)
    assert hub.state.read_text() == "/previous/model.ptn\n"


def test_main_rechecks_a_cached_companion_against_its_blob_id(hub, publish_snapshot, rocm_glimmer):
    names = [f"{rocm_glimmer.directory}/{file}" for file in rocm_glimmer.files]
    publish_snapshot(*names)
    download.pull("1.5")
    hub.state.unlink()
    vision = hub.snapshot / "native-int4/vision/vision.ptn"
    assert vision.is_symlink() and vision.resolve().name == hashlib.sha256(vision.read_bytes()).hexdigest()
    vision.write_bytes(b"corrupted on disk")
    hub.api.model_info.reset_mock()
    download.snapshot_download.reset_mock()

    download.pull("1.5")  # A name or existence check alone would silently reuse the damaged companion.
    assert_snapshot_pull(hub, rocm_glimmer, names)
    assert vision.read_bytes() == hub.payloads["native-int4/vision/vision.ptn"]


@pytest.mark.parametrize("args", [[], ["glimmer"], ["1.5", "--variant", "native-int4"]])
def test_remove_native_glimmer_includes_nested_vision(cached_export, rocm_glimmer, monkeypatch, args):
    cache = cached_export
    source = rocm_glimmer
    paths = [cache.add(f"native-int4/{name}", name.split("/")[-1])[0] for name in source.files]
    other, _ = cache.add("native-int4/vision.ptn", "unrelated")
    monkeypatch.setattr(download, "snapshot_download", Mock(return_value=str(cache.snapshot)))
    download._save_default(paths[0], source)
    assert main(["pull", *args, "--remove"]) == 0
    assert not any(path.exists() or path.is_symlink() for path in paths)
    assert other.exists() and download.default_model() is None


@pytest.mark.parametrize("variant", ["cuda-int4-text", "cuda-nvfp4-text"])
def test_rocm_refuses_cuda_glimmer_before_download(hub, rocm_glimmer, capsys, variant):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.ptn")
    assert main(["pull", "glimmer", "--variant", variant]) == 1
    error = capsys.readouterr().err
    assert "ROCm build serves .ptn" in error and variant in error
    assert hub.state.read_text() == "/previous/model.ptn"
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    download.snapshot_download.assert_not_called()


def test_the_rocm_build_still_pulls_explicit_1_0(monkeypatch):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    source = download._model_source("1.0")
    assert source.directory == "muse-glimmer-k-quant-17G-128K-native"
    assert source.files == ["muse-glimmer-k-quant-17G-128K-native.ptn", "vision.ptn", "dflash.ptn"]
    assert source.dflash and source.dflash_n_draft == 7 and set(source.sha256) == set(source.files)
    assert source.vision == "vision.ptn"
    monkeypatch.setattr(download, "installed_backend", lambda: "cuda")
    assert download._model_source("1.0").directory.endswith("-cuda")


@pytest.mark.parametrize(("variant", "draft"), [
    ("muse-glimmer-k-quant-17G-128K-native", "dflash.ptn"),
    ("muse-glimmer-k-quant-17G-128K-native-dflash2", "dflash2.ptn"),
])
def test_each_native_variant_serves_with_its_own_draft(hub, monkeypatch, variant, draft):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    # The bundled entry's files and digests, with the placeholder revision swapped for a pin.
    source = download._model_source("1.0", variant)
    folder = source.directory
    names = [f"{folder}/{name}" for name in (
        "muse-glimmer-k-quant-17G-128K-native.ptn", "dflash.ptn", "dflash2.ptn", "vision.ptn")]
    files(hub, *names)
    monkeypatch.setattr(download, "_sha256", lambda path: dict(zip(names, [
        "1281f2dfaa462b36f56cbf1c63095e56c67c2cf8e75028c6b22a239d6ac6972f",
        "388d08cd2e0cb0784e5c16db9bf5e3d651f42c01417f3922e728ac1b53bf36b2",
        "b48a7b37c032d1c4f839afeaa10ea4cbe3853209ddcc9e93e51e502e0b765304",
        "35cb31082cf289150d32fe6e567a4645e24a1b33cc02c00d3e22569620b8b540",
    ]))[str(path.relative_to(hub.snapshot))])
    # Both drafts end up in the shared folder: the other variant was pulled before.
    other = names[2] if draft == "dflash.ptn" else names[1]
    (hub.snapshot / other).parent.mkdir(parents=True, exist_ok=True)
    (hub.snapshot / other).write_bytes(b"other draft")
    assert main(["pull", "1.0", "--variant", variant]) == 0
    assert sorted(item.args[1] for item in hub.fetch.call_args_list) == sorted([names[0], names[3], f"{folder}/{draft}"])
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    settings = serve.call_args.args[1]
    assert settings.dflash and settings.dflash_n_draft == 7
    assert settings.dflash_draft == str(hub.snapshot / folder / draft)
    assert settings.native_vision_ptn == str(hub.snapshot / folder / "vision.ptn")


def test_the_plain_native_variant_serves_without_a_draft(hub, monkeypatch, capsys):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    variant = "muse-glimmer-k-quant-17G-128K-native-plain"
    folder = download._model_source("1.0", variant).directory
    base = f"{folder}/muse-glimmer-k-quant-17G-128K-native.ptn"
    vision = f"{folder}/vision.ptn"
    files(hub, base, vision, f"{folder}/dflash.ptn", f"{folder}/dflash2.ptn")
    monkeypatch.setattr(download, "_sha256", lambda path: {
        base: "1281f2dfaa462b36f56cbf1c63095e56c67c2cf8e75028c6b22a239d6ac6972f",
        vision: "35cb31082cf289150d32fe6e567a4645e24a1b33cc02c00d3e22569620b8b540",
    }[str(path.relative_to(hub.snapshot))])
    # Drafts from the other variants may already sit in the shared folder.
    for draft in ("dflash.ptn", "dflash2.ptn"):
        (hub.snapshot / folder).mkdir(parents=True, exist_ok=True)
        (hub.snapshot / folder / draft).write_bytes(b"draft")
    assert main(["pull", "1.0", "--variant", variant]) == 0
    assert sorted(item.args[1] for item in hub.fetch.call_args_list) == sorted([base, vision])
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    settings = serve.call_args.args[1]
    assert not settings.dflash and settings.dflash_draft is None
    assert settings.native_vision_ptn == str(hub.snapshot / vision)
    # It is an option, not the default: the default keeps its draft.
    capsys.readouterr()
    assert main(["pull", "--list"]) == 0
    listing = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert any(line.startswith(variant) and "[recommended]" not in line for line in listing)
    assert any(line.startswith("muse-glimmer-k-quant-17G-128K-native [recommended]") for line in listing)


@pytest.fixture
def shared_base(cached_export, tmp_path, monkeypatch):
    """Three native variants sharing one base .ptn in one Hub snapshot: DFlash, DFlash2 and plain."""
    path = tmp_path / "shared.yaml"
    path.write_text(f"""
local:
  backends:
    native:
      platform: linux-x86_64
      default_variant: default
      variants:
        default: {{repo_id: owner/repo, revision: {"a" * 40}, directory: native, files: [base.ptn, dflash.ptn], dflash: true, dflash_draft: dflash.ptn}}
        dflash2: {{repo_id: owner/repo, revision: {"a" * 40}, directory: native, files: [base.ptn, dflash2.ptn], dflash: true, dflash_draft: dflash2.ptn}}
        plain: {{repo_id: owner/repo, revision: {"a" * 40}, directory: native, files: [base.ptn]}}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    monkeypatch.setattr(download, "snapshot_download", lambda *args, **kwargs: str(cached_export.snapshot))

    def add(*names):
        return {name: cached_export.add(f"native/{name}", name.split(".")[0]) for name in names}

    def select(*names):
        model = cached_export.snapshot / "native/base.ptn"
        cached_export.state.write_text(download.PulledModel(path=model, files=list(names)).model_dump_json())

    def present():
        return {name for name in ("base.ptn", "dflash.ptn", "dflash2.ptn") if (cached_export.snapshot / "native" / name).exists()}

    return SimpleNamespace(add=add, select=select, present=present, state=cached_export.state)


# Each step removes one variant by name (or the selection, None), then lists the files left and whether the
# selection stays. A plain variant shares only the base, so it keeps nothing on its own.
@pytest.mark.parametrize(("downloaded", "selection", "steps"), [
    # All three downloaded, DFlash selected: the base stays while any download or the selection uses it.
    (["base.ptn", "dflash.ptn", "dflash2.ptn"], ["base.ptn", "dflash.ptn"], [
        ("plain", {"base.ptn", "dflash.ptn", "dflash2.ptn"}, True),
        ("dflash2", {"base.ptn", "dflash.ptn"}, True),
        ("default", set(), False),
        ("plain", set(), False),
    ]),
    # Only DFlash downloaded and selected: the never-pulled DFlash2 is not downloaded, plain shares the base.
    (["base.ptn", "dflash.ptn"], ["base.ptn", "dflash.ptn"], [
        ("dflash2", {"base.ptn", "dflash.ptn"}, True),
        ("plain", {"base.ptn", "dflash.ptn"}, True),
        (None, set(), False),
    ]),
    # No selection: DFlash2's download keeps the base when DFlash goes, and then goes last.
    (["base.ptn", "dflash.ptn", "dflash2.ptn"], None, [
        ("default", {"base.ptn", "dflash2.ptn"}, False),
        ("dflash2", set(), False),
    ]),
    # Plain selected among all three: removing the selection keeps the base the drafts' downloads use.
    (["base.ptn", "dflash.ptn", "dflash2.ptn"], ["base.ptn"], [
        (None, {"base.ptn", "dflash.ptn", "dflash2.ptn"}, False),
        ("default", {"base.ptn", "dflash2.ptn"}, False),
        ("dflash2", set(), False),
    ]),
], ids=["all three, dflash selected", "dflash only", "no selection", "plain selected"])
def test_removing_a_variant_keeps_files_other_downloads_and_the_selection_use(shared_base, capsys, downloaded, selection, steps):
    shared_base.add(*downloaded)
    if selection is not None:
        shared_base.select(*selection)
    for variant, left, selected in steps:
        args = ["pull", "--remove"] if variant is None else ["pull", "local", "--variant", variant, "--remove"]
        assert main(args) == 0, capsys.readouterr()
        assert shared_base.present() == left, (variant, capsys.readouterr().out)
        assert shared_base.state.exists() is selected, variant


def test_a_partial_snapshot_of_the_listed_files_is_reused_without_the_hub(cached_export, monkeypatch):
    from functools import partial

    from huggingface_hub import try_to_load_from_cache

    cache = cached_export
    # The real per-file cache lookup, pointed at the temporary cache.
    monkeypatch.setattr(download, "try_to_load_from_cache", partial(try_to_load_from_cache, cache_dir=cache.repo.parent))
    # huggingface_hub 2.x refuses a whole-snapshot lookup when files the export does not list were never fetched.
    monkeypatch.setattr(download, "snapshot_download", Mock(side_effect=LocalEntryNotFoundError("incomplete snapshot")))
    model, _ = cache.add("pinned/pinned.ptn", "model")
    draft, _ = cache.add("pinned/dflash.ptn", "draft")
    source = download.ModelSource(repo_id="owner/repo", revision="a" * 40, directory="pinned", files=["pinned.ptn", "dflash.ptn"])
    assert download._local_export(source) == (model, [model, draft])
    # A file outside the export's list changes nothing.
    cache.add("pinned/notes.txt", "notes")
    assert download._local_export(source) == (model, [model, draft])
    # A missing listed file is a cache miss, so pull goes to the Hub for it.
    draft.unlink()
    assert download._local_export(source) is None
    # A catalog without a file list still needs the whole snapshot.
    assert download._local_export(source.model_copy(update={"files": None})) is None


# huggingface_hub may refuse the partial snapshot (then each listed file is looked up) or return it without the file.
@pytest.mark.parametrize("snapshot_returned", [False, True], ids=["looked up file by file", "partial snapshot returned"])
def test_pull_names_the_missing_file_before_going_offline(cached_export, tmp_path, monkeypatch, capsys, snapshot_returned):
    from functools import partial

    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.errors import OfflineModeIsEnabled

    path = tmp_path / "pair.yaml"
    path.write_text(f"""
local:
  backends:
    native:
      platform: linux-x86_64
      default_variant: pinned
      variants:
        pinned: {{repo_id: owner/repo, revision: {"a" * 40}, directory: pinned, files: [pinned.ptn, dflash.ptn], dflash: true}}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    monkeypatch.setattr(download, "try_to_load_from_cache", partial(try_to_load_from_cache, cache_dir=cached_export.repo.parent))
    if snapshot_returned:
        monkeypatch.setattr(download, "snapshot_download", Mock(return_value=str(cached_export.snapshot)))
    else:
        monkeypatch.setattr(download, "snapshot_download", Mock(side_effect=LocalEntryNotFoundError("incomplete snapshot")))
    cached_export.add("pinned/pinned.ptn", "model")
    api = Mock()
    api.model_info.side_effect = OfflineModeIsEnabled("offline mode is enabled")
    monkeypatch.setattr(download, "HfApi", lambda: api)
    assert main(["pull", "local"]) == 1
    err = capsys.readouterr().err
    assert "The downloaded local export lacks dflash.ptn; fetching it from the Hub." in err
    assert "offline mode is enabled" in err


def test_a_missing_listed_file_goes_to_the_hub_and_says_so_offline(tmp_path, monkeypatch, capsys):
    from huggingface_hub.errors import OfflineModeIsEnabled

    pinned_catalog(tmp_path, monkeypatch, b"ptn", repo="owner/repo", backend="rocm")
    monkeypatch.setattr(download, "default_model_file", lambda: tmp_path / "default-model")
    monkeypatch.setattr(download, "snapshot_download", Mock(side_effect=LocalEntryNotFoundError("incomplete snapshot")))
    monkeypatch.setattr(download, "try_to_load_from_cache", lambda *args, **kwargs: None)
    api = Mock()
    api.model_info.side_effect = OfflineModeIsEnabled("offline mode is enabled")
    monkeypatch.setattr(download, "HfApi", lambda: api)
    assert main(["pull", "local", "--variant", "pinned"]) == 1
    api.model_info.assert_called_once()
    assert "offline mode is enabled" in capsys.readouterr().err


@pytest.fixture
def vision_catalog(tmp_path, monkeypatch):
    path = tmp_path / "vision-models.yaml"
    path.write_text(f"""
local:
  backends:
    native:
      platform: linux-x86_64
      default_variant: with-images
      variants:
        with-images:
          repo_id: owner/ptn
          revision: {"a" * 40}
          directory: with-images
          files: [encoder.ptn, glimmer.ptn]
          vision: encoder.ptn
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    return path


def test_pull_fetches_the_vision_package_and_serve_uses_it(hub, vision_catalog, monkeypatch):
    files(hub, "with-images/encoder.ptn", "with-images/glimmer.ptn")
    assert main(["pull", "local"]) == 0
    # The vision package is a .ptn too, but the catalog names it, so it is not taken for the model.
    assert download.default_model().path == hub.snapshot / "with-images/glimmer.ptn"
    assert sorted(item.args[1] for item in hub.fetch.call_args_list) == [
        "with-images/encoder.ptn", "with-images/glimmer.ptn"]
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    settings = serve.call_args.args[1]
    assert settings.native_vision_ptn == str(hub.snapshot / "with-images/encoder.ptn")


@pytest.mark.parametrize(("variant", "error"), [
    ("{repo_id: o/r, revision: x, directory: a, files: [a.ptn], vision: v.ptn}", "vision must be declared"),
    ("{repo_id: o/r, revision: x, directory: a, vision: v.ptn}", "vision must be declared"),
    ("{repo_id: o/r, revision: x, directory: a, files: [a.pte, v.ptn], vision: v.ptn}", "vision must be declared"),
    ("{repo_id: o/r, revision: x, directory: a, files: [a.ptn, v.ptn, m.json], vision: v.ptn, vision_manifest: m.json}",
     "vision_manifest"),
])
def test_a_vision_package_is_declared_in_the_files_of_a_ptn_export(tmp_path, monkeypatch, variant, error):
    path = tmp_path / "models.yaml"
    path.write_text(f"local:\n  backends:\n    native: {{platform: linux-x86_64, default_variant: a, variants: {{a: {variant}}}}}\n")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    with pytest.raises(ValueError, match=error):
        model_catalog.load_catalog()


def test_a_ptn_export_takes_a_vision_package_without_a_manifest(tmp_path, monkeypatch):
    path = tmp_path / "models.yaml"
    variant = "{repo_id: o/r, revision: x, directory: a, files: [a.ptn, v.ptn], vision: v.ptn}"
    path.write_text(f"local:\n  backends:\n    native: {{platform: linux-x86_64, default_variant: a, variants: {{a: {variant}}}}}\n")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    model_catalog.load_catalog()


def test_a_vision_package_never_decides_the_engine_or_the_model(tmp_path, monkeypatch):
    # Listed first, a vision package must not be taken for the export's model.
    assert model_catalog.engine_of(["vision.ptn", "base.ptn"], "vision.ptn") == "native"
    assert model_catalog.engine_of(["vision.ptn", "model.pte"], "vision.ptn") == "pte"
    source = download.ModelSource(
        repo_id="o/r", revision="a" * 40, directory="d", files=["vision.ptn", "base.ptn"], vision="vision.ptn"
    )
    assert source.runs_on() == "native"
    path = tmp_path / "models.yaml"
    variant = "{repo_id: o/r, revision: x, directory: a, files: [v.ptn, a.ptn], vision: v.ptn}"
    path.write_text(f"local:\n  backends:\n    native: {{platform: linux-x86_64, default_variant: a, variants: {{a: {variant}}}}}\n")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(download, "installed_backend", lambda: "rocm")
    checked = Mock()
    monkeypatch.setattr(download, "_check_servable", checked)
    download._model_source("local")
    assert checked.call_args.args[0] == "a.ptn"


@pytest.mark.parametrize(("files", "vision"), [
    (["v.ptn", "a.pte"], "v.ptn"),  # a .pte export, whatever comes first
    (["base.ptn", "v.bin"], "v.bin"),  # not a .ptn
    (["base.ptn", "dflash.ptn"], "dflash.ptn"),  # a DFlash draft
    (["base.ptn"], "v.ptn"),  # not listed
], ids=["pte export", "not a ptn", "a draft", "not listed"])
def test_vision_must_be_a_listed_ptn_package_of_a_ptn_export(files, vision):
    with pytest.raises(ValueError, match="vision must be declared"):
        download.ModelSource(repo_id="o/r", revision="a" * 40, directory="d", files=files, vision=vision)


@pytest.mark.parametrize("vision", [
    "../vision.ptn", "/vision.ptn", "vision/../vision.ptn", "vision//v.ptn",
    "vision/./v.ptn", "vision/dflash2.ptn", "vision/vision.ptn/", r"vision\v.ptn",
])
def test_nested_vision_paths_must_be_canonical_and_inside_export(vision):
    with pytest.raises(ValueError):
        download.PulledModel(path="/model.ptn", files=["model.ptn", vision], vision=vision)


def test_nested_vision_cannot_redirect_removal_through_a_symlink(cached_export, rocm_glimmer, capsys):
    model, _ = cached_export.add("native-int4/model.ptn", "base")
    vision, _ = cached_export.add("unrelated/vision.ptn", "other")
    (model.parent / "vision").symlink_to(vision.parent, target_is_directory=True)
    download._save_default(model, rocm_glimmer)
    assert main(["pull", "--remove"]) == 1
    assert "symlinked directory" in capsys.readouterr().err
    assert model.exists() and vision.exists() and cached_export.state.exists()


def test_cached_digests_match_on_the_path_inside_the_snapshot(cached_export, capsys):
    import hashlib

    snapshot = cached_export.snapshot
    good, _ = cached_export.add("pinned/model.ptn", "model")
    # Same file name and a path ending in the pinned path, but another folder: no pin applies to it.
    other, _ = cached_export.add("xpinned/model.ptn", "other")
    pin = {"model.ptn": hashlib.sha256(b"model").hexdigest()}
    source = download.ModelSource(repo_id="owner/repo", revision="a" * 40, directory="pinned", files=["model.ptn"], sha256=pin)
    assert download._cached_files_match(source, [good, other], snapshot)
    assert good.exists() and other.exists()
    # A pinned file whose bytes differ is removed so pull downloads it again (failing control).
    wrong = source.model_copy(update={"sha256": {"model.ptn": "0" * 64}})
    assert not download._cached_files_match(wrong, [good, other], snapshot)
    assert not good.exists() and other.exists()
    assert download._snapshot_root(snapshot / "pinned/model.ptn", source) == snapshot


def test_removing_a_variant_names_a_variant_it_leaves_incomplete(shared_base, capsys):
    # Only the DFlash variant was pulled; the plain variant's one file is part of it, so it cannot show it was
    # pulled on its own: removing DFlash deletes the base too, and says the plain variant is no longer complete.
    shared_base.add("base.ptn", "dflash.ptn")
    assert main(["pull", "local", "--variant", "default", "--remove"]) == 0
    out = capsys.readouterr().out
    assert shared_base.present() == set()
    assert "No longer complete: local plain" in out
    # Removing a variant that leaves no other one incomplete says nothing of the kind (control).
    shared_base.add("base.ptn", "dflash.ptn", "dflash2.ptn")
    assert main(["pull", "local", "--variant", "dflash2", "--remove"]) == 0
    out = capsys.readouterr().out
    assert shared_base.present() == {"base.ptn", "dflash.ptn"}
    assert "No longer complete" not in out
