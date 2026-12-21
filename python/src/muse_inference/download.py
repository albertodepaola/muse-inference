# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import tempfile
from dataclasses import replace
from pathlib import Path, PurePosixPath

import httpx
from huggingface_hub import (
    CacheNotFound,
    HfApi,
    hf_hub_download,
    scan_cache_dir,
    snapshot_download,
    try_to_load_from_cache,
)
from huggingface_hub.errors import (
    GatedRepoError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from platformdirs import user_data_path
from pydantic import model_validator

from .catalog import (
    DFLASH_DRAFTS,
    MODEL_SUFFIXES,
    SHA256_DIGEST,
    ModelExport,
    ModelSource,
    ModelVersion,
    ServingProfile,
    engine_of,
    is_model,
    load_catalog,
)
from .resources import installed_backend, served_model_suffix
from .terminal import print_path

# Hub 2 uses httpx2; Hub 1 uses httpx.
try:
    from httpx2 import HTTPError as HubHTTPError
except ImportError:
    HubHTTPError = httpx.HTTPError


class PulledModel(ModelExport):
    path: Path

    @model_validator(mode="after")
    def selected_export(self):
        if self.files is not None and (self.path.name not in self.files or self.path.suffix not in MODEL_SUFFIXES):
            raise ValueError("Selected model path must match the declared export")
        return self


def served_engines() -> set[str]:
    """The catalog engines this build serves. OpenVINO takes local IR directories."""
    if installed_backend() == "openvino":
        return set()
    from .glimmer import NATIVE_BACKENDS

    return {"native"} if installed_backend() in NATIVE_BACKENDS else {"pte"}


def cuda_sm() -> int | None:
    """Compute capability of CUDA device 0, respecting CUDA_VISIBLE_DEVICES without needing PyTorch."""
    import ctypes

    try:
        driver = ctypes.CDLL("libcuda.so.1")
        device = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
            return None
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR in cuda.h.
        major, minor = ctypes.c_int(), ctypes.c_int()
        if driver.cuDeviceGetAttribute(ctypes.byref(major), 75, device):
            return None
        if driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, device):
            return None
        return major.value * 10 + minor.value
    except (OSError, AttributeError):
        return None


def _cuda_variants(model: ModelVersion, target: str, engines: set[str]) -> dict[str, ModelSource]:
    """CUDA exports with device-specific selection or compatibility rules."""
    if target != "linux-x86_64" or "pte" not in engines:
        return {}
    return {
        name: source
        for name, locations in model.variants.items()
        if (source := locations.get(target)) and source.runs_on() == "pte"
        and (source.prefer_from_sm or source.min_sm or source.max_sm)
    }


def _variant_for_device(
    model: ModelVersion, target: str, engines: set[str], requested: str | None = None,
) -> tuple[str | None, int | None]:
    """Return the chosen variant and the SM used to check it, probing CUDA at most once."""
    default = requested if requested is not None else model.default_for(target, engines)
    candidates = _cuda_variants(model, target, engines)
    if not candidates or default is None or (requested is not None and requested not in candidates):
        return default, None
    sm = cuda_sm()
    if requested is not None or sm is None:
        return default, sm
    choices = (
        (source.prefer_from_sm, name) for name, source in candidates.items()
        if source.prefer_from_sm is not None and source.prefer_from_sm <= sm
    )
    return max(choices, default=(0, default))[1], sm


def unservable(version: str, variant: str, target: str, engine: str) -> str:
    if engine == "native":
        return (
            f"This installation cannot serve {version!r} variant {variant!r} for {target}: it is a .ptn export, "
            "and this worker lacks ExecuTorch's native backend. Install the +rocm10.0 wheel from GitHub "
            "Releases to serve .ptn exports."
        )
    return (
        f"This ROCm build serves .ptn exports, and {version!r} variant {variant!r} for {target} is not one. "
        "Pull a .ptn variant (see pull --list), serve a local .ptn with --model, or set "
        "MUSE_INFERENCE_CATALOG to a catalog that lists one."
    )


def _model_source(
    version: str, variant: str | None = None, *, servable: bool = True, selected: PulledModel | None = None,
) -> ModelSource:
    """The catalog source of a model version and variant; servable checks this build can run it (pull, not remove)."""
    if servable and installed_backend() == "openvino":
        raise ValueError(missing_model_hint())
    catalog = load_catalog()
    requested_name = version
    version = catalog.resolve(version)
    model = catalog.models[version]
    if not model.variants:
        raise ValueError(f"No downloadable checkpoint exports are configured for {version!r} in this catalog.")
    target = f"{platform.system().lower()}-{platform.machine().lower()}"
    engines = served_engines()
    sm = None
    if servable:
        variant, sm = _variant_for_device(model, target, engines, variant)
    elif variant is None:
        variant = _variant_for_removal(model, target, engines, selected)
    if variant is None:
        supported = {key for sources in model.variants.values() for key in sources}
        defaults = model.defaults_for(target)
        if defaults:
            # Every default needs an engine this worker lacks: refuse before downloading.
            first = defaults[0]
            raise ValueError(unservable(version, first, target, model.variants[first][target].runs_on()))
        if target in supported:
            raise ValueError(f"No default variant for {target}. Choose one with --variant.")
        raise ValueError(
            f"Model version {version!r} is not supported on this platform ({target}). "
            f"Supported platforms: {', '.join(sorted(supported))}."
        )
    if variant not in model.variants:
        raise ValueError(
            f"Unknown variant {variant!r} for model version {version!r}. "
            f"Available variants: {', '.join(sorted(model.variants))}."
        )
    sources = model.variants[variant]
    if target not in sources:
        raise ValueError(
            f"Model version {version!r} variant {variant!r} is not supported on this platform ({target}). "
            f"Supported platforms: {', '.join(sorted(sources))}."
        )
    source = sources[target]
    engine = source.engine or engine_of(source.files, source.vision)
    if servable and engine is not None and engine not in engines:
        # Refuse before downloading an export this installation's worker cannot run. A directory-only entry
        # declares no engine; pull checks the model it lists below.
        raise ValueError(unservable(version, variant, target, engine))
    if mismatch := source.sm_mismatch(sm):
        fallback = model.default_for(target, engines)
        hint = ""
        alternative = model.variants.get(fallback, {}).get(target) if fallback else None
        if alternative and fallback != variant and not alternative.sm_mismatch(sm):
            hint = f" Run muse-inference pull {requested_name} --variant {fallback}."
        raise ValueError(f"{variant} does not support SM{sm} ({mismatch}).{hint}")
    if servable and source.files is not None:
        # A directory-only entry names its model once pull lists the export; check it there.
        model_file = next(name for name in source.files if is_model(name) and name != source.vision)
        _check_servable(model_file, f"{version!r} variant {variant!r} for {target}")
    profile = {"model_id": version, **model.serving.model_dump(exclude_none=True)}
    return source.model_copy(update={
        key: value for key, value in profile.items() if getattr(source, key) is None
    })


def _check_servable(model: str, export: str) -> None:
    """Refuse an export whose model, not merely a file beside it, this installation's worker cannot run,
    before anything is downloaded or saved. A build that records no backend (a source checkout) is not checked."""
    backend = installed_backend()
    suffix = PurePosixPath(model).suffix
    if backend == "rocm" and suffix != ".ptn":
        # The ROCm worker is built only with the native backend, so a .pte export cannot run on it.
        raise ValueError(
            f"This ROCm build serves .ptn exports, and {export} is not one. "
            "Serve a local .ptn with --model, or set MUSE_INFERENCE_CATALOG to a catalog that lists one."
        )
    if backend == "cuda" and suffix != ".pte":
        # The CUDA worker has no native backend, so a .ptn export cannot run on it.
        raise ValueError(f"This CUDA build serves .pte exports, and {export} is not one.")


def missing_model_hint() -> str:
    """What serve asks for when no model is set or pulled: this build's catalog route or a local model."""
    if installed_backend() == "openvino":
        return "This OpenVINO build requires a local Glimmer IR. Run muse-inference serve --model /path/to/export."
    if installed_backend() == "rocm":
        return "Run muse-inference pull glimmer or pass --model /path/to/model.ptn."
    return "Run muse-inference pull glimmer or pass --model /path/to/model.pte."


def default_model_file() -> Path:
    return user_data_path("muse-inference", appauthor=False) / "default-model"


def default_model() -> PulledModel | None:
    try:
        value = default_model_file().read_text().strip()
    except FileNotFoundError:
        return None
    if not value:
        return None
    if value.startswith("{"):
        try:
            selected = PulledModel.model_validate_json(value)
        except ValueError as error:
            raise ValueError(
                "Saved model selection is invalid. Run muse-inference pull --remove to reset it."
            ) from error
    else:
        selected = PulledModel(path=Path(value))
    # Before serving profiles, pull saved only Glimmer 1.0 checkpoints, either
    # as a path or as JSON with export settings. Keep those usable offline.
    if selected.model_id is None and selected.tokenizer is None and selected.path.suffix == ".pte":
        selected.model_id = "muse-glimmer-30B"
        selected.tokenizer = "tokenizers/glimmer_1_0"
    return selected


def _cached_snapshot(source: ModelSource, *, allow_partial: bool = False) -> Path | None:
    """Find a local snapshot containing all listed files, or at least one when checking a selection."""
    snapshot = None
    for name in source.files:
        relative = PurePosixPath(source.directory) / name
        cached = try_to_load_from_cache(source.repo_id, str(relative), revision=source.revision)
        if not isinstance(cached, str):
            # Not cached, or cached as missing on the Hub.
            if allow_partial:
                continue
            return None
        root = Path(cached)
        for _ in relative.parts:
            root = root.parent
        if snapshot not in (None, root):
            return None
        snapshot = root
    return snapshot


def _missing_cached_files(source: ModelSource) -> list[str]:
    """The files an export lists that its cached snapshot lacks, when it holds some of them."""
    missing = [
        name for name in source.files or ()
        if not isinstance(
            try_to_load_from_cache(source.repo_id, str(PurePosixPath(source.directory) / name), revision=source.revision),
            str,
        )
    ]
    return missing if len(missing) < len(source.files or ()) else []


def export_file(directory: Path, name: str) -> Path:
    """Keep Hub file symlinks intact, but never follow a redirected companion directory."""
    path = directory / name
    if path.parent != directory and path.parent.resolve() != directory.resolve() / PurePosixPath(name).parent:
        raise ValueError(f"Export file {name!r} crosses a symlinked directory.")
    return path


def _local_export(source: ModelSource, *, allow_partial: bool = False) -> tuple[Path, list[Path]] | None:
    """Inspect an existing snapshot without contacting the Hub or downloading files."""
    try:
        snapshot = Path(snapshot_download(
            source.repo_id, revision=source.revision, local_files_only=True,
        ))
    except LocalEntryNotFoundError:
        # A pull fetches only the files an export lists, and huggingface_hub 2.x calls such a snapshot
        # incomplete. Then look the listed files up one by one; nothing else in the repository matters.
        snapshot = _cached_snapshot(source, allow_partial=allow_partial) if source.files is not None else None
        if snapshot is None:
            return None
    directory = snapshot / source.directory
    if source.files is None:
        # Older/custom catalogs discover filenames online. Still expose their cached files.
        if not directory.is_dir():
            return None
        names = {str(p.relative_to(snapshot)): None for p in directory.iterdir()}
        try:
            filename = _select_model(names, source.directory, source.vision)
        except ValueError:
            return None
        required = [snapshot / name for name in _export_files(filename, names, dflash=source.dflash, draft=source.dflash_draft)]
    else:
        names = {str(PurePosixPath(source.directory) / name): None for name in source.files}
        filename = _select_model(names, source.directory, source.vision)
        required = [export_file(directory, name) for name in source.files]
    return snapshot / filename, required


def _entry_path(path: Path) -> Path:
    # Normalize directory aliases without dereferencing the artifact's blob symlink.
    return path.parent.resolve() / path.name


def _served_choice(export: ModelExport) -> dict:
    """The variant settings serve applies beyond its model file (files and digests describe the download)."""
    fields = set(ModelExport.model_fields) - set(ServingProfile.model_fields) - {"files", "sha256"}
    return export.model_dump(include=fields)


def list_models(version: str | None = None) -> None:
    if installed_backend() == "openvino":
        print(missing_model_hint())
        return
    catalog = load_catalog()
    versions = catalog.models
    if version is not None:
        name = catalog.resolve(version)
        versions = {name: versions[name]}
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"

    def style(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if color else text

    try:
        selected = default_model()
        selection_error = None
    except ValueError as error:
        selected, selection_error = None, str(error)
    print(style("SELECTED MODEL", "1;36"))
    print("==============")
    if selection_error:
        print(style(selection_error, "33"))
    elif selected is None:
        print("Artifact: none")
    else:
        path = selected.path.absolute()
        missing = " " + style("[missing]", "33") if not path.is_file() else ""
        print(f"Artifact: {style(path.name, '1')}{missing}")
        print_path(path)
    print("Selection applies to the next serve; a running server keeps its model.")
    print()
    target = f"{platform.system().lower()}-{platform.machine().lower()}"
    engines = served_engines()
    print(f"Available models for {target}:")
    available = False
    for version, model in sorted(versions.items()):
        variants = sorted(name for name, sources in model.variants.items() if target in sources)
        if variants:
            available = True
            aliases = [alias for alias, name in catalog.aliases.items() if name == version]
            suffix = f" (aliases: {', '.join(sorted(aliases))})" if aliases else ""
            print(f"  {version}{suffix}")
            exports = {name: _local_export(model.variants[name][target]) for name in variants}
            # The variants whose model file is the selection's; variants can share one, and then
            # the selection's saved settings name the variant serve uses.
            path_matches = {name for name, local in exports.items()
                            if local and selected and _entry_path(local[0]) == _entry_path(selected.path)}
            if len(path_matches) > 1 and selected.files is not None:
                path_matches = {
                    name for name in path_matches
                    if _served_choice(model.variants[name][target]) == _served_choice(selected)
                }
            recommended, sm = _variant_for_device(model, target, engines)
            for name in variants:
                source = model.variants[name][target]
                local = exports[name]
                labels = []
                if source.sm_mismatch(sm):
                    labels.append(f"unsupported on SM{sm}")
                elif name == recommended:
                    labels.append("recommended")
                if source.runs_on() not in engines:
                    labels.append("needs the native backend" if source.runs_on() == "native" else "needs a .pte backend")
                is_selected = False
                if local is not None:
                    path, required = local
                    is_selected = name in path_matches
                    if any(p.is_file() or p.is_symlink() for p in required):
                        labels.append("downloaded" if all(p.is_file() for p in required) else "incomplete")
                        if is_selected:
                            labels.append("selected")
                print(f"    {name}" + "".join(f" [{label}]" for label in labels))
                if local is not None and not is_selected and any(p.is_file() or p.is_symlink() for p in local[1]):
                    print_path(local[0], prefix="      Location: ")
    if not available:
        print("  No models available for this platform.")


def _variant_for_removal(
    model: ModelVersion, target: str, engines: set[str], selected: PulledModel | None,
) -> str | None:
    """Resolve a hardware-dependent default from local files, never the currently visible GPU."""
    default = model.default_for(target, engines)
    candidates = _cuda_variants(model, target, engines)
    if not candidates or default is None:
        return default
    if fallback := model.variants.get(default, {}).get(target):
        candidates[default] = fallback
    complete = []
    for name, source in candidates.items():
        # A selected export missing its sidecar must not redirect removal to a different variant.
        local = _local_export(source, allow_partial=True)
        if local is None:
            continue
        path, files = local
        if selected and _entry_path(path) == _entry_path(selected.path):
            return name
        if all(file.is_file() for file in files):
            complete.append(name)
    if len(complete) > 1:
        raise ValueError(f"Multiple variants are downloaded. Choose one with --variant: {', '.join(sorted(complete))}.")
    return complete[0] if complete else default


def remove_model(version: str | None = None, variant: str | None = None) -> Path | None:
    try:
        selected = default_model()
    except ValueError:
        if version is None:
            default_model_file().unlink()
            print("Cleared invalid selection. No model files were removed; use a model version to target a download.")
            return None
        selected = None
    if version is not None:
        # An export another installation pulled can still be removed by name.
        source = _model_source(version, variant, servable=False, selected=selected)
        local = _local_export(source)
        # Variants can share files, so a variant counts as downloaded only with every file it declares.
        if local is None or (source.files is not None and not all(p.is_file() for p in local[1])):
            print(f"Model {version} ({source.directory}) is not downloaded. Nothing to remove.")
            return None
        model, paths = local
    elif selected is not None:
        model = selected.path
        # A selection without a file list knows only its model: remove a .pte's own
        # sidecars with it, never a draft that may have been cached separately.
        names = selected.files or [model.name, *(COMPANIONS if model.suffix == ".pte" else ())]
        paths = [export_file(model.parent, name) for name in names]
    else:
        print("No model selected. Nothing to remove.")
        return None
    model = _entry_path(model)
    paths = {_entry_path(p) for p in paths}
    # Keep what another complete download, or a selection other than this one, still uses.
    users: dict[Path, list[str]] = {}
    downloads, contained = _downloads_beside(model, paths)
    for label, files in downloads:
        for path in files & paths:
            users.setdefault(path, []).append(label)
    is_selection = selected is not None and _entry_path(selected.path) == model and (
        version is None or {export_file(model.parent, name) for name in selected.files or [model.name]} == paths
    )
    if selected is not None and not is_selection and _entry_path(selected.path).parent == model.parent:
        for name in selected.files or [selected.path.name]:
            path = export_file(model.parent, name)
            if path in paths:
                users.setdefault(path, []).append("the current selection")
    removed = paths - users.keys()
    if removed:
        _delete_export(model, removed)
    for path in sorted(users):
        print(f"Kept {path.name}: still used by {', '.join(users[path])}.")
    # A variant whose files all belong to this one cannot show it was pulled on its own, so its files go too.
    incomplete = [label for label, files in contained if files & removed]
    if incomplete:
        print(f"No longer complete: {', '.join(incomplete)} (its files were part of this download); pull it again to use it.")
    if selected is not None and (is_selection or _entry_path(selected.path) in removed) and default_model() == selected:
        default_model_file().unlink(missing_ok=True)
    if model in removed:
        return model
    if removed:
        print(f"Removed {', '.join(sorted(path.name for path in removed))}.")
    return None


def _downloads_beside(
    model: Path, paths: set[Path]
) -> tuple[list[tuple[str, set[Path]]], list[tuple[str, set[Path]]]]:
    """Other catalog variants for this platform downloaded in full next to model, by label and files: those that
    keep shared files, and those whose files all belong to the one being removed.

    A variant whose files all belong to the one being removed (such as a draft-less variant beside a
    DFlash one) cannot show it was downloaded on its own, so it does not keep them; removal names it instead."""
    target = f"{platform.system().lower()}-{platform.machine().lower()}"
    downloads, contained = [], []
    for version, release in load_catalog().models.items():
        for name, sources in release.variants.items():
            source = sources.get(target)
            if source is None or source.files is None:
                continue
            local = _local_export(source)
            if local is None or _entry_path(local[0]).parent != model.parent or not all(p.is_file() for p in local[1]):
                continue
            files = {_entry_path(p) for p in local[1]}
            # Only a file outside the removed set shows that the other variant was downloaded itself.
            if not files <= paths:
                downloads.append((f"{version} {name}", files))
            elif files != paths:
                contained.append((f"{version} {name}", files))
    return downloads, contained


def _delete_export(model: Path, paths: set[Path]) -> None:
    snapshots = next(
        (p for p in model.parents if p.name == "snapshots" and p.parent.name.startswith("models--")),
        None,
    )
    if snapshots is None or model.suffix not in MODEL_SUFFIXES:
        raise ValueError("Model is not in a Hugging Face model cache; no files were removed.")
    if not snapshots.parent.exists():
        return
    # Keep the first symlink hop: a repo blob may itself link to a shared payload.
    links = {p: os.readlink(p) for p in paths if p.is_symlink()}
    blobs_dir = (snapshots.parent / "blobs").resolve()
    for path, target in links.items():
        if _entry_path(path.parent / target).parent != blobs_dir:
            raise ValueError("Model cache points outside its blob directory; no files were removed.")
    # Missing payloads have no bytes to reclaim, but stale links must not block cache inspection.
    for path in links:
        if not path.exists():
            path.unlink()
    try:
        cache = scan_cache_dir(snapshots.parent.parent)
    except CacheNotFound as error:
        raise ValueError("Model cache disappeared during removal; try again.") from error
    repo = next((r for r in cache.repos if r.repo_path == snapshots.parent), None)
    if repo is None:
        raise ValueError("Cannot inspect this model's cache. Other damaged entries may need repair.")
    files = [f for revision in repo.revisions for f in revision.files if f.file_path in paths]
    for file in files:
        if file.blob_path != file.file_path and _entry_path(file.blob_path).parent != blobs_dir:
            raise ValueError("Model cache points outside its blob directory; no files were removed.")
    strategy = cache.delete_files(*files)
    retained = {
        _entry_path(f.blob_path) for revision in repo.revisions for f in revision.files
        if f.file_path not in paths
    }
    # HF compares paths lexically; normalize aliases before deciding a blob is unreferenced.
    strategy = replace(strategy, blobs=frozenset(
        p for p in strategy.blobs if _entry_path(p) not in retained
    ))
    try:
        strategy.execute()
        if any(p.exists() or p.is_symlink() for p in strategy.files | strategy.blobs):
            raise OSError("Could not remove all model cache files. Fix permissions and retry removal.")
    except BaseException:
        # Preserve references to payloads that survived a partial failure so retry can find them.
        for path, target in links.items():
            if not path.is_symlink() and not path.exists() and (path.parent / target).exists():
                path.symlink_to(target)
        raise
    if any(_entry_path(f.blob_path) in retained for f in files):
        print("Shared data still used by other downloads was kept.")


COMPANIONS = ("pos_embed.bin", "aoti_cuda_blob.ptd")


def _export_files(model: str, files: dict[str, int | None], *, dflash: bool = False, draft: str | None = None) -> list[str]:
    # Companions follow the model's format: a .pte's sidecars, or a .ptn's draft.
    suffix = PurePosixPath(model).suffix
    companions = [str(PurePosixPath(model).with_name(name)) for name in COMPANIONS] if suffix == ".pte" else []
    if dflash and suffix == ".ptn":
        # Serve uses one draft: the variant's own, else DFlash before DFlash2.
        drafts = [str(PurePosixPath(model).with_name(name)) for name in ([draft] if draft else DFLASH_DRAFTS)]
        companions.extend(next(([draft] for draft in drafts if draft in files), []))
    return [model, *[name for name in companions if name in files]]


def _download_size(names: list[str], files: dict[str, int | None]) -> str:
    sizes = [files[name] for name in names]
    if any(size is None for size in sizes):
        return "size unknown"
    total = sum(sizes)
    for unit, scale in [("GB", 10**9), ("MB", 10**6), ("KB", 10**3)]:
        if total >= scale:
            return f"{total / scale:.1f} {unit}"
    return f"{total} bytes"


def _select_model(files: dict[str, int | None], directory: str, vision: str | None = None) -> str:
    directory = str(PurePosixPath(directory))
    models = sorted(
        name
        for name in files
        if is_model(name) and PurePosixPath(name).name != vision and str(PurePosixPath(name).parent) == directory
    )
    if not models:
        raise ValueError(f"No .pte or .ptn files found in export directory {directory!r}.")
    # A directory holding one export per build gives each build its own format.
    served = [name for name in models if PurePosixPath(name).suffix == served_model_suffix()]
    if len(models) > 1 and len(served) == 1:
        return served[0]
    if len(models) != 1:
        raise ValueError(
            f"Export directory {directory!r} contains multiple .pte or .ptn files. "
            "Each variant must contain exactly one model file. "
            "For a local copy, use serve --model with the explicit model path."
        )
    return models[0]


def _follows_release_branch(source: ModelSource) -> bool:
    return (
        source.repo_id == "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch"
        and source.revision == "main" and bool(source.files) and not source.sha256
    )


def _release_receipt(source: ModelSource, snapshot: Path) -> Path:
    # Selections and Hub refs can change independently. Only reuse digests verified for this
    # particular repo, commit and export, even if the user switches variants or clears their selection.
    key = hashlib.sha256(json.dumps([source.repo_id, snapshot.name, source.directory]).encode()).hexdigest()
    return default_model_file().parent / "verified-exports" / f"{key}.json"


def _cached_source(source: ModelSource, snapshot: Path) -> ModelSource | None:
    if not _follows_release_branch(source):
        return source
    try:
        digests = json.loads(_release_receipt(source, snapshot).read_text())
    except (OSError, ValueError):
        return None
    if (not isinstance(digests, dict) or set(digests) != set(source.files)
            or not all(isinstance(v, str) and SHA256_DIGEST.fullmatch(v) for v in digests.values())):
        return None
    return source.model_copy(update={"sha256": digests})


def pull(version: str, variant: str | None = None, force: bool = False) -> Path:
    source = _model_source(version, variant)
    if not force and source.files is not None:
        local = _local_export(source)
        complete = local is not None and all(p.is_file() for p in local[1])
        if complete:
            snapshot = _snapshot_root(local[0], source)
            cached_source = _cached_source(source, snapshot)
            if cached_source is not None and _cached_files_match(cached_source, local[1], snapshot):
                model = local[0]
                _save_default(model, cached_source)
                print(f"Using downloaded model: {model.name}", flush=True)
                return model
        # A snapshot can come back without some listed files; name them as for a snapshot found file by file.
        if local is None:
            missing = _missing_cached_files(source)
        else:
            missing = [str(p.relative_to(local[0].parent)) for p in local[1] if not p.is_file()]
            missing = missing if len(missing) < len(local[1]) else []
        if not complete and missing:
            # Say which file sends pull to the Hub, so an offline failure names it.
            print(f"The downloaded {version} export lacks {', '.join(missing)}; fetching it from the Hub.",
                  file=sys.stderr, flush=True)
    repo_id = source.repo_id
    try:
        # A release branch moves. Let the Hub resolve it once, download the declared files together,
        # and record its local branch ref so a subsequent pull can find the snapshot offline.
        snapshot = None
        if _follows_release_branch(source):
            print(f"Downloading {source.directory} from {source.revision}", flush=True)
            snapshot = Path(snapshot_download(
                repo_id, revision=source.revision, force_download=force,
                allow_patterns=[str(PurePosixPath(source.directory) / name) for name in source.files],
            ))
        info = HfApi().model_info(repo_id, revision=snapshot.name if snapshot else source.revision, files_metadata=True)
        files = {file.rfilename: file.size for file in info.siblings}
        filename = _select_model(files, source.directory, source.vision)
        _check_servable(filename, f"{version!r} export {filename!r}")
        required = _export_files(filename, files, dflash=source.dflash, draft=source.dflash_draft)
        if source.files is not None:
            declared = [str(PurePosixPath(source.directory) / name) for name in source.files]
            # The declared list names the draft to fetch, if any; other drafts next to it are ignored.
            undeclared = {name for name in set(required) - set(declared) if PurePosixPath(name).name not in DFLASH_DRAFTS}
            if undeclared or any(name not in files for name in declared):
                raise ValueError(f"Model catalog files do not match export {source.directory!r}.")
            required = [filename, *[name for name in declared if name != filename]]

        digests = {
            str(PurePosixPath(source.directory) / name): digest for name, digest in (source.sha256 or {}).items()
        }
        hub_digests = {file.rfilename: getattr(getattr(file, "lfs", None), "sha256", None) for file in info.siblings}
        for name in required:
            # The Hub's own record of the file must match the catalog before anything downloads.
            if name in digests and isinstance(hub_digests.get(name), str) and hub_digests[name] != digests[name]:
                raise ValueError(f"{repo_id} {name} at {info.sha} does not match the model catalog's SHA-256.")
        if snapshot is not None:
            # Pin bytes to this pull's resolved snapshot, not to a digest baked into the wheel.
            if info.sha != snapshot.name:
                raise ValueError("The Hub returned metadata for a different snapshot.")
            for name in required:
                digest = hub_digests.get(name)
                if not isinstance(digest, str) or not SHA256_DIGEST.fullmatch(digest):
                    raise ValueError(f"No Hub SHA-256 for {name} at {info.sha}.")
                digests[name] = digest
            paths = [export_file(snapshot / source.directory, str(PurePosixPath(name).relative_to(source.directory)))
                     for name in required]
        else:
            print(f"Downloading {source.directory} ({_download_size(required, files)})", flush=True)
            paths = [Path(hf_hub_download(repo_id, name, revision=info.sha, force_download=force)) for name in required]
        model = paths[0]
        for name, path in zip(required, paths):
            if not path.is_file():
                raise ValueError(f"Incomplete snapshot: missing {name} at {info.sha}.")
            if name in digests:
                print(f"Verifying {PurePosixPath(name).name}", flush=True)
                if _sha256(path) != digests[name]:
                    _discard(path)
                    if snapshot is not None:
                        raise ValueError(f"Downloaded {name} does not match the Hub SHA-256 at {info.sha}; the copy was removed.")
                    retry = (
                        "Check the model catalog's pin for this file." if force
                        else "Run pull again to download it afresh; if it fails again, check the catalog's pin."
                    )
                    raise ValueError(
                        f"Downloaded {name} does not match the model catalog's SHA-256; the copy was removed. {retry}"
                    )
    except RevisionNotFoundError as error:
        raise ValueError(
            f"{version} export {source.directory!r} is not available: "
            f"{repo_id} has no revision {source.revision}. Check the model catalog entry.\n{error}"
        ) from error
    except GatedRepoError as error:
        raise ValueError(
            f"Could not download {version}: {error}\n{repo_id} is gated: request access on its "
            "Hugging Face page, then log in with `hf auth login`."
        ) from error
    except RepositoryNotFoundError as error:
        # The Hub answers this way for a missing repository and for a private one you cannot read.
        raise ValueError(
            f"Could not download {version}: {error}\nIf {repo_id} is private or gated, "
            "log in with `hf auth login` to an account that can read it."
        ) from error
    except (httpx.HTTPError, HubHTTPError) as error:
        raise ValueError(f"Could not download {version}: {error}") from error
    except ValueError as error:
        # Hub wraps forced-download metadata failures in a generic ValueError.
        if not force or error.__cause__ is None:
            raise
        raise ValueError(f"Could not download {version}: {error.__cause__}") from error

    # Record exactly what was fetched, so removal and serve use those files and no neighbors.
    if snapshot is not None:
        verified = {str(PurePosixPath(name).relative_to(source.directory)): digests[name] for name in required}
        receipt = _release_receipt(source, snapshot)
        _write_atomic(receipt, json.dumps(verified))
        source = source.model_copy(update={"sha256": verified})
    _save_default(model, source, [str(PurePosixPath(name).relative_to(source.directory)) for name in required])
    return model


def _snapshot_root(model: Path, source: ModelSource) -> Path:
    """The snapshot folder that holds model, the export's model file under source.directory."""
    return model.parents[len(PurePosixPath(source.directory).parts)]


def _cached_files_match(source: ModelSource, paths: list[Path], snapshot: Path) -> bool:
    """Check pinned files already in the cache; a copy that differs is removed so pull downloads it again."""
    pinned = {PurePosixPath(source.directory) / name: digest for name, digest in (source.sha256 or {}).items()}
    match = True
    for path in paths:
        try:
            # The file's place in the snapshot, not a suffix of its path, names its pin.
            relative = PurePosixPath(path.relative_to(snapshot).as_posix())
        except ValueError:
            relative = None
        digest = pinned.get(relative) if relative is not None else None
        if digest is None:
            continue
        print(f"Verifying {path.name}", flush=True)
        if _sha256(path) != digest:
            print(f"Cached {path.name} does not match the model catalog's SHA-256; downloading it again.", flush=True)
            _discard(path)
            match = False
    return match


def _discard(path: Path) -> None:
    """Remove a cached file: a Hub snapshot link and the blob it points to, or a plain file."""
    if path.is_symlink():
        blob = path.resolve()
        path.unlink()
        blob.unlink(missing_ok=True)
    else:
        path.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _save_default(model: Path, source: ModelSource, files: list[str] | None = None) -> None:
    # Keep the snapshot path: resolving its symlink would lose neighboring files.
    export = source.model_dump(include=set(ModelExport.model_fields))
    if files is not None:
        export["files"] = files
    selected = PulledModel(path=model.absolute(), **export)
    _write_atomic(default_model_file(), selected.model_dump_json(exclude_none=True))


def _write_atomic(destination: Path, contents: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(contents + "\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
