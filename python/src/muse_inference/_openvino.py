# SPDX-License-Identifier: Apache-2.0
"""Select a local OpenVINO Glimmer export. Only the child process loads GenAI."""

from __future__ import annotations

import json
import sys
from importlib.util import find_spec
from pathlib import Path

from .catalog import load_catalog
from .config import Settings, load_settings


def _config(path: Path) -> dict:
    try:
        config = json.loads((path / "config.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read OpenVINO export config in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}/config.json")
    return config


def settings_for_export(model: Path, values: dict, draft: str | None) -> Settings:
    """Use the same template and served ID as the corresponding native release."""
    target = model.parent
    config = _config(target)
    if config.get("model_type") != "muse_glimmer":
        raise ValueError(f"Expected a Muse Glimmer OpenVINO export in {target}")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError(f"Missing OpenVINO text config in {target}")
    # The published Glimmer configs have distinct context lengths. Check the draft
    # architecture separately so a 1.0 assistant cannot silently serve 1.5.
    limit = text.get("max_position_embeddings")
    release = {65536: "glimmer_1_0", 1048576: "glimmer_1_5"}.get(limit)
    if release is None:
        raise ValueError(f"Unrecognized Glimmer text_config.max_position_embeddings in {target}")
    for name in ("generation_config.json", "preprocessor_config.json", "tokenizer.json"):
        if not (target / name).is_file():
            raise ValueError(f"Missing OpenVINO file: {target / name}")
    for name in (
        "language_model",
        "text_embeddings_model",
        "vision_embeddings_model",
        "tokenizer",
        "detokenizer",
    ):
        for ext in ("xml", "bin"):
            file = target / f"openvino_{name}.{ext}"
            if not file.is_file():
                raise ValueError(f"Missing OpenVINO file: {file}")
    if values.get("context", 0) > limit:
        raise ValueError(f"Context exceeds the OpenVINO export's limit of {limit} tokens")
    incompatible = [k for k in values if k.startswith("native_") or k == "kv_storage"]
    if incompatible:
        raise ValueError(f"Unsupported OpenVINO options: {', '.join(sorted(incompatible))}")
    defaults = load_catalog().models[release].serving.model_dump(exclude_none=True)
    defaults.setdefault("model_id", release)
    defaults.update(worker="openvino_genai", context=8192, dflash_n_draft=3)
    selected = dict(values)
    # A native draft configured for a PTN selection does not apply to an IR.
    enabled = values.get("dflash", draft is not None)
    selected.update(dflash=enabled, dflash_draft=None)
    # GenAI 2026.5.1 can return only token 0 on a repeated Glimmer 1.5
    # image, with or without an assistant. Keep prefix reuse opt-in.
    if release == "glimmer_1_5":
        defaults["prefix_cache_entries"] = 0
        if selected.get("prefix_cache_entries"):
            print(
                "OpenVINO Glimmer 1.5 prefix caching can break repeat image requests. "
                "Use --prefix-cache-entries 0 for multimodal serving.",
                file=sys.stderr,
            )
    if enabled:
        directory = Path(draft).expanduser() if draft else target / "draft"
        if (
            not (directory / "openvino_model.xml").is_file()
            or not (directory / "openvino_model.bin").is_file()
        ):
            raise ValueError(
                "OpenVINO DFlash requires --dflash-draft DIR with an exported assistant"
            )
        assistant = _config(directory)
        expected = "DFlash2DraftModel" if release == "glimmer_1_5" else "MuseGlimmerAssistantModel"
        if expected not in assistant.get("architectures", []):
            raise ValueError(f"{release} requires a matching {expected} OpenVINO assistant")
        block = assistant.get("dflash_config", assistant).get("block_size")
        if not isinstance(block, int) or block < 2:
            raise ValueError("Missing or invalid OpenVINO assistant block size")
        width = selected.get("dflash_n_draft", defaults["dflash_n_draft"]) or block - 1
        if not 1 <= width < block:
            raise ValueError(f"OpenVINO draft width must be between 1 and {block - 1}")
        selected.update(dflash_draft=str(directory.absolute()), dflash_n_draft=width)
    return load_settings(selected, model_defaults=defaults)


def worker_command(model: Path, settings: Settings) -> list[str]:
    packages = ("openvino", "openvino_genai", "openvino_tokenizers", "PIL")
    if any(find_spec(name) is None for name in packages):
        raise ValueError("Install the muse-inference[openvino] extra to serve OpenVINO exports")
    command = [
        sys.executable,
        "-m",
        "muse_inference._openvino_worker",
        "--target",
        str(model.parent.absolute()),
        "--context",
        str(settings.context),
        "--concurrency",
        str(settings.concurrency),
    ]
    if settings.prefix_cache_entries:
        command.append("--prefix-cache")
    if settings.dflash and settings.dflash_draft:
        command.extend(["--draft", settings.dflash_draft, "--width", str(settings.dflash_n_draft)])
    return command
