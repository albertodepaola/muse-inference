# SPDX-License-Identifier: Apache-2.0
"""Select a local OpenVINO Glimmer export. Only the child process loads GenAI."""

from __future__ import annotations

import json
import sys
from importlib.util import find_spec
from pathlib import Path

from ._openvino_ir import RELEASE_BY_CONTEXT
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


def settings_for_export(model: Path, values: dict) -> Settings:
    """Use the same template and served ID as the corresponding native release."""
    target = model.parent
    config = _config(target)
    if config.get("model_type") != "muse_glimmer":
        raise ValueError(f"Expected a Muse Glimmer OpenVINO export in {target}")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError(f"Missing OpenVINO text config in {target}")
    limit = text.get("max_position_embeddings")
    if not isinstance(limit, int) or limit not in RELEASE_BY_CONTEXT:
        raise ValueError(f"Unrecognized Glimmer text_config.max_position_embeddings in {target}")
    hidden = text.get("hidden_size")
    if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1:
        raise ValueError(f"Missing or invalid Glimmer text_config.hidden_size in {target}")
    release = RELEASE_BY_CONTEXT[limit]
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
    incompatible = [k for k in values if k.startswith("native_") or k == "kv_storage"]
    if incompatible:
        raise ValueError(f"Unsupported OpenVINO options: {', '.join(sorted(incompatible))}")
    defaults = load_catalog().models[release].serving.model_dump(exclude_none=True)
    defaults.setdefault("model_id", release)
    defaults.update(worker="openvino_genai", context=8192, dflash_n_draft=3)
    defaults["dflash"] = bool(values.get("dflash_draft"))
    settings = load_settings(values, model_defaults=defaults)
    if settings.context > limit:
        raise ValueError(f"Context exceeds the OpenVINO export's limit of {limit} tokens")
    if settings.openvino_windowed:
        if release != "glimmer_1_5":
            raise ValueError("Windowed prefill requires Glimmer 1.5")
        if settings.dflash or settings.dflash_draft:
            raise ValueError("Windowed prefill requires a target without an assistant")
        if ("concurrency" in values and settings.concurrency != 1) or (
            "prefix_cache_entries" in values and settings.prefix_cache_entries
        ):
            raise ValueError("Windowed prefill requires --concurrency 1 and --prefix-cache-entries 0")
        return settings.model_copy(update={"concurrency": 1, "prefix_cache_entries": 0})
    if not settings.dflash:
        return settings.model_copy(update={"dflash_draft": None})
    directory = (
        Path(settings.dflash_draft).expanduser() if settings.dflash_draft else target / "draft"
    )
    if (
        not (directory / "openvino_model.xml").is_file()
        or not (directory / "openvino_model.bin").is_file()
    ):
        raise ValueError("OpenVINO DFlash requires --dflash-draft DIR with an exported assistant")
    assistant = _config(directory)
    expected = "DFlash2DraftModel" if release == "glimmer_1_5" else "MuseGlimmerAssistantModel"
    architectures = assistant.get("architectures")
    if not isinstance(architectures, list) or expected not in architectures:
        raise ValueError(f"{release} requires a matching {expected} OpenVINO assistant")
    spec = assistant.get("dflash_config", assistant)
    block = spec.get("block_size") if isinstance(spec, dict) else None
    if not isinstance(block, int) or block < 2:
        raise ValueError("Missing or invalid OpenVINO assistant block size")
    width = settings.dflash_n_draft or block - 1
    if not 1 <= width < block:
        raise ValueError(f"OpenVINO draft width must be between 1 and {block - 1}")
    return settings.model_copy(
        update={"dflash_draft": str(directory.absolute()), "dflash_n_draft": width}
    )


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
    if settings.openvino_windowed:
        command.append("--windowed")
    if settings.prefix_cache_entries:
        command.append("--prefix-cache")
    if settings.dflash and settings.dflash_draft:
        command.extend(["--draft", settings.dflash_draft, "--width", str(settings.dflash_n_draft)])
    return command
