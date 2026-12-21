# SPDX-License-Identifier: Apache-2.0
"""Prepare a private Glimmer model directory without modifying the user's OpenVINO export."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from .resources import OPENVINO_MODEL

# OpenVINO's published 1.0 IR has 128K positions. Earlier local exports
# may use a 64K window. The two releases share the same model_type.
RELEASE_BY_CONTEXT = {65536: "glimmer_1_0", 131072: "glimmer_1_0", 1048576: "glimmer_1_5"}


def language_model(source: Path, output: Path, config: dict, root: Path) -> None:
    """Supply residual locators only for old exports lacking this metadata."""
    tree = ET.parse(source)
    net = tree.getroot()
    info = net.find("rt_info")
    if info is None:
        info = ET.SubElement(net, "rt_info")
    if info.find("hidden_states_decoder_layers") is not None:
        output.symlink_to(root / OPENVINO_MODEL)
        return

    # These names and shapes are specific to the original Muse Glimmer 1.0 IR.
    layers = {}
    for layer in net.findall("./layers/layer[@type='Add']"):
        name = layer.get("name", "")
        match = re.search(r"(?:^|\.)layers\.(\d+)/aten::add/Add_1$", name)
        if not match:
            continue
        index = match[1]
        ports = layer.findall("./output/port")
        dims = [int(d.text) for d in ports[0].findall("dim")] if len(ports) == 1 else []
        if index in layers or len(dims) != 3 or dims[2] != config["hidden_size"]:
            raise ValueError(f"Ambiguous or invalid final residual for layer {index}")
        layers[index] = {"producer": name, "output_index": 0}
    if set(layers) != {str(i) for i in range(config["num_hidden_layers"])}:
        raise ValueError("Incomplete decoder residual metadata. Re-export the Glimmer target.")
    ET.SubElement(info, "hidden_states_decoder_layers", value=json.dumps({"layers": layers}))
    tree.write(output, encoding="utf-8", xml_declaration=True)


def stage_ir(directory: Path, target: Path, draft: Path | None, width: int) -> dict:
    """Keep the weights in place and override generation settings only for this worker."""
    root = target.absolute()
    config = json.loads((target / "config.json").read_text())
    if config.get("model_type") != "muse_glimmer":
        raise ValueError("Expected a Muse Glimmer OpenVINO target")
    generation = json.loads((target / "generation_config.json").read_text())
    generation.pop("num_assistant_tokens", None)
    if draft is not None:
        assistant = json.loads((draft / "config.json").read_text())
        spec = assistant.get("dflash_config", assistant)
        if not 1 <= width < spec["block_size"]:
            raise ValueError("Draft width must be positive and smaller than the block size")
        if "token_type_ids" not in (draft / "openvino_model.xml").read_text():
            raise ValueError("Re-export the assistant for OpenVINO GenAI 2026.5.1")
        if "DFlash2DraftModel" in assistant.get("architectures", []):
            for ext in ("xml", "bin"):
                if not (draft / f"openvino_markov_head_model.{ext}").is_file():
                    raise ValueError("Missing DFlash2 Markov head")
        generation["num_assistant_tokens"] = width
        language_model(
            target / OPENVINO_MODEL, directory / OPENVINO_MODEL, config["text_config"], root
        )
    for file in target.iterdir():
        if file.name == "generation_config.json" or (draft and file.name == OPENVINO_MODEL):
            continue
        if file.is_file() and file.suffix in {".json", ".xml", ".bin", ".jinja", ".model"}:
            (directory / file.name).symlink_to(root / file.name)
    (directory / "generation_config.json").write_text(json.dumps(generation, indent=2) + "\n")
    return config
