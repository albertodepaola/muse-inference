# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path


def resource_path(name: str) -> Path:
    source = Path(__file__).resolve()
    root = source.parents[3]
    if source == root / "python/src/muse_inference/resources.py":
        return root / name
    return source.parent / name


def native_dir() -> Path:
    return Path(__file__).with_name("_native")


def _provenance() -> dict:
    """The wheel's record of how its worker was built; empty without one."""
    try:
        provenance = json.loads((Path(__file__).with_name("_vendor") / "provenance.json").read_text())
    except (OSError, ValueError):
        return {}
    return provenance if isinstance(provenance, dict) else {}


def installed_backend() -> str | None:
    """The backend the packaged worker was built for, as the wheel's provenance records it."""
    return _provenance().get("backend")


def installed_rocm_version() -> str | None:
    """The ROCm release a ROCm wheel's worker was built against, as its provenance records it."""
    version = _provenance().get("rocm_version")
    return version if isinstance(version, str) else None


# Only these workers build ExecuTorch's native .ptn engine.
NATIVE_BACKENDS = {"rocm": "ROCm", "intel": "Intel Vulkan"}


def served_model_suffix() -> str:
    """The model format this build serves: .ptn for native builds, .pte for the CUDA and Metal builds."""
    return ".ptn" if installed_backend() in NATIVE_BACKENDS else ".pte"
