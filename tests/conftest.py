# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Small ET12 fixtures compiled with flatc 24.3.25, not a copy of the reader's layout.

To reproduce either fixture, put the JSON in its docstring in model.json and run:
    flatc -b third-party/executorch/schema/program.fbs model.json
    xxd -p model.pte
"""

import pytest


@pytest.fixture(autouse=True, scope="session")
def no_installed_backend():
    """Test as in a source checkout, whatever wheel is installed: the ROCm CI job installs the +rocm wheel,
    whose provenance would otherwise switch every test to its .ptn-only behaviour. Session-wide, so module
    fixtures see it too; a test that sets a backend itself overrides it."""
    from muse_inference import cli, download, glimmer

    with pytest.MonkeyPatch.context() as patch:
        for module in (cli, download, glimmer):
            if hasattr(module, "installed_backend"):
                patch.setattr(module, "installed_backend", lambda: None)
        yield


@pytest.fixture
def vision_pte():
    """{"execution_plan":[{"name":"forward"},{"name":"vision_encoder"}]}"""
    return bytes.fromhex("""
        10000000 45543132 08000800 00000400 08000000 04000000 02000000 2c000000
        04000000 e2ffffff 04000000 0e000000 76697369 6f6e5f65 6e636f64 65720000
        00000600 08000400 06000000 04000000 07000000 666f7277 61726400
    """)


@pytest.fixture
def text_pte():
    """{"execution_plan":[{"name":"forward","container_meta_type":{"encoded_inp_str":"vision_encoder"}},{"name":"vision_encoder_aux"}]}"""
    return bytes.fromhex("""
        10000000 45543132 08000800 00000400 08000000 04000000 02000000 30000000
        04000000 caffffff 04000000 12000000 76697369 6f6e5f65 6e636f64 65725f61
        75780000 08000e00 04000800 08000000 2c000000 0c000000 00000600 08000400
        06000000 04000000 0e000000 76697369 6f6e5f65 6e636f64 65720000 07000000
        666f7277 61726400
    """)
