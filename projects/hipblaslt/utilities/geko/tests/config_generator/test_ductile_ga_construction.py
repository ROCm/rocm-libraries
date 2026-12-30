# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A generated gfx950 MXFP8 subtile config must construct the Ductile genetic algorithm.

The GA takes one sampling weight per entry of the expanded group dimension, so every group a geko config
emits has to stay one entry after Ductile expands list-valued group entries.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HIPBLASLT = Path(__file__).resolve().parents[4]
PROBE = Path(__file__).resolve().parent / "ductile_ga_probe.py"

SKINNY_SIZE = [1152, 32, 1, 5120]

MODES = {
    "1001": {},
    "1020": {"MX_A_2D": True},
}


@pytest.fixture(scope="module", params=sorted(MODES))
def probe_result(request, tmp_path_factory):
    """The probe's process result and the job config it configured, for the skinny MXFP8 TN shape."""
    if not (HIPBLASLT / "tensilelite" / "tensilelite").is_dir():
        pytest.skip("tensilelite is not in the tree")
    workload = {
        "TRANSA": "T",
        "TRANSB": "N",
        "DataType": "F8",
        "DestDataType": "B",
        "ComputeDataType": "S",
        "ARCH": "gfx950",
        "MX": True,
        "MX_BLOCK": 32,
        "MI_FILTER": 0,
        "Sizes": [SKINNY_SIZE],
        **MODES[request.param],
    }
    workdir = tmp_path_factory.mktemp(f"ga_{request.param}")
    result = subprocess.run(
        [sys.executable, str(PROBE), str(HIPBLASLT), json.dumps(workload), str(workdir)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    return result


@pytest.mark.cg_components
def test_ductile_ga_is_constructed_from_the_generated_config(probe_result) -> None:
    """Ductile builds its GA from the generated config, which needs one weight per group."""
    result = probe_result
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.cg_components
def test_group_weights_match_the_expanded_group_dimension(probe_result) -> None:
    """One sampling weight per group entry once Ductile has expanded list-valued entries."""
    counts = json.loads(probe_result.stdout.splitlines()[0])
    assert counts["weights"] == counts["groups"]
