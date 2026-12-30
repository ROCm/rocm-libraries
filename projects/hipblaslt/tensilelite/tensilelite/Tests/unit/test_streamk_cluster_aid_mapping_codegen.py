# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ClusterAIDMapping -2 on persistent StreamK spatial clusters.

Which kernels renumber their workers, and whether the kernels of the GPU config assemble.
test_persistent_cluster_launch_gpu.py executes the numbering.
"""

from pathlib import Path

import pytest

from config_harness import assert_assembles, derive_states, emit_kernels_from_config
from tensilelite.Components.WorkGroupMappingAlgos import streamKClusterAIDRemap

pytestmark = pytest.mark.unit

_GPU_CONFIG = Path(__file__).resolve().parents[1] / "common/streamk/gfx1250/static_streamk_cluster_aid_mapping.yaml"


@pytest.mark.parametrize("overrides, remapped", [
    ({}, True),
    ({"ClusterAIDMapping": -1}, False),
    ({"ClusterDim": [1, 1]}, False),
    ({"WorkAssignment": "DynamicWorkQueue"}, False),
    ({"SpaceFillingAlgo": [0]}, False),
    ({"TileProcessingStrategy": "DataParallel"}, False),
    ({"ProblemType": {"FusedA2A": "GemmA2A"}}, False),
])
def test_which_streamk_kernels_renumber_their_workers(overrides, remapped):
    state = derive_states(_GPU_CONFIG, arch="gfx1250", limit_solutions=1)[0]
    assert streamKClusterAIDRemap({**state, **overrides}) == remapped


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1250-strict"])
@pytest.mark.parametrize("group, kernels", [(0, 8), (1, 3)])
def test_gpu_config_kernels_assemble(group, kernels, arch):
    results = emit_kernels_from_config(_GPU_CONFIG, limit=None, arch=arch, size_group_index=group)
    assert len(results) == kernels
    for base, src, err in results:
        assert err == 0, base
        assert_assembles(src, base)
