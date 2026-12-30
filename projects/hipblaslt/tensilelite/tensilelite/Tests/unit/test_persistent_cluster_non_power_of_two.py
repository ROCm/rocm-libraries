# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Persistent gfx1250 clusters with an axis that is not a power of two.

Which shapes are accepted, and whether the kernels of the GPU configs assemble.
test_persistent_cluster_launch_gpu.py executes the arithmetic of the cluster extents.
"""

from pathlib import Path

import pytest

from config_harness import assert_assembles, derive_states, emit_kernels_from_config
from test_streamk_multicast import _write_variant

pytestmark = pytest.mark.unit

_GPU_CONFIGS = Path(__file__).resolve().parents[1] / "common/streamk/gfx1250"


@pytest.mark.parametrize("cluster, accepted", [
    ((3, 1), True), ((3, 5), True), ((7, 2), True),
    # The hardware cluster and the host library take at most 15 x 8 work-groups.
    ((16, 1), False), ((1, 16), False),
])
@pytest.mark.parametrize("mode", ["DataParallel", "StreamK"])
def test_which_cluster_shapes_are_accepted(tmp_path, mode, cluster, accepted):
    config = _write_variant(tmp_path, "cluster.yaml", fork_overrides={
        "TileProcessingStrategy": [mode], "ClusterDim": [list(cluster)]})
    states = derive_states(config, arch="gfx1250")
    assert bool(states) == accepted
    assert all(state["ClusterDim"] == list(cluster) for state in states)


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1250-strict"])
@pytest.mark.parametrize("config, group, kernels", [
    ("data_parallel_cluster_non_power_of_two", 0, 10),
    ("data_parallel_cluster_aid_mapping", 0, 6),
    ("static_streamk_cluster_non_power_of_two", 0, 5),
    ("static_streamk_cluster_non_power_of_two", 1, 2),
])
def test_gpu_config_kernels_assemble(config, group, kernels, arch):
    results = emit_kernels_from_config(_GPU_CONFIGS / f"{config}.yaml", limit=None, arch=arch, size_group_index=group)
    assert len(results) == kernels
    for base, src, err in results:
        assert err == 0, base
        assert_assembles(src, base)
