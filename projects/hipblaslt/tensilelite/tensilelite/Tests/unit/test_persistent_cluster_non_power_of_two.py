# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Code generation of persistent gfx1250 clusters with an axis that is not a power of two.

The kernel folds its work-group id into a cluster and a peer, counts the cluster blocks
of the problem, and maps a block and a peer back to a tile. With a power-of-two extent
that arithmetic is shifts and masks; any other extent multiplies, and divides by a
constant. These tests check which shapes are accepted and that their kernels assemble
within the register limit, with the barriers of a power-of-two cluster.
test_persistent_cluster_launch_gpu.py executes the arithmetic, and
test_scalar_static_divide.py the constant divide.
"""

import re

import pytest

from config_harness import (
    assert_assembles, assert_cluster_barrier_balanced, derive_states, emit_kernels_from_config,
)
from test_streamk_multicast import _write_variant

pytestmark = pytest.mark.unit

_MODES = ("DataParallel", "StreamK")
_ARCHS = ("gfx1250", "gfx1250-strict")
# 3 on the M axis, on the N axis, on one axis of a 2-D cluster, and on both.
_SHAPES = ((3, 1), (1, 3), (2, 3), (3, 2), (3, 3))
_SGPR_LIMIT = 106


def _config(tmp_path, mode, cluster, mapping=-1):
    return _write_variant(tmp_path, "%s_%dx%d_%d.yaml" % (mode, *cluster, mapping), fork_overrides={
        "TileProcessingStrategy": [mode], "ClusterDim": [list(cluster)],
        "ClusterAIDMapping": [mapping], "ScheduleIterAlg": [4],
        "MatrixInstruction": [[16, 16, 128, 1, 1, 2, 2, 2, 2]],
    })


@pytest.fixture(scope="module")
def emit(tmp_path_factory):
    """(mode, cluster, arch, mapping) -> (kernel name, assembly), emitted once per module."""
    cache = {}

    def get(mode, cluster, arch="gfx1250", mapping=-1):
        key = (mode, cluster, arch, mapping)
        if key not in cache:
            cfg = _config(tmp_path_factory.mktemp("cfg"), mode, cluster, mapping)
            (base, src, err), = emit_kernels_from_config(cfg, limit=1, arch=arch)
            assert err == 0, base
            cache[key] = (base, src)
        return cache[key]

    return get


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("mode", _MODES)
def test_shapes_are_derived(tmp_path, mode, arch):
    for cluster in _SHAPES + ((5, 3), (3, 5), (7, 2), (6, 2), (3, 4)):
        states = derive_states(_config(tmp_path, mode, cluster), arch=arch)
        assert states, (mode, cluster)
        assert all(state["ClusterDim"] == list(cluster) for state in states)


@pytest.mark.parametrize("mode", _MODES)
def test_unsupported_shapes_are_still_rejected(tmp_path, mode):
    """16 work-groups on one axis: the hardware cluster and the host library do not take it."""
    for cluster in ((16, 1), (1, 16)):
        assert derive_states(_config(tmp_path, mode, cluster)) == []


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("cluster", _SHAPES)
@pytest.mark.parametrize("mode", _MODES)
def test_kernel_assembles_within_the_scalar_register_limit(emit, mode, cluster, arch):
    base, src = emit(mode, cluster, arch)
    assert "STATIC_DIV: divisor=3" in src
    assert int(re.search(r"^\s*\.sgpr_count:\s*(\d+)", src, re.M).group(1)) <= _SGPR_LIMIT
    assert_assembles(src, base)


def _barriers(src):
    return [line.split()[:2] for line in src.splitlines() if line.startswith("s_barrier")]


@pytest.mark.parametrize("cluster,reference", (((3, 1), (4, 1)), ((2, 3), (2, 2)), ((3, 3), (2, 2))))
@pytest.mark.parametrize("mode", _MODES)
def test_cluster_barriers_pair_as_in_a_power_of_two_cluster(emit, mode, cluster, reference):
    """The extent changes arithmetic only: the same barriers, in the same order."""
    src = emit(mode, cluster)[1]
    assert _barriers(src) and _barriers(src) == _barriers(emit(mode, reference)[1])
    if mode == "DataParallel":
        assert_cluster_barrier_balanced(src, emit(mode, cluster)[0])


@pytest.mark.parametrize("mode", _MODES)
def test_power_of_two_cluster_has_no_divide(emit, mode):
    assert "STATIC_DIV" not in emit(mode, (2, 2))[1]


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("mode", _MODES)
def test_cluster_aid_mapping_assembles(emit, mode, arch):
    base, src = emit(mode, (3, 2), arch, mapping=-2)
    label = "label_ClusterAIDRemapEnd" if mode == "DataParallel" else "label_StreamKClusterAIDSections:"
    assert label in src
    assert int(re.search(r"^\s*\.sgpr_count:\s*(\d+)", src, re.M).group(1)) <= _SGPR_LIMIT
    assert_assembles(src, base)
