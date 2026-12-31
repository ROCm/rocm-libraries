# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ClusterAIDMapping -2 on persistent DataParallel spatial clusters.

The kernel reads its worker's XCC once, before the persistent loop, and stores the
starting XCC s of the launch. Every tile (and the PrefetchAcrossPersistent next-tile
setup) remaps its cluster block with xcc = (s + block) % X, X being the partition's
XCC count from internalArgs1, then flags and clamps padded peers at the remapped
position instead of exiting.
"""
from pathlib import Path
import re

import pytest
import yaml

from config_harness import assert_assembles, emit_kernels_from_config
from tensilelite.Components.WorkGroupMappingAlgos import persistentClusterAIDRemap

pytestmark = pytest.mark.unit
_CONFIG = Path(__file__).resolve().parents[1] / "common/streamk/gfx1250/data_parallel_cluster_aid_mapping.yaml"
_XCC_MSG = re.compile(r"^s_sendmsg_rtn_b32 s\[sgprClusterAIDStart\], (135|sendmsg\(MSG_RTN_GET_SE_AID_ID\))$")
_TILE_XCC = re.compile(r"^s_add_u32 s\d+, s\[sgprClusterAIDStart\], s\d+$")
_NUM_XCC = re.compile(r"^s_bfe_u32 s\d+, s\[sgprWGM\], 0x60010$")
_NUM_AID = re.compile(r"^s_lshr_b32 s\d+, s\[sgprWGM\], 0x16$")
_PHANTOM = "s_cselect_b32 s[sgprPersistentPhantomTile], 1, 0"


def _instructions(source):
    """Instruction text and labels of a kernel, without comments."""
    lines = [line.split("//", 1)[0].strip() for line in source.splitlines()]
    return [line for line in lines if line]


def _aid_config(tmp_path, mapping=-2):
    """The DataParallel YAML reduced to its ClusterAIDMapping group."""
    config = yaml.safe_load(_CONFIG.read_text())
    problem, *groups = config["BenchmarkProblems"][0]
    [group] = [g for g in groups if any("ClusterAIDMapping" in fork for fork in g["ForkParameters"])]
    for fork in group["ForkParameters"]:
        if "ClusterAIDMapping" in fork:
            fork["ClusterAIDMapping"] = [mapping]
    config["BenchmarkProblems"] = [[problem, group]]
    path = tmp_path / f"dp_cluster_aid_mapping_{-mapping}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _emit(config_path, expected):
    results = emit_kernels_from_config(config_path, limit=None, arch="gfx1250", canonical=False)
    assert len(results) == expected
    kernels = {}
    for name, source, error in results:
        assert error == 0, (name, error)
        cluster = tuple(map(int, re.search(r"_CD(\d+)_(\d+)_", source).groups()))
        pap = int(re.search(r"_PAP(\d)_", source).group(1))
        kernels[cluster, pap] = (name, source)
    return kernels


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    return _emit(_aid_config(tmp_path_factory.mktemp("aid")), 4)


@pytest.mark.parametrize("cluster", [(4, 4), (2, 2)])
@pytest.mark.parametrize("pap", [0, 1])
def test_start_xcc_is_read_once_and_every_tile_remaps(kernels, cluster, pap):
    name, source = kernels[cluster, pap]
    assert_assembles(source, name)
    instructions = _instructions(source)
    loop_start = instructions.index("label_PersistentLoopStart:")

    messages = [i for i, line in enumerate(instructions) if line.startswith("s_sendmsg_rtn_b32")]
    assert len(messages) == 1, name
    assert _XCC_MSG.match(instructions[messages[0]]), instructions[messages[0]]
    assert messages[0] < loop_start, "the XCC must be read once, outside the persistent loop"
    start = instructions[messages[0]:loop_start]
    assert any(_NUM_XCC.match(line) for line in start), "s is taken modulo the runtime XCC count"
    assert any(re.fullmatch(r"s_sub_u32 s\[sgprClusterAIDStart\], s\[sgprClusterAIDStart\], s\d+", line)
               for line in start), "s = (xcc - worker cluster) % X"

    # The loop remaps the current tile, plus the next tile when PrefetchAcrossPersistent
    # materializes it ahead of time. Each remap checks the runtime AID count, derives the
    # tile's xcc from s and its block, and only then flags and clamps padded peers.
    loop = instructions[loop_start:]
    remaps = [i for i, line in enumerate(loop) if _NUM_AID.match(line)]
    assert len(remaps) == (2 if pap else 1), name
    ends = [i for i, line in enumerate(loop) if re.fullmatch(r"label_ClusterAIDRemapEnd(_\d+)?:", line)]
    phantoms = [i for i, line in enumerate(loop) if line == _PHANTOM]
    assert len(ends) == len(phantoms) == len(remaps), name
    for remap, end, phantom in zip(remaps, ends, phantoms):
        assert remap < end < phantom, name
        assert any(_TILE_XCC.match(line) for line in loop[remap:end]), name
    # Padded peers stay in the loop: the only exit after the loop start is the kernel end.
    assert loop.count("s_endpgm") == 1, name


def test_mapping_disabled_emits_no_remap(tmp_path):
    for name, source in _emit(_aid_config(tmp_path, mapping=-1), 4).values():
        assert "s_sendmsg_rtn_b32" not in source, name
        assert "sgprClusterAIDStart" not in source, name
        assert "label_ClusterAIDRemapEnd" not in source, name
        assert _PHANTOM in _instructions(source), name


def _state(**overrides):
    state = {
        "ClusterAIDMapping": -2,
        "ClusterDim": [4, 4],
        "TileProcessingStrategy": "DataParallel",
        "WorkAssignment": "StaticGrid",
        "ReuseAcrossPersistent": 0,
        "SpaceFillingAlgo": [],
        "ProblemType": {"FusedA2A": "None"},
    }
    state.update(overrides)
    return state


@pytest.mark.parametrize("overrides, remapped", [
    ({}, True),
    ({"ClusterDim": [2, 2]}, True),
    ({"ClusterAIDMapping": -1}, False),
    ({"ClusterDim": [1, 1]}, False),
    ({"ClusterDim": [3, 1]}, False),
    ({"ReuseAcrossPersistent": 1}, False),
    ({"SpaceFillingAlgo": [0]}, False),
    ({"TileProcessingStrategy": "StreamK"}, True),
    ({"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"}, False),
    ({"TileProcessingStrategy": "None"}, False),
    ({"ProblemType": {"FusedA2A": "GemmA2A"}}, False),
])
def test_which_persistent_kernels_remap(overrides, remapped):
    assert persistentClusterAIDRemap(_state(**overrides)) == remapped
