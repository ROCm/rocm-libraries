# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ClusterAIDMapping -2 on persistent StreamK spatial clusters.

The kernel reads its cluster's XCC once, in the prologue, and renumbers its StreamK
worker so that each AID's workers are contiguous. The stride and the end of the worker's
whole blocks are kept for the persistent loop. These tests check where that code is
emitted and what it reads; test_persistent_cluster_launch_gpu.py executes it.
"""

import re
from pathlib import Path

import pytest

from config_harness import (
    assert_assembles, derive_states, emit_kernels_from_config,
)
from test_streamk_multicast import _write_variant
from tensilelite.Components.WorkGroupMappingAlgos import streamKClusterAIDRemap

pytestmark = pytest.mark.unit

_ARCHS = ("gfx1250", "gfx1250-strict")
_CLUSTERS = ((2, 2), (4, 1))
_WORKER = "s[sgprWorkGroup0]"
_SECTIONS = "label_StreamKClusterAIDSections:"
_LAST = "// end of this worker's whole blocks"


def _config(tmp_path, cluster, mapping):
    return _write_variant(tmp_path, "streamk_%dx%d_%d.yaml" % (*cluster, -mapping), fork_overrides={
        "TileProcessingStrategy": ["StreamK"], "ClusterDim": [list(cluster)],
        "ClusterAIDMapping": [mapping], "ScheduleIterAlg": [4],
        "MatrixInstruction": [[16, 16, 128, 1, 1, 2, 2, 2, 2]],
    })


@pytest.fixture(scope="module")
def emit(tmp_path_factory):
    """(arch, cluster, mapping) -> (kernel name, assembly), emitted once per module."""
    cache = {}

    def get(arch="gfx1250", cluster=(2, 2), mapping=-2):
        key = (arch, cluster, mapping)
        if key not in cache:
            cfg = _config(tmp_path_factory.mktemp("cfg"), cluster, mapping)
            (base, src, err), = emit_kernels_from_config(cfg, limit=1, arch=arch)
            assert err == 0, base
            cache[key] = (base, src)
        return cache[key]

    return get


def _code(src):
    """Instruction and label lines, comments dropped."""
    lines = (line.split("//")[0].strip() for line in src.splitlines())
    return [line for line in lines if line and not line.startswith(("/*", "."))]


def _worker_block(src):
    """The worker numbering and its whole-block section: from the comment that opens it
    to the store of the section end."""
    lines = src.splitlines()
    opener = lines.index("/* number cluster workers by AID: one contiguous range of the workers per GL2 */")
    last = next(i for i in range(opener, len(lines)) if lines[i].endswith(_LAST))
    return _code("\n".join(lines[opener + 1:last + 1]))


@pytest.mark.parametrize("arch", _ARCHS)
def test_mapping_is_derived(tmp_path, arch):
    [state] = derive_states(_config(tmp_path, (2, 2), -2), arch=arch, limit_solutions=1)
    assert state["ClusterAIDMapping"] == -2
    assert state["TileProcessingStrategy"] == "StreamK"
    assert state["ClusterDim"] == [2, 2]
    assert streamKClusterAIDRemap(state)


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("cluster", _CLUSTERS)
def test_worker_is_numbered_once_in_the_prologue(emit, arch, cluster):
    base, src = emit(arch, cluster)
    assert_assembles(src, base)
    code = _code(src)
    messages = [i for i, line in enumerate(code) if line.startswith("s_sendmsg_rtn_b32")]
    assert len(messages) == 1, base
    end = code.index(_SECTIONS)
    # After the cluster fold, before the worker is saved as the persistent rank, and
    # ahead of the persistent loop and the first load.
    fold = next(i for i, line in enumerate(code) if line.startswith("s_lshr_b32 " + _WORKER + ", " + _WORKER))
    saved = next(i for i, line in enumerate(code) if line.endswith(", " + _WORKER) and line.startswith("v_mov_b32"))
    assert fold < messages[0] < end < saved < code.index("label_PersistentLoopStart:")
    assert not any(line.startswith("tensor_load_to_lds") for line in code[:end])
    block = _worker_block(src)
    # The XCC is Virtual_XCC_ID, bits [19:16] of the message, once the message has returned.
    message = next(i for i, line in enumerate(block) if line.startswith("s_sendmsg_rtn_b32"))
    xcc = re.fullmatch(r"s_sendmsg_rtn_b32 (s\d+), (135|sendmsg\(MSG_RTN_GET_SE_AID_ID\))", block[message]).group(1)
    assert block[message + 1:message + 3] == ["s_wait_kmcnt 0", f"s_bfe_u32 {xcc}, {xcc}, 0x40010"]
    assert any(re.fullmatch(r"s_lshr_b32 s\d+, s\[sgprWGM\], 0x16", line) for line in block), "AID count"
    assert any(re.fullmatch(r"s_bfe_u32 s\d+, s\[sgprWGM\], 0x60010", line) for line in block), "XCC count"


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("cluster", _CLUSTERS)
def test_worker_numbering_reads_the_parked_grid_and_streamk_tiles(emit, arch, cluster):
    """gfx1250 keeps skGrid and skTiles in VGPRs. The launch test holds them in SGPRs, so which
    parked constant each step reads back is checked here."""
    _, src = emit(arch, cluster)
    parked = {match[2]: match[1] for match in re.finditer(r"// Save (\w+) to VGPR (v\d+)$", src, re.MULTILINE)}
    assert {"skGrid", "skTiles"} <= set(parked.values())
    block = _worker_block(src)
    split = block.index(_SECTIONS)
    reads = [(i, parked[match[2]], match[1]) for i, line in enumerate(block)
             if (match := re.fullmatch(r"v_readfirstlane_b32 (s\d+), (v\d+)", line)) and match[2] in parked]
    assert [name for _, name, _ in reads] == ["skGrid", "skGrid", "skTiles"]
    (first, _, workers), (second, _, divisor), (third, _, streamkTiles) = reads
    assert first < split < second < third
    # f(s + Nc): the AID0 slots are counted over all Nc workers.
    assert any(re.fullmatch(rf"s_add_u32 {workers}, s\d+, {workers}", line) for line in block[first:split])
    # dpTiles = blocks - skTiles is what is dealt out, over Nc workers.
    whole = next(match[1] for line in block[third:]
                 if (match := re.fullmatch(rf"s_sub_u32 (s\d+), \1, {streamkTiles}", line)))
    divide = [line for line in block[third:] if line.startswith("v_cvt_f64_u32")]
    assert [line.rsplit(", ", 1)[1] for line in divide] == [divisor, whole]


@pytest.mark.parametrize("arch", _ARCHS)
def test_next_whole_block_uses_the_stride_and_end_of_the_worker(emit, arch):
    _, src = emit(arch)
    lines = src.splitlines()

    def parked(comment):
        [line] = [line for line in lines if line.endswith("// " + comment)]
        return re.match(r"v_mov_b32 (v\d+), s\d+", line).group(1)

    # The prologue parks both in VGPRs; the static cursor update reads them back.
    stride, end = parked("stride through the whole blocks"), parked(_LAST[3:])
    code = _code(src)
    update = code[code.index("label_SK_SplitUpdate:"):]
    update = update[:next(i for i, line in enumerate(update) if line.startswith("s_cbranch_scc1 label_SK_UpdateDone"))]
    held = {}
    for line in update:
        if match := re.fullmatch(r"v_readfirstlane_b32 (s\d+), (v\d+)", line):
            held[match.group(2)] = match.group(1)
    assert stride != end
    shift = rf"s_mul_i32 s\d+, {held[stride]}, s\d+"
    assert any(re.fullmatch(shift, line) for line in update), "shift = stride * iterations"
    assert re.fullmatch(rf"s_cmp_lt_u32 s\d+, {held[end]}", update[-1]), "still in this worker's whole blocks?"


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("cluster", _CLUSTERS)
def test_cluster_barriers_and_registers_are_unchanged(emit, arch, cluster):
    base, src = emit(arch, cluster)
    _, plain = emit(arch, cluster, mapping=-1)
    # The numbering holds no barrier and branches only to its own end, so it cannot put a
    # path around an arrive or a wait.
    block = _worker_block(src)
    assert not any(line.startswith("s_barrier") for line in block)
    branches = [line.split()[-1] for line in block if line.startswith(("s_branch", "s_cbranch"))]
    assert branches == [_SECTIONS[:-1]]
    # The kernel keeps the barriers of the kernel without the mapping, in the same order.
    barriers = [line for line in _code(src) if line.startswith("s_barrier")]
    assert barriers == [line for line in _code(plain) if line.startswith("s_barrier")]
    assert sum(line.startswith("s_barrier_signal -3") for line in barriers) >= 2

    def counts(source):
        return [int(re.search(r"^\s*\.%sgpr_count:\s*(\d+)" % reg, source, re.M).group(1)) for reg in "sv"]

    # The stride and end of the worker's whole blocks are parked in two VGPRs, as the
    # other persistent StreamK values are on gfx1250.
    (sgprs, vgprs), (plainSgprs, plainVgprs) = counts(src), counts(plain)
    assert sgprs == plainSgprs
    assert plainVgprs <= vgprs <= plainVgprs + 2


def test_disabled_mapping_emits_nothing(emit):
    src = emit(mapping=-1)[1]
    assert "s_sendmsg_rtn_b32" not in src
    assert _SECTIONS not in src
    assert _LAST not in src


def test_persistent_kernel_without_a_cluster_is_unchanged(tmp_path):
    # As in non-persistent kernels, the parameter has no effect without a cluster.
    sources = []
    for mapping in (-1, -2):
        cfg = _write_variant(tmp_path, "nocluster_%d.yaml" % -mapping, fork_overrides={
            "TileProcessingStrategy": ["StreamK"], "ClusterDim": [[1, 1]],
            "ClusterAIDMapping": [mapping], "ScheduleIterAlg": [4],
            "MatrixInstruction": [[16, 16, 128, 1, 1, 2, 2, 2, 2]]})
        (_base, src, err), = emit_kernels_from_config(cfg, limit=1, arch="gfx1250")
        assert err == 0
        # The parameter is part of the kernel name whenever it is set.
        sources.append([line for line in _code(src) if "Cijk_" not in line])
    assert sources[0] == sources[1]


def _state(**overrides):
    state = {
        "ClusterAIDMapping": -2,
        "ClusterDim": [2, 2],
        "TileProcessingStrategy": "StreamK",
        "WorkAssignment": "StaticGrid",
        "SpaceFillingAlgo": [],
        "ProblemType": {"FusedA2A": "None"},
    }
    state.update(overrides)
    return state


@pytest.mark.parametrize("overrides, remapped", [
    ({}, True),
    ({"ClusterDim": [4, 1]}, True),
    ({"ClusterDim": [1, 4]}, True),
    ({"ClusterAIDMapping": -1}, False),
    ({"ClusterDim": [1, 1]}, False),
    ({"WorkAssignment": "DynamicWorkQueue"}, False),
    ({"WorkAssignment": "Hybrid"}, False),
    ({"SpaceFillingAlgo": [0]}, False),
    ({"TileProcessingStrategy": "DataParallel"}, False),
    ({"TileProcessingStrategy": "None"}, False),
    ({"ProblemType": {"FusedA2A": "GemmA2A"}}, False),
])
def test_which_streamk_kernels_renumber_their_workers(overrides, remapped):
    assert streamKClusterAIDRemap(_state(**overrides)) == remapped


_GPU_CONFIG = Path(__file__).resolve().parents[1] / "common/streamk/gfx1250/static_streamk_cluster_aid_mapping.yaml"


@pytest.mark.parametrize("group, kernels", [(0, 6), (1, 2)])
def test_gpu_config_kernels_number_their_workers(group, kernels):
    results = emit_kernels_from_config(str(_GPU_CONFIG), limit=None, arch="gfx1250", size_group_index=group)
    assert len(results) == kernels
    for base, src, err in results:
        assert err == 0, base
        assert _SECTIONS in src, base
        assert_assembles(src, base)
