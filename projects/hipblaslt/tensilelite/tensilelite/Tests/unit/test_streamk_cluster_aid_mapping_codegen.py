# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ClusterAIDMapping -2 on persistent StreamK spatial clusters (CPU only).

A static StreamK launch is one row of Nc hardware clusters, dispatched round-robin over
the X XCCs of the compute partition, and worker w takes the w-th range of the flat
iteration space. Each cluster reads its XCC once, in the prologue, and takes the worker
l that ClusterAIDRemap's numbering gives it (clusterAIDSplit): AID0's clusters take
workers [0, B), AID1's [B, Nc), so each AID works on one contiguous part of the
iteration space. The whole blocks ahead of the StreamK section are split the same way:
AID0's workers walk the first h of them with a stride of B, AID1's the rest with a
stride of Nc - B. The emitted code is run here, for every cluster of a launch, by a
small interpreter of its instructions, so the checks are on the arithmetic the kernel
performs rather than on its text.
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
_MASK = 0xFFFFFFFF


def _config(tmp_path, cluster, mapping):
    return _write_variant(tmp_path, "streamk_%dx%d_%d.yaml" % (*cluster, -mapping), fork_overrides={
        "TileProcessingStrategy": ["StreamK"], "ClusterDim": [list(cluster)],
        "ClusterAIDMapping": [mapping], "ScheduleIterAlg": [0],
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


def _parked(src):
    """Persistent constant name -> the VGPR it is parked in."""
    return {name: reg for reg, name in re.findall(r"^v_mov_b32 (v\d+), s\[sgpr(\w+)\]", src, re.M)}


def _worker_block(src):
    """The worker numbering and its whole-block section: from the comment that opens it
    to the store of the section end."""
    lines = src.splitlines()
    opener = lines.index("/* number cluster workers by AID: one contiguous range of the workers per GL2 */")
    last = next(i for i in range(opener, len(lines)) if lines[i].endswith(_LAST))
    return _code("\n".join(lines[opener + 1:last + 1]))


def _between(code, first, last):
    """code[first .. last], both given as the start of a line; last is the first match after first."""
    begin = next(i for i, line in enumerate(code) if line.startswith(first))
    end = next(i for i in range(begin, len(code)) if code[i].startswith(last))
    return code[begin:end + 1]




def _run(block, regs, xcc=None, vgprs=None):
    """Run a block of uniform scalar code; returns the register dict.

    regs maps operand text to value. VGPRs hold one value for every lane (the divides
    only ever see uniform values), and EXEC is all or no lanes. A branch to a label
    outside the block ends the run; "scc" in the result is the condition code there.
    """
    regs = dict(regs)
    regs.update(vgprs or {})
    scc, exec_on = None, True

    def pair(operand):
        match = re.fullmatch(r"s\[(\d+):(\d+)\]", operand)
        return ("s" + match.group(1), "s" + match.group(2)) if match else None

    def val(operand):
        if operand in regs:
            return regs[operand]
        if pair(operand):
            lo, hi = pair(operand)
            return regs[lo] | (regs[hi] << 32)
        return int(operand, 0) & _MASK

    def put(operand, value):
        if pair(operand):
            lo, hi = pair(operand)
            regs[lo], regs[hi] = value & _MASK, (value >> 32) & _MASK
        else:
            regs[operand] = value & _MASK

    pc = 0
    while pc < len(block):
        op, _, rest = block[pc].partition(" ")
        args = [arg.strip() for arg in rest.split(",")] if rest else []
        pc += 1
        if op.endswith(":") or op in ("s_wait_kmcnt", "s_wait_alu", "s_set_vgpr_msb", "s_nop"):
            continue
        if op in ("s_cbranch_scc0", "s_cbranch_scc1", "s_branch"):
            if op == "s_branch" or bool(scc) == (op == "s_cbranch_scc1"):
                if args[0] + ":" not in block:
                    break
                pc = block.index(args[0] + ":")
            continue
        if op.startswith("v_") and not op.startswith(("v_readfirstlane", "v_cmp")) and not exec_on:
            continue
        if op == "s_sendmsg_rtn_b32":
            assert args[1] in ("135", "sendmsg(MSG_RTN_GET_SE_AID_ID)")
            # [19:16] carries the virtual XCC; the rest is not the kernel's to read.
            regs[args[0]] = (0xA << 20) | (xcc << 16) | 0xBEEF
        elif op == "s_mov_b32" and args[0] == "exec_lo":
            exec_on = val(args[1]) != 0
        elif op in ("s_mov_b32", "v_readfirstlane_b32", "v_mov_b32"):
            regs[args[0]] = val(args[1])
        elif op == "v_cvt_f64_u32":
            regs[args[0]] = float(val(args[1]))
        elif op == "v_rcp_f64":
            regs[args[0]] = 1.0 / val(args[1])
        elif op == "v_mul_f64":
            regs[args[0]] = val(args[1]) * val(args[2])
        elif op == "v_cvt_u32_f64":
            regs[args[0]] = int(val(args[1]))
        elif op == "v_cmp_ge_u32":
            assert args[0] == "vcc_lo"
            regs["vcc_lo"] = int(val(args[1]) >= val(args[2]))
        elif op in ("s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_ge_u32", "s_cmp_gt_u32", "s_cmp_lt_u32", "s_cmp_le_u32"):
            a, b = val(args[0]), val(args[1])
            scc = {"eq": a == b, "lg": a != b, "ge": a >= b, "gt": a > b, "lt": a < b, "le": a <= b}[op[6:8]]
        elif op == "s_bfe_u32":
            # s_bfe_u32 dst, src, (width << 16) | offset
            a, b = val(args[1]), val(args[2])
            regs[args[0]] = (a >> (b & 0x1F)) & ((1 << ((b >> 16) & 0x7F)) - 1)
            scc = regs[args[0]] != 0
        elif op == "s_cselect_b32":
            regs[args[0]] = val(args[1]) if scc else val(args[2])
        elif op == "s_addc_u32":
            result = val(args[1]) + val(args[2]) + int(bool(scc))
            scc = result > _MASK
            regs[args[0]] = result & _MASK
        elif op in ("s_mul_hi_u32", "s_lshr_b64"):
            # the constant divide of a cluster extent that is not a power of two
            a, b = val(args[1]), val(args[2])
            put(args[0], (a * b) >> 32 if op == "s_mul_hi_u32" else a >> b)
        else:
            a, b = val(args[1]), val(args[2])
            result = {"s_and_b32": lambda: a & b, "s_lshr_b32": lambda: a >> b, "s_lshl_b32": lambda: a << b,
                      "s_add_u32": lambda: a + b, "s_sub_u32": lambda: a - b, "s_mul_i32": lambda: a * b,
                      "s_min_u32": lambda: min(a, b), "s_max_u32": lambda: max(a, b),
                      "v_mul_lo_u32": lambda: a * b, "v_sub_nc_u32": lambda: a - b,
                      "v_add_nc_u32": lambda: a + b}[op]()
            if op == "s_add_u32":
                scc = result > _MASK
            elif op == "s_sub_u32":
                scc = result < 0
            elif op in ("s_and_b32", "s_lshr_b32", "s_lshl_b32"):
                scc = (result & _MASK) != 0
            regs[args[0]] = result & _MASK
    regs["scc"] = scc
    return regs


def _internal_args1(aids, xccs):
    return (aids << 22) | (xccs << 16) | 1


def _xcc(c, start, xccs):
    return (c + start) % xccs


def _launch(src, clusters, blocks, skTiles, cluster):
    """Kernel arguments of a launch: Nc clusters over a row of blocks, one batch."""
    parked = _parked(src)
    cs, ck = cluster
    consts = {"s[sgprNumWorkGroups0]": blocks * cs, "s[sgprNumWorkGroups1]": ck, "s[sgprSizesFree+2]": 1}
    return consts, {parked["skGrid"]: clusters, parked["skTiles"]: skTiles}


def _workers(block, src, clusters, start, xccs, aids=2, blocks=None, skTiles=0, cluster=(2, 2)):
    """Hardware cluster -> (xcc, registers after the prologue) for one launch of Nc = clusters."""
    consts, vgprs = _launch(src, clusters, clusters if blocks is None else blocks, skTiles, cluster)
    out = {}
    for c in range(clusters):
        xcc = _xcc(c, start, xccs)
        regs = {**consts, _WORKER: c, "s[sgprWGM]": _internal_args1(aids, xccs)}
        out[c] = (xcc, _run(block, regs, xcc, vgprs))
    return out


def _ranks(workers):
    return {c: (xcc, regs[_WORKER]) for c, (xcc, regs) in workers.items()}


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
    assert any(re.fullmatch(r"s_lshr_b32 s\d+, s\[sgprWGM\], 0x16", line) for line in block), "AID count"
    assert any(re.fullmatch(r"s_bfe_u32 s\d+, s\[sgprWGM\], 0x60010", line) for line in block), "XCC count"


@pytest.mark.parametrize("cluster", _CLUSTERS)
def test_workers_form_one_contiguous_range_per_aid(emit, cluster):
    _, src = emit(cluster=cluster)
    block = _worker_block(src)
    for xccs in (8, 6):
        aid0 = (xccs + 1) // 2
        for clusters in (1, 5, 8, 16, 30, 40, 129):
            for start in range(xccs):
                workers = _ranks(_workers(block, src, clusters, start, xccs))
                ranks = [rank for _, rank in workers.values()]
                assert sorted(ranks) == list(range(clusters)), (xccs, clusters, start)
                split = sum(xcc < aid0 for xcc, _ in workers.values())
                for c, (xcc, rank) in workers.items():
                    assert (rank < split) == (xcc < aid0), (xccs, clusters, start, c)
                # Each AID keeps its clusters in dispatch order.
                for on_aid1 in (False, True):
                    own = [rank for xcc, rank in workers.values() if (xcc >= aid0) == on_aid1]
                    assert own == sorted(own)


@pytest.mark.parametrize("aids, xccs", [(1, 4), (1, 8), (0, 0), (4, 8)])
def test_other_partitions_keep_the_hardware_order(emit, aids, xccs):
    _, src = emit()
    block = _worker_block(src)
    for clusters in (8, 12):
        workers = _ranks(_workers(block, src, clusters, 3, xccs or 8, aids))
        assert [rank for _, rank in workers.values()] == list(range(clusters))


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


def _host_splits(clusters):
    """(blocks, skTiles) of the host's two-tile splits for Nc = clusters: none when only
    whole blocks are scheduled, one grid of StreamK blocks when the grid divides the
    blocks, and the remainder on top otherwise. The whole-block section is either empty
    or at least the grid."""
    return ((clusters, 0), (clusters + 3, 0), (5 * clusters + 7, 0), (3 * clusters, clusters),
            (4 * clusters + 5, clusters + 5), (7 * clusters + 1, clusters + 1), (clusters + 2, clusters + 2))


def _walk(src, cluster, clusters, blocks, skTiles, start, xccs, aids=2):
    """Every worker's whole blocks: hardware cluster -> (xcc, worker, [blocks]).

    Runs the worker numbering, the tree-reduction partition setup for the first block and
    the static cursor update for every later one.
    """
    code = _code(src)
    block = _worker_block(src)
    setup = _between(code, "label_SK_SplitInit:", "s_cbranch_scc1 label_SK_InitDone")
    update = _between(code, "label_SK_SplitUpdate:", "s_cbranch_scc1 label_SK_UpdateDone")
    cursor = "s[sgprPersistentIteration]"
    nextCursor = next(line.split()[1].rstrip(",") for line in update
                      if line.startswith("s_add_u32") and line.endswith(cursor))
    parked = _parked(src)
    iters = 5
    consts, vgprs = _launch(src, clusters, blocks, skTiles, cluster)
    vgprs[parked["ItersPerTile"]] = iters
    dpTiles = blocks - skTiles
    out = {}
    for c, (xcc, regs) in _workers(_worker_block(src), src, clusters, start, xccs, aids,
                                   blocks, skTiles, cluster).items():
        # The worker and its section bounds as the prologue left them.
        state = {**vgprs, parked["WorkGroup0"]: regs[_WORKER]}
        state.update({reg: value for reg, value in regs.items() if reg.startswith("v") and reg[1:].isdigit()})
        first = _run(setup, {**consts, cursor: regs[cursor]}, vgprs=state)
        seq = []
        if first["scc"]:
            at = first[cursor]
            while True:
                assert at % iters == 0 and at // iters < dpTiles, (clusters, blocks, skTiles, c)
                seq.append(at // iters)
                stepped = _run(update, {**consts, cursor: at}, vgprs=state)
                if not stepped["scc"]:
                    break
                at = stepped[nextCursor]
        out[c] = (xcc, regs[_WORKER], seq)
    return out


@pytest.mark.parametrize("cluster", _CLUSTERS)
def test_whole_block_section_is_split_between_the_aids(emit, cluster):
    _, src = emit(cluster=cluster)
    for xccs, starts in ((8, (0, 3, 6)), (6, (0, 5))):
        aid0 = (xccs + 1) // 2
        for clusters in (8, 16, 30):
            for blocks, skTiles in _host_splits(clusters):
                dpTiles = blocks - skTiles
                for start in starts:
                    owners = _walk(src, cluster, clusters, blocks, skTiles, start, xccs)
                    split = sum(xcc < aid0 for xcc, _, _ in owners.values())
                    h = dpTiles // clusters * split + min(dpTiles % clusters, split)
                    visits = sorted(b for _, _, seq in owners.values() for b in seq)
                    assert visits == list(range(dpTiles)), (xccs, clusters, blocks, skTiles, start)
                    for xcc, rank, seq in owners.values():
                        # One part per AID, and as many blocks as the plain walk gives the worker.
                        assert all((b >= h) == (xcc >= aid0) for b in seq), (xccs, clusters, blocks, start)
                        assert len(seq) == len(range(rank, dpTiles, clusters))


@pytest.mark.parametrize("aids", [1, 0])
def test_other_partitions_keep_the_plain_whole_block_walk(emit, aids):
    _, src = emit()
    for clusters, blocks, skTiles in ((12, 31, 7), (8, 9, 0), (16, 48, 16)):
        for c, (_, rank, seq) in _walk(src, (2, 2), clusters, blocks, skTiles, 3, 8, aids).items():
            assert rank == c and seq == list(range(c, blocks - skTiles, clusters))


def test_disabled_mapping_emits_nothing(emit):
    src = emit(mapping=-1)[1]
    assert "s_sendmsg_rtn_b32" not in src
    assert _SECTIONS not in src
    assert "end of this worker's part of the DP section" not in src


def test_persistent_kernel_without_a_cluster_is_unchanged(tmp_path):
    # As in non-persistent kernels, the parameter has no effect without a cluster.
    sources = []
    for mapping in (-1, -2):
        cfg = _write_variant(tmp_path, "nocluster_%d.yaml" % -mapping, fork_overrides={
            "TileProcessingStrategy": ["StreamK"], "ClusterDim": [[1, 1]],
            "ClusterAIDMapping": [mapping], "ScheduleIterAlg": [0],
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


@pytest.mark.parametrize("group, kernels", [(0, 8), (1, 3)])
def test_gpu_config_kernels_number_their_workers(group, kernels):
    results = emit_kernels_from_config(str(_GPU_CONFIG), limit=None, arch="gfx1250", size_group_index=group)
    assert len(results) == kernels
    for base, src, err in results:
        assert err == 0, base
        assert _SECTIONS in src, base
        assert_assembles(src, base)
