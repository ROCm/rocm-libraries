# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Persistent gfx1250 cluster kernels with a ClusterDim axis that is not a power of two (CPU only).

A persistent launch is one row of Nc hardware clusters of Cs x Ck work-groups.
The kernel folds its work-group id into a cluster and a peer, counts the cluster
blocks of the problem, and maps a block and a peer back to a tile. With a
power-of-two extent that arithmetic is shifts and masks; any other extent
multiplies, and divides by a constant.

The emitted arithmetic is run here by a small interpreter, for every work-group
of a launch and every block it is given, and compared with the geometry it has
to implement: each tile is produced exactly once, peers past the edge of the
problem are marked as phantoms, and the peers of a cluster stay on one block.
"""

import re
import struct

import pytest

from rocisa.container import ContinuousRegister
from rocisa.functions import scalarStaticDivideAndRemainder

from config_harness import (
    assert_assembles, assert_cluster_barrier_balanced, derive_states, emit_kernels_from_config,
)
from test_streamk_multicast import _write_variant

pytestmark = pytest.mark.unit

_MODES = ("DataParallel", "StreamK")
_ARCHS = ("gfx1250", "gfx1250-strict")
# 3 on the M axis, on the N axis, on one axis of a 2-D cluster, and on both.
_SHAPES = ((3, 1), (1, 3), (2, 3), (3, 2), (3, 3))
_MASK = 0xFFFFFFFF
_SGPR_LIMIT = 106


def _config(tmp_path, mode, cluster, mapping=-1):
    return _write_variant(tmp_path, "%s_%dx%d_%d.yaml" % (mode, *cluster, mapping), fork_overrides={
        "TileProcessingStrategy": [mode], "ClusterDim": [list(cluster)],
        "ClusterAIDMapping": [mapping], "ScheduleIterAlg": [0],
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


# --- a small interpreter of the emitted arithmetic ---------------------------

def _code(lines):
    """Instruction and label lines, comments dropped."""
    lines = (line.split("//")[0].strip() for line in lines)
    return [line for line in lines if line and not line.startswith(("/*", "."))]


def _span(src, first, last, lead=0):
    """Code from the first line that mentions `first` (and `lead` lines before it) to the next that mentions `last`."""
    lines = src.splitlines()
    begin = next(i for i, line in enumerate(lines) if first in line)
    end = next(i for i in range(begin, len(lines)) if last in lines[i])
    return _code(lines[begin - lead:end + 1])


def _f32(value):
    """value rounded to a float32, as its bit pattern."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _float(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _run(block, regs, xcc=None):
    """Run a block on a dict of operand text -> 32-bit value; returns the dict.

    Vector instructions act on lane 0 and honour exec_lo. A branch to a label
    outside the block ends the run. A read of a register that was never written
    is an error, so a block cannot depend on state the test did not supply.
    """
    regs = {"exec_lo": _MASK, **regs}
    scc = None

    def pair(operand):
        match = re.fullmatch(r"s\[(\d+):(\d+)\]", operand)
        return ("s" + match.group(1), "s" + match.group(2)) if match else None

    def signed(value):
        return value - (1 << 32) if value >> 31 else value

    def val(operand):
        if pair(operand):
            lo, hi = pair(operand)
            return regs[lo] | (regs[hi] << 32)
        if operand[0] in "sv" or operand in ("exec_lo", "vcc_lo"):
            return regs[operand]
        if operand == "-1":
            return _MASK
        return int(operand, 0) & _MASK

    def put(operand, value):
        if pair(operand):
            lo, hi = pair(operand)
            regs[lo], regs[hi] = value & _MASK, (value >> 32) & _MASK
        else:
            regs[operand] = value & _MASK

    scalar = {
        "s_and_b32": lambda a, b: a & b, "s_lshr_b32": lambda a, b: a >> b,
        "s_lshl_b32": lambda a, b: a << b, "s_add_u32": lambda a, b: a + b,
        "s_sub_u32": lambda a, b: a - b, "s_mul_i32": lambda a, b: a * b,
        "s_mul_hi_u32": lambda a, b: (a * b) >> 32, "s_min_u32": min, "s_max_u32": max,
        "s_lshr_b64": lambda a, b: a >> b, "s_xor_b32": lambda a, b: a ^ b,
        "s_bfe_u32": lambda a, b: (a >> (b & 0x1F)) & ((1 << ((b >> 16) & 0x7F)) - 1),
    }
    vector = {
        "v_mul_lo_u32": lambda a, b: a * b, "v_mul_hi_u32": lambda a, b: (a * b) >> 32,
        "v_sub_nc_u32": lambda a, b: a - b, "v_add_nc_u32": lambda a, b: a + b,
        "v_sub_u32": lambda a, b: a - b, "v_add_u32": lambda a, b: a + b,
        "v_mul_f32": lambda a, b: _f32(_float(a) * _float(b)),
    }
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
        elif op == "s_sendmsg_rtn_b32":
            assert args[1] == "135"
            put(args[0], (xcc << 16) | 0xBEEF)
        elif op in ("s_mov_b32", "v_readfirstlane_b32"):
            put(args[0], val(args[1]))
        elif op in ("s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_ge_u32", "s_cmp_gt_u32", "s_cmp_lt_u32",
                    "s_cmp_le_u32", "s_cmp_gt_i32"):
            a, b = val(args[0]), val(args[1])
            if op.endswith("i32"):
                a, b = signed(a), signed(b)
            scc = {"eq": a == b, "lg": a != b, "ge": a >= b, "gt": a > b, "lt": a < b, "le": a <= b}[op[6:8]]
        elif op == "s_abs_i32":
            put(args[0], abs(signed(val(args[1]))))
        elif op == "s_addc_u32":
            result = val(args[1]) + val(args[2]) + int(bool(scc))
            scc = result > _MASK
            put(args[0], result)
        elif op == "v_cvt_f64_u32":
            regs[args[0]] = float(val(args[1]))
        elif op == "v_rcp_f64":
            regs[args[0]] = 1.0 / regs[args[1]]
        elif op == "v_mul_f64":
            regs[args[0]] = regs[args[1]] * regs[args[2]]
        elif op == "v_cvt_u32_f64":
            put(args[0], int(regs[args[1]]))
        elif op == "s_cselect_b32":
            put(args[0], val(args[1]) if scc else val(args[2]))
        elif op == "s_cmov_b32":
            if scc:
                put(args[0], val(args[1]))
        elif op in scalar:
            result = scalar[op](val(args[1]), val(args[2]))
            if op == "s_add_u32":
                scc = result > _MASK
            elif op == "s_sub_u32":
                scc = result < 0
            elif op in ("s_and_b32", "s_lshr_b32", "s_lshl_b32", "s_lshr_b64", "s_bfe_u32"):
                scc = (result & (_MASK if op != "s_lshr_b64" else (1 << 64) - 1)) != 0
            put(args[0], result)
        elif op == "v_cmp_ge_u32":
            regs[args[0]] = int(val(args[1]) >= val(args[2]))
        elif op in ("v_add_u32", "v_sub_u32") and len(args) == 4:
            # v_add_u32 dst, vcc, a, b: the carry-out form
            if regs["exec_lo"] & 1:
                put(args[0], val(args[2]) + val(args[3]) if op == "v_add_u32" else val(args[2]) - val(args[3]))
        elif op.startswith("v_"):
            if not regs["exec_lo"] & 1:
                continue
            if op == "v_mov_b32":
                put(args[0], val(args[1]))
            elif op == "v_cvt_f32_u32":
                put(args[0], _f32(float(val(args[1]))))
            elif op == "v_rcp_iflag_f32":
                put(args[0], _f32(1.0 / _float(val(args[1]))))
            elif op == "v_cvt_u32_f32":
                put(args[0], min(max(int(_float(val(args[1]))), 0), _MASK))
            else:
                put(args[0], vector[op](val(args[1]), val(args[2])))
        else:
            raise AssertionError("instruction not modelled: " + block[pc - 1])
    regs["scc"] = scc
    return regs


def _sgpr(name):
    return "s[sgpr%s]" % name


_WG0, _WG1, _WG2 = _sgpr("WorkGroup0"), _sgpr("WorkGroup1"), _sgpr("WorkGroup2")
_NWG0, _NWG1, _BATCH = _sgpr("NumWorkGroups0"), _sgpr("NumWorkGroups1"), _sgpr("SizesFree+2")
_PHANTOM, _PEER = _sgpr("PersistentPhantomTile"), _sgpr("StreamKClusterPeer")

# Tiles along M and N, and batches. Edges that end inside a cluster, problems
# narrower than one cluster, and whole numbers of clusters.
_PROBLEMS = ((1, 1, 1), (2, 5, 1), (3, 3, 2), (4, 7, 1), (6, 6, 3), (7, 4, 2), (10, 11, 1), (9, 12, 2))


def _blocks(cluster, problem):
    (cs, ck), (m, n, batch) = cluster, problem
    blocksM, blocksN = -(-m // cs), -(-n // ck)
    return blocksM, blocksN, blocksM * blocksN * batch


def _expected(cluster, problem, block, peer):
    """Registers the tile mapping has to leave for a block and a peer, and the tile it stands for."""
    (cs, ck), (m, n, _) = cluster, problem
    blocksM, blocksN, _ = _blocks(cluster, problem)
    tileM = (block % blocksM) * cs + peer % cs
    tileN = (block // blocksM % blocksN) * ck + peer // cs
    batch = block // (blocksM * blocksN)
    phantom = tileM >= m or tileN >= n
    return {_WG0: min(tileM, m - 1), _WG1: min(tileN, n - 1), _WG2: batch, _PHANTOM: int(phantom)}, \
        None if phantom else (tileM, tileN, batch)


# --- generation --------------------------------------------------------------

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
    return [line.split()[:2] for line in _code(src.splitlines()) if line.startswith("s_barrier")]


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


# --- the constant divide -----------------------------------------------------

def test_constant_divide_is_exact_for_every_cluster_extent():
    """Extents up to 16 work-groups, and the 8 clusters per XCC round of ClusterAIDMapping."""
    divisors = [d for d in range(3, 17) if d & (d - 1)] + [8 * p for p in (3, 6, 9, 12, 15)]
    for divisor in divisors:
        module = scalarStaticDivideAndRemainder(
            qReg=1, rReg=2, dReg=0, divisor=divisor,
            tmpSgprRes=ContinuousRegister(idx=4, size=2))
        block = _code(str(module).splitlines())
        edges = [k * divisor + d for k in (1, 2, 1000, (1 << 22) // divisor) for d in (-1, 0, 1)]
        for dividend in list(range(4 * divisor)) + edges + [(1 << 24) - 1, 1 << 24]:
            out = _run(block, {"s0": dividend})
            assert (out["s1"], out["s2"]) == divmod(dividend, divisor), (divisor, dividend)


# --- DataParallel ------------------------------------------------------------

@pytest.mark.parametrize("cluster", _SHAPES)
def test_data_parallel_visits_every_tile_once(emit, cluster):
    src = emit("DataParallel", cluster)[1]
    cs, ck = cluster
    peers = cs * ck
    fold = _span(src, "DP fold: peerX", "Save mapped persistent rank")
    count = _span(src, "blocksM = ceil(nwg0 / Cs)", "totalTiles = blocks * Cs*Ck", lead=1)
    mapping = _span(src, "Map cluster-block index to wg0/1/2", "clamp N tile to the edge")
    cursor = _sgpr("NextTile")
    total = count[-1].split()[1].rstrip(",")

    for problem in _PROBLEMS:
        m, n, batch = problem
        blocks = _blocks(cluster, problem)[2]
        bound = _run(count, {_NWG0: m, _NWG1: n, _BATCH: batch})[total]
        assert bound == blocks * peers
        for clusters in (1, 2, 5, 8):
            seen = {}
            for c in range(clusters):
                steps = None
                for peer in range(peers):
                    # The launch is (Cs * clusters, Ck, 1).
                    rank = _run(fold, {_WG0: c * cs + peer % cs, _WG1: peer // cs})[cursor]
                    assert rank == c * peers + peer
                    walk = range(rank, bound, clusters * peers)
                    for index in walk:
                        want, tile = _expected(cluster, problem, index // peers, peer)
                        out = _run(mapping, {cursor: index, _NWG0: m, _NWG1: n})
                        assert {name: out[name] for name in want} == want, (problem, clusters, index)
                        if tile is not None:
                            seen[tile] = seen.get(tile, 0) + 1
                    # Multicast partners take the same blocks.
                    blocksOfPeer = [index // peers for index in walk]
                    assert steps in (None, blocksOfPeer)
                    steps = blocksOfPeer
            assert seen == {(i, j, b): 1 for i in range(m) for j in range(n) for b in range(batch)}, \
                (problem, clusters)


# --- StreamK -----------------------------------------------------------------

@pytest.mark.parametrize("cluster", _SHAPES)
def test_streamk_peers_cover_every_block(emit, cluster):
    src = emit("StreamK", cluster)[1]
    cs, ck = cluster
    peers = cs * ck
    fold = _span(src, "cluster peerX", "Save mapped persistent rank")
    mapping = _span(src, "Map cluster-block index to wg0/1/2", "clamp N tile to the edge")
    worker = fold[-1].split()[-1]
    # The block is the dividend of the first divide of the mapping.
    block = next(re.match(r"v_mul_hi_u32 v\d+, (s\S+), v\d+", line) for line in mapping
                 if re.match(r"v_mul_hi_u32 v\d+, s", line)).group(1)

    for c in range(9):
        for peer in range(peers):
            out = _run(fold, {_WG0: c * cs + peer % cs, _WG1: peer // cs})
            assert (out[worker], out[_PEER]) == (c, peer)

    for problem in _PROBLEMS:
        m, n, batch = problem
        seen = {}
        for index in range(_blocks(cluster, problem)[2]):
            for peer in range(peers):
                want, tile = _expected(cluster, problem, index, peer)
                out = _run(mapping, {block: index, _PEER: peer, _NWG0: m, _NWG1: n})
                assert {name: out[name] for name in want} == want, (problem, index, peer)
                if tile is not None:
                    seen[tile] = seen.get(tile, 0) + 1
        assert seen == {(i, j, b): 1 for i in range(m) for j in range(n) for b in range(batch)}, problem


@pytest.mark.parametrize("cluster", _SHAPES)
def test_streamk_partial_slots_are_one_per_worker_and_peer(emit, cluster):
    """Flag and workspace slots: producer cluster * peers + peer."""
    src = emit("StreamK", cluster)[1]
    peers = cluster[0] * cluster[1]
    slots = [i for i, line in enumerate(src.splitlines()) if "producer cluster * peers" in line]
    assert slots
    for at in slots:
        block = _code(src.splitlines()[at:at + 2])
        dst, producer = (arg.strip() for arg in block[0].partition(" ")[2].split(",")[:2])
        assert block[1].startswith("s_add_u32 %s, %s, %s" % (dst, dst, _PEER))
        got = {_run(block, {producer: worker, _PEER: peer})[dst]
               for worker in range(11) for peer in range(peers)}
        assert got == set(range(11 * peers))


# --- ClusterAIDMapping -------------------------------------------------------

@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("mode", _MODES)
def test_cluster_aid_mapping_assembles(emit, mode, arch):
    base, src = emit(mode, (3, 2), arch, mapping=-2)
    label = "label_ClusterAIDRemapEnd" if mode == "DataParallel" else "label_StreamKClusterAIDSections:"
    assert label in src
    assert int(re.search(r"^\s*\.sgpr_count:\s*(\d+)", src, re.M).group(1)) <= _SGPR_LIMIT
    assert_assembles(src, base)


_GSU, _ARGS1, _START = _sgpr("GSU"), _sgpr("WGM"), _sgpr("ClusterAIDStart")


def _remap(src):
    """ClusterAIDRemap of a persistent DataParallel kernel: its code up to the end label,
    the register that holds the decoded WGM, and the macro tile."""
    lines = src.splitlines()
    begin = next(i for i, line in enumerate(lines) if "remap clusters onto AIDs" in line)
    end = next(i for i in range(begin, len(lines)) if re.match(r"label_ClusterAIDRemapEnd(_\d+)?:", lines[i]))
    block = _code(lines[begin:end + 1])
    wgm = next(line.split(",")[-1].strip() for line in block if line.startswith("s_abs_i32"))
    tile = tuple(map(int, re.search(r"_MT(\d+)x(\d+)x", src).groups()))
    return block, wgm, tile


def _remapped(remap, cluster, grid, problem, position, peer, xccs, aids, start, wgm):
    """The cluster and peer the remap leaves for the cluster at position of the grid."""
    block, wgmReg, _ = remap
    (cs, ck), (cx, cy), (px, py) = cluster, position, peer
    regs = {_WG0: cx * cs + px, _WG1: cy * ck + py, _NWG0: problem[0], _NWG1: problem[1], _GSU: 1,
            _ARGS1: (aids << 22) | (xccs << 16), _START: start, wgmReg: wgm & _MASK}
    out = _run(block, regs)
    (ncx, npx), (ncy, npy) = divmod(out[_WG0], cs), divmod(out[_WG1], ck)
    return (ncx, ncy), (npx, npy)


# Cluster grids (Cx, Cy): taller and wider than square, square, and one row or column.
_GRIDS = ((5, 12), (12, 5), (7, 7), (1, 9), (9, 1), (16, 3))


@pytest.mark.parametrize("cluster", ((3, 1), (3, 2), (2, 3), (3, 3)))
def test_data_parallel_aid_remap_matches_a_power_of_two_cluster(emit, cluster):
    """The remap orders clusters, not work-groups: a 3-wide cluster grid is remapped as a
    [2, 2] grid of the same shape is, and every peer keeps its place in the cluster."""
    remap = _remap(emit("DataParallel", cluster, mapping=-2)[1])
    reference = _remap(emit("DataParallel", (2, 2), mapping=-2)[1])
    assert any(line.startswith("s_mul_hi_u32") for line in remap[0]), "constant divide by the extent"
    assert not any(line.startswith("s_mul_hi_u32") for line in reference[0])
    (cs, ck), (mt0, mt1) = cluster, remap[2]
    assert reference[2] == remap[2]
    compared = 0
    for grid in _GRIDS:
        cx, cy = grid
        # Tiles of the 3-wide problem end inside the last cluster; the reference has whole clusters.
        problem = (cx * cs - (cs - 1) // 2, cy * ck - (ck - 1) // 2)
        twin = (cx * 2, cy * 2)
        # The remap splits the dim of the larger operand; compare only where both agree.
        if (problem[0] * mt0 <= problem[1] * mt1) != (twin[0] * mt0 <= twin[1] * mt1):
            continue
        for xccs, aids, start in ((8, 2, 0), (8, 2, 5), (6, 2, 1), (8, 1, 3)):
            for wgm in (1, 2, -3):
                seen = set()
                for y in range(cy):
                    for x in range(cx):
                        peer = (x % cs, y % ck)
                        got, kept = _remapped(remap, cluster, grid, problem, (x, y), peer, xccs, aids, start, wgm)
                        want, _ = _remapped(reference, (2, 2), grid, twin, (x, y), (0, 0), xccs, aids, start, wgm)
                        assert got == want and kept == peer, (grid, xccs, aids, start, wgm, (x, y))
                        seen.add(got)
                assert seen == {(x, y) for x in range(cx) for y in range(cy)}
                compared += 1
    assert compared >= 3 * 12


@pytest.mark.parametrize("cluster", ((3, 1), (3, 2)))
def test_streamk_aid_workers_split_the_whole_blocks(emit, cluster):
    """StreamK numbers its logical workers by AID after the fold, which does not depend on
    the cluster extents: one contiguous range of workers and of whole blocks per AID."""
    import test_streamk_cluster_aid_mapping_codegen as aid

    src = emit("StreamK", cluster, mapping=-2)[1]
    block = aid._worker_block(src)
    for xccs in (8, 6):
        aid0 = (xccs + 1) // 2
        for clusters in (5, 16, 21, 42):
            for start in (0, 3):
                workers = aid._ranks(aid._workers(block, src, clusters, start, xccs, cluster=cluster))
                assert sorted(rank for _, rank in workers.values()) == list(range(clusters))
                split = sum(xcc < aid0 for xcc, _ in workers.values())
                assert all((rank < split) == (xcc < aid0) for xcc, rank in workers.values())
    for clusters in (16, 21):
        for blocks, skTiles in aid._host_splits(clusters):
            dpTiles = blocks - skTiles
            owners = aid._walk(src, cluster, clusters, blocks, skTiles, 3, 8)
            split = sum(xcc < 4 for xcc, _, _ in owners.values())
            h = dpTiles // clusters * split + min(dpTiles % clusters, split)
            assert sorted(b for _, _, seq in owners.values() for b in seq) == list(range(dpTiles))
            assert all((b >= h) == (xcc >= 4) for xcc, _, seq in owners.values() for b in seq)
