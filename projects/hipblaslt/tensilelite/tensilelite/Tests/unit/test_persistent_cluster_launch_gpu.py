# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Execute the work assignment of persistent spatial clusters in small GPU kernels.

Each test emits the real prologue, tile activation and loop close of a persistent
kernel, launches one work-group per cluster peer, and records what every work-group is
told to compute. The spatial cluster itself is gfx1250 hardware: here the launch table
supplies the ids a cluster launch would have, and the XCC a cluster would run on.
"""

import struct
from collections import Counter
from contextlib import contextmanager

import numpy as np
import pytest
from rocisa.code import Module
from rocisa.container import ContinuousRegister, sgpr
from rocisa.instruction import SMovB32

from tensilelite.Common.DataType import DataType
from tensilelite.Component import Component
from tensilelite.Components import WorkGroupMappingAlgos
from tensilelite.Components.StreamK import StreamKTwoTileDPFirst
from tensilelite.Components.WorkAssignment import StaticGrid
from gpu_test_helpers import (
    GPU_MARKS, assemble_kernel, generate_kernel_asm, generate_load_params, init_rocisa, run_on_gpu,
)
from test_persistent_assignment_execution import _Writer

pytestmark = [pytest.mark.unit, *GPU_MARKS]

_ITERS = 4  # K iterations per tile
_UNWRITTEN = 0xFFFFFFFF
_LAUNCH_IDS = ("WorkGroup0", "WorkGroup1", "ClusterXCC")


@pytest.fixture(autouse=True)
def _gpu_instruction_set(_isolate_rocisa_state):
    init_rocisa(wavesize=64)


class _ClusterWriter(_Writer):
    def __init__(self, kernel, processing, registers):
        names = ("WorkGroup2", "NumWorkGroups0", "NumWorkGroups1", "PersistentPhantomTile",
                 "WGM", "TableOffset", "TraceOffset", "TraceStep", *_LAUNCH_IDS, *registers)
        super().__init__(kernel, processing.tileWork(kernel),
                         [("LaunchTable", 2), ("AddressFlags", 2), ("SizesFree", 3)] + [(n, 1) for n in names])
        # Free registers for the checkouts that may not grow the pool.
        self.sgprPool.checkIn(self.sgprPool.checkOut(24, "scratch"))

    @contextmanager
    def allocTmpSgprList(self, nums, alignments=None, tag=""):
        temps = [ContinuousRegister(self.sgprPool.checkOut(num, tag), num) for num in nums]
        try:
            yield temps
        finally:
            for temp in temps:
                self.sgprPool.checkIn(temp.idx)

    def isPersistentConstantsToVgprEnabled(self, kernel, name=None):
        return False

    def isPrefetchAcrossPersistentEnabled(self, kernel):
        return False

    def acquirePersistentConstSgpr(self, kernel, name):
        return name

    def releasePersistentConstSgpr(self, name):
        assert isinstance(name, str)


def _kernel(strategy, cluster, mapping=-1):
    return {"TileProcessingStrategy": strategy, "WorkAssignment": "StaticGrid",
            "ClusterDim": list(cluster), "ClusterBarrier": False, "ClusterAIDMapping": mapping,
            "SpaceFillingAlgo": [], "NumThreads": 64, "WavefrontSize": 64,
            "PrefetchGlobalRead": 0, "ReuseAcrossPersistent": 0,
            "ProblemType": {"NumIndicesC": 3, "NumIndicesFree": 2, "FusedA2A": "None",
                            "ComputeDataType": DataType("S")}}


def _run_launch(monkeypatch, tmp_path, kernel, processing, registers, inputs, outputs, launch, slots):
    """[one tuple of outputs per activated tile] for every work-group of the launch.

    launch holds each work-group's _LAUNCH_IDS. A trace that needs more than slots tiles
    stops there, so a broken loop fails instead of hanging the GPU.
    """
    writer = _ClusterWriter(kernel, processing, registers)
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: processing)
    monkeypatch.setattr(Component.XCCMapping, "find", lambda writer: lambda writer, kernel: Module("no XCC remap"))
    assignment = StaticGrid()
    initialize = assignment.initialize(writer, kernel, processing)
    activate = assignment.activateReservedOrAcquire(writer, kernel, processing, {}, {})
    close = assignment.closeLoop(writer, kernel)

    args = [("launch", 8, "global_buffer", "u32"), ("output", 8, "global_buffer", "u32")]
    loads = [("LaunchTable", 2, 0, "launch table"), (4, 2, 8, "output pointer")]
    for i, name in enumerate(inputs):
        args.append((f"input_{i}", 4, "by_value", "u32"))
        loads.append((name, 1, 16 + 4 * i, name))
    record = 4 * len(outputs)
    body = [str(generate_load_params(loads))]
    for i, name in enumerate(_LAUNCH_IDS):
        body += [f"s_mul_i32 s[sgprTableOffset], s2, {4 * len(_LAUNCH_IDS)}",
                 f"s_add_u32 s[sgprTableOffset], s[sgprTableOffset], {4 * i}",
                 f"s_load_dword s[sgpr{name}], s[sgprLaunchTable:sgprLaunchTable+1], s[sgprTableOffset]"]
        body.append("s_waitcnt lgkmcnt(0)")
    body += [f"s_mul_i32 s[sgprTraceOffset], s2, {slots * record}",
             "s_mov_b32 s[sgprTraceStep], 0",
             str(initialize),
             "label_PersistentLoopStart:",
             f"s_cmp_ge_u32 s[sgprTraceStep], {slots}",
             "s_cbranch_scc1 label_KernelEnd",
             str(activate),
             "s_mov_b64 exec, 1"]
    for i, name in enumerate(outputs):
        body += ["v_mov_b32 v1, s[sgprTraceOffset]",
                 f"v_mov_b32 v2, s[sgpr{name}]",
                 f"global_store_dword v1, v2, s[4:5] offset:{4 * i}",
                 "s_waitcnt vmcnt(0)"]
    body += ["s_mov_b64 exec, -1",
             f"s_add_u32 s[sgprTraceOffset], s[sgprTraceOffset], {record}",
             "s_add_u32 s[sgprTraceStep], s[sgprTraceStep], 1",
             str(close),
             "label_PersistentLoopClose:",
             "label_KernelEnd:"]
    asm = generate_kernel_asm("\n".join(body), writer, args, num_threads=64)
    (tmp_path / "launch.s").write_text(asm)
    co = str(tmp_path / "launch.co")
    assemble_kernel(asm, co)
    raw = run_on_gpu(co, len(launch) * slots * record, inputs=(np.array(launch, dtype=np.uint32),),
                     scalars=tuple(inputs.values()), num_threads=64, grid=len(launch))
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    traces = []
    for group in range(len(launch)):
        records = [words[at:at + len(outputs)] for at in range(
            group * slots * len(outputs), (group + 1) * slots * len(outputs), len(outputs))]
        done = next((i for i, r in enumerate(records) if r == (_UNWRITTEN,) * len(outputs)), slots)
        assert done < slots, f"work-group {group} did not leave the persistent loop"
        traces.append(records[:done])
    return traces


def _cluster_launch(cluster, clusters, xcc=lambda c: 0):
    """(cluster, peer) of every work-group, and its launch ids: the launch is (Cs * clusters, Ck, 1)."""
    cs, ck = cluster
    groups = [(c, peer) for c in range(clusters) for peer in range(cs * ck)]
    return groups, [(c * cs + peer % cs, peer // cs, xcc(c)) for c, peer in groups]


def _block_count(cluster, tiles):
    (cs, ck), (m, n, batches) = cluster, tiles
    return -(-m // cs) * -(-n // ck) * batches


def _peer_tile(cluster, tiles, block, peer):
    """(WorkGroup0, WorkGroup1, WorkGroup2, phantom) of a peer of a cluster block.

    Blocks run along M, then N, then the batches. A peer past the edge of the problem
    is a phantom that aliases the edge tile.
    """
    (cs, ck), (m, n, _) = cluster, tiles
    blocksM, blocksN = -(-m // cs), -(-n // ck)
    batch, inBatch = divmod(block, blocksM * blocksN)
    tileM = inBatch % blocksM * cs + peer % cs
    tileN = inBatch // blocksM * ck + peer // cs
    return min(tileM, m - 1), min(tileN, n - 1), batch, int(tileM >= m or tileN >= n)


def _streamk_ranges(clusters, skTiles, perTile):
    """Each worker's [start, end) of the StreamK section, in iterations.

    The section is cut into one range per worker, or, with uniform summation order and
    a whole number of workers per tile, every tile into the same ranges. The first
    ranges take the iterations that do not divide evenly.
    """
    perTile = perTile and skTiles and clusters % skTiles == 0
    sections = skTiles if perTile else 1
    workers = clusters // sections
    size, extra = divmod(skTiles * _ITERS // sections, workers)
    ranges = []
    for _ in range(sections):
        for i in range(workers):
            start = ranges[-1][1] if ranges else 0
            ranges.append((start, start + size + (i < extra)))
    return ranges


def _expected_workers(clusters, dpTiles, xcc, xccs, aids):
    """hardware cluster -> (worker, [whole blocks]).

    With two AIDs, the clusters on AID0 (the first half of the XCCs, rounded up) are
    numbered first, each AID in dispatch order. The whole blocks are cut in two at the
    number AID0's workers would take from a round-robin over all workers, and each AID
    deals its own part round-robin.
    """
    onAid1 = [aids == 2 and xcc(c) >= (xccs + 1) // 2 for c in range(clusters)]
    order = sorted(range(clusters), key=lambda c: onAid1[c])
    onAid0 = clusters - sum(onAid1)
    split = sum(len(range(worker, dpTiles, clusters)) for worker in range(onAid0))
    out = {}
    for worker, c in enumerate(order):
        part, position, members = ((range(split, dpTiles), worker - onAid0, clusters - onAid0) if onAid1[c]
                                   else (range(split), worker, onAid0))
        out[c] = worker, list(part[position::members])
    return out


# (cluster blocks (M, N, batches), tiles missing from the last block (M, N), clusters, StreamK blocks,
# (XCCs, AIDs), XCC of cluster 0). The host schedules no whole blocks, or at least one per cluster.
_STREAMK_LAUNCHES = {
    "streamk_only": ((3, 2, 1), (1, 0), 8, 6, (8, 2), 0),
    "streamk_only_fewer_clusters_than_xccs": ((2, 2, 1), (0, 0), 5, 4, (8, 2), 6),
    # 60 blocks leave 12 over for 16 clusters, more than the 8 that are on AID0.
    "whole_blocks_only": ((5, 6, 2), (1, 1), 16, 0, (8, 2), 3),
    "whole_blocks_then_streamk": ((4, 6, 2), (0, 0), 16, 16, (8, 2), 5),
    "uneven_whole_blocks_then_streamk": ((8, 7, 1), (1, 0), 16, 17, (8, 2), 0),
    "clusters_not_a_multiple_of_the_xccs": ((7, 11, 1), (0, 1), 30, 31, (8, 2), 7),
    "six_xccs": ((7, 7, 1), (0, 0), 16, 16, (6, 2), 4),
    "odd_xccs": ((7, 7, 1), (0, 0), 16, 16, (7, 2), 2),
    "one_aid": ((7, 7, 1), (0, 0), 16, 16, (4, 1), 1),
    "unknown_partition": ((7, 7, 1), (0, 0), 16, 16, (0, 0), 0),
}


def _problem_tiles(cluster, blocks, missing):
    """The (M, N, batches) tiles of a problem of that many blocks, whatever the cluster shape."""
    m, n = (count * size - min(short, size - 1) for count, size, short in zip(blocks, cluster, missing))
    return m, n, blocks[2]


@pytest.mark.parametrize("uniform_order", [0, 1])
@pytest.mark.parametrize("cluster,mapping", [((2, 2), -1), ((2, 2), -2), ((4, 1), -2)])
@pytest.mark.parametrize("name", _STREAMK_LAUNCHES)
def test_streamk_cluster_launch_computes_every_iteration_once(
    monkeypatch, tmp_path, name, cluster, mapping, uniform_order,
):
    shape, missing, clusters, skTiles, (xccs, aids), firstXcc = _STREAMK_LAUNCHES[name]
    tiles = _problem_tiles(cluster, shape, missing)
    blocks = _block_count(cluster, tiles)
    dpTiles = blocks - skTiles
    assert dpTiles == 0 or dpTiles >= clusters, "not a split the host makes"

    def xcc(c):
        return (firstXcc + c) % (xccs or 8)

    # The device supplies the XCC with a gfx1250 message; the launch table stands in for it.
    monkeypatch.setattr(WorkGroupMappingAlgos, "loadClusterXCC",
                        lambda module, dst: module.add(SMovB32(sgpr(dst), sgpr("ClusterXCC"))))
    inputs = {
        "NumWorkGroups0": tiles[0], "NumWorkGroups1": tiles[1], "SizesFree+2": tiles[2],
        "skGrid": clusters, "skTiles": skTiles, "ItersPerTile": _ITERS,
        "SKItersPerWG": skTiles * _ITERS // clusters,
        "MagicNumberItersPerTile": (1 << 32) // _ITERS, "MagicShiftItersPerTile": uniform_order << 29,
        "WGM": (aids << 22) | (xccs << 16) | 1,
        "AddressFlags+0": 1, "AddressFlags+1": 0, "Alpha": 0x3F800000,
    }
    registers = ("skGrid", "skTiles", "ItersPerTile", "SKItersPerWG", "MagicNumberItersPerTile",
                 "MagicShiftItersPerTile", "Alpha", "PersistentWorkGroupIndex", "PersistentIteration",
                 "PersistentIterationEnd", "StreamKLocalStart", "StreamKLocalEnd", "StreamKClusterPeer",
                 "ClusterAIDStep", "ClusterAIDEnd", "SkPartialIdx")
    outputs = ("PersistentWorkGroupIndex", "WorkGroup0", "WorkGroup1", "WorkGroup2",
               "PersistentPhantomTile", "StreamKLocalStart", "StreamKLocalEnd")
    groups, launch = _cluster_launch(cluster, clusters, xcc)
    traces = _run_launch(monkeypatch, tmp_path, _kernel("StreamK", cluster, mapping), StreamKTwoTileDPFirst(),
                         registers, inputs, outputs, launch, slots=blocks + 2)

    workers = _expected_workers(clusters, dpTiles, xcc, xccs, aids if mapping == -2 else 0)
    ranges = _streamk_ranges(clusters, skTiles, uniform_order)
    computed = Counter()
    for (c, peer), trace in zip(groups, traces):
        worker, wholeBlocks = workers[c]
        work = [(block, 0, _ITERS) for block in wholeBlocks]
        start, end = ranges[worker]
        while start < end:
            tile = start // _ITERS
            stop = min(end, (tile + 1) * _ITERS)
            work.append((dpTiles + tile, start - tile * _ITERS, stop - tile * _ITERS))
            start = stop
        assert trace == [(worker, *_peer_tile(cluster, tiles, block, peer), lo, hi)
                         for block, lo, hi in work], (c, peer)
        computed.update((m, n, batch, k) for _, m, n, batch, phantom, lo, hi in trace if not phantom
                        for k in range(lo, hi))
    assert computed == Counter({(m, n, batch, k): 1 for m in range(tiles[0]) for n in range(tiles[1])
                                for batch in range(tiles[2]) for k in range(_ITERS)})
