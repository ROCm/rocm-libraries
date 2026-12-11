################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################

"""Scheduling contracts of the uniform PGR2 epoch.

The uniform epoch issues every A/B global read for a body's future epoch at
the configured PGR distance, and the preloop seeds a complete n+1 epoch.  The
half-disjoint plan places those reads; see test_SubtileBasedLogicalScheduler.py.
This file pins the config invariants and the preloop seed, and runs without an
assembler.  The assembly level is covered by test_dual_period_mxfp8_emit.py.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensilelite.Components.Subtile.InstructionEmitter import (
    SCALE_SUBTILES_PER_GROUP,
    InstructionEmitter,
)
from tensilelite.Components.Subtile.LogicalScheduler import (
    GRPlacement,
    LogicalScheduler,
    LRPlacement,
    MFMATileRange,
    ReadGranularity,
    SchedulerConfig,
    SubIterKSlot,
    WaitGRCounts,
    WaitGROp,
)


def _config(**over):
    """A minimal uniform-epoch config; A/B load one tile over one K step.

    Partition-directed prefetch pins numSubIterK to 1 and double-buffers A/B,
    so the flat slot index is just the partition index.
    """
    params = dict(
        numMFMATilesM=8, numMFMATilesN=8, numSubIterK=1,
        lrA=ReadGranularity(mn=2, k=1), lrB=ReadGranularity(mn=2, k=1),
        grA=ReadGranularity(mn=1, k=1), grB=ReadGranularity(mn=1, k=1),
        grSA=ReadGranularity(mn=1, k=1), grSB=ReadGranularity(mn=1, k=1),
        # 8 tiles split 4+4 on each axis gives a 2x2 grid, so numPartitions=4.
        partitionSizeM=4, partitionSizeN=4,
        pgr=2, plr=0, prefetchNextPartition=True,
        doubleBufferTensors=('A', 'B'), uniformPgrEpoch=True,
    )
    params.update(over)
    return SchedulerConfig(**params)


def _scheduler(cfg, partitions):
    """A scheduler positioned at the point these passes run.

    The passes under test read only the config and the placement grid, so
    bypassing __init__ keeps the fixture free of the toolchain and ISA setup
    a full construction would require.
    """
    sched = LogicalScheduler.__new__(LogicalScheduler)
    sched.config = cfg
    sched._partitions = partitions
    sched._halfLoadHalf = None
    return sched


def _lr(tensor, mt, k_slot, t_start, t_end, partition=0):
    return LRPlacement(tensor=tensor, mtIteration=mt,
                       tiles=MFMATileRange(k_slot, k_slot + 1, t_start, t_end),
                       subIterK_slot=k_slot, partition=partition)


def _gr(tensor, mt, k_slot, t_start, t_end, partition=0):
    return GRPlacement(tensor=tensor, mtIteration=mt,
                       tiles=MFMATileRange(k_slot, k_slot + 1, t_start, t_end),
                       subIterK_slot=k_slot, partition=partition)


def _grid(numK, numPartitions):
    return [[SubIterKSlot(subIterK=k) for k in range(numK)]
            for _ in range(numPartitions)]


# ── config invariants ────────────────────────────────────────

def test_uniform_epoch_requires_pgr2():
    with pytest.raises(AssertionError, match="PrefetchGlobalRead=2"):
        _config(pgr=1)


def test_uniform_epoch_requires_partition_directed_prefetch():
    with pytest.raises(AssertionError, match="partition-directed prefetch"):
        _config(prefetchNextPartition=False)


def test_a_valid_uniform_epoch_config_is_accepted():
    assert _config().uniformPgrEpoch is True


def _preloop_mt1_tensors(dual_period):
    cfg = _config(lrSA=ReadGranularity(mn=2, k=1),
                  lrSB=ReadGranularity(mn=2, k=1),
                  scaleReuse=2 if dual_period else 1)
    assert cfg.dualPeriodScale is dual_period
    parts = _grid(numK=1, numPartitions=4)
    for partition in parts:
        for slot in partition:
            # The preloop reads the K step off each slot's MFMA.
            slot.mfma = SimpleNamespace(subIterK=slot.subIterK)
    sched = _scheduler(cfg, parts)
    return {gr.tensor for gr in sched._make_preloop_mt1_grs()}


def test_dual_period_preloop_seeds_one_scale_epoch():
    """The MT1 batch covers a data iteration the seeded epoch already spans.

    Issuing scales there would start a second epoch, and its increment would
    leave the scale stream one epoch past the data frontier for the rest of
    the kernel.
    """
    assert _preloop_mt1_tensors(dual_period=True) == {'A', 'B'}


# ── preloop helpers ──────────────────────────────────────────

def test_wait_gr_counts_for_ops_counts_only_global_reads():
    cfg = _config()
    sched = _scheduler(cfg, _grid(numK=1, numPartitions=4))
    ops = [_gr('A', 2, 0, 0, 3), _gr('SB', 2, 0, 0, 2),
           _lr('A', 0, 0, 0, 2)]
    counts = sched._wait_gr_counts_for_ops(ops)
    assert (counts.A, counts.B, counts.SA, counts.SB) == (3, 0, 0, 2)


def test_wait_gr_counts_for_an_empty_sequence_is_zero():
    sched = _scheduler(_config(), _grid(numK=1, numPartitions=4))
    counts = sched._wait_gr_counts_for_ops([])
    assert (counts.A, counts.B, counts.SA, counts.SB) == (0, 0, 0, 0)


def test_internal_label_op_builds_that_label():
    op = LogicalScheduler._make_internal_label_op("SubtilePreloopWaitDone")
    assert op.label == "SubtilePreloopWaitDone"
    text = str(op.build(None))
    assert "SubtilePreloopWaitDone" in text


def test_internal_branch_op_targets_the_label():
    op = LogicalScheduler._make_internal_branch_op("SubtilePreloopWaitDone")
    assert op.label == "branch_SubtilePreloopWaitDone"
    text = str(op.build(None))
    assert "s_branch" in text and "SubtilePreloopWaitDone" in text


# ── the emitter half of the per-body contract ────────────────

class _TileInfo:
    loadRatioGR = 1.0
    numGRTotal = 0
    subtileShape = (1, 1)


class _VgprPool:
    """Hands out distinct indices and records what came back."""

    def __init__(self, first=100):
        self._next = first
        self.checked_in = []

    def checkOut(self, num, tag=None, *args, **kwargs):
        idx = self._next
        self._next += num
        return idx

    def checkIn(self, idx):
        self.checked_in.append(idx)


class _SgprBlock:
    def __init__(self, idx):
        self.idx = idx


class _Writer:
    """Only the register bookkeeping the emit paths ask for.

    The real KernelWriter brings the assembler and the ISA tables with it;
    emit_mask_k touches none of that, so a pool and a scratch-sgpr
    allocator are the whole contract.
    """

    def __init__(self):
        self.vgprPool = _VgprPool()
        self.states = SimpleNamespace(laneSGPRCount=2, unrollIdx=0)

    @contextlib.contextmanager
    def allocTmpSgpr(self, num, alignment=None, tag=None):
        yield _SgprBlock(80)

    @staticmethod
    def loopCounterName(kernel, idx):
        return "LoopCounterL"


def _dtype(num_bytes):
    """A data type that answers only what the mask path dispatches on."""
    d = MagicMock()
    d.numBytes.return_value = num_bytes
    d.numRegisters.return_value = num_bytes / 4
    d.isBFloat16.return_value = (num_bytes == 2)
    d.is8bitFloat.return_value = (num_bytes == 1)
    return d


def _emitter(config=None, scale=False, writer=None, **kwargs):
    scale_info = _TileInfo() if scale else None
    return InstructionEmitter(
        writer=writer if writer is not None else _Writer(),
        kernel=kwargs.pop("kernel", {"enableTDMA": False, "enableTDMB": False}),
        config=config if config is not None else _config(),
        tileInfoA=_TileInfo(), tileInfoB=_TileInfo(), dtileInfo=_TileInfo(),
        vgprTilesA=kwargs.pop("vgprTilesA", {}),
        vgprTilesB=kwargs.pop("vgprTilesB", {}),
        scaleTileInfoA=scale_info, scaleTileInfoB=scale_info,
        **kwargs)


def _counts(a, b, sa, sb):
    c = WaitGRCounts()
    c.A, c.B, c.SA, c.SB = a, b, sa, sb
    return c


def test_wait_gr_selects_the_count_for_this_body():
    """Body C1 must wait on its own request count, not C0's.

    This is the consumer of the per-body wait_gr_counts_by_unroll that
    TestHalfDisjointLds.test_each_half_opens_with_one_wait_and_barrier
    checks on the producer side.
    """
    op = WaitGROp(wait_gr_counts=_counts(3, 2, 1, 1),
                  wait_gr_counts_by_unroll=(_counts(3, 2, 1, 1),
                                            _counts(3, 2, 0, 0)))
    em = _emitter()
    assert em.emit_wait_gr(op, unroll_iter=0)[0].vlcnt == 7
    assert em.emit_wait_gr(op, unroll_iter=1)[0].vlcnt == 5


def test_wait_gr_wraps_the_body_index():
    """Bodies repeat, so an index past the last one wraps rather than lifts."""
    op = WaitGROp(wait_gr_counts=_counts(1, 0, 0, 0),
                  wait_gr_counts_by_unroll=(_counts(1, 0, 0, 0),
                                            _counts(4, 0, 0, 0)))
    em = _emitter()
    assert em.emit_wait_gr(op, unroll_iter=2)[0].vlcnt == 1
    assert em.emit_wait_gr(op, unroll_iter=3)[0].vlcnt == 4


def test_wait_gr_falls_back_to_the_single_count():
    """Emitters that never set the per-body tuple keep the legacy behavior."""
    op = WaitGROp(wait_gr_counts=_counts(2, 2, 0, 0))
    assert _emitter().emit_wait_gr(op, unroll_iter=1)[0].vlcnt == 4


def test_wait_gr_without_counts_emits_nothing():
    assert _emitter().emit_wait_gr(WaitGROp()) == []


# ── the dual-period scale phase in the tail ──────────────────

def _mask_config(scale_reuse=2, scale_stride=4):
    """An MXFP8 tail config: one scale dword serves scale_stride K-steps."""
    return SchedulerConfig(
        numMFMATilesM=4, numMFMATilesN=4, numSubIterK=8,
        lrA=ReadGranularity(mn=2, k=1), lrB=ReadGranularity(mn=2, k=1),
        grA=ReadGranularity(mn=1, k=1), grB=ReadGranularity(mn=1, k=1),
        lrSA=ReadGranularity(mn=2, k=scale_stride),
        lrSB=ReadGranularity(mn=2, k=scale_stride),
        grSA=ReadGranularity(mn=1, k=1), grSB=ReadGranularity(mn=1, k=1),
        pgr=2, plr=0, scaleReuse=scale_reuse)


def _mask_emitter(scale_reuse=2, scale_stride=4, depth_u=128):
    writer = _Writer()
    kernel = {"MatrixInstK": 128, "DepthU": depth_u,
              "_ABTilePairA": "AB_B8", "_ABTilePairB": "AB_B8",
              "ProblemType": {"DataTypeA": _dtype(1), "DataTypeB": _dtype(1)}}
    em = _emitter(config=_mask_config(scale_reuse, scale_stride),
                  scale=True, writer=writer, kernel=kernel,
                  vgprTilesA={0: list(range(8, 16))}, vgprTilesB={0: list(range(24, 32))},
                  vgprTilesSA={0: [200]}, vgprTilesSB={0: [210]})
    # emit_mask_k_init stages this; its own value is irrelevant to the
    # branch under test, only that the init ran.
    em._tail_vDiff = 50
    em._tail_boundaryMask = None
    return em


def _mask_instructions(em, subIterK):
    source = SimpleNamespace(
        subIterK=subIterK,
        vgpr_tile_map={'A': [{0: 0}], 'B': [{0: 0}],
                       'SA': [{0: 0}], 'SB': [{0: 0}]})
    return em.emit_mask_k(source)


def _mask_text(em, subIterK):
    return "\n".join(map(str, _mask_instructions(em, subIterK)))


def test_tail_shifts_the_scale_dword_on_an_odd_depthu_count():
    """The tail is built for phase 0, so an odd count must rewind to it.

    DepthU=128 makes bit 7 of the unrolled size the completed-iteration
    parity; on odd the tail continues the epoch and owns byte 2, so the
    dword shifts down one phase.
    """
    text = _mask_text(_mask_emitter(), subIterK=0)
    assert "s_bitcmp1_b32" in text and "SizesSum+0" in text
    assert "s_cbranch_scc0" in text
    assert "SubtileTailScalePhase0_k0" in text
    # One shift per scale vgpr, moving it down by a whole subtile group.
    shifts = [l for l in text.splitlines() if "v_lshrrev_b32" in l]
    assert len(shifts) == 2
    assert all(", %d," % (8 * SCALE_SUBTILES_PER_GROUP) in l for l in shifts)


def _phase_bit(text):
    line, = [l for l in text.splitlines() if "s_bitcmp1_b32" in l]
    return int(line.split("//")[0].rsplit(",", 1)[1])


@pytest.mark.parametrize("depth_u, bit", [(64, 6), (128, 7), (256, 8)])
def test_the_phase_bit_tracks_depthu(depth_u, bit):
    """Parity lives in the bit that one DepthU iteration advances."""
    text = _mask_text(_mask_emitter(depth_u=depth_u), subIterK=0)
    assert _phase_bit(text) == bit


def test_only_the_step_that_loaded_the_dword_shifts_it():
    """The shift rewrites the dword, so it must not repeat on reuse steps."""
    text = _mask_text(_mask_emitter(), subIterK=1)
    assert "s_bitcmp1_b32" not in text
    assert "v_lshrrev_b32" not in text


def test_single_period_scale_never_shifts_phase():
    """With no reuse every step loads its own dword, already at phase 0."""
    em = _mask_emitter(scale_reuse=1)
    assert em.config.dualPeriodScale is False
    text = _mask_text(em, subIterK=0)
    assert "s_bitcmp1_b32" not in text
    assert "v_lshrrev_b32" not in text


def test_scale_lanes_still_get_the_k_mask_every_step():
    """Masks nest across the steps that share a dword, so re-ANDing is safe."""
    for subIterK in (0, 1):
        text = _mask_text(_mask_emitter(), subIterK=subIterK)
        assert text.count("v_and_b32") == 2, subIterK


def test_mxfp8_masks_the_two_data_spans_separately():
    from rocisa.instruction import VMovB64

    insts = _mask_instructions(_mask_emitter(), subIterK=0)
    pairs = [inst.dst.regIdx for inst in insts if isinstance(inst, VMovB64)]
    assert pairs == [8, 10, 24, 26,   # First 16 bytes of A and B
                     12, 14, 28, 30]  # Second 16 bytes, 64 K later


@pytest.mark.parametrize("fp4", ["A", "B"])
def test_mixed_mx_masks_only_the_fp8_data_spans(fp4):
    from rocisa.instruction import VAndB32, VMovB64

    em = _mask_emitter()
    em.kernel[f"_ABTilePair{fp4}"] = "AB_B4"
    em.kernel["ProblemType"][f"DataType{fp4}"] = _dtype(0.5)
    insts = _mask_instructions(em, subIterK=0)
    pairs = [inst.dst.regIdx for inst in insts if isinstance(inst, VMovB64)]
    assert pairs == ([24, 26, 28, 30] if fp4 == "A" else [8, 10, 12, 14])
    assert [inst.dst.regIdx for inst in insts if isinstance(inst, VAndB32)] == [200, 210]
