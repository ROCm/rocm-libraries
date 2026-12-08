# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""m0 and SCC pairs in the subtile slot placer, and the GR prefetch distance
under block scheduling."""

import dataclasses

from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
from rocisa.instruction import BufferLoadB128, SAddU32

from tensilelite.Components.Subtile.InstructionScheduler import _SchedulingRules, _SlotPlacer
from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler

from test_SubtileBasedLogicalScheduler import make_cfg_256x256_fp4


def _dtlPair(offset):
    m0 = SAddU32(dst=mgpr(0), src0=sgpr(1), src1=offset)
    load = BufferLoadB128(dst=None, vaddr=vgpr(0), saddr=sgpr(4, 4), soffset=0,
                          mubuf=MUBUFModifiers(offen=True, lds=True))
    return [(0, m0), (0, load)]


def _place(keepPairs, reverse=False):
    rules = _SchedulingRules(totalSlots=8)
    placer = _SlotPlacer(4, 1, [[0]], validators=[rules.noM0WithBufferLoad])
    placer.keepPairs = keepPairs
    path = _dtlPair(0) + _dtlPair(64)
    placer.placePath(path[::-1] if reverse else path, reverse=reverse)
    return [[str(inst).split()[0] for _, inst in slot] for slot in placer._placed]


def test_pairs_split_by_default():
    """Without keepPairs the m0 rule keeps a write and the loads in
    different intervals (MFMAs separate them)."""
    slots = _place(keepPairs=False)
    for slot in slots:
        assert not ("s_add_u32" in slot and any(op.startswith("buffer_load") for op in slot))


def test_kept_pairs_share_a_slot_with_a_wait_state():
    """A kept m0 pair sits in one slot with s_nop 0 between write and DMA,
    in issue order on forward and reverse walks."""
    for reverse in (False, True):
        slots = [s for s in _place(keepPairs=True, reverse=reverse) if s]
        assert slots and all(s == ["s_add_u32", "s_nop", "buffer_load_dwordx4"] for s in slots)


def test_merged_tail_prefetches_two_macro_tiles_ahead():
    """PGR2 block scheduling (spanNgllMerge) wraps every partition, so every
    GR fetches macro tile n+2; otherwise the next partition's is n+1."""
    base = make_cfg_256x256_fp4(partSizeM=4, pgr=2)
    for blockSched, expected in ((False, {1, 2}), (True, {2})):
        cfg = dataclasses.replace(base, blockSched=blockSched)
        assert cfg.spanNgllMerge == blockSched
        sched = LogicalScheduler(cfg)
        sched.build()
        mts = {gr.mtIteration for slots in sched._partitions for slot in slots for gr in slot.grs}
        assert mts == expected


def test_pgr3_does_not_merge_the_tail():
    """Only PGR2 has a merged tail; PGR3 keeps the separate NGLL."""
    base = make_cfg_256x256_fp4(partSizeM=4, pgr=2)
    cfg = dataclasses.replace(base, pgr=3, numLdsBufs=3, blockSched=True)
    assert not cfg.spanNgllMerge
