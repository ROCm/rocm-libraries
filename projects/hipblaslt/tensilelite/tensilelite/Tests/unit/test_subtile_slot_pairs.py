# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""m0 and SCC pairs in the subtile slot placer."""

from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
from rocisa.instruction import BufferLoadB128, SAddU32

from tensilelite.Components.Subtile.InstructionScheduler import _SchedulingRules, _SlotPlacer


def _dtlPair(offset):
    m0 = SAddU32(dst=mgpr(0), src0=sgpr(1), src1=offset)
    load = BufferLoadB128(dst=None, vaddr=vgpr(0), saddr=sgpr(4, 4), soffset=0,
                          mubuf=MUBUFModifiers(offen=True, lds=True))
    return [(0, m0), (0, load)]


def _place(keepPairs, reverse=False):
    rules = _SchedulingRules(totalSlots=8)
    placer = _SlotPlacer(4, 1, [[0]], validators=[rules.noM0WithBufferLoad])
    path = _dtlPair(0) + _dtlPair(64)
    placer.placePath(path[::-1] if reverse else path, reverse=reverse, keepPairs=keepPairs)
    return [[str(inst).split()[0] for _, inst in slot] for slot in placer._placed]


def test_pairs_split_by_default():
    """Without keepPairs the m0 rule keeps a write and the loads in
    different intervals (MFMAs separate them)."""
    for reverse in (False, True):
        for slot in _place(keepPairs=False, reverse=reverse):
            assert not ("s_add_u32" in slot and any(op.startswith("buffer_load") for op in slot))


def test_kept_pairs_share_a_slot():
    """A kept m0 pair sits in one slot in issue order (keepPairs applies to
    reverse walks)."""
    slots = [s for s in _place(keepPairs=True, reverse=True) if s]
    assert slots and all(s == ["s_add_u32", "buffer_load_dwordx4"] for s in slots)
