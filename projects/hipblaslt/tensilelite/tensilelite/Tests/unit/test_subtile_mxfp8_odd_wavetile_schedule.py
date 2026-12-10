# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The schedule of a dual-period MXFP8 subtile main loop with an odd MIWaveTile (gfx950, DepthU 128, PGR2).

Every dual-period main loop is scheduled half-disjoint, an odd MIWaveTile
included.  An odd MIWaveTile reads its scales by group dwords ("perm" /
"modtile") and fixes their bytes in front of the first MFMA that uses a
register.

These tests pin:
  * that an odd kernel's bodies are half-disjoint, go through the half
    scheduler and are held to the half-disjoint barrier rule, the per-tile LDS
    checks and the scale order check;
  * that a half-disjoint cell keeps a scale fix-up, and the reads it depends
    on, ahead of the cell's first MFMA;
  * that the scale reads of an odd kernel are not moved across the loop's
    back edge;
  * that the "at least two partitions" requirement counts an odd dimension
    with the granularity the scheduler splits it at.
"""

import types

import pytest

from subtile_mxfp8_odd_test_helpers import emit as _emit, solve as _solve


@pytest.fixture(autouse=True)
def _gfx950_rocisa(gfx950_iim):
    """Point rocisa at gfx950 for every test of this file.  The tests that
    build instructions by hand compare mnemonics (v_mfma_scale..., not
    v_wmma_scale...), and the spelling follows rocisa's active kernel, which
    an earlier test of the same worker may have left on another ISA.
    conftest restores it after the test."""
    import rocisa
    rocisa.rocIsa.getInstance().setKernel((9, 5, 0), 64)

pytestmark = pytest.mark.unit


_ODD_M5_2W = [16, 16, 128, 1, 1, 5, 4, 2, 2]   # MT160x128 "modtile" on M
_ODD_N5_2W = [16, 16, 128, 1, 1, 4, 5, 2, 2]   # MT128x160 "modtile" on N
_BOTH_ODD = [16, 16, 128, 1, 1, 3, 3, 1, 1]    # MT48x48   "perm" on M and N
_ODD_M13 = [16, 16, 128, 1, 1, 13, 4, 1, 2]    # MT208x128 "perm" on M, read in two pieces
_ODD_3X5_2W = [16, 16, 128, 1, 1, 3, 5, 2, 2]  # MT96x160  "modtile" on M and N
_EVEN = [16, 16, 128, 1, 1, 8, 4, 2, 4]        # MT256x256 (even control)

_ODD_KERNELS = {"5x4": _ODD_M5_2W, "4x5": _ODD_N5_2W, "3x3": _BOTH_ODD, "13x4": _ODD_M13, "3x5": _ODD_3X5_2W}



def _code(lines):
    """Instructions of assembly lines: no comments, labels or blank lines."""
    out = []
    for line in lines:
        line = " ".join(line.split("//")[0].split())
        if line and not line.startswith("/*") and not line.endswith(":"):
            out.append(line)
    return out


def _emit_recording(gfx950_iim, assembler, mi):
    """Emit a kernel, recording what scheduled and checked its main loop.

    Returns the assembly and a dict: the halfDisjoint value each _emitLoop
    call saw, the number of calls of the half scheduler and of each main-loop
    LDS check, whether a schedule moved its entry scale reads out of C0, and
    per region label the instructions each scale order check walked."""
    from tensilelite.Components.Subtile import (
        InstructionScheduler, LogicalScheduler as ls, ScheduleChecks)
    seen = {"emitLoop": [], "halves": 0, "overwrites": 0, "reads": 0, "barriers": 0,
            "entryScales": [], "scaleOrder": {}}
    emitLoop = ls.LogicalScheduler._emitLoop
    scheduleHalf = InstructionScheduler.instructionScheduleHalf
    qualify = ls.LogicalScheduler._entry_scales_qualify
    scaleOrder = ls.checkScaleFixOrder

    def recordEmitLoop(self, *args, **kwargs):
        seen["emitLoop"].append(self.halfDisjoint)
        return emitLoop(self, *args, **kwargs)

    def recordHalf(*args, **kwargs):
        seen["halves"] += 1
        return scheduleHalf(*args, **kwargs)

    def recordQualify(self):
        seen["entryScales"].append(qualify(self))
        return seen["entryScales"][-1]

    def recordScaleOrder(module, selectorVgprs, where):
        seen["scaleOrder"][where.split(": ", 1)[1]] = _code(str(module).splitlines())
        return scaleOrder(module, selectorVgprs, where)

    def counting(key, check):
        def counted(*args, **kwargs):
            seen[key] += 1
            return check(*args, **kwargs)
        return counted

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ls.LogicalScheduler, "_emitLoop", recordEmitLoop)
        mp.setattr(ls.LogicalScheduler, "_entry_scales_qualify", recordQualify)
        mp.setattr(InstructionScheduler, "instructionScheduleHalf", recordHalf)
        for key, name in (("overwrites", "checkMainLoopLdsOverwrites"),
                          ("reads", "checkMainLoopLdsReads"),
                          ("barriers", "checkBarriersFollowLocalReadDrain")):
            mp.setattr(ScheduleChecks, name, counting(key, getattr(ScheduleChecks, name)))
        mp.setattr(ls, "checkScaleFixOrder", recordScaleOrder)
        src = _emit(gfx950_iim, assembler, mi)
    return src, seen


@pytest.fixture(scope="module", params=sorted(_ODD_KERNELS))
def odd_kernel(request, gp_gfx950, gfx950_iim, assembler):
    return (request.param,) + _emit_recording(gfx950_iim, assembler, _ODD_KERNELS[request.param])


def test_odd_kernel_is_scheduled_half_disjoint(odd_kernel):
    """The steady bodies of an odd kernel are half-disjoint and the half scheduler runs."""
    _name, _src, seen = odd_kernel
    assert any(seen["emitLoop"])
    assert seen["halves"] > 0


def test_odd_kernel_runs_the_half_disjoint_checks_and_the_scale_order_check(odd_kernel):
    """An odd kernel is held to what an even one is (the per-tile LDS
    overwrite and read checks, no local read in flight at a barrier) and, on
    top, to the order of its scale reads, waits, fix-ups and MFMAs."""
    _name, _src, seen = odd_kernel
    assert seen["overwrites"] > 0 and seen["reads"] > 0 and seen["barriers"] > 0
    assert seen["scaleOrder"]


def test_odd_kernel_keeps_its_scale_reads_in_c0(odd_kernel):
    """The scale order check starts each region with nothing known, so a
    schedule must not carry a group-read scale read across the back edge: the
    entry-scale prefetch does not apply to an odd kernel."""
    _name, _src, seen = odd_kernel
    assert seen["entryScales"] and not any(seen["entryScales"])


@pytest.mark.parametrize("groupRead, expected", [((), True), (("SA",), False), (("SA", "SB"), False)])
def test_entry_scale_prefetch_is_refused_for_group_read_scales(groupRead, expected):
    """The rule itself, on a geometry that otherwise qualifies (today an odd
    dimension already fails the two-tiles-per-read condition; the refusal
    does not depend on that)."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    gran = types.SimpleNamespace(mn=2)
    scheduler = types.SimpleNamespace(
        config=types.SimpleNamespace(
            scaleGroupReadTensors=groupRead, dualPeriodScale=True, scaleReuse=2, pgr=2,
            prefetchNextPartition=True, uniformPgrEpoch=True, numSubIterK=1,
            numPartitionsM=2, numPartitionsN=2, lrSA=gran, lrSB=gran),
        _partition_tile_range=lambda index: {"A": (0, 4), "B": (0, 2)})
    assert LogicalScheduler._entry_scales_qualify(scheduler) is expected


def test_even_kernel_is_scheduled_half_disjoint(gp_gfx950, gfx950_iim, assembler):
    """The even control: half-disjoint bodies, the half scheduler runs, the
    barrier rule is checked, and there is no scale order to check."""
    _src, seen = _emit_recording(gfx950_iim, assembler, _EVEN)
    assert any(seen["emitLoop"])
    assert seen["halves"] > 0
    assert seen["overwrites"] > 0 and seen["reads"] > 0 and seen["barriers"] > 0
    assert not seen["scaleOrder"]


# ---------------------------------------------------------------------------
# The cell split (InstructionScheduler._splitHalfDisjointCell): what stays
# ahead of the cell's first MFMA.
# ---------------------------------------------------------------------------
def _instructions():
    """Builders for a cell with scale registers v3 (the MFMA's), v5 (the one
    v3's fix-up takes its upper bytes from), v11 (a later cell's) and a data
    read; selector v9."""
    from rocisa.container import DSModifiers, VOP3PModifiers, vgpr
    from rocisa.enum import InstType
    from rocisa.instruction import DSLoadB32, MXMFMAInstruction, SWaitCnt, VPermB32
    read = lambda dst, off: DSLoadB32(dst=vgpr(dst), src=vgpr(20), ds=DSModifiers(offset=off), comment="")
    return {
        "read3": lambda: read(3, 0), "read5": lambda: read(5, 4), "read11": lambda: read(11, 8),
        "data": lambda: read(30, 12),
        "wait": lambda: SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment=""),
        "wait1": lambda: SWaitCnt(dscnt=1, vlcnt=-1, vscnt=-1, comment=""),
        "fix3": lambda: VPermB32(dst=vgpr(3), src0=vgpr(5), src1=vgpr(3), src2=vgpr(9), comment=""),
        "mfma3": lambda: MXMFMAInstruction(
            instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
            acc=vgpr(40, 8), a=vgpr(50, 8), b=vgpr(60, 8), acc2=vgpr(40, 8), mxsa=vgpr(3), mxsb=vgpr(7),
            vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment=""),
    }


def _cell(withFix):
    """One cell's pre-MFMA chain: the reads, the cell's local-read wait and,
    with withFix, the fix-up of v3."""
    build = _instructions()
    insts = {name: build[name]() for name in ("read3", "read5", "read11", "data", "wait", "fix3")}
    chain = [("lr", "read3"), ("lr", "read5"), ("lr", "read11"), ("lr", "data"), ("wait_lr", "wait")]
    if withFix:
        chain.append(("scale_fix", "fix3"))
    emitted = [types.SimpleNamespace(opType=op, instructions=[insts[name]], source=None) for op, name in chain]
    return emitted, insts, build["mfma3"]()


def _names(items, insts):
    return [next(name for name, inst in insts.items() if inst is item) for _mid, item in items]


def test_half_disjoint_cell_keeps_a_scale_fix_and_its_reads_ahead_of_the_first_mfma():
    """The fix-up of v3 stays ahead of MFMA 0, behind the cell's local-read
    wait, and so does the read of v5 it takes its bytes from; reads no MFMA
    or fix-up of the cell needs still follow the opener."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    emitted, insts, mfma = _cell(withFix=True)
    sync, prefix, reads, requests, others = _splitHalfDisjointCell(
        emitted, [], [list(range(len(emitted)))], [mfma])
    assert _names(prefix, insts) == ["read3", "read5", "wait", "fix3"]
    assert _names(reads, insts) == ["read11", "data"]
    assert not sync and not requests and not others


def test_half_disjoint_cell_without_a_fix_keeps_only_what_its_mfmas_read():
    """The control: without the fix-up nothing of this cell reads v5, and its
    read follows the opener with the other reads."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    emitted, insts, mfma = _cell(withFix=False)
    _sync, prefix, reads, _requests, _others = _splitHalfDisjointCell(
        emitted, [], [list(range(len(emitted)))], [mfma])
    assert _names(prefix, insts) == ["read3", "wait"]
    assert _names(reads, insts) == ["read5", "read11", "data"]


def test_half_disjoint_cell_refuses_a_scale_fix_outside_the_pre_mfma_chain():
    """A fix-up is an op of its consumer MFMA; one on another path would be
    spread into the MFMA gaps.  A broken invariant of the writer: the error
    that stops a build, not the RuntimeError the kernel writer turns into an
    error code."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    emitted, _insts, mfma = _cell(withFix=True)
    assert not issubclass(OddScaleSchemeError, RuntimeError)
    with pytest.raises(OddScaleSchemeError, match="a scale fix-up outside the pre-MFMA chain"):
        _splitHalfDisjointCell(emitted, [list(range(len(emitted)))], [], [mfma])


# ---------------------------------------------------------------------------
# "At least two partitions" (Solution's dual-period derivation)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tiles, sizes", [(3, [2, 1]), (5, [3, 2]), (9, [5, 4]), (13, [7, 6])])
def test_odd_dimension_splits_at_single_tile_granularity(tiles, sizes):
    """An odd dimension reads its scales one tile per local read, so the
    scheduler's rule splits it; counted at the even-dimension granularity of
    two tiles it would be one partition."""
    from tensilelite.Components.Subtile.LogicalScheduler import SchedulerConfig
    split = lambda gran: SchedulerConfig._normalize_partition_sizes(
        SchedulerConfig._even_split_size(tiles, gran), tiles, "M", gran)
    assert split(1) == sizes
    assert split(2) == [tiles]


@pytest.mark.parametrize("mi", [
    _BOTH_ODD, [16, 16, 128, 1, 1, 5, 5, 2, 2], [16, 16, 128, 1, 1, 9, 7, 2, 2], [16, 16, 128, 1, 1, 3, 2, 2, 2]])
def test_odd_tile_meets_the_half_disjoint_partition_requirement(
        gp_gfx950, gfx950_iim, assembler, mi):
    """A kernel odd in both dimensions, or odd with two tiles in the other,
    has at least two partitions once its odd dimensions are counted as the
    scheduler splits them: it stays valid and dual-period."""
    sol = _solve(gfx950_iim, assembler, mi)
    assert sol.get("Valid")
    assert sol.get("_DualPeriodMXFP8")
