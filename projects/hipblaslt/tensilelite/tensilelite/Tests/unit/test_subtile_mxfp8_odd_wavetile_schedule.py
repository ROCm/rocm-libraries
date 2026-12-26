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
    on, ahead of the cell's first MFMA, and that what it refuses stops the
    build with the kernel and the region named;
  * that a "modtile" kernel prefetches its entry scales in the body ahead of
    C0, like an even kernel, and a "perm" kernel keeps its scale reads in C0;
  * that the fix-up wait state and the scale order check are applied to the
    order that is emitted, after the passes that edit a region once it has
    been scheduled: in the plain regions and, where a kernel has a fused
    store (the Stream-K kernels here), in the loops of its arms;
  * that the "at least two partitions" requirement counts an odd dimension
    with the granularity the scheduler splits it at.
"""

import types

import pytest

from subtile_mxfp8_odd_test_helpers import (
    DUAL_PERIOD as _DU128, code_lines as _code, emit as _emit, loop_region as _loop_region,
    loop_regions as _loop_regions, solve as _solve)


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

# name -> (MatrixInstruction, parameters on top of the dual-period path)
_ODD_KERNELS = {"5x4": (_ODD_M5_2W, {}), "4x5": (_ODD_N5_2W, {}), "3x3": (_BOTH_ODD, {}), "13x4": (_ODD_M13, {}),
                "3x5": (_ODD_3X5_2W, {}),
                "5x4 Stream-K": (_ODD_M5_2W, {"StreamK": 3}), "3x3 Stream-K": (_BOTH_ODD, {"StreamK": 3})}

_LOOP_REGIONS = ("MAINLOOP_C0", "MAINLOOP_C1", "NGLL_C0", "NLL_C0", "NGLL_C1", "NLL_C1")
# The arms that run the fused store, in a kernel that has it (PostLoopStoreInNll;
# of the kernels above, the Stream-K ones): other schedules of the same tiles.
_FUSED_ARMS = ("NGLL_C0_INIT", "NLL_C0_FUSED", "NGLL_C1_INIT", "NLL_C1_FUSED")


def _fused_arms(name, src):
    """The fused-store arms of an emitted kernel: all of them or none."""
    arms = tuple(arm for arm in _FUSED_ARMS if arm in _loop_regions(src))
    assert arms == (_FUSED_ARMS if "Stream-K" in name else ()), (name, arms)
    return arms
_FINAL = " (final order)"


def _emit_recording(gfx950_iim, assembler, mi, **over):
    """Emit a kernel, recording what scheduled and checked its main loop.

    Returns the assembly and a dict: the halfDisjoint value each _emitLoop
    call saw, the number of calls of the half scheduler and of each main-loop
    LDS check, the main-loop barriers the final-order check held, whether a
    schedule moved its entry scale reads out of C0, and per region label
    the instructions the scale fix order rule walked: under the label alone
    when the region was emitted, with " (final order)" on what is emitted."""
    from tensilelite.Components.Subtile import (
        InstructionScheduler, LogicalScheduler as ls, ScheduleChecks)
    seen = {"emitLoop": [], "halves": 0, "overwrites": 0, "reads": 0, "barriers": 0,
            "entryScales": [], "scaleOrder": {}}
    emitLoop = ls.LogicalScheduler._emitLoop
    scheduleHalf = InstructionScheduler.instructionScheduleHalf
    qualify = ls.LogicalScheduler._entry_scales_qualify
    finalOrder = ls.checkFinalOrder

    def recordEmitLoop(self, *args, **kwargs):
        seen["emitLoop"].append(self.halfDisjoint)
        return emitLoop(self, *args, **kwargs)

    def recordHalf(*args, **kwargs):
        seen["halves"] += 1
        return scheduleHalf(*args, **kwargs)

    def recordQualify(self):
        seen["entryScales"].append(qualify(self))
        return seen["entryScales"][-1]

    def recordFinalOrder(flow, rules, kernel=""):
        for rule in rules:
            if isinstance(rule, ls.ScaleFixOrder):
                walked = {}
                for inst, region in zip(flow.items, flow.region):
                    walked.setdefault(region + rule.suffix, []).append(str(inst))
                seen["scaleOrder"].update({where: _code("".join(text)) for where, text in walked.items()})
        counts = finalOrder(flow, rules, kernel=kernel)
        seen["barriers"] += counts.get("barriersFollowReadDrain", {}).get("barriers", 0)
        return counts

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
                          ("reads", "checkMainLoopLdsReads")):
            mp.setattr(ScheduleChecks, name, counting(key, getattr(ScheduleChecks, name)))
        mp.setattr(ls, "checkFinalOrder", recordFinalOrder)
        src = _emit(gfx950_iim, assembler, mi, **dict(_DU128, **over))
    return src, seen


@pytest.fixture(scope="module", params=sorted(_ODD_KERNELS))
def odd_kernel(request, gp_gfx950, gfx950_iim, assembler):
    mi, over = _ODD_KERNELS[request.param]
    return (request.param,) + _emit_recording(gfx950_iim, assembler, mi, **over)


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


# The odd kernels above whose odd dimensions all take "modtile" (two or more waves).
_MODTILE_KERNELS = ("5x4", "4x5", "3x5", "5x4 Stream-K")


def _scale_read_count(text):
    return sum(line.startswith("ds_read_b32 ") for line in _code(text))


# "perm" on a dimension of 7 tiles or more: it keeps a register for the epoch-start read.
_PERM_PREFETCH_KERNELS = ("13x4",)


def test_which_odd_kernels_prefetch_their_entry_scales(odd_kernel):
    """The pair registers of a "modtile" dimension take no fix-up, so the ones
    partition 0 consumes are read in the tail of C1 for the next epoch, as in
    an even kernel, and C0 opens with an MFMA.  A "perm" dimension fixes every
    pair register in front of its first consumer: with 7 tiles or more the
    registers of partition 0's tiles, and the one behind them that the last
    of those fix-ups takes its bytes from, are read in the tail of C1 as
    well, and C0 opens with their fix-ups and an MFMA.  With 3 or 5 tiles
    every register would be one of those, and the reads stay in C0, ahead of
    the first MFMA."""
    name, src, seen = odd_kernel
    regions = _loop_regions(src)
    c0, c1 = _code(regions["MAINLOOP_C0"]), regions["MAINLOOP_C1"]
    firstMfma = next(i for i, line in enumerate(c0) if line.startswith("v_mfma"))
    readsAhead = sum(line.startswith("ds_read_b32 ") for line in c0[:firstMfma])
    fixesAhead = sum(line.startswith("v_perm_b32 ") for line in c0[:firstMfma])
    assert seen["entryScales"]
    if name in _MODTILE_KERNELS + _PERM_PREFETCH_KERNELS:
        assert all(seen["entryScales"])
        assert _scale_read_count(c1) > 0 and readsAhead == 0
        assert not any(line.startswith("s_barrier") for line in c0[:firstMfma])
        assert (fixesAhead > 0) == (name in _PERM_PREFETCH_KERNELS)
        if name in _PERM_PREFETCH_KERNELS:
            # the fix-ups follow the wait that covers C1's reads, and the other registers are still read in C0
            wait = next(i for i, line in enumerate(c0) if line.startswith("s_waitcnt") and "lgkmcnt(0)" in line)
            assert wait < next(i for i, line in enumerate(c0) if line.startswith("v_perm_b32 "))
            assert _scale_read_count(regions["MAINLOOP_C0"]) > 0
            # one more register than fix-ups: the last fix-up's source
            assert sum("// SA " in line for line in c1.splitlines() if line.strip().startswith("ds_read_b32 ")) == fixesAhead + 1
    else:
        assert not any(seen["entryScales"])
        assert _scale_read_count(c1) == 0 and readsAhead > 0 and fixesAhead > 0


def test_perm_cell_issues_no_data_read_of_the_next_cell_ahead_of_its_first_mfma(odd_kernel):
    """A cell with a scale fix-up keeps its scale reads, the barrier and the
    waits ahead of its first MFMA; the A and B reads the chain orders ahead
    of them feed the next cell and take MFMA gaps."""
    name, src, _seen = odd_kernel
    c0 = _code(_loop_regions(src)["MAINLOOP_C0"])
    firstMfma = next(i for i, line in enumerate(c0) if line.startswith("v_mfma"))
    # (a kernel that prefetches its entry scales has neither kind of read there)
    assert any(line.startswith("ds_read_b32 ") for line in c0[:firstMfma]) == (
        name not in _MODTILE_KERNELS + _PERM_PREFETCH_KERNELS)
    assert not any(line.startswith("ds_read_b128 ") for line in c0[:firstMfma])
    assert any(line.startswith("ds_read_b128 ") for line in c0[firstMfma:])


def _prefetch_rule(perm=(), mod=(), mnA=2, mnB=2, firstA=(0, 4), firstB=(0, 2), tilesM=8, tilesN=4):
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    scheduler = types.SimpleNamespace(
        config=types.SimpleNamespace(
            scalePermTensors=perm, scaleModTensors=mod, scaleGroupReadTensors=tuple(perm) + tuple(mod),
            scalePieceEndTiles=lambda tensor: frozenset(), dualPeriodScale=True, scaleReuse=2, pgr=2,
            prefetchNextPartition=True, uniformPgrEpoch=True, numSubIterK=1,
            numPartitionsM=2, numPartitionsN=2, numMFMATilesM=tilesM, numMFMATilesN=tilesN,
            lrSA=types.SimpleNamespace(mn=mnA), lrSB=types.SimpleNamespace(mn=mnB)),
        _partition_tile_range=lambda index: {"A": firstA, "B": firstB})
    for method in ("_reg_tile", "_perm_entry_end"):
        setattr(scheduler, method, types.MethodType(getattr(LogicalScheduler, method), scheduler))
    return LogicalScheduler._entry_scales_qualify(scheduler)


def test_entry_scale_prefetch_rule_for_odd_scale_dimensions():
    """The rule itself, on a geometry that otherwise qualifies."""
    assert _prefetch_rule() is True
    # "perm": the registers of partition 0's tiles and the one behind them are the entry scales; the tensor
    # has to keep a register for the epoch-start read
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=13, firstA=(0, 6)) is True     # registers 0..3 of 7
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=9, firstA=(0, 5)) is True      # registers 0..3 of 5
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=7, firstA=(0, 4)) is True      # registers 0..2 of 4
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=7, firstA=(0, 3)) is True      # registers 0..2 of 4
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=5, firstA=(0, 3)) is False     # registers 0..2 of 3: all of them
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=5, firstA=(0, 2)) is True      # registers 0..1 of 3 (5 tiles are computed 3 + 2)
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=3, firstA=(0, 2)) is False
    assert _prefetch_rule(perm=("SA",), mod=("SB",), mnA=1, mnB=1, tilesM=9, firstA=(0, 5), tilesN=5, firstB=(0, 3)) is True
    assert _prefetch_rule(perm=("SA", "SB"), mnA=1, mnB=1, tilesM=7, firstA=(0, 4), tilesN=7, firstB=(0, 4)) is True
    assert _prefetch_rule(perm=("SA", "SB"), mnA=1, mnB=1, tilesM=7, firstA=(0, 4), tilesN=5, firstB=(0, 3)) is False
    assert _prefetch_rule(perm=("SA",), mnA=1, tilesM=9, firstA=(2, 5)) is False
    # "modtile": reads placed per tile, one register per pair, partition 0 may end inside a pair
    assert _prefetch_rule(mod=("SA",), mnA=1, firstA=(0, 5)) is True
    assert _prefetch_rule(mod=("SA", "SB"), mnA=1, mnB=1, firstA=(0, 3), firstB=(0, 3)) is True
    # the even dimension beside it still has to consume whole pairs, and partition 0 starts each dimension
    assert _prefetch_rule(mod=("SA",), mnA=1, firstA=(0, 5), firstB=(0, 3)) is False
    assert _prefetch_rule(mod=("SA",), mnA=1, firstA=(2, 5)) is False
    # an even dimension read one tile at a time has a register per tile, not per pair
    assert _prefetch_rule(mnA=1) is False


def test_scale_order_is_checked_on_the_emitted_order(odd_kernel):
    """A half-disjoint region is edited after it was scheduled (waits and
    barriers are dropped once the loop and its exits are complete).  Every
    loop region is checked again after those passes, and what that check
    walks is what the kernel contains."""
    name, src, seen = odd_kernel
    for region in _LOOP_REGIONS:
        assert seen["scaleOrder"][region + _FINAL] == _code(_loop_region(src, region))
    assert "TAILLOOP" + _FINAL in seen["scaleOrder"]
    # The exit passes edit the loop of a fused-store arm as well.  It may be
    # woven with hoisted address arithmetic, which the check walks with it;
    # what did not fit the loop's MFMA gaps follows its end marker.
    for arm in _fused_arms(name, src):
        emitted = _code(_loop_region(src, arm))
        walked = seen["scaleOrder"][arm + _FINAL]
        assert walked[:len(emitted)] == emitted, arm
        assert not [line for line in walked[len(emitted):]
                    if line.startswith(("v_perm_b32", "v_mfma", "ds_read", "s_waitcnt"))], arm
    assert not [where for where in seen["scaleOrder"]
                if where.endswith(_FINAL) and where[:-len(_FINAL)] in set(_FUSED_ARMS) - set(_fused_arms(name, src))]


def test_no_scale_fix_closer_than_two_instructions_to_its_mfma(odd_kernel):
    """In the emitted loop regions an MFMA never reads a scale register whose
    fix-up is fewer than two instruction slots ahead of it (s_nop K counts K+1)."""
    import re
    name, src, _seen = odd_kernel
    for region in _LOOP_REGIONS + _fused_arms(name, src):
        since = {}
        for line in _code(_loop_region(src, region)):
            if line.startswith("v_mfma"):
                operands = [op.strip() for op in line.split(" op_sel")[0].split(",")[-2:]]
                assert all(since.get(op, 2) >= 2 for op in operands), (region, line)
            nop = re.match(r"s_nop (\d+)", line)
            slots = int(nop.group(1)) + 1 if nop else 1
            since = {reg: n + slots for reg, n in since.items()}
            if line.startswith("v_perm_b32"):
                since[line.split()[1].rstrip(",")] = 0


def test_c0_edits_made_while_c1_is_emitted_reach_the_kernel(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """MAINLOOP_C0 is final only once C1 is emitted: the passes that run then
    edit the C0 body the scheduler kept.  That body has to be the one the
    kernel contains, also when C0 was padded for a scale fix-up as it was
    emitted (the pad used to rebuild the region).  Today those passes move
    nothing in an odd kernel, so the edit is made here."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls, SchedulePasses
    from tensilelite.Components.Subtile.WaitAluInsertion import SCALE_FIX_MFMA_WAIT_COMMENT
    marker = "C0 edited while C1 is emitted"
    emitting, edited = [], []
    emitLoop = ls.LogicalScheduler._emitLoop
    keepValu = SchedulePasses.keepValuBehindLeader

    def recordEmitLoop(self, writer, kernel, label, *args, **kwargs):
        emitting.append(label)
        try:
            return emitLoop(self, writer, kernel, label, *args, **kwargs)
        finally:
            emitting.pop()

    def keepValuAndMark(module, *args, **kwargs):
        result = keepValu(module, *args, **kwargs)
        if emitting[-1:] == ["MAINLOOP_C1"] and module.name == "MAINLOOP_C0":
            module.addComment0(marker)
            edited.append(module)
        return result

    monkeypatch.setattr(ls.LogicalScheduler, "_emitLoop", recordEmitLoop)
    monkeypatch.setattr(SchedulePasses, "keepValuBehindLeader", keepValuAndMark)
    src = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 1, 3, 1, 1], **_DU128)
    assert len(edited) == 1, "C0 is revisited once, while C1 is emitted"
    assert SCALE_FIX_MFMA_WAIT_COMMENT in _loop_region(src, "MAINLOOP_C0"), "C0 was padded as it was emitted"
    assert src.count(marker) == 1
    assert src.index("/* MAINLOOP_C0 end */") < src.index(marker) < src.index("/* MAINLOOP_C1 start */")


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
        # "perm", the last pair of a dimension, and the mod tile of "modtile": the register from itself
        "fix3self": lambda: VPermB32(dst=vgpr(3), src0=vgpr(3), src1=vgpr(3), src2=vgpr(9), comment=""),
        "fix5": lambda: VPermB32(dst=vgpr(5), src0=vgpr(11), src1=vgpr(5), src2=vgpr(9), comment=""),
        "fix11self": lambda: VPermB32(dst=vgpr(11), src0=vgpr(11), src1=vgpr(11), src2=vgpr(9), comment=""),
        "mfma3": lambda: MXMFMAInstruction(
            instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
            acc=vgpr(40, 8), a=vgpr(50, 8), b=vgpr(60, 8), acc2=vgpr(40, 8), mxsa=vgpr(3), mxsb=vgpr(7),
            vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment=""),
    }


def _cell(withFix, fixes=("fix3",)):
    """One cell's pre-MFMA chain: the reads, the cell's local-read wait and,
    with withFix, one fix-up op holding fixes (the fix-up of v3)."""
    build = _instructions()
    insts = {name: build[name]() for name in ("read3", "read5", "read11", "data", "wait") + tuple(fixes)}
    chain = [("lr", ["read3"]), ("lr", ["read5"]), ("lr", ["read11"]), ("lr", ["data"]), ("wait_lr", ["wait"])]
    if withFix:
        chain.append(("scale_fix", list(fixes)))
    emitted = [types.SimpleNamespace(opType=op, instructions=[insts[name] for name in names], source=None)
               for op, names in chain]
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


def test_half_disjoint_cell_keeps_a_self_permute_without_another_read():
    """ "modtile" fixes the mod tile's register from itself (and "perm" the
    last pair of a dimension): the fix-up stays ahead of MFMA 0 and brings no
    second register's read with it."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    emitted, insts, mfma = _cell(withFix=True, fixes=("fix3self",))
    _sync, prefix, reads, _requests, _others = _splitHalfDisjointCell(
        emitted, [], [list(range(len(emitted)))], [mfma])
    assert _names(prefix, insts) == ["read3", "wait", "fix3self"]
    assert _names(reads, insts) == ["read5", "read11", "data"]


def test_half_disjoint_cell_keeps_every_fix_of_its_op_and_their_reads():
    """One fix-up op holds the fix-ups of every register its MFMA's read
    event fixes ("perm": v3 from v5, v5 from v11, v11 from itself).  All stay
    ahead of MFMA 0 in the order they were emitted, with the read of every
    register one of them rewrites or takes its bytes from, also the
    registers no MFMA of this cell names."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    emitted, insts, mfma = _cell(withFix=True, fixes=("fix3", "fix5", "fix11self"))
    _sync, prefix, reads, _requests, _others = _splitHalfDisjointCell(
        emitted, [], [list(range(len(emitted)))], [mfma])
    assert _names(prefix, insts) == ["read3", "read5", "read11", "wait", "fix3", "fix5", "fix11self"]
    assert _names(reads, insts) == ["data"]


def test_half_disjoint_cell_without_a_fix_keeps_only_what_its_mfmas_read():
    """The control: without the fix-up nothing of this cell reads v5, and its
    read follows the opener with the other reads."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    emitted, insts, mfma = _cell(withFix=False)
    _sync, prefix, reads, _requests, _others = _splitHalfDisjointCell(
        emitted, [], [list(range(len(emitted)))], [mfma])
    assert _names(prefix, insts) == ["read3", "wait"]
    assert _names(reads, insts) == ["read5", "read11", "data"]


def _cell_with_data_reads(withFix):
    """A chain as the epoch start of an unprefetched kernel has it: the A and B
    reads of the next cell (v30, v31) and one this cell's MFMA consumes (v50)
    ordered ahead of the cell's scale reads."""
    from rocisa.container import DSModifiers, vgpr
    from rocisa.instruction import DSLoadB128
    build = _instructions()
    data = lambda dst: DSLoadB128(dst=vgpr(dst, 4), src=vgpr(21), ds=DSModifiers(offset=0), comment="")
    insts = {name: build[name]() for name in ("read3", "read5", "read11", "wait", "fix3")}
    insts.update(nextA=data(30), nextB=data(34), ownA=data(50))
    A, B, S = (types.SimpleNamespace(tensor=t) for t in ("A", "B", "SA"))
    chain = [("lr", ["nextA"], A), ("lr", ["ownA"], A), ("lr", ["nextB"], B), ("lr", ["read11"], S), ("lr", ["read3"], S),
             ("lr", ["read5"], S), ("wait_lr", ["wait"], None)]
    if withFix:
        chain.append(("scale_fix", ["fix3"], None))
    emitted = [types.SimpleNamespace(opType=op, instructions=[insts[name] for name in names], source=source)
               for op, names, source in chain]
    return emitted, insts, build["mfma3"]()


def test_half_disjoint_cell_with_a_scale_fix_sends_the_next_cells_data_reads_to_the_gaps():
    """In a cell with a fix-up, an A or B read the chain orders ahead of the
    cell's own scale reads, and that feeds a later cell, goes with the cell's
    other reads into the MFMA gaps.  A data read the cell's MFMAs consume
    stays, and so does a scale read of a later cell: the swap of its address
    register is an op of the same chain."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    emitted, insts, mfma = _cell_with_data_reads(withFix=True)
    _sync, prefix, reads, _requests, _others = _splitHalfDisjointCell(
        emitted, [], [list(range(len(emitted)))], [mfma])
    assert _names(prefix, insts) == ["ownA", "read11", "read3", "read5", "wait", "fix3"]
    assert _names(reads, insts) == ["nextA", "nextB"]


def test_half_disjoint_cell_without_a_scale_fix_keeps_the_chain_ahead_of_its_scale_read():
    """The control, and the limit of the rule: a cell without a fix-up (an
    even kernel whose scale reads stay in C0, or a "modtile" one) is split as
    before, the chain kept up to the last read the cell consumes."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    emitted, insts, mfma = _cell_with_data_reads(withFix=False)
    _sync, prefix, reads, _requests, _others = _splitHalfDisjointCell(
        emitted, [], [list(range(len(emitted)))], [mfma])
    assert _names(prefix, insts) == ["nextA", "ownA", "nextB", "read11", "read3", "wait"]
    assert _names(reads, insts) == ["read5"]


def test_half_disjoint_cell_refuses_a_scale_fix_outside_the_pre_mfma_chain():
    """A fix-up is an op of its consumer MFMA; one on another path would be
    spread into the MFMA gaps.  A broken invariant of the writer: the error
    that stops a build, not the RuntimeError the kernel writer turns into an
    error code."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    emitted, _insts, mfma = _cell(withFix=True)
    assert not issubclass(OddScaleSchemeError, RuntimeError)
    # the error names the cell by its first MFMA, and the fix-up
    with pytest.raises(OddScaleSchemeError,
                       match=r"^a scale fix-up outside the pre-MFMA chain of its cell "
                             r"\(first MFMA: v_mfma_scale\S+ .*\): v_perm_b32 v3, v5, v3, v9"):
        _splitHalfDisjointCell(emitted, [list(range(len(emitted)))], [], [mfma])


def test_half_disjoint_cell_refuses_a_scale_fix_op_that_is_not_a_permute_on_vgprs():
    """The split reads the registers a fix-up depends on from its v_perm_b32;
    a fix-up op that holds anything else is not skipped, it stops the build."""
    from tensilelite.Components.Subtile.InstructionScheduler import _splitHalfDisjointCell
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    emitted, _insts, mfma = _cell(withFix=True)
    emitted[-1].instructions.append(_instructions()["wait1"]())
    with pytest.raises(OddScaleSchemeError,
                       match=r"^a scale fix-up op holds something other than a v_perm_b32 on vgprs "
                             r"\(first MFMA of its cell: v_mfma_scale\S+ .*\): s_waitcnt lgkmcnt\(1\)"):
        _splitHalfDisjointCell(emitted, [], [list(range(len(emitted)))], [mfma])


def test_cell_split_error_names_the_kernel_and_the_region(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The instruction scheduler knows neither the kernel nor the region it
    schedules; an error of its cell split reaches the build with both, like
    the errors of the scale order check."""
    from rocisa.instruction import SNop
    from tensilelite.Components.Subtile import InstructionEmitter
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    emitScaleFix = InstructionEmitter.InstructionEmitter.emit_scale_fix

    def emitMore(self, source, unroll_iter=0):
        fixes = emitScaleFix(self, source, unroll_iter)
        return fixes + [SNop(waitState=0, comment="")] if fixes else fixes

    monkeypatch.setattr(InstructionEmitter.InstructionEmitter, "emit_scale_fix", emitMore)
    with pytest.raises(OddScaleSchemeError,
                       match=r"^\S+: MAINLOOP_C0: a scale fix-up op holds something other than a v_perm_b32 on vgprs "
                             r"\(first MFMA of its cell: v_mfma_scale\S+ .*\): s_nop 0"):
        _emit(gfx950_iim, assembler, _ODD_M5_2W, **_DU128)


# ---------------------------------------------------------------------------
# The final order (LogicalScheduler._holdScaleFixesInFinalOrder)
# ---------------------------------------------------------------------------
def _region(order):
    from rocisa.code import Module
    build = _instructions()
    region = Module("MAINLOOP_C0")
    for name in order.split():
        region.add(build[name]())
    container = Module("loop")
    container.add(region)
    return container, region


def _final_order_scheduler(isGfx1250=False, fusedExitArms=None):
    """A scheduler that has only what the passes over the final order of the scale fix-ups read."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    scheduler = types.SimpleNamespace(
        config=types.SimpleNamespace(scaleGroupReadTensors=("SA",)),
        _emitter=types.SimpleNamespace(tileInfoMap={"SA": types.SimpleNamespace(scalePermSelVgpr=9)}),
        _regionLabels={"MAINLOOP_C0"}, _fusedExitArms=fusedExitArms or {})
    for method in ("_padAndCheckScaleFixes", "_scaleFixSelectors", "_scaleFixRegions"):
        setattr(scheduler, method, types.MethodType(getattr(LogicalScheduler, method), scheduler))
    writer = types.SimpleNamespace(states=types.SimpleNamespace(
        kernelName="some_kernel", archCaps={"HasWmmaArbStallBit": isGfx1250}))
    return scheduler, writer


def _final_order(container, isGfx1250=False, fusedExitArms=None):
    """LogicalScheduler._holdScaleFixesInFinalOrder: every region padded and checked on its own (the tail loop)."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    scheduler, writer = _final_order_scheduler(isGfx1250, fusedExitArms)
    LogicalScheduler._holdScaleFixesInFinalOrder(scheduler, writer, (container,))


def _pad_final_order(container, isGfx1250=False, fusedExitArms=None):
    """LogicalScheduler._padScaleFixesInFinalOrder: the pad alone (the loop and its exits, which _checkFinalOrder holds)."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    scheduler, writer = _final_order_scheduler(isGfx1250, fusedExitArms)
    LogicalScheduler._padScaleFixesInFinalOrder(scheduler, writer, (container,))


def _mnemonics(region):
    return [str(inst).split()[0] for inst in region.flatitems()]


def test_final_order_pads_a_fix_left_next_to_its_mfma_in_place():
    """A pass that dropped the instructions between a fix-up and its MFMA
    leaves them adjacent; the final pass restores the two slots in the region
    object the kernel holds."""
    container, region = _region("read3 read5 wait fix3 mfma3")
    _final_order(container)
    assert container.items()[0] is region
    assert _mnemonics(region) == ["ds_read_b32", "ds_read_b32", "s_waitcnt", "v_perm_b32", "s_nop", "v_mfma_scale_f32_16x16x128_f8f6f4"]


def test_final_order_leaves_a_region_that_keeps_the_distance():
    container, region = _region("read3 read5 wait fix3 data data mfma3")
    before = list(region.flatitems())
    _final_order(container)
    assert list(region.flatitems()) == before


def test_final_order_does_not_pad_on_gfx1250():
    container, region = _region("read3 read5 wait fix3 mfma3")
    _final_order(container, isGfx1250=True)
    assert "s_nop" not in _mnemonics(region)


def test_final_order_refuses_a_region_whose_wait_no_longer_covers_a_scale_read():
    """The order check runs on the final order too: a region left with a
    wait that does not cover the fix-up's reads fails the kernel."""
    import tensilelite.Components.Subtile.SubtileScaleEmit as SSE
    container, _region_ = _region("read3 read5 wait1 fix3 data data mfma3")
    with pytest.raises(SSE.OddScaleSchemeError,
                       match=r"^some_kernel: MAINLOOP_C0 \(final order\): a scale fix-up comes before the read of v5"):
        _final_order(container)


def _fused_arm(order):
    """The loop of a fused-store arm as the kernel holds it: woven into a
    module of another name, registered by the arm's label, followed by the store."""
    from rocisa.code import Module
    build = _instructions()
    loop, store = Module("NLL_C0_FUSED_storeinit_hoistwoven"), Module("fusedStore")
    for name in order.split():
        loop.add(build[name]())
    container = Module("exits")
    container.add(loop)
    container.add(store)
    return container, loop, {"NLL_C0_FUSED": [loop, store]}


def test_final_order_pads_the_loop_of_a_fused_store_arm_in_place():
    """No module of the arm carries a region label, so the walk does not
    find it; the pass takes the arm's loop from where the scheduler keeps it."""
    container, loop, arms = _fused_arm("read3 read5 wait fix3 mfma3")
    _final_order(container)
    assert "s_nop" not in _mnemonics(loop)
    _final_order(container, fusedExitArms=arms)
    assert container.items()[0] is loop and arms["NLL_C0_FUSED"][0] is loop
    assert _mnemonics(loop) == ["ds_read_b32", "ds_read_b32", "s_waitcnt", "v_perm_b32", "s_nop", "v_mfma_scale_f32_16x16x128_f8f6f4"]


def test_final_order_refuses_a_fused_store_arm_whose_wait_no_longer_covers_a_scale_read():
    import tensilelite.Components.Subtile.SubtileScaleEmit as SSE
    container, _loop, arms = _fused_arm("read3 read5 wait1 fix3 data data mfma3")
    with pytest.raises(SSE.OddScaleSchemeError,
                       match=r"^some_kernel: NLL_C0_FUSED \(final order\): a scale fix-up comes before the read of v5"):
        _final_order(container, fusedExitArms=arms)


def test_final_order_holds_a_region_once(monkeypatch):
    """An arm whose loop was not woven is still the region _emitLoop named:
    reached by the walk and through the arm, it is checked once."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    checked = []
    check = ls.checkFinalOrder

    def record(flow, rules, kernel=""):
        checked.append("%s: %s" % (kernel, flow.region[0]))
        return check(flow, rules, kernel=kernel)

    monkeypatch.setattr(ls, "checkFinalOrder", record)
    container, region = _region("read3 read5 wait fix3 mfma3")
    _final_order(container, fusedExitArms={"NGLL_C0_INIT": [region]})
    assert checked == ["some_kernel: MAINLOOP_C0 (final order)"]
    assert _mnemonics(region).count("s_nop") == 1


@pytest.mark.parametrize("isGfx1250, nops", [(False, 1), (True, 0)])
def test_pad_of_the_final_order_rewrites_in_place_and_checks_nothing(monkeypatch, isGfx1250, nops):
    """The loop and its exits are padded region by region and then held as a
    whole (_checkFinalOrder): the pad itself is not a check."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    monkeypatch.setattr(ls, "checkFinalOrder", lambda *args, **kwargs: pytest.fail("the pad checked"))
    container, region = _region("read3 read5 wait1 fix3 mfma3")     # the wait covers nothing: a check would refuse it
    _pad_final_order(container, isGfx1250=isGfx1250)
    assert container.items()[0] is region
    assert _mnemonics(region).count("s_nop") == nops
    container, loop, arms = _fused_arm("read3 read5 wait fix3 mfma3")
    _pad_final_order(container, isGfx1250=isGfx1250, fusedExitArms=arms)
    assert arms["NLL_C0_FUSED"][0] is loop and _mnemonics(loop).count("s_nop") == nops


def _check_final_order(container, fusedExitArms=None, regionLabels=("MAINLOOP_C0",)):
    """LogicalScheduler._checkFinalOrder on a scheduler that has only what it reads; the loop is container."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    scheduler, writer = _final_order_scheduler(fusedExitArms=fusedExitArms)
    scheduler.__dict__.update(halfDisjoint=False, _nextEpochScaleReads=[], _tail_merged_scheduler=None,
                              _regionLabels=set(regionLabels))
    for method in ("_finalOrderRegions", "_mainLoopBodies"):
        setattr(scheduler, method, types.MethodType(getattr(LogicalScheduler, method), scheduler))
    return LogicalScheduler._checkFinalOrder(scheduler, writer, container, container)


def test_final_order_check_refuses_a_region_whose_wait_no_longer_covers_a_scale_read():
    """What _holdScaleFixesInFinalOrder held region by region, the one walk
    over the loop and its exits holds as well, under the same name.  The
    loop is entered with anything in flight, so the regions drain first."""
    import tensilelite.Components.Subtile.SubtileScaleEmit as SSE
    container, _region_ = _region("read3 read5 wait fix3 data data mfma3")
    assert _check_final_order(container)["scaleFixOrder"] == {"fixUps": 1}
    container, _region_ = _region("wait read3 read5 wait1 fix3 data data mfma3")
    with pytest.raises(SSE.OddScaleSchemeError,
                       match=r"^some_kernel: MAINLOOP_C0 \(final order\): a scale fix-up comes before the read of v5"):
        _check_final_order(container)
    container, _loop, arms = _fused_arm("wait read3 read5 wait1 fix3 data data mfma3")
    with pytest.raises(SSE.OddScaleSchemeError,
                       match=r"^some_kernel: NLL_C0_FUSED \(final order\): a scale fix-up comes before the read of v5"):
        _check_final_order(container, fusedExitArms=arms, regionLabels=())


def test_final_order_check_refuses_a_fix_left_next_to_its_mfma():
    """The pad runs ahead of the check; a region that reaches the check
    unpadded is refused, not emitted."""
    import tensilelite.Components.Subtile.SubtileScaleEmit as SSE
    container, _region_ = _region("read3 read5 wait fix3 mfma3")
    with pytest.raises(SSE.OddScaleSchemeError,
                       match=r"^some_kernel: MAINLOOP_C0 \(final order\): an MFMA reads v3 with 0 instruction\(s\) between it and "):
        _check_final_order(container)
    _pad_final_order(container)
    _check_final_order(container)


def test_final_order_check_follows_a_read_from_one_region_into_the_next():
    """A straight-line walk of one region forgets what the region before
    left in flight; the one walk does not."""
    import tensilelite.Components.Subtile.SubtileScaleEmit as SSE
    from rocisa.code import Module
    build = _instructions()
    container = Module("loop")
    for name, order in (("MAINLOOP_C0", "wait fix3 data data mfma3 read3"), ("MAINLOOP_C1", "fix3 wait data data mfma3")):
        region = Module(name)
        for item in order.split():
            region.add(build[item]())
        container.add(region)
    with pytest.raises(SSE.OddScaleSchemeError,
                       match=r"^some_kernel: MAINLOOP_C1 \(final order\): a scale fix-up comes before the read of v3"):
        _check_final_order(container, regionLabels=("MAINLOOP_C0", "MAINLOOP_C1"))


def test_final_order_skips_a_kernel_without_group_read_scales():
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    container, region = _region("read3 read5 fix3 mfma3")     # would fail the order check
    before = list(region.flatitems())
    scheduler = types.SimpleNamespace(config=types.SimpleNamespace(scaleGroupReadTensors=()))
    LogicalScheduler._holdScaleFixesInFinalOrder(scheduler, None, (container,))
    assert list(region.flatitems()) == before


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
    sol = _solve(gfx950_iim, assembler, mi, **_DU128)
    assert sol.get("Valid")
    assert sol.get("_DualPeriodMXFP8")


@pytest.mark.parametrize("mi", [
    _BOTH_ODD, _ODD_M5_2W, _ODD_N5_2W, _ODD_M13, _ODD_3X5_2W,
    [16, 16, 128, 1, 1, 9, 8, 2, 2],     # odd, 9 -> 5 + 4
    [16, 16, 128, 1, 1, 3, 2, 2, 2],     # odd next to a dimension that cannot be split
    _EVEN, [16, 16, 128, 1, 1, 4, 4, 2, 2],
    [16, 16, 128, 1, 1, 6, 4, 2, 2],     # even, 6 -> 4 + 2
])
def test_solution_counts_the_partitions_the_scheduler_makes(gp_gfx950, gfx950_iim, assembler, monkeypatch, mi):
    """Solution validation counts the partitions of each dimension before a
    scheduler exists; the count is the one the main loop is then scheduled
    with, for odd and for even dimensions."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    counted, scheduled = [], []
    sizes = ls.dualPeriodPartitionSizes
    emitLoop = ls.LogicalScheduler._emitLoop

    def recordSizes(*args):
        counted.append(sizes(*args))
        return counted[-1]

    def recordEmitLoop(self, writer, kernel, label, *args, **kwargs):
        if label == "MAINLOOP_C0":
            scheduled.append((self.config.numPartitionsM, self.config.numPartitionsN, self.config.numPartitions))
        return emitLoop(self, writer, kernel, label, *args, **kwargs)

    monkeypatch.setattr(ls, "dualPeriodPartitionSizes", recordSizes)
    monkeypatch.setattr(ls.LogicalScheduler, "_emitLoop", recordEmitLoop)
    _emit(gfx950_iim, assembler, mi, **_DU128)
    assert len(counted) >= 2 and scheduled
    perDim = [len(part) for part in counted[:2]]
    assert scheduled[-1] == (perDim[0], perDim[1], perDim[0] * perDim[1])
    assert scheduled[-1][2] >= 2
