# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Replay of the MX scale SRD limit across the emitted scale-pointer updates of whole kernels.

The base of a tracked scale SRD advances by one epoch per scale load and Srd+2 shrinks with it, with no
clamp. A tile with one scale group (M or N <= 32) has no slack past the epochs it reads, and a LocalSplitU
group starts with its limit already lowered by its K slice, so a shrink that runs past zero would wrap as
an unsigned dword and a later load would see a huge window. The invariant: no scale load of the emitted
program sees a wrapped limit, for every K, grid and LocalSplitU group.

A group with no K in the tail still runs the tail loop; emitLsuTailSrdClamp zeroes its limit first, so its
tail loads are modelled as closed. Kernels: LocalSplitU 2 at DepthU 512 and LocalSplitU 4 at DepthU 1024
(2D A scale, PrefetchGlobalRead 2 and 3) and the dual-period DepthU 128 kernel with the 1D and 2D A scale.
"""

import functools
import pathlib
import re
import tempfile
from types import SimpleNamespace

import pytest
import yaml

from config_harness import emit_kernels_from_config, solutions_from_config

pytestmark = pytest.mark.unit

_U32 = 0xFFFFFFFF
_SIGN_BIT = 1 << 31

# ---------------------------------------------------------------------------
# The kernels: one benchmark problem per entry, written to a scratch YAML.
# ---------------------------------------------------------------------------
_LSU_FORKS = {
    "KernelLanguage": ["Assembly"], "PrefetchLocalRead": [1], "ScheduleIterAlg": [3],
    "ExpandPointerSwap": [True], "TransposeLDS": [1], "LocalReadVectorWidth": [16],
    "GlobalReadVectorWidthA": [16], "GlobalReadVectorWidthB": [16], "StaggerU": [0],
    "SourceSwap": [True], "WorkAssignment": ["StaticGrid"], "GlobalSplitU": [1], "UseSubtileImpl": [True],
}
_DUAL_PERIOD_FORKS = {
    "KernelLanguage": ["Assembly"], "MatrixInstruction": [[16, 16, 128, 1, 1, 8, 8, 2, 2]],
    "PrefetchGlobalRead": [2], "PrefetchLocalRead": [1], "DepthU": [128], "ScheduleIterAlg": [3],
    "DirectToLds": [1], "TileProcessingStrategy": ["StreamK"], "WorkAssignment": ["StaticGrid"],
    "StaggerU": [0], "WorkGroupMapping": [4], "UseSubtileImpl": [True],
}


def _lsuForks(matrixInstruction, localSplitU, depthU, prefetchGlobalRead):
    return dict(_LSU_FORKS, MatrixInstruction=[matrixInstruction], WorkGroup=[[16, 16, localSplitU]],
                DepthU=[depthU], PrefetchGlobalRead=[prefetchGlobalRead])


_MT32X32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]
_MT16X32 = [16, 16, 128, 1, 1, 1, 2, 1, 1]

# name -> (scale block A, destination type, forks, K values, free sizes). The sizes include one scale
# group, a partial last group and several workgroups; K runs from below one DepthU to several.
_CASES = {
    "2d_lsu2_du512_pgr2": ([32, 32], "s", _lsuForks(_MT32X32, 2, 512, 2),
                           [128, 256, 384, 512, 640, 1024, 1152], [1, 16, 32, 33, 100, 1000]),
    "2d_lsu2_du512_pgr3": ([32, 32], "s", _lsuForks(_MT32X32, 2, 512, 3),
                           [128, 256, 384, 512, 640, 1024, 1152], [1, 16, 32, 33, 100, 1000]),
    "2d_lsu4_du1024_pgr2": ([32, 32], "s", _lsuForks(_MT32X32, 4, 1024, 2),
                            [256, 512, 768, 1024, 1152, 2048], [1, 16, 32, 33, 100]),
    "2d_lsu4_du1024_pgr3": ([32, 32], "s", _lsuForks(_MT16X32, 4, 1024, 3),
                            [256, 512, 768, 1024, 1152, 2048], [1, 16, 32, 33, 100]),
    "1d_dual_period_du128": (32, "b", _DUAL_PERIOD_FORKS, [128, 256, 384, 512, 2176], [1, 16, 32, 33, 100, 257]),
    "2d_dual_period_du128": ([32, 32], "b", _DUAL_PERIOD_FORKS, [128, 256, 384, 512, 2176],
                             [1, 16, 32, 33, 100, 257]),
}
_NAMES = list(_CASES)

_MARKS = ["skip-gfx900", "skip-gfx906", "skip-gfx908", "skip-gfx90a", "skip-gfx940", "skip-gfx941",
          "skip-gfx942", "skip-gfx1010", "skip-gfx1011", "skip-gfx1012", "skip-gfx1030", "skip-gfx1100",
          "skip-gfx1101", "skip-gfx1102", "skip-gfx1200", "skip-gfx1201", "skip-gfx1250"]


def _config(name):
    mxBlockA, destType, forks, _, sizes = _CASES[name]
    problemType = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": destType, "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "MXBlockA": mxBlockA, "MXBlockB": 32, "TransposeA": True,
        "TransposeB": False, "UseBeta": True, "Batched": True,
    }
    return {
        "TestParameters": {"marks": _MARKS},
        "GlobalParameters": {"MinimumRequiredVersion": "5.0.0", "MXScaleFormat": 1},
        "BenchmarkProblems": [[problemType, {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": [{key: value} for key, value in forks.items()],
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [128, 128, 1, 128]}]}]}]],
    }


_workDir = tempfile.TemporaryDirectory(prefix="rf_scale_limit_")


@pytest.fixture(scope="session", autouse=True)
def _removeWorkDir():
    """Remove the generated configs explicitly: xdist workers exit without running finalizers."""
    yield
    _workDir.cleanup()


@functools.lru_cache(maxsize=None)
def _kernelOf(name):
    """The emitted asm and generated state of the single kernel of a case, with its replay programs."""
    path = pathlib.Path(_workDir.name) / f"{name}.yaml"
    path.write_text(yaml.safe_dump(_config(name)))
    results = emit_kernels_from_config(str(path), limit=None, arch="gfx950")
    assert len(results) == 1 and not results[0][2], "expected one generated kernel"
    asm = results[0][1]
    state = solutions_from_config(str(path), arch="gfx950")[0]._state
    is2D = _CASES[name][0] != 32
    tcs = [tc for tc in ("MXSA", "MXSB") if _advances(asm, tc) and _shrinks(asm, tc)]
    assert tcs, "no tracked scale limit in the kernel"
    return SimpleNamespace(
        asm=asm, tcs=tcs, depthU=state["DepthU"], lsu=state.get("LocalSplitU", 1),
        macroTile={"MXSA": state["MacroTile0"], "MXSB": state["MacroTile1"]},
        # One scale row group is 32 rows of 1D scale, or one row of the 2D A scale.
        rowsPerGroup={tc: 1 if tc == "MXSA" and is2D else 32 for tc in tcs},
        programs={tc: _programOfAsm(asm, tc) for tc in tcs})


# ---------------------------------------------------------------------------
# Reading the emitted asm.
# ---------------------------------------------------------------------------
def _advances(asm, tc):
    return [int(v) for v in re.findall(
        rf"s_add_u32 s\[sgprSrd{tc}\], s\[sgprSrd{tc}\], (\d+) +// {tc}: advance", asm)]


def _shrinks(asm, tc):
    return [int(v) for v in re.findall(
        rf"s_sub_u32 s\[sgprSrd{tc}\+2\], s\[sgprSrd{tc}\+2\], (\d+) +// shrink num_records in lock-step", asm)]


def _scaleAdvance(asm, tc):
    """Bytes the scale SRD advances per epoch, read off the emitted base advances."""
    advances = set(_advances(asm, tc))
    assert len(advances) == 1, advances
    assert _shrinks(asm, tc) == _advances(asm, tc), "the limit does not shrink by every base advance"
    return advances.pop()


def _region(asm, begin, end):
    return asm[asm.index(begin):asm.index(end)]


# Clones and the fused/plain store variants of NGLL and NLL are exclusive paths, not a sequence.
_EXCLUSIVE_PATHS = re.compile(
    r"^(?:s_branch label_NGLL_C\d_PostInitNGLL|label_NGLL_C\d_(?:PlainNGLL|PostInitNGLL):|label_ExitC0:).*$", re.M)
# The pre-loop leaves for an exit path when LoopCounterL is at most the threshold of a compare.
_PRELOOP_EXIT = re.compile(
    r"s_cmp_le_u32 s\[sgprLoopCounterL\], (\d+) +// LoopCounter LE \d+\?\n(?:[^\n]*\n){0,8}?[^\n]*?(label_SkipTo\w+)")


# A PGR 3 pre-loop issues all three stages behind two guards, then leaves for an exit path at the end.
_PRELOOP_STAGE_GUARD = re.compile(r"^s_cbranch_scc1 label_SubtilePreloop(?:NoMT1|OnlyMT1) .*$", re.M)
_GUARDED_EXIT = re.compile(
    r"s_cmp_le_u32 s\[sgprLoopCounterL\], (\d+) +// LoopCounter LE \d+\?\n\s*s_cbranch_scc1 (label_SkipTo\w+)")


def _preloopParts(preloop):
    """The events text before the first exit skip, then (threshold, exit label, events text above it) per exit."""
    if "label_SubtilePreloopOnlyMT1:" not in preloop:
        first, *rest = _PRELOOP_EXIT.split(preloop)
        return first, [(rest[i], rest[i + 1], rest[i + 2]) for i in range(0, len(rest), 3)]
    first, secondStage, thirdStage = _PRELOOP_STAGE_GUARD.split(preloop)
    exits = _GUARDED_EXIT.findall(preloop)
    # The stage each exit skips: the second above the NLL threshold, the third above the NGLL one, none above the last.
    return first, [(threshold, label, stage)
                   for (threshold, label), stage in zip(exits, (secondStage, thirdStage, ""))]


def _events(text, tc):
    """Scale loads (L) and base advances (A) of a code region, in program order."""
    event = re.compile(
        rf"^(?:(buffer_load_dword(?:x\d)? v\d+, s\[sgprSrd{tc}:)|s_add_u32 s\[sgprSrd{tc}\], .*// {tc}: advance)",
        re.M)
    return "".join("L" if m.group(1) else "A" for m in event.finditer(text))


def _pathEvents(text, tc):
    paths = {_events(piece, tc) for piece in _EXCLUSIVE_PATHS.split(text)} - {""}
    assert len(paths) <= 1, f"exclusive paths disagree on the scale events: {paths}"
    return paths.pop() if paths else ""


def _exitPathEvents(asm, label, tc):
    """Scale events from a label to the end of the main part: a branch to the tail, or the tail label."""
    start = asm.index(f"\n{label}:")
    ends = [asm.find(end, start) for end in ("s_branch label_SkipToEnd", "\nlabel_SkipToEnd:")]
    text = asm[start:min(end for end in ends if end >= 0)]
    # The exit labels in the text are consecutive stages of one path.
    return "".join(_pathEvents(stage, tc) for stage in re.split(r"^label_SkipTo\w+:.*$", text, flags=re.M))


def _programOfAsm(asm, tc):
    """Scale events of each part of a kernel and the loop-counter thresholds that select them.

    The pre-loop is a first part that every K >= DepthU runs, then parts that each need LoopCounterL
    above a threshold and, below it, an exit path. The loop is its unrolled copies; each ends in a
    decrement of LoopCounterL and a compare with the exit count.
    """
    preloop = _region(asm, "/* PRELOOP start */", "/* PRELOOP end */")
    first, exits = _preloopParts(preloop)
    loop = _region(asm, "label_LoopBeginL:", "label_SkipMainloop:")
    copies = re.split(r"s_sub_u32 s\[sgprLoopCounterL\].*dec counterL.*\n", loop)[:-1]
    assert copies, "no unrolled loop copy found"
    exitCounts = [int(count) for count in re.findall(r"// counterL == (\d+)\? \(copy \d exit\)", loop)]
    assert len(exitCounts) == len(copies) and len(set(exitCounts)) == 1, exitCounts
    tail = _region(asm, "label_SkipToEnd:", "label_SkipTailLoopL:")
    return SimpleNamespace(
        first=_events(first, tc),
        # (threshold, exit path events, events of the part that runs above the threshold).
        parts=[(int(threshold), _exitPathEvents(asm, label, tc), _events(stage, tc))
               for threshold, label, stage in exits],
        copies=[_events(copy, tc) for copy in copies],
        exitCount=exitCounts[0],
        loopExit=_exitPathEvents(asm, "label_SkipMainloop", tc),
        tail=_events(tail, tc),
        restoresOverAdvance=f"// {tc}: restore" in tail,
        inc=_scaleAdvance(asm, tc))


def _hasTailClamp(asm, tc):
    """True if the tail zeroes the limit of a group without tail K before the tail loop."""
    return re.search(rf"s_cselect_b32 s\[sgprSrd{tc}\+2\], 0, s\[sgprSrd{tc}\+2\] +// {tc}: no tail K", asm)


# ---------------------------------------------------------------------------
# The replay.
# ---------------------------------------------------------------------------
def _replayLimits(program, fullIters, hasTail, limit):
    """Srd+2 (unsigned dwords) seen by the main-part and the tail scale loads of a work item.

    The shrink is the asm's bare subtraction: a limit that runs below zero wraps.
    """
    seen = []

    def run(events):
        nonlocal limit
        for event in events:
            if event == "L":
                seen.append(limit & _U32)
                continue
            limit -= program.inc

    def runMain():
        counter = fullIters
        run(program.first)
        for threshold, exitEvents, events in program.parts:
            if counter <= threshold:
                run(exitEvents)
                return
            run(events)
        assert counter > program.exitCount, "the loop is entered only above its exit count"
        while True:
            for copy in program.copies:
                run(copy)
                counter -= 1
                if counter == program.exitCount:
                    run(program.loopExit)
                    return

    if fullIters >= 1:
        runMain()
        if program.restoresOverAdvance:
            limit += program.inc
    mainLoads = len(seen)
    if hasTail:
        run(program.tail)
    return seen[:mainLoads], seen[mainLoads:]


def _scaleSrdLimitLines(asm, tc):
    """Scalar instructions that compute Srd+2 of a scale tensor, up to the limit itself."""
    lines = asm.splitlines()
    start = lines.index(f"/* global read addresses: addresses {tc.lower()} */")
    end = next(i for i in range(start, len(lines)) if f"buffer_load limit for {tc}" in lines[i])
    return [l.split("//")[0].strip() for l in lines[start + 1:end + 1] if l.startswith("s_")]


# The symbols the limit computation reads, by scale tensor: workgroup id, free size, K-span stride.
_SRD_LIMIT_SYMBOLS = {
    "MXSA": ("sgprWorkGroup0", "sgprSizeI", "sgprStrideMXSA0I"),
    "MXSB": ("sgprWorkGroup1", "sgprSizeJ", "sgprStrideMXSB1J"),
}


def _evaluateScaleSrdLimit(lines, workGroup, size, span, tc):
    """Run the limit computation of the asm; 32-bit, the high halves of the products are zero."""
    workGroupSymbol, sizeSymbol, strideSymbol = _SRD_LIMIT_SYMBOLS[tc]
    symbols = {workGroupSymbol: workGroup, sizeSymbol: size, strideSymbol: span}
    regs = {}

    def read(operand):
        operand = operand.strip()
        if operand.startswith("s[sgpr"):
            return symbols[operand[2:-1]]
        return regs[operand] if operand.startswith("s") else int(operand, 0)

    ops = {
        "s_mul_i32": lambda a, b: a * b,
        "s_add_u32": lambda a, b: a + b,
        "s_sub_u32": lambda a, b: a - b,
        "s_min_u32": min,
        "s_lshr_b32": lambda a, b: a >> b,
        "s_mov_b32": lambda a: a,
        "s_lshl_b32": lambda a, b: a << b,
    }
    for line in lines:
        name, operands = line.split(None, 1)
        if name == "s_mul_hi_u32":
            continue
        dst, *srcs = [o.strip() for o in operands.split(",")]
        assert name in ops, "unexpected instruction in the scale limit computation: " + line
        key = dst[2:-1] if dst.startswith("s[sgpr") else dst
        regs[key] = ops[name](*[read(o) for o in srcs]) & _U32
    return regs[f"sgprSrd{tc}+2"]


def _roundUp(value, multiple):
    return -(-value // multiple) * multiple


def _workGroupLimits(kernel, tc, k, size):
    """(scale groups, start limit, span) of the Srd+2 of each workgroup along the free dimension."""
    macroTile = kernel.macroTile[tc]
    lines = _scaleSrdLimitLines(kernel.asm, tc)
    # Host layout: a scale group holds K / 32 bytes per row, rounded to 8, for each of its rows.
    span = _roundUp(-(-k // 32), 8) * kernel.rowsPerGroup[tc]
    groupsInTile = -(-macroTile // 32)
    numGroups = -(-size // 32)
    for workGroup in range(-(-size // macroTile)):
        groups = min(numGroups - workGroup * macroTile // 32, groupsInTile)
        assert _evaluateScaleSrdLimit(lines, workGroup, size, span, tc) == groups * span
        yield groups, groups * span, span


def _wrappedLoads(program, depthU, lsu, tailClamped, fullIters, tail, start, group):
    """Limits seen by the loads of one LocalSplitU group that are wrapped; closed tail loads are exempt."""
    main, tailLoads = _replayLimits(program, fullIters, bool(tail), start)
    ownsTail = tail > group * (depthU // lsu)
    if tailClamped and not ownsTail:
        tailLoads = []
    return [limit for limit in main + tailLoads if limit >= _SIGN_BIT]


def _scenarios():
    for name in _NAMES:
        _, _, _, ks, _ = _CASES[name]
        for k in ks:
            yield pytest.param(name, k, id=f"{name}-K{k}")


@pytest.mark.parametrize("name,k", _scenarios())
def test_no_scale_load_sees_a_wrapped_limit(name, k):
    kernel = _kernelOf(name)
    sizes = _CASES[name][4]
    fullIters, tail = divmod(k, kernel.depthU)
    for tc in kernel.tcs:
        program = kernel.programs[tc]
        columnBytes = program.inc // kernel.lsu
        tailClamped = bool(_hasTailClamp(kernel.asm, tc))
        assert tailClamped or kernel.lsu == 1, "an LSU kernel leaves a group's tail limit open"
        for size in sizes:
            for _, tileLimit, _ in _workGroupLimits(kernel, tc, k, size):
                for group in range(kernel.lsu):
                    # A group starts with its limit lowered by its own K column of the epoch.
                    start = max(tileLimit - group * columnBytes, 0)
                    wrapped = _wrappedLoads(program, kernel.depthU, kernel.lsu, tailClamped,
                                            fullIters, tail, start, group)
                    assert not wrapped, (tc, size, group, wrapped)


@pytest.mark.parametrize("name,k", _scenarios())
def test_every_real_scale_load_stays_inside_its_window(name, k):
    """The limit never clips a load that reads real K: it covers the bytes the tile reads at that epoch."""
    kernel = _kernelOf(name)
    sizes = _CASES[name][4]
    fullIters, tail = divmod(k, kernel.depthU)
    for tc in kernel.tcs:
        program = kernel.programs[tc]
        inc, lsu = program.inc, kernel.lsu
        columnBytes = inc // lsu
        # K covered by one epoch's advance: inc bytes of K blocks per scale row (32 K each).
        epochs = -(-k * kernel.rowsPerGroup[tc] // (32 * inc))
        for size in sizes:
            for groups, tileLimit, span in _workGroupLimits(kernel, tc, k, size):
                for group in range(lsu):
                    start = max(tileLimit - group * columnBytes, 0)
                    main, tailLoads = _replayLimits(program, fullIters, bool(tail), start)
                    limits = main + tailLoads
                    assert limits, "the kernel issued no scale load"
                    for j, limit in enumerate(limits[:epochs]):
                        needed = min(columnBytes, span - j * inc - group * columnBytes)
                        if needed <= 0:
                            continue
                        assert limit >= (groups - 1) * span + needed, (tc, size, group, j, limits)


def test_a_wrapping_shrink_is_caught_by_the_replay():
    """Self-check: the derived M <= 32 case with a limit one shrink too small wraps on the second load."""
    program = SimpleNamespace(first="LA", parts=[], copies=["LA"], exitCount=0, loopExit="", tail="",
                              restoresOverAdvance=False, inc=16)
    main, _ = _replayLimits(program, 1, False, 8)
    assert main == [8, (8 - 16) & _U32]
    assert _wrappedLoads(program, 512, 2, False, 1, 0, 8, 1) == [(8 - 16) & _U32]
    assert _wrappedLoads(program, 512, 2, False, 1, 0, 16, 1) == []


@pytest.mark.parametrize("name", [n for n in _NAMES if "lsu" in n])
def test_lsu_kernels_close_the_tail_limit_of_a_group_without_tail_k(name):
    """The replay models the tail loads of such a group as closed; pin the clamp it relies on."""
    kernel = _kernelOf(name)
    for tc in kernel.tcs:
        assert _hasTailClamp(kernel.asm, tc), tc
