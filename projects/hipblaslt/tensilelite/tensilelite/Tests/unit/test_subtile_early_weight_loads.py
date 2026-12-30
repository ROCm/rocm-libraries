# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The first DirectToLds weight (A) loads of a gfx950 MXFP8 subtile kernel issue before the kernarg wait.

A persistent static-grid kernel with a pre-shuffled DirectToLds A issues its stage-0 A loads for a
plain, single batch, K >= DepthU launch right after the tile mapping. They use only the arguments the
SGPR preload delivers; the wait for the rest of the kernel arguments and the alpha short circuit move
behind them, to where the B address code first reads a non-preloaded argument. Any other launch, and
every later tile of the persistent loop, takes the generic arm, which waits first. A launch that
issued early but has no loop to run (K < DepthU, Alpha == 0) drains the loads before it moves on.

A pre-shuffled DirectToVgprA (B and the scales DirectToLds) qualifies too. Its early loads fill the stage-0
A tile registers, which they write asynchronously, so the GR offset code of B moves to the top of the preloop,
where it draws its scratch from the idle tiles and cannot touch the registers the loads write.

Kernels that do not qualify (an unswizzled A, no K tail, a non-persistent or StreamK grid, a DirectToVgprA
with the "modtile" ownership or LocalSplitU) keep the prologue they had.

CPU-only. No GPU and no hardware access.
"""
import re

import pytest

import config_harness

from subtile_mxfp8_odd_test_helpers import emit_solution, make_params
from tensilelite.SolutionStructs.Solution import Solution
from test_subtile_dtva_gate import dtvaParams

pytestmark = pytest.mark.unit

_WG_ONE_WAVE = [16, 4, 1]
_MI_MT16 = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_MI_MT128 = [16, 16, 128, 1, 1, 2, 2, 4, 1]
_PERSISTENT = dict(TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid")
# The kernarg loads still in flight when the early loads issue: AddressB through the C strides.
_INFLIGHT = range(23, 48)
_KERNARG_WAIT = re.compile(r"^s_waitcnt lgkmcnt\(0\)\s+// wait for \d+/\d+ bytes of kern args over preload")


def _solution(gfx950_iim, assembler, params):
    params.pop("StreamK", None)
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol.get("Valid")
    src = emit_solution(assembler, sol)
    assert ("MXAE8B32x32" in src) == (params["ProblemType"]["MXBlockA"] == [32, 32])
    return src


def _dtlParams(gfx950_iim, scale2D, pgr=1, **over):
    params = make_params(gfx950_iim, _MI_MT16, 512, pgr, PrefetchLocalRead=1, WorkGroup=_WG_ONE_WAVE, **over)
    params["ProblemType"]["SwizzleTensorA"] = True
    if scale2D:
        params["ProblemType"]["MXBlockA"] = [32, 32]
    return params


@pytest.fixture(scope="module")
def sources(gp_gfx950, gfx950_iim, assembler):
    def dtl(scale2D, **over):
        return _solution(gfx950_iim, assembler, _dtlParams(gfx950_iim, scale2D, **dict(_PERSISTENT, **over)))

    def dtva(scale2D, **over):
        over = dict(dict(AssertSummationElementMultiple=128), **_PERSISTENT, **over)
        return _solution(gfx950_iim, assembler, dtvaParams(gfx950_iim, scale2D, **over))

    return {
        "dtl-1001": dtl(False),
        "dtl-1020": dtl(True),
        "dtl-pgr2": dtl(False, pgr=2),
        "dtva-1001": dtva(False),
        "dtva-1020": dtva(True),
        "dtva-pgr2": dtva(False, PrefetchGlobalRead=2),
        "dtva-pgr3": dtva(False, PrefetchGlobalRead=3),
        "dtva-mt128-pgr1": dtva(False, mi=_MI_MT128, depthU=512, PrefetchGlobalRead=1),
        # Not eligible.
        "dtva-no-tail": _solution(gfx950_iim, assembler, dtvaParams(gfx950_iim, False, **_PERSISTENT)),
        "no-tail": dtl(False, AssertSummationElementMultiple=512),
        "unswizzled": _solution(gfx950_iim, assembler, make_params(
            gfx950_iim, _MI_MT16, 512, 1, PrefetchLocalRead=1, WorkGroup=_WG_ONE_WAVE, **_PERSISTENT)),
        "ordinary": _solution(gfx950_iim, assembler, _dtlParams(gfx950_iim, False)),
        "streamk": _solution(gfx950_iim, assembler, _dtlParams(
            gfx950_iim, False, TileProcessingStrategy="StreamK", WorkAssignment="StaticGrid")),
    }


_DTL = ["dtl-1001", "dtl-1020", "dtl-pgr2"]
_DTVA = ["dtva-1001", "dtva-1020", "dtva-pgr2", "dtva-pgr3", "dtva-mt128-pgr1"]
_EARLY = _DTL + _DTVA
# DepthU of the sources that do not use 512.
_DEPTHU = {"dtva-1001": 256, "dtva-1020": 256, "dtva-pgr2": 256, "dtva-pgr3": 256}
_PLAIN = ["dtva-no-tail", "no-tail", "unswizzled", "ordinary", "streamk"]


def _lines(src):
    return src.splitlines()


def _first(lines, text, start=0):
    return next(i for i in range(start, len(lines)) if text in lines[i])


def _aLoads(lines, lo, hi):
    return [i for i in range(lo, hi) if lines[i].startswith("buffer_load") and "sgprSrdA:" in lines[i]]


def _kernargWaits(lines):
    return [i for i, line in enumerate(lines) if _KERNARG_WAIT.match(line)]


class _Symbols:
    """The .set table at a point of the file, which redefinitions update in place."""

    def __init__(self):
        self.table = {}

    def feed(self, line):
        match = re.match(r"\.set\s+((?:sgpr|vgpr)\w+),\s*([^/\s]+)", line)
        if match:
            self.table[match.group(1)] = match.group(2)

    def value(self, expr):
        expr = expr.strip()
        for _ in range(16):
            names = set(re.findall(r"(?:sgpr|vgpr)\w+", expr))
            if not names:
                break
            for name in sorted(names, key=len, reverse=True):
                expr = re.sub(r"\b%s\b" % name, "(%s)" % self.table[name], expr)
        return int(eval(expr))

    def sgprs(self, operand):
        """SGPR numbers an operand names; none for any other kind of operand."""
        match = re.fullmatch(r"s\[([^\]]+)\]|s(\d+)", operand)
        if not match:
            return set()
        if match.group(2):
            return {int(match.group(2))}
        body = match.group(1)
        low, _, high = body.partition(":")
        return set(range(self.value(low), self.value(high or low) + 1)) if high else {self.value(low)}


def _operands(line):
    code = line.split("//")[0].strip()
    parts = code.split(None, 1)
    if len(parts) < 2:
        return parts[0], []
    return parts[0], [p.strip() for p in re.split(r",(?![^\[]*\])", parts[1])]


def _touched(symbols, lines, lo, hi):
    """(reads, writes) of the SGPRs the instructions of lines[lo:hi] name, kernarg loads aside."""
    reads, writes = {}, {}
    for i in range(lo, hi):
        line = lines[i].strip()
        symbols.feed(line)
        if not line or line.startswith(("/", ".", "label_")) or line.endswith(":"):
            continue
        op, operands = _operands(line)
        if op.startswith(("s_waitcnt", "s_branch", "s_cbranch", "s_nop")):
            continue
        for k, operand in enumerate(operands):
            regs = {r for r in symbols.sgprs(operand) if r in _INFLIGHT}
            if not regs:
                continue
            isDest = k == 0 and not op.startswith(("s_cmp", "s_bitcmp", "buffer_", "v_cmp"))
            (writes if isDest else reads).setdefault(i + 1, set()).update(regs)
    return reads, writes


def _earlyPath(lines):
    """Line range from the end of the kernarg-free prologue to the early arm's wait."""
    start = _first(lines, "label_MultiGemmEnd:")
    wait = next(i for i in _kernargWaits(lines) if i > start)
    return start, wait


@pytest.mark.parametrize("name", _EARLY)
def test_first_a_loads_precede_the_kernarg_wait(sources, name):
    lines = _lines(sources[name])
    start, wait = _earlyPath(lines)
    loads = _aLoads(lines, start, wait)
    assert loads, "the early arm issues no A load"
    assert max(loads) < wait
    # The wait no longer sits ahead of the tile mapping.
    assert wait > _first(lines, "label_PersistentLoopStart:") > start
    assert wait > _first(lines, "End setupNewTile")


@pytest.mark.parametrize("name", _EARLY)
def test_the_wait_sits_ahead_of_the_first_non_preloaded_read(sources, name):
    lines = _lines(sources[name])
    start, wait = _earlyPath(lines)
    # The B address code reads StrideB1J and the C/D arguments after it.
    firstLateRead = _first(lines, "s[sgprStrideB1J]", wait)
    assert wait < firstLateRead
    assert not any("sgprStrideB1J" in lines[i] for i in range(start, wait))
    alpha = _first(lines, "v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0", wait)
    assert wait < alpha < firstLateRead


@pytest.mark.parametrize("name", _EARLY)
def test_nothing_ahead_of_the_wait_touches_an_inflight_kernarg(sources, name):
    lines = _lines(sources[name])
    symbols = _Symbols()
    for line in lines[:_first(lines, "label_MultiGemmEnd:")]:
        symbols.feed(line)
    start, wait = _earlyPath(lines)
    reads, writes = _touched(symbols, lines, start, wait)
    assert not reads, "reads of an in-flight kernarg SGPR before the wait: %s" % reads
    assert not writes, "writes of an in-flight kernarg SGPR before the wait: %s" % writes


@pytest.mark.parametrize("name", _EARLY)
def test_the_stride_lives_in_a_scratch_sgpr_until_the_wait(sources, name):
    lines = _lines(sources[name])
    start, wait = _earlyPath(lines)
    alias = _first(lines, ".set sgprStrideA0I, ", start)
    scratch = int(re.match(r"\.set sgprStrideA0I, (\d+)", lines[alias]).group(1))
    assert scratch not in _INFLIGHT
    restore = _first(lines, ".set sgprStrideA0I, sgprStridesA+0", alias)
    assert alias < _aLoads(lines, start, wait)[0] < restore < wait


@pytest.mark.parametrize("name", _EARLY)
def test_the_early_arm_drops_the_batch_and_pointer_array_terms(sources, name):
    lines = _lines(sources[name])
    start, wait = _earlyPath(lines)
    early = "\n".join(lines[start:wait])
    assert "sgprStrideAK" not in early
    assert "sgprArgType" not in early.split("label_PersistentLoopStart:")[1].split("End setupNewTile")[1]
    # The generic arm keeps both.
    generic = "\n".join(lines[wait:_first(lines, "label_EarlyWeightMerge:")])
    assert "sgprStrideAK" in generic and "ArgType == 3" in generic


@pytest.mark.parametrize("name", _EARLY)
def test_the_generic_arm_waits_and_runs_the_alpha_short_circuit_first(sources, name):
    lines = _lines(sources[name])
    generic = _first(lines, "label_EarlyWeightGeneric:")
    merge = _first(lines, "label_EarlyWeightMerge:")
    wait = next(i for i in _kernargWaits(lines) if i > generic)
    alpha = _first(lines, "v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0", generic)
    firstAddress = _first(lines, "s_mov_b32 s[sgprStrideA0I], s[sgprSizeL]", generic)
    assert generic < wait < alpha < firstAddress < merge
    # The generic arm needs no scratch stride: sgprStrideA0I is its own register again.
    assert _first(lines, ".set sgprStrideA0I, sgprStridesA+0", 0) < generic


@pytest.mark.parametrize("name", _EARLY)
def test_both_arms_issue_the_same_a_loads(sources, name):
    lines = _lines(sources[name])
    wait = _earlyPath(lines)[1]
    preloop = _first(lines, "/* PRELOOP start */")
    early = [re.sub(r"//.*", "", lines[i]) for i in _aLoads(lines, 0, wait)]
    generic = [re.sub(r"//.*", "", lines[i]) for i in _aLoads(lines, wait, preloop)]
    assert early and early == generic
    # The generic copy trails the K < DepthU test and leads the B loads.
    firstGeneric = _aLoads(lines, wait, preloop)[0]
    assert _first(lines, "label_PreloopGenericWeightLoads:") < firstGeneric < _first(lines, "label_PreloopWeightLoadsDone:")
    assert preloop > _first(lines, "label_PreloopWeightLoadsDone:")
    assert not _aLoads(lines, preloop, _first(lines, "label_PreloopScaleSetup:"))


@pytest.mark.parametrize("name", _EARLY)
def test_a_launch_with_no_loop_drains_the_early_loads(sources, name):
    lines = _lines(sources[name])
    head = _first(lines, "first A loads issued before the kernarg wait?")
    done = _first(lines, "s_cbranch_scc0 label_PreloopWeightLoadsDone", head)
    assert "s[sgprLoopCounterL], 0" in lines[done - 1]
    assert lines[done + 1].startswith("s_waitcnt vmcnt(0)")
    assert lines[done + 2].startswith("s_branch label_PreloopScaleSetup")
    # The flag is spent before either exit, so a later tile takes the generic arm.
    assert "s_mov_b32 s[sgprEarlyWeightPending], 1" in lines[head + 2]


@pytest.mark.parametrize("name", _EARLY)
def test_the_gate_tests_only_preloaded_arguments(sources, name):
    lines = _lines(sources[name])
    gate = _first(lines, "weight loads before the kernarg wait")
    loop = _first(lines, "label_PersistentLoopStart:")
    assert gate < loop
    symbols = _Symbols()
    for line in lines[:gate]:
        symbols.feed(line)
    reads, writes = _touched(symbols, lines, gate, loop)
    assert not reads and not writes
    text = "\n".join(lines[gate:loop])
    assert "s_and_b32 s[sgprEarlyWeightPending], s[sgprArgType], 0xff" in text
    assert re.search(r"s_sub_u32 s\d+, s\[sgprSizesFree\+2\], 1\s", text), "the gate must test batch == 1"
    assert "s_cmp_ge_u32 s[sgprSizesSum], %u" % _DEPTHU.get(name, 512) in text
    # The gate (four), the arm test and the preloop head (a test and the spent mark) are the only users of the flag.
    users = [line.split()[0] for line in lines if "sgprEarlyWeightPending]" in line and not line.startswith(".set")]
    assert sorted(users) == sorted(["s_and_b32", "s_or_b32", "s_cselect_b32", "s_cselect_b32",
                                    "s_cmp_eq_u32", "s_cmp_eq_u32", "s_mov_b32"])
    # StaggerU is dead in these kernels: past its restore, only the alias names that register.
    assert not [line for line in lines[loop:] if "sgprStaggerU" in line]


@pytest.mark.parametrize("name", _EARLY)
def test_the_gate_sends_a_null_a_to_the_generic_arm(sources, name):
    lines = _lines(sources[name])
    gate = _first(lines, "weight loads before the kernarg wait")
    loop = _first(lines, "label_PersistentLoopStart:")
    cmp64 = _first(lines, "s_cmp_eq_u64 s[sgprAddressA:", gate)
    assert cmp64 < loop
    assert re.match(r"s_cmp_eq_u64 s\[sgprAddressA:sgprAddressA\+1\], 0\s", lines[cmp64])
    # Alpha is 0 when hipBLASLt accepts a null A, and only the generic arm short-circuits it before any load.
    select = lines[cmp64 + 1]
    assert re.match(r"s_cselect_b32 s\[sgprEarlyWeightPending\], 1, s\[sgprEarlyWeightPending\]\s", select)
    # The null test is the last write of the flag, so the K test cannot undo it.
    assert max(i for i in range(gate, loop) if "s_cselect_b32" in lines[i]) == cmp64 + 1


def test_the_inflight_kernarg_check_rejects_a_write_into_the_window():
    from types import SimpleNamespace

    from rocisa.code import Module
    from rocisa.container import sgpr
    from rocisa.instruction import SMovB32
    from tensilelite.KernelWriter import KernelWriter

    def writing(index):
        module = Module("early")
        module.add(SMovB32(dst=sgpr(index), src=0))
        return module

    writer = SimpleNamespace(kernArgInflightSgprs=lambda: _INFLIGHT)
    KernelWriter.checkClearOfInflightKernArgs(writer, writing(_INFLIGHT.start - 1))
    with pytest.raises(RuntimeError, match="in-flight kernarg SGPR"):
        KernelWriter.checkClearOfInflightKernArgs(writer, writing(_INFLIGHT.start))


@pytest.mark.parametrize("name", _EARLY)
def test_the_wait_and_the_alpha_short_circuit_leave_the_prologue(sources, name):
    lines = _lines(sources[name])
    loop = _first(lines, "label_PersistentLoopStart:")
    # Only the grouped gemm copy, out of line, and the two arms wait; the prologue does not.
    waits = _kernargWaits(lines)
    assert len(waits) == 3 and min(waits) > loop
    assert not any("sgprAlpha" in line for line in lines[:loop] if not line.startswith(".set"))


def _vgprs(operand):
    match = re.fullmatch(r"v\[(\d+):(\d+)\]|v(\d+)", operand)
    if not match:
        return set()
    if match.group(3):
        return {int(match.group(3))}
    return set(range(int(match.group(1)), int(match.group(2)) + 1))


def _vgprWrites(line):
    """VGPRs the instruction writes by its first operand; a load into LDS writes none."""
    line = line.strip()
    if not line or line.startswith(("/", ".", "label_")) or line.endswith(":"):
        return set()
    op, operands = _operands(line)
    if not operands:
        return set()
    code = line.split("//")[0]
    if op.startswith("v_") and not op.startswith(("v_cmp", "v_readfirstlane", "v_readlane")):
        return _vgprs(operands[0])
    if op.startswith("ds_read") or (op.startswith(("buffer_load", "global_load")) and " lds" not in code):
        return _vgprs(operands[0])
    return set()


def _earlyLoadRegisters(lines):
    start, wait = _earlyPath(lines)
    loads = _aLoads(lines, start, wait)
    return loads, set().union(*(_vgprs(_operands(lines[i])[1][0]) for i in loads))


@pytest.mark.parametrize("name", _DTVA)
def test_the_early_loads_are_the_stage_0_direct_to_vgpr_loads(sources, name):
    lines = _lines(sources[name])
    loads, registers = _earlyLoadRegisters(lines)
    assert all("A DTV tile" in lines[i] and " lds" not in lines[i] for i in loads)
    assert all(" K window " in lines[i] for i in loads)
    # The generic arm loads the same registers from the same addresses (test_both_arms_issue_the_same_a_loads).
    assert registers == set().union(*(_vgprs(_operands(lines[i])[1][0]) for i in _aLoads(
        lines, _first(lines, "label_PreloopGenericWeightLoads:"), _first(lines, "label_PreloopWeightLoadsDone:"))))


@pytest.mark.parametrize("name", _DTVA)
def test_the_offsets_of_the_loads_are_built_before_them_in_both_arms(sources, name):
    lines = _lines(sources[name])
    start, wait = _earlyPath(lines)
    firstLoad = _aLoads(lines, start, wait)[0]
    early = "\n".join(lines[start:firstLoad])
    assert "A DTV: lane * 16 bytes" in early and "A DTV: tile 0 per-lane global offset" in early
    # The row step reads the scratch stride, which is alive up to the restore.
    assert _first(lines, "A DTV: bytes per tile row block", start) < _first(lines, ".set sgprStrideA0I, sgprStridesA+0", start)
    generic = "\n".join(lines[_first(lines, "label_EarlyWeightGeneric:"):_first(lines, "label_EarlyWeightMerge:")])
    assert "A DTV: lane * 16 bytes" in generic
    # Nothing of the loads' address code is left for the preloop to emit a second time.
    assert sources[name].count("A DTV: lane * 16 bytes") == 2


@pytest.mark.parametrize("name", _DTVA)
def test_the_gr_offsets_of_b_open_the_preloop(sources, name):
    lines = _lines(sources[name])
    merge = _first(lines, "label_EarlyWeightMerge:")
    head = _first(lines, "first A loads issued before the kernarg wait?")
    code = "GR Offset Calculation for Subtile Based Tiling"
    assert sources[name].count(code) == 1
    # Behind the wait of both arms and ahead of every route that leaves the head, K < DepthU included.
    assert max(i for i in _kernargWaits(lines) if i < head) < _first(lines, code) < head
    assert merge < _first(lines, code)
    assert any("B: GR row_offset" in line for line in lines[_first(lines, code):head])
    assert not any("A DTV" in line for line in lines[_first(lines, code):head])


@pytest.mark.parametrize("name", _DTVA)
def test_the_gr_offsets_of_b_write_none_of_the_early_load_registers(sources, name):
    lines = _lines(sources[name])
    _, registers = _earlyLoadRegisters(lines)
    head = _first(lines, "first A loads issued before the kernarg wait?")
    written = {}
    for i in range(_first(lines, "label_EarlyWeightMerge:"), head):
        for register in _vgprWrites(lines[i]) & registers:
            written.setdefault(register, []).append(i + 1)
    assert not written, "the B offset code writes registers the early A loads target: %s" % written


@pytest.mark.parametrize("name", _DTVA)
def test_nothing_writes_the_early_load_registers_before_the_first_a_wait(sources, name):
    lines = _lines(sources[name])
    loads, registers = _earlyLoadRegisters(lines)
    firstWait = next(i for i in range(loads[-1], len(lines))
                     if lines[i].startswith("s_waitcnt") and "Wait GR (direct-to-vgpr A)" in lines[i])
    # The two generic arms are other paths: the early path jumps over them.
    skipped = [(_first(lines, "label_EarlyWeightGeneric:"), _first(lines, "label_EarlyWeightMerge:")),
               (_first(lines, "label_PreloopGenericWeightLoads:"), _first(lines, "label_PreloopWeightLoadsDone:"))]
    written = {}
    for i in range(loads[-1] + 1, firstWait):
        if any(low <= i < high for low, high in skipped):
            continue
        for register in _vgprWrites(lines[i]) & registers:
            written.setdefault(register, []).append(i + 1)
    assert not written, "registers an early A load targets are written before its wait: %s" % written


@pytest.mark.parametrize("name", _DTVA)
def test_the_offset_code_keeps_clear_of_the_kernarg_window(sources, name):
    lines = _lines(sources[name])
    start, wait = _earlyPath(lines)
    soffsets = [line for line in lines[start:wait] if "A DTV: K window offset" in line]
    # DepthU above 256 keeps its K window offsets in SGPRs, set once ahead of the loads.
    assert bool(soffsets) == (name == "dtva-mt128-pgr1")
    for line in soffsets:
        assert not (_Symbols().sgprs(_operands(line)[1][0]) & set(_INFLIGHT))


@pytest.mark.parametrize("name", _PLAIN)
def test_other_kernels_keep_the_wait_in_the_prologue(sources, name):
    lines = _lines(sources[name])
    assert "EarlyWeight" not in sources[name]
    assert "weight loads before the kernarg wait" not in sources[name]
    wait = _kernargWaits(lines)[0]
    alpha = _first(lines, "v_cmp_eq_f32 vcc, s[sgprAlpha], 0.0", wait)
    assert wait < _first(lines, "label_MultiGemmEnd:") < alpha < _aLoads(lines, 0, len(lines))[0]


@pytest.mark.parametrize("name", _EARLY + _PLAIN)
def test_kernel_assembles(sources, name):
    config_harness.assert_assembles(sources[name], f"early_weight_loads_{name}")
