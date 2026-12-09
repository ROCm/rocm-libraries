################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
################################################################################
# ISA-level regression for the dual-period MXFP8 subtile kernel.
#
# The dual-period path keeps the 128-K data loop while running a decoupled
# 256-K pre-shuffled scale epoch that is reused by two data iterations.  This
# test drives the REAL winning geometry (MT256x256, MIWT 8x4, MIWG 2x4, DU128,
# PGR2/PLR1, 4x2 partitions, N-major, WGM4) through CPU-only codegen and
# asserts the steady-state mainloop honors the scale contract:
#
#   * exactly SIX scale ds_read_b32 per 256-K epoch (4 SA groups + 2 SB groups)
#   * both K phases consumed by the MFMAs (K=0 for data iter 0, K=1 for iter 1)
#   * every scale GR / SRD-advance / LDS-swap fires exactly once per epoch
#   * architectural VGPR stays within the two-wave-slot budget (<= 128)
#
# It needs the gfx950 assembly toolchain (amdclang++); it skips otherwise.
################################################################################

import os
import re
import shutil

import pytest


# MT256x256, MIWT 8x4, MIWG 2x4: the geometry described above.
_MI_8X4 = (16, 16, 128, 1, 1, 8, 4, 2, 4)
# MT256x320, MIWT 8x10, MIWG 2x2 (library sol 102): its halves are long enough
# for planHalfDisjointBalance to move wrap A tiles into a current-cell read.
_MI_8X10 = (16, 16, 128, 1, 1, 8, 10, 2, 2)


def _emit_dual_period_kernel(plr=1, mi=_MI_8X4):
    """Build the real dual-period MXFP8 solution and return its assembly text.

    Partition-directed PLR (next-partition prefetch, n-major traversal, 2x2
    partition grid) is selected automatically from the dual-period MXFP8 solution
    parameters -- no environment knobs are required.  ``plr`` only reaches the
    solution; the schedule pins its own base, so it cannot change the assembly.
    """
    res = _codegen_kernel(plr=plr, mi=mi)
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src
    if isinstance(src, (bytes, bytearray)):
        src = src.decode(errors="replace")
    return src


def _codegen_kernel(plr=1, mx=True, mi=_MI_8X4, extra=None, debug=None, dual=None):
    """Run codegen on the dual-period geometry, or a plain-FP8 kernel when not mx.

    ``extra`` overrides solution parameters, e.g. to make the kernel persistent;
    ``debug`` sets DebugConfig fields, e.g. enableAsserts; ``dual`` is the
    expected dual-period selection, mx by default."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import validateToolchain, ToolchainDefaults
    from tensilelite.Common.GlobalParameters import assignGlobalParameters
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")

    isa = gfxToIsa("gfx950")
    iim = makeIsaInfoMap([isa], cxx)
    bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
    asm = makeAssemblyToolchain(cxx, bundler, "default").assembler
    assignGlobalParameters({}, iim)

    mi = list(mi)
    pt = {"OperationType": "GEMM", "DataType": "F8", "DestDataType": "b",
          "ComputeDataType": "s", "HighPrecisionAccumulate": True,
          "TransposeA": True, "TransposeB": False, "UseBeta": True,
          "Batched": True, "StridedBatched": True}
    if mx:
        pt.update({"MXBlockA": 32, "MXBlockB": 32})
    params = {"ProblemType": pt, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": 128,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": plr,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "DirectToLds": 1, "StreamK": 0, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": True, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 4}
    params.update(extra or {})
    params.update(matrixInstructionToMIParameters(
        mi, isa, 64, pt, params["WorkGroup"], iim))
    sol = Solution(params, False, True, False, asm, iim)
    assert sol.get("Valid"), "solution did not validate"
    assert bool(sol.get("_DualPeriodMXFP8")) == (mx if dual is None else dual), \
        "unexpected dual-period selection"

    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions, processKernelSource)
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Common.Types import DebugConfig
    import rocisa

    kernels = generateKernelObjectsFromSolutions([sol])
    kwa = KernelWriterAssembly(asm, DebugConfig(**(debug or {})))
    for kernel in kernels:
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kernel["BaseName"] = "dual_period_probe"
        try:
            kernel.duplicate = False
        except Exception:
            pass
        return processKernelSource(
            kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
    pytest.skip("no kernel object generated")


def _refuse_half_disjoint_plans(monkeypatch):
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    monkeypatch.setattr(LogicalScheduler, "_plan_half_disjoint_loads",
                        lambda self, partitions: None)


def test_refused_half_disjoint_plan_rejects_the_kernel(monkeypatch, capsys):
    _refuse_half_disjoint_plans(monkeypatch)
    res = _codegen_kernel()
    assert res.err != 0
    assert "no dual-period MXFP8 partition candidate has a half-disjoint schedule" \
        in capsys.readouterr().out


def test_plain_fp8_kernel_ignores_the_half_disjoint_plan(monkeypatch):
    _refuse_half_disjoint_plans(monkeypatch)
    assert _codegen_kernel(mx=False, mi=(16, 16, 128, 1, 1, 4, 4, 2, 2)).err == 0


def _mainloop_lines(src):
    """Return the steady-state mainloop body (label_LoopBeginL .. back-branch)."""
    lines = src.splitlines()
    start = end = None
    for i, ln in enumerate(lines):
        if start is None and ln.strip() == "label_LoopBeginL:":
            start = i
        elif start is not None and "s_cbranch_scc0 label_LoopBeginL" in ln:
            end = i
            break
    assert start is not None and end is not None, "could not locate mainloop body"
    return lines[start:end + 1]


def _mfma_gap_lines(body):
    """Code of the instructions after each mainloop MFMA, up to the next."""
    gaps = None
    out = []
    for ln in body:
        code = ln.split("//")[0].strip()
        if not code or code.startswith("/*") or code.endswith(":"):
            continue
        if code.startswith("v_mfma"):
            gaps = []
            out.append(gaps)
        elif gaps is not None:
            gaps.append(code)
    return out


def _mfma_gaps(body):
    """Opcodes of the instructions after each mainloop MFMA, up to the next."""
    return [[code.split()[0] for code in gap] for gap in _mfma_gap_lines(body)]


def _is_valu(op):
    return op.startswith("v_") and not op.startswith("v_mfma")


@pytest.fixture(scope="module")
def dual_src():
    return _emit_dual_period_kernel()


@pytest.fixture(scope="module")
def balanced_8x10():
    """The 8x10 kernel, with each body that issues balanced reads recorded.

    Returns the assembly and one (body, balanced reads, split) entry per
    such body, in emit order: split says the body's partition 0 was cut at
    the reads' consumer (_splitBalancedCells). The bodies are the
    scheduler's modules after every post-pass, so they hold the final order."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    emitLoop = ls.LogicalScheduler._emitLoop
    split = ls.LogicalScheduler._splitBalancedCells
    calls, cut = [], []

    def recordSplit(emitted_3d, *args, **kwargs):
        cells = split(emitted_3d, *args, **kwargs)
        cut.append(sum(map(len, cells)) > sum(map(len, emitted_3d)))
        return cells

    def record(self, writer, kernel, label, emitted_3d, *args, **kwargs):
        reads = [inst for partition in emitted_3d for cell in partition for em in cell
                 if em.opType == "lr" and em.source.balancedCurrentCell
                 for inst in em.instructions]
        del cut[:]
        module = emitLoop(self, writer, kernel, label, emitted_3d, *args, **kwargs)
        if reads:
            calls.append((module, reads, any(cut)))
        return module

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ls.LogicalScheduler, "_emitLoop", record)
        mp.setattr(ls.LogicalScheduler, "_splitBalancedCells", staticmethod(recordSplit))
        src = _emit_dual_period_kernel(mi=_MI_8X10)
    return src, calls


@pytest.fixture(scope="module")
def unbalanced_8x10_src():
    from tensilelite.Components.Subtile import LogicalScheduler
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LogicalScheduler, "planHalfDisjointBalance", lambda *a, **k: None)
        return _emit_dual_period_kernel(mi=_MI_8X10)


@pytest.fixture(scope="module", params=["8x4", "8x10"])
def any_src(request, dual_src, balanced_8x10):
    """Geometry-independent checks run on both kernels."""
    return dual_src if request.param == "8x4" else balanced_8x10[0]


def _body_sync(src):
    """(barriers, vmcnt waits) of each main-loop body, C0 then C1."""
    bodies, counts = _mainloop_lines(src), []
    for cell in ("C0", "C1"):
        start = next(i for i, ln in enumerate(bodies) if f"MAINLOOP_{cell} start" in ln)
        end = next(i for i, ln in enumerate(bodies) if f"MAINLOOP_{cell} end" in ln)
        code = [ln.split("//")[0].strip() for ln in bodies[start:end]]
        counts.append((sum(c.startswith("s_barrier") for c in code),
                       sum(c.startswith("s_waitcnt") and "vmcnt" in c for c in code)))
    return counts


def test_half_disjoint_bodies_open_each_half_with_a_vmem_wait_and_barrier(dual_src):
    assert _body_sync(dual_src) == [(2, 2), (2, 2)]


def _partial_lgkm_waits(src):
    """(count, lgkm ops in flight at most) of each main-loop lgkmcnt(N > 0).

    In flight is bounded only after an lgkmcnt(0) in the same body; it is
    None before one or after a label or branch."""
    waits, bound = [], None
    for ln in _mainloop_lines(src)[1:-1]:
        if "MAINLOOP_C" in ln and "start" in ln:
            bound = None
        code = ln.split("//")[0].strip()
        if not code or code.startswith("/*"):
            continue
        count = re.match(r"s_waitcnt lgkmcnt\((\d+)\)", code)
        if count and int(count.group(1)) == 0:
            bound = 0
        elif count:
            waits.append((int(count.group(1)), bound))
            bound = None if bound is None else min(bound, int(count.group(1)))
        elif code.endswith(":") or "branch" in code:
            bound = None
        elif code.startswith(("ds_", "s_load", "s_buffer_load")) and bound is not None:
            bound += 1
    return waits


def test_partial_lgkm_waits_each_retire_a_read(any_src):
    waits = _partial_lgkm_waits(any_src)
    assert waits
    assert [(n, bound) for n, bound in waits if bound is not None and bound <= n] == []


_VGPR = re.compile(r"\bv\[([^\]:]+)(?::([^\]]+))?\]|\bv(\d+)\b")


def _vgprs(operands, symbols):
    """VGPR numbers named in operand text; unresolved symbols name none."""
    def value(expr):
        total = 0
        for term in expr.replace(" ", "").split("+"):
            if term.isdigit():
                total += int(term)
            elif term in symbols:
                total += symbols[term]
            else:
                return None
        return total
    regs = set()
    for m in _VGPR.finditer(operands):
        if m[3] is not None:
            regs.add(int(m[3]))
            continue
        lo = value(m[1])
        hi = lo if m[2] is None else value(m[2])
        if lo is not None and hi is not None:
            regs.update(range(lo, hi + 1))
    return regs


def _join_lgkm(a, b):
    if a is None or b is None:
        return b if a is None else a
    out = dict(a)
    for op, (regs, age) in b.items():
        out[op] = (regs, min(age, out[op][1])) if op in out else (regs, age)
    return out


def _lgkm_hazards(src):
    """Uses of a VGPR an LDS op may still be writing, on any path.

    Each LDS op in flight carries the number of LDS ops issued after it. They
    return in order, so lgkmcnt(N) retires those with N or more behind them;
    scalar loads return in any order and retire none. Nothing is assumed about
    the counter stopping issue at its maximum, so lgkmcnt(15) retires nothing.
    Paths join at labels, keeping each op's smallest count, until the states
    reaching the labels stop changing."""
    symbols = {m[1]: int(m[2]) for m in re.finditer(
        r"^\.set (vgpr\w+), (\d+)$", src, re.M)}
    program, inMacro = [], False
    for n, ln in enumerate(src.splitlines()):
        code = ln.split("//")[0].strip()
        if code.startswith(".macro"):
            inMacro = True
        if inMacro:
            inMacro = not code.startswith(".endm")
            continue
        if code and not code.startswith(("/*", ".")):
            program.append((n, code, ln))
    atLabel = {}
    for _ in range(50):
        hazards, changed, state = set(), False, {}
        for n, code, ln in program:
            if code.endswith(":"):
                state = _join_lgkm(state, atLabel.get(code[:-1]))
                continue
            if state is None:
                continue
            op, _, operands = code.partition(" ")
            if op == "s_waitcnt":
                count = re.search(r"lgkmcnt\((\d+)\)", operands)
                if count or not re.search(r"cnt\(", operands):
                    keep = int(count[1]) if count else 0
                    if keep < 15:
                        state = {k: v for k, v in state.items() if v[1] < keep}
                continue
            if op.startswith(("s_branch", "s_cbranch", "s_setpc")):
                if op.startswith("s_setpc"):
                    target = re.search(r"branch to (label_\w+)", ln)
                    assert target, ln
                    target = target[1]
                else:
                    target = operands.split()[0]
                joined = _join_lgkm(atLabel.get(target), state)
                if joined != atLabel.get(target):
                    atLabel[target], changed = joined, True
                if not op.startswith("s_cbranch"):
                    state = None
                continue
            if op == "s_endpgm":
                state = None
                continue
            writes = op.startswith(("ds_read", "ds_load", "ds_bpermute", "ds_permute",
                                    "ds_swizzle")) or "_rtn" in op
            dst, _, rest = operands.partition(",") if writes else ("", "", operands)
            busy = set().union(*(regs for regs, _ in state.values()))
            used = busy & _vgprs(rest if writes else operands, symbols)
            if used:
                hazards.add((n, min(used), code))
            if op.startswith("ds_"):
                state = {k: (regs, age + 1) for k, (regs, age) in state.items()}
                state[n] = (_vgprs(dst, symbols), 0)
        if not changed:
            return sorted(hazards)
    raise AssertionError("lgkm states at the labels did not settle")


@pytest.fixture(scope="module", params=[
    "dual_src", "balanced_8x10", "unbalanced_8x10_src", "late_reader_6x4_src",
    "square_6x6_src", "persistent_src", "tight_tail_4x2_src"])
def every_src(request):
    src = request.getfixturevalue(request.param)
    return src[0] if isinstance(src, tuple) else src


def test_no_vgpr_is_used_while_an_lds_read_may_still_write_it(every_src):
    assert _lgkm_hazards(every_src) == []


def test_lgkm_hazard_check_assumes_no_counter_stall():
    reads = "\n".join(f"ds_read_b32 v{10 + n}, v1 offset:{4 * n}" for n in range(17))
    use = "v_mov_b32 v40, v10"
    assert _lgkm_hazards(f"{reads}\ns_waitcnt lgkmcnt(15)\n{use}")
    assert _lgkm_hazards(f"{reads}\n{use}")
    assert not _lgkm_hazards(f"{reads}\ns_waitcnt lgkmcnt(14)\n{use}")
    assert _lgkm_hazards(f"{reads}\ns_waitcnt lgkmcnt(14)\nv_mov_b32 v40, v13")
    three = "\n".join(f"ds_read_b32 v{10 + n}, v1 offset:{4 * n}" for n in range(3))
    assert _lgkm_hazards(f"{three}\ns_waitcnt lgkmcnt(5)\n{use}")


def test_lgkm_hazard_check_follows_every_path():
    read, use = "ds_read_b32 v10, v1 offset:0", "v_mov_b32 v40, v10"
    assert _lgkm_hazards(f"{read}\ns_branch label_X\ns_waitcnt lgkmcnt(0)\nlabel_X:\n{use}")
    assert _lgkm_hazards(f"{read}\ns_cbranch_scc1 label_X\ns_waitcnt lgkmcnt(0)\n"
                         f"label_X:\n{use}")
    assert not _lgkm_hazards(f"{read}\ns_waitcnt lgkmcnt(0)\ns_cbranch_scc1 label_X\n"
                             f"label_X:\n{use}")
    assert _lgkm_hazards(f"label_L:\n{use}\n{read}\ns_cbranch_scc0 label_L")
    assert _lgkm_hazards(f"{read}\ns_setpc_b64 s[2:3] // branch to label_X\n"
                         f"s_waitcnt lgkmcnt(0)\nlabel_X:\n{use}")


def test_six_scale_reads_per_epoch(dual_src):
    body = _mainloop_lines(dual_src)
    reads = [ln for ln in body if "ds_read" in ln and re.search(r"// S[AB] MT=", ln)]
    assert len(reads) == 6, (
        "expected exactly six scale ds_reads per 256-K epoch, got %d:\n%s"
        % (len(reads), "\n".join(reads)))
    # 4 SA tiles + 2 SB tiles, each carrying its macro-tile epoch.
    sa = sorted(int(re.search(r"tile=(\d+)", r).group(1))
                for r in reads if "// SA " in r)
    sb = sorted(int(re.search(r"tile=(\d+)", r).group(1))
                for r in reads if "// SB " in r)
    assert sa == [0, 2, 4, 6], "scale-A tiles: %s" % sa
    assert sb == [0, 2], "scale-B tiles: %s" % sb
    assert all("MT=" in r for r in reads)


def test_both_scale_phases_consumed(dual_src):
    body = _mainloop_lines(dual_src)
    mfmas = [ln for ln in body if "v_mfma_scale" in ln]
    phases = {}
    for ln in mfmas:
        m = re.search(r"A\[\d+,K=(\d+)\]", ln)
        if m:
            phases[m.group(1)] = phases.get(m.group(1), 0) + 1
    assert set(phases) == {"0", "1"}, "MFMA scale phases present: %s" % phases
    # Symmetric: scaleReuse==2 data iterations => equal MFMA counts per phase.
    assert phases["0"] == phases["1"], "phase MFMA counts asymmetric: %s" % phases
    # Phase 1 MFMAs must select the high scale byte (op_sel_hi:[1,1]).
    for ln in mfmas:
        if re.search(r"A\[\d+,K=1\]", ln):
            assert "op_sel_hi:[1,1]" in ln, "phase-1 MFMA missing hi byte-sel: %s" % ln


def test_scale_cadence_once_per_epoch(dual_src):
    body = "\n".join(_mainloop_lines(dual_src))
    # One SRD advance, one DTL load, one GR write-half swap and one LR read-half
    # swap for EACH of the two scale tensors (MXSA, MXSB) per 256-K epoch.
    assert body.count("Scale SRD update") == 2
    scale_dtl = [
        ln for ln in body.splitlines()
        if "buffer_load" in ln and re.search(r"// S[AB] MT=", ln)
    ]
    assert len(scale_dtl) == 2, "scale DTL loads: %s" % scale_dtl
    assert len(re.findall(r"swap MXS\w+ GR m0", body)) == 2
    assert len(re.findall(r"swap MXS\w+ LR vgpr", body)) == 2


def test_valu_stays_out_of_direct_to_lds_gaps(any_src):
    for i, gap in enumerate(_mfma_gaps(_mainloop_lines(any_src))):
        assert not (any(_is_valu(op) for op in gap)
                    and any(op.startswith("buffer_load") for op in gap)), (i, gap)


def test_no_gap_opens_with_a_valu(any_src):
    for i, gap in enumerate(_mfma_gaps(_mainloop_lines(any_src))):
        assert not (gap and _is_valu(gap[0])), (i, gap)


def test_salu_issues_first_in_each_gap(any_src):
    """No SALU, m0 write or load follows a ds_read or VALU of its gap
    unless a wait, barrier or branch separates them or it uses the
    earlier instruction's result. The loop counter and back-branch after
    the C1 cell are not part of any gap."""
    body = _mainloop_lines(any_src)
    body = body[:next(i for i, ln in enumerate(body) if "MAINLOOP_C1 end" in ln)]
    for i, gap in enumerate(_mfma_gap_lines(body)):
        behind = []
        for code in gap:
            op = code.split()[0]
            if op.startswith(("s_waitcnt", "s_barrier", "s_cbranch", "s_branch")):
                behind = []
            elif op.startswith("ds_read") or _is_valu(op):
                behind.append(code)
            elif op.startswith(("s_", "buffer_load")):
                operands = code[len(op):]
                for earlier in behind:
                    dst = earlier.split()[1].rstrip(",")
                    assert dst in operands, (i, gap, earlier, code)


def test_load_runs_and_salu_per_gap_stay_capped(any_src):
    """At most five consecutive gaps issue a load, and no gap holds more
    SALU and m0 writes than its five follower slots."""
    run = 0
    for i, gap in enumerate(_mfma_gaps(_mainloop_lines(any_src))):
        run = run + 1 if any(op.startswith("buffer_load") for op in gap) else 0
        assert run <= 5, (i, gap)
        salu = [op for op in gap if op.startswith("s_") and not op.startswith(
            ("s_waitcnt", "s_barrier", "s_cbranch", "s_branch"))]
        assert len(salu) <= 5, (i, gap)


def _partition_cell_gaps(body):
    """Instructions per MFMA gap of each partition cell, in body order.

    A cell's gaps sit between its own MFMAs; the gap after its last MFMA
    holds the next cell's prefix."""
    cells = []
    gaps = None
    for ln in body:
        code = ln.split("//")[0].strip()
        if code.startswith("/* partition="):
            cells.append([])
            gaps = None
        elif not code or code.startswith("/*") or code.endswith(":"):
            continue
        elif code.startswith("v_mfma"):
            if cells:
                gaps = []
                cells[-1].append(gaps)
        elif gaps is not None:
            gaps.append(code)
    return [cell[:-1] for cell in cells if cell]


def _half_gaps(body):
    """Instructions per MFMA gap of each half, in body order.

    Partition cells of one half are scheduled together, so a half's gaps
    run across its partition markers; the gap after a cell's last MFMA
    holds the next cell's fence. Each half opens with its barrier."""
    halves = []
    gaps = None
    for ln in body:
        code = ln.split("//")[0].strip()
        if not code or code.startswith("/*") or code.endswith(":"):
            continue
        if code.startswith("v_mfma"):
            gaps = []
            if halves:
                halves[-1].append(gaps)
        elif (code.startswith("s_barrier") and gaps is not None
              and all(prior.startswith("s_waitcnt") for prior in gaps)):
            if halves and halves[-1][-1] is gaps:
                halves[-1].pop()
            halves.append([gaps])
            gaps.append(code)
        elif gaps is not None:
            gaps.append(code)
    return [half[:-1] for half in halves]


def test_c1_scale_refreshes_follow_their_last_readers(dual_src):
    """Each next-C0 scale refresh issues in a C1 gap at or after the one
    that follows its last C1 reader, and takes the back-edge gap only when
    that is its floor."""
    body = _mainloop_lines(dual_src)
    gap, c1Start, refreshes = -1, None, []
    for ln in body:
        code = ln.split("//")[0].strip()
        if "MAINLOOP_C1 start" in ln:
            c1Start = gap + 1
        if code.startswith("v_mfma"):
            gap += 1
        elif "prior C1 shadow" in ln:
            last = int(re.search(r"last-use=M(\d+)", ln).group(1))
            refreshes.append((gap, c1Start + last))
    backEdge = gap
    assert refreshes
    gaps = _mfma_gap_lines(body)
    for at, floor in refreshes:
        assert floor <= at <= backEdge, (at, floor)
        assert sum(code.startswith("ds_read") for code in gaps[at]) <= 2, gaps[at]
        assert at < backEdge or floor == backEdge, (at, floor)


def test_loads_share_a_gap_with_reads_only_when_no_free_gap_is_left(any_src):
    """A half puts a load beside a ds_read only when it has fewer gaps
    after its barrier that could take a load alone than loads: gaps with
    no read, wait, barrier, VALU or request, room for m0 and the load,
    and no run past five. The SRD and LDS-base updates that close the
    requests follow the last load, so a gap after the half's last SALU
    does not count."""
    def has(gap, *prefixes):
        return any(code.startswith(prefixes) for code in gap)

    halves = _half_gaps(_mainloop_lines(any_src))
    assert len(halves) == 4
    for c, gaps in enumerate(halves):
        barrier = [i for i, gap in enumerate(gaps) if has(gap, "s_barrier")]
        opened = barrier[0] + 1 if barrier else 0
        loaded = [has(gap, "buffer_load") for gap in gaps]
        lastSalu = max((i for i, gap in enumerate(gaps) if any(
            code.startswith("s_") and not code.startswith(("s_waitcnt", "s_barrier"))
            and code.split()[1:2] != ["m0,"] for code in gap)), default=-1)

        def run(i):
            left = right = i
            while left > 0 and loaded[left - 1]:
                left -= 1
            while right + 1 < len(gaps) and loaded[right + 1]:
                right += 1
            return right - left + 1

        shared = [i for i in range(opened, len(gaps))
                  if loaded[i] and has(gaps[i], "ds_read")]
        free = [i for i in range(opened, lastSalu)
                if not loaded[i] and len(gaps[i]) <= 3 and run(i) <= 5
                and not has(gaps[i], "ds_read", "s_waitcnt", "s_barrier")
                and not any(_is_valu(code.split()[0]) for code in gaps[i])
                and not any(code.split()[1:2] == ["m0,"] for code in gaps[i])]
        assert not shared or len(free) < sum(loaded), (c, shared, free, gaps)


def test_vgpr_within_two_wave_slot_budget(dual_src):
    m = re.search(r"\.vgpr_count:\s*(\d+)", dual_src)
    assert m, "could not find .vgpr_count in emitted assembly"
    vgpr = int(m.group(1))
    assert vgpr <= 128, (
        "architectural VGPR %d exceeds the two-wave-slot budget (128)" % vgpr)


def test_odd_phase_tail_swaps_scale_write_half(dual_src):
    """An odd residual re-enters mid-epoch, so the write half needs a step.

    The scale SRDs are already where the tail wants them -- the kernel seeds
    one epoch in the preloop and advances once per epoch it consumes -- so the
    only thing out of phase is which LDS half the tail's own scale load lands
    in.  Nothing here may touch Srd+0/+1/+2.
    """
    align_start = dual_src.index(
        "dual-period tail: test completed-DepthU parity for scale LDS")
    align_end = dual_src.index("label_SubtileTailScalePhased:", align_start)
    tail_start = dual_src.index("/* TAILLOOP */", align_end)
    alignment = dual_src[align_start:align_end]

    parity_test = next(
        ln for ln in dual_src.splitlines()
        if "dual-period tail: test completed-DepthU parity for scale LDS" in ln)
    assert parity_test.lstrip().startswith("s_bitcmp1_b32")
    assert re.search(r",\s*7(?:\s|//)", parity_test), parity_test
    assert "s_cbranch_scc0 label_SubtileTailScalePhased" in alignment

    for tc in ("MXSA", "MXSB"):
        swap = next(
            ln for ln in alignment.splitlines()
            if f"sgprLocalWriteBaseAddr{tc}" in ln)
        assert swap.lstrip().startswith("s_xor_b32"), swap
        assert f"sgprSwap{tc}" in swap, swap

    assert not re.search(r"SrdMXS[AB]\+?\d*\]", alignment), (
        "tail scale phase fixup must not touch the scale SRDs:\n%s" % alignment)
    assert align_start < align_end < tail_start


def test_preloop_seeds_one_scale_epoch(dual_src):
    """PGR2 seeds two data iterations but only the one epoch that covers them.

    A second scale prefetch would cover data the preloop never fetched, and
    its SRD advance would leave every later epoch load one epoch past the
    data frontier.  So the preloop issues one DTL load per scale tensor, no
    scale SRD advance, and no write-half swap -- the mainloop body owns the
    advance-swap-load cadence from there.
    """
    preloop = []
    for ln in dual_src.splitlines():
        if ln.strip() == "label_LoopBeginL:":
            break
        preloop.append(ln)
    preloop = "\n".join(preloop)

    scale_loads = [ln for ln in preloop.splitlines()
                   if ln.startswith("buffer_load") and re.search(r"// S[AB] MT=", ln)]
    assert len(scale_loads) == 2, scale_loads
    assert "Scale SRD update" not in preloop
    assert not re.search(r"swap MXS\w+ GR m0", preloop)

    wait = next(ln for ln in preloop.splitlines()
                if "Wait GR" in ln and "SA=" in ln and "s_branch" not in ln)
    assert "SA=0 SB=0" in wait, (
        "preloop wait must retire the seeded epoch, not leave one in flight: %s"
        % wait)


@pytest.fixture(scope="module", params=[
    _MI_8X4, (16, 16, 128, 1, 1, 6, 4, 2, 2), _MI_8X10], ids=["8x4", "6x4", "8x10"])
def streamk_kernel(request):
    """A dual-period kernel with StreamK, ready to simulate: the 8x4, the
    6x4 whose entry scales are last read late in C1, and the balanced 8x10.

    StreamK lets a workgroup start part-way into K, so its completed-DepthU
    count and the global K parity can differ."""
    from mxfp8_scale_provenance import Kernel
    extra = {"StreamK": 3}
    if request.param == _MI_8X10:
        # With the fused store this kernel needs 257 VGPRs, one over the cap.
        extra["PostLoopStoreInNll"] = False
    res = _codegen_kernel(mi=request.param, extra=extra)
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src
    if isinstance(src, (bytes, bytearray)):
        src = src.decode(errors="replace")
    return Kernel(src)


# No tail, K < DepthU, and odd and even completed-DepthU counts at every K
# remainder, plus one long count of each parity.
_PROVENANCE_K = sorted({128 * L + r for L in range(6) for r in (0, 32, 64, 96)} - {0}
                       | {4288, 4416})


def test_every_mfma_reads_the_scales_of_its_depthu(streamk_kernel):
    """Each scaled MFMA reads scale epoch DU // 2, half DU % 2, of the DepthU
    its A/B operands come from.

    StreamK starts a workgroup on a whole scale epoch, so only even starts are
    valid. The tail cases are the fragile ones: the tail's own scale load has
    to land in the half the tail reads on an odd count, and when the
    workgroup ran at most one DepthU it is the only load that fills it."""
    bad = []
    for K in _PROVENANCE_K:
        for start in (0, 2, 4):
            if start >= -(-K // 128):
                continue
            checks, unresolved = streamk_kernel.run(K, start)
            assert checks and unresolved == 0, (K, start, len(checks), unresolved)
            bad += [(K, start, c["line"], c["du"], c["got"]) for c in checks
                    if c["got"] != (c["du"] // 2, c["du"] % 2)]
    assert not bad, "(K, start, line, DU, (epoch, half) read): %s" % bad[:8]


def test_every_mfma_of_the_fused_store_arms_reads_the_scales_of_its_depthu(streamk_kernel):
    """A PostLoopStoreInNll kernel leaves the loop through NGLL_C*_INIT and
    NLL_C*_FUSED when its store is fused. The scales those bodies read are
    checked like the plain ones, and all four bodies are reached."""
    if "sgprPostLoopFusedStore" not in streamk_kernel.syms:
        pytest.skip("this geometry has no fused store")
    bad, bodies = [], set()
    for K in _PROVENANCE_K:
        for start in (0, 2, 4):
            if start >= -(-K // 128):
                continue
            checks, unresolved = streamk_kernel.run(K, start, fused=True)
            assert checks and unresolved == 0, (K, start, len(checks), unresolved)
            bodies |= {streamk_kernel.body(c["line"]) for c in checks}
            bad += [(K, start, c["line"], c["du"], c["got"]) for c in checks
                    if c["got"] != (c["du"] // 2, c["du"] % 2)]
    assert not bad, "(K, start, line, DU, (epoch, half) read): %s" % bad[:8]
    assert {"NGLL_C0_INIT", "NGLL_C1_INIT", "NLL_C0_FUSED", "NLL_C1_FUSED"} <= bodies, bodies


def _code(ln):
    return ln.split("//")[0].strip()


def _tail_entry(src):
    """Tail lines from TAILLOOP start through its first run of MFMAs.

    Returns the lines (comments kept) and the indices of the parity branch
    around the scale-dword shift and of its target label."""
    lines = src[src.index("/* TAILLOOP start */"):].splitlines()
    raw = [ln for ln in lines if _code(ln) and not _code(ln).startswith("/*")]
    last = next(i for i, ln in enumerate(raw) if _code(ln).startswith("v_mfma"))
    while last + 1 < len(raw) and _code(raw[last + 1]).startswith("v_mfma"):
        last += 1
    raw = raw[:last + 1]
    code = [_code(ln) for ln in raw]
    branch = next(i for i, c in enumerate(code)
                  if c.startswith("s_cbranch_scc0 label_SubtileTailScalePhase0"))
    label = code.index(code[branch].split()[1] + ":")
    return raw, branch, label


def _tail_paths(src):
    """Code each parity takes from TAILLOOP start to the end of the first MFMA run."""
    raw, branch, label = _tail_entry(src)
    code = [_code(ln) for ln in raw]
    return {"odd": code[:label] + code[label + 1:],
            "even": code[:branch + 1] + code[label + 1:]}


def _mfma_scale_regs(code):
    ops = [o.strip() for o in code.split(None, 1)[1].split(",")]
    return [ops[4].split()[0], ops[5].split()[0]]


def _wait_states(codes):
    n = 0
    for c in codes:
        nop = re.match(r"s_nop\s+(\d+)$", c)
        n += int(nop.group(1)) + 1 if nop else 1
    return n


def test_odd_phase_tail_shifts_every_scale_dword_to_phase_one(dual_src):
    """The tail MFMAs encode phase 0 of each scale dword. After an odd
    completed-DepthU count the tail's DU is phase 1 of its epoch, so every scale
    vgpr the tail consumes moves down one phase on that path, and only there."""
    raw, branch, label = _tail_entry(dual_src)
    code = [_code(ln) for ln in raw]
    parity = code[branch - 1]
    assert parity.startswith("s_bitcmp1_b32") and "SizesSum+0" in parity, parity
    assert re.search(r",\s*7$", parity), parity

    masked = {_code(ln).split()[1].rstrip(",") for ln in raw if "mask scale vgpr" in ln}
    assert masked
    shifted = []
    for c in code[branch + 1:label]:
        op, args = c.split(None, 1)
        assert op == "v_lshrrev_b32", c
        dst, amount, src = [a.strip() for a in args.split(",")]
        assert int(amount, 0) == 16 and dst == src, c
        shifted.append(dst)
    assert sorted(shifted) == sorted(masked)

    mfmas = [c for c in code[label:] if c.startswith("v_mfma")]
    assert {r for c in mfmas for r in _mfma_scale_regs(c)} <= masked
    assert all("op_sel_hi:[0,0]" in c for c in mfmas), mfmas


@pytest.fixture(scope="module")
def tight_tail_4x2_src():
    """MT128x64, MIWT 4x2: the tail's first MFMA reads the scale vgpr written
    last, so its s_nop is all that separates them."""
    return _emit_dual_period_kernel(mi=(16, 16, 128, 1, 1, 4, 2, 2, 2))


@pytest.fixture(scope="module", params=["8x4", "4x2"])
def tail_src(request, dual_src, tight_tail_4x2_src):
    return {"8x4": dual_src, "4x2": tight_tail_4x2_src}[request.param]


def test_tail_scale_writes_clear_the_mfma_read_hazard(tail_src):
    """A VALU write needs two wait states before an MFMA reads the vgpr, scale
    operands included. The tail masks (and on odd counts shifts) every scale
    vgpr right before its first MFMAs, on both parity paths."""
    checked = 0
    for parity, path in _tail_paths(tail_src).items():
        for i, c in enumerate(path):
            if not c.startswith("v_mfma"):
                continue
            for reg in _mfma_scale_regs(c):
                writes = [j for j in range(i) if _is_valu(path[j].split()[0])
                          and path[j].split()[1].rstrip(",") == reg]
                if writes:
                    checked += 1
                    gap = _wait_states(path[writes[-1] + 1:i])
                    assert gap >= 2, (parity, reg, path[writes[-1]:i + 1])
    assert checked


def test_single_period_mxfp8_keeps_its_comments_and_clears_the_tail_hazard():
    """The MT/tile comment tags belong to dual-period kernels; a single-period
    MX subtile kernel keeps develop's. Its tail masks the scale vgprs too, so
    the first MFMAs still need two wait states after those writes."""
    res = _codegen_kernel(mi=(16, 16, 128, 1, 1, 4, 2, 2, 2), extra={"DepthU": 256}, dual=False)
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
    loads = [ln for ln in src.splitlines() if ln.startswith(("ds_read", "buffer_load"))]
    assert loads and not [ln for ln in loads if "MT=" in ln]
    assert re.search(r"^ds_read_b32 .*scaleMXS[AB]\[group\d+,K=\d+\]", src, re.M)

    lines = src.splitlines()
    start = next(i for i, ln in enumerate(lines) if "TAILLOOP start" in ln)
    path = [c for c in (_code(ln) for ln in lines[start:]) if c]
    first = next(i for i, c in enumerate(path) if c.startswith("v_mfma"))
    end = next(i for i in range(first, len(path)) if not path[i].startswith("v_mfma"))
    checked = 0
    for i in range(first, end):
        for reg in _mfma_scale_regs(path[i]):
            writes = [j for j in range(i) if _is_valu(path[j].split()[0])
                      and path[j].split()[1].rstrip(",") == reg]
            if writes:
                checked += 1
                assert _wait_states(path[writes[-1] + 1:i]) >= 2, path[writes[-1]:i + 1]
    assert checked


def test_preloop_reads_only_the_entry_scales(dual_src):
    """The pre-loop prefetches partition 0's data operands and its scales.

    The loop reads a scale once per epoch.  The scales partition 0 consumes
    (the entry scales) are read for the next epoch in the tail of C1, so
    the pre-loop reads them for the first epoch, where no C1 has run; they
    are the scale reads MAINLOOP_C1 issues.  Every other scale is read at the
    head of MAINLOOP_C0, NGLL_C1 and NLL_C0, so a pre-loop copy would be
    overwritten before any MFMA consumes it.  Data local reads are
    partition-granular and feed partition 0's MFMAs.
    """
    preloop = []
    for ln in dual_src.splitlines():
        if ln.strip() == "label_LoopBeginL:":
            break
        preloop.append(ln)

    scale_lr = sorted(l.split()[1].rstrip(",") for l in preloop
                      if l.startswith("ds_read") and re.search(r"// S[AB] MT=n ", l))
    assert scale_lr and scale_lr == _scale_read_dests(dual_src, "MAINLOOP_C1")
    assert not set(scale_lr) & set(_scale_read_dests(dual_src, "MAINLOOP_C0"))

    data_lr = [l for l in preloop if "ds_read" in l and re.search(r"// [AB] MT=", l)]
    assert data_lr, "pre-loop lost its data operand prefetch"


def test_loads_name_their_macro_tile(dual_src):
    """A, B, and scale loads name the macro-tile epoch they fill.

    PGR2 issues the current tile, the next tile, and the tile two ahead.
    The comment is the identity later physical passes use to tell those
    loads apart.  Opcodes and addresses are unchanged.
    """
    src = dual_src
    assert re.search(r"// A MT=n ", src)
    assert re.search(r"// B MT=n ", src)
    assert re.search(r"// A MT=n\+1 ", src) or re.search(r"// B MT=n\+1 ", src)
    assert "MT=n+2" in src


def test_8x10_balances_main_loop_and_exit_bodies(balanced_8x10):
    """Every body that issues the balanced reads has partition 0 cut at
    their consumer, and no balanced read is left ahead of the body's first
    MFMA."""
    from tensilelite.Components.Subtile.InstructionPredicates import _isMfma
    _src, calls = balanced_8x10
    assert len(calls) == 6, "expected the C0 and C1 main-loop bodies and both NGLL and NLL copies"
    for body, reads, split in calls:
        assert split, body.name
        items = list(body.flatitems())
        first = next(k for k, inst in enumerate(items) if _isMfma(inst))
        assert all(items.index(read) > first for read in reads), body.name


def test_8x10_split_cells_are_marked_as_one_k_step(balanced_8x10):
    """The cell behind the cut is the rest of partition 0's one K step:
    its marker says so instead of counting it as a second step."""
    src, calls = balanced_8x10
    for body, _reads, _split in calls:
        lines = src.splitlines()
        start = lines.index("/* %s start */" % body.name)
        markers = [ln for ln in lines[start:lines.index("/* %s end */" % body.name, start)]
                   if ln.startswith("/* partition=")]
        assert markers == [
            "/* partition=0 subIterK=0 */",
            "/* partition=0 subIterK=0 from its balanced read's consumer */",
            "/* partition=1 subIterK=0 */", "/* partition=2 subIterK=0 */",
            "/* partition=3 subIterK=0 */"], body.name


def test_cells_that_are_not_split_keep_their_marker(dual_src):
    for name in ("MAINLOOP_C0", "MAINLOOP_C1", "NGLL_C0", "NLL_C0"):
        lines = dual_src.splitlines()
        start = lines.index("/* %s start */" % name)
        markers = [ln for ln in lines[start:lines.index("/* %s end */" % name, start)]
                   if ln.startswith("/* partition=")]
        assert markers == ["/* partition=%d subIterK=0 */" % pi for pi in range(4)], name


def _region_lines(src, name):
    """Code lines between a loop region's start and end markers."""
    lines = src.splitlines()
    start = lines.index("/* %s start */" % name)
    end = lines.index("/* %s end */" % name, start)
    return [ln.split("//")[0].strip() for ln in lines[start + 1:end]]


def _scale_read_dests(src, name):
    lines = src.splitlines()
    start = lines.index("/* %s start */" % name)
    end = lines.index("/* %s end */" % name, start)
    return sorted(ln.split()[1].rstrip(",") for ln in lines[start + 1:end]
                  if ln.startswith("ds_read") and re.search(r"// S[AB] ", ln))


# Each exit body runs the unroll copy of the opposite main-loop body.
_ROLE = {"NGLL_C1": "MAINLOOP_C0", "NGLL_C0": "MAINLOOP_C1", "NLL_C0": "MAINLOOP_C0"}


@pytest.fixture(scope="module")
def late_reader_6x4_src():
    """MIWT 6x4: the entry scales' last C1 readers sit late in the tail."""
    return _emit_dual_period_kernel(mi=(16, 16, 128, 1, 1, 6, 4, 2, 2))


@pytest.fixture(scope="module")
def square_6x6_src():
    """MIWT 6x6: _lgkm_hazards coverage for a square odd-half geometry."""
    return _emit_dual_period_kernel(mi=(16, 16, 128, 1, 1, 6, 6, 2, 2))


# Library sols 30 (MIWT 4x14 MIWG 2x2) and 58 (MIWT 8x6 MIWG 1x4): one
# partition has no reads of its own, which once left another partition's B
# loads with no barrier. They still build half-disjoint on the current path.
@pytest.fixture(scope="module", params=[(16, 16, 128, 1, 1, 4, 14, 2, 2),
                                        (16, 16, 128, 1, 1, 8, 6, 1, 4)],
                ids=["sol30", "sol58"])
def idle_partition_src(request):
    return _emit_dual_period_kernel(mi=request.param)


def test_main_loop_lds_checks_run_during_a_half_disjoint_build():
    """checkMainLoopLdsOverwrites/Reads are invoked on a half-disjoint emit.
    Guards against the call sites being dropped from the scheduler."""
    from tensilelite.Components.Subtile import ScheduleChecks
    seen = set()
    real_reads = ScheduleChecks.checkMainLoopLdsReads
    real_over = ScheduleChecks.checkMainLoopLdsOverwrites

    def spy_reads(*a, **k):
        seen.add("reads")
        return real_reads(*a, **k)

    def spy_over(*a, **k):
        seen.add("overwrites")
        return real_over(*a, **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ScheduleChecks, "checkMainLoopLdsReads", spy_reads)
        mp.setattr(ScheduleChecks, "checkMainLoopLdsOverwrites", spy_over)
        _emit_dual_period_kernel()
    assert seen == {"reads", "overwrites"}


def _exit_path_check_with(mutate):
    """Emit the 8x4 kernel with ``mutate(name, body)`` applied to each exit
    body just before the exit-path LDS read check; returns the path names."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    real = LogicalScheduler._exitPaths
    seen = []

    def paths(self, bodies, module):
        found = real(self, bodies, module)
        for path in found:
            seen.append([name for name, _body in path])
            for name, body in path[-2:]:
                mutate(name, body)
        return found

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LogicalScheduler, "_exitPaths", paths)
        res = _codegen_kernel()
    return res, seen


def test_exit_bodies_are_checked_for_reads_ahead_of_their_loads():
    """The LDS read check runs over both loop exits, C0 and C1, each through
    its NGLL and NLL."""
    res, seen = _exit_path_check_with(lambda name, body: None)
    assert res.err == 0
    assert sorted(path[-2:] for path in seen) == [
        ["NGLL_C0", "NLL_C0"], ["NGLL_C1", "NLL_C1"]]
    assert all(path[:4] == ["MAINLOOP_C0", "MAINLOOP_C1"] * 2 for path in seen)


def test_an_exit_body_that_reads_before_its_barrier_fails_codegen():
    """Without NGLL_C0's opening barrier its reads see LDS that C1's loads
    have not published to every wave: the exit-path check refuses it."""
    from rocisa.instruction import SBarrier

    def dropFirstBarrier(name, body):
        if name != "NGLL_C0":
            return

        def walk(container):
            for item in container.items():
                if isinstance(item, SBarrier):
                    container.removeItem(item)
                    return True
                if hasattr(item, "items") and walk(item):
                    return True
            return False

        assert walk(body)

    res, _seen = _exit_path_check_with(dropFirstBarrier)
    assert res.err != 0


def test_idle_partition_b_loads_follow_a_drain_and_barrier_after_their_reads(
        idle_partition_src):
    """Each B MT=n+2 load comes after lgkmcnt(0) and s_barrier, in that order,
    behind every read in its body of the MT n tile it overwrites."""
    bodies = _mainloop_lines(idle_partition_src)
    checked = 0
    for cell in ("C0", "C1"):
        start = next(i for i, ln in enumerate(bodies) if f"MAINLOOP_{cell} start" in ln)
        end = next(i for i, ln in enumerate(bodies) if f"MAINLOOP_{cell} end" in ln)
        lastRead, drained, synced = {}, set(), set()
        for ln in bodies[start:end]:
            code = ln.split("//")[0].strip()
            read = re.search(r"// B MT=n tile=(\d+) ", ln)
            load = re.search(r"// B MT=n\+2 tile=(\d+) ", ln)
            if code.startswith("ds_read") and read:
                lastRead[read.group(1)] = True
                drained.discard(read.group(1))
                synced.discard(read.group(1))
            elif code.startswith("s_waitcnt lgkmcnt(0)"):
                drained |= set(lastRead)
            elif code.startswith("s_barrier"):
                synced |= drained
            elif code.startswith("buffer_load") and load and load.group(1) in lastRead:
                assert load.group(1) in synced, f"{cell}: {ln.strip()}"
                checked += 1
    assert checked


@pytest.fixture(scope="module", params=["8x4", "8x10", "6x4"])
def exit_src(request, dual_src, balanced_8x10, late_reader_6x4_src):
    return {"8x4": dual_src, "8x10": balanced_8x10[0], "6x4": late_reader_6x4_src}[request.param]


def test_exit_bodies_read_only_their_roles_scales(exit_src):
    """The body ahead of each exit copy, or the preloop seed on its skip paths,
    already refreshed the entry scales, so the exits read each scale once per
    epoch, as the main loop does. A refresh the C1 tail spills into the next C0
    is read at the end of NGLL_C0 instead of in NLL_C0."""
    assert _scale_read_dests(exit_src, "NGLL_C1") == _scale_read_dests(exit_src, "MAINLOOP_C0")
    exits = _scale_read_dests(exit_src, "NGLL_C0") + _scale_read_dests(exit_src, "NLL_C0")
    main = _scale_read_dests(exit_src, "MAINLOOP_C1") + _scale_read_dests(exit_src, "MAINLOOP_C0")
    assert sorted(exits) == sorted(main)


@pytest.fixture(scope="module")
def fused_6x4_src():
    """The 6x4 as a StreamK kernel: its exit bodies carry the fused-store arms."""
    res = _codegen_kernel(mi=(16, 16, 128, 1, 1, 6, 4, 2, 2), extra={"StreamK": 3})
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src
    return src.decode(errors="replace") if isinstance(src, (bytes, bytearray)) else src


def test_fused_exit_arms_read_the_scales_their_plain_arms_read(fused_6x4_src):
    """The fused-store arms are emitted from the same logical schedule as
    the plain exit bodies, so each reads its role's scales and no more: the
    NGLL arm behind C0 refreshes the entry scales in its tail, and the arms
    that run C0's role leave them to the body ahead."""
    src = fused_6x4_src
    for plain, fused in (("NGLL_C1", "NGLL_C1_INIT"), ("NGLL_C0", "NGLL_C0_INIT"),
                         ("NLL_C0", "NLL_C0_FUSED"), ("NLL_C1", "NLL_C1_FUSED")):
        assert _scale_read_dests(src, fused) == _scale_read_dests(src, plain), fused
    assert _scale_read_dests(src, "NGLL_C0_INIT") == _scale_read_dests(src, "MAINLOOP_C1")
    assert _scale_read_dests(src, "NLL_C0_FUSED") == _scale_read_dests(src, "MAINLOOP_C0")


@pytest.mark.parametrize("mi,regions", [
    (_MI_8X4, ("MAINLOOP_C0", "NGLL_C1")),
    ((16, 16, 128, 1, 1, 6, 4, 2, 2), ("MAINLOOP_C0", "NGLL_C1", "NGLL_C1_INIT")),
], ids=["8x4", "6x4-fused"])
def test_entry_scales_spill_into_the_next_c0_when_the_tail_has_no_gap(mi, regions):
    """No library kernel fills its C1 tail, so this takes every tail gap away.
    Each entry scale read then issues in the prologue of the bodies that
    follow C1 -- the next C0 and the NGLL copies behind the loop -- and at
    the end of the NGLL copies ahead of NLL_C0, and every MFMA still reads
    its own epoch."""
    from mxfp8_scale_provenance import Kernel
    from tensilelite.Components.Subtile import InstructionScheduler, SchedulePasses
    place = InstructionScheduler.placeScaleShadowReads

    def noGap(entries, gaps, start, **kwargs):
        return place(entries, gaps, start, **dict(kwargs, tiers=()))

    with pytest.MonkeyPatch.context() as mp:
        # The half schedulers and placeTailScaleRefreshes each hold the name.
        mp.setattr(InstructionScheduler, "placeScaleShadowReads", noGap)
        mp.setattr(SchedulePasses, "placeScaleShadowReads", noGap)
        res = _codegen_kernel(mi=mi, extra={"StreamK": 3})
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src
    src = src.decode(errors="replace") if isinstance(src, (bytes, bytearray)) else src
    assert "prior C1 shadow" not in src

    def comments(name):
        lines = src.splitlines()
        start = lines.index("/* %s start */" % name)
        return lines[start:lines.index("/* %s end */" % name, start)]

    entry = _scale_read_dests(src, "PRELOOP")
    assert entry
    for name in regions:
        body = comments(name)
        spilled = sorted(ln.split()[1].rstrip(",") for ln in body
                         if "next C0 prologue" in ln)
        assert spilled == entry, name
        first = next(k for k, ln in enumerate(body) if ln.startswith("v_mfma"))
        assert all("next C0 prologue" not in ln for ln in body[first:]), name
    assert sum("load next scale epoch for NLL after NGLL" in ln
               for ln in comments("NGLL_C0")) == len(entry)

    kernel = Kernel(src)
    for K in (128, 256, 352, 640, 4288, 4416):
        for start in (0, 2):
            if start >= -(-K // 128):
                continue
            checks, unresolved = kernel.run(K, start)
            assert checks and unresolved == 0, (K, start)
            assert all(c["got"] == (c["du"] // 2, c["du"] % 2) for c in checks), (K, start)


def _opening(body):
    """(LDS reads before the first MFMA, MFMAs ahead of the opening vmcnt, that vmcnt)."""
    first = next(k for k, c in enumerate(body) if c.startswith("v_mfma"))
    at = next(k for k, c in enumerate(body) if "vmcnt" in c)
    return (sum(c.startswith("ds_read") for c in body[:first]),
            sum(c.startswith("v_mfma") for c in body[:at]), body[at])


def test_ngll_copies_open_like_their_main_loop_role(exit_src):
    """The NGLL's opening vmcnt keeps the previous copy's loads in flight, and
    its first MFMA waits on the reads its main-loop role waits on."""
    for ngll in ("NGLL_C1", "NGLL_C0"):
        body = _region_lines(exit_src, ngll)
        assert _opening(body) == _opening(_region_lines(exit_src, _ROLE[ngll])), ngll
        assert _opening(body)[2] != "s_waitcnt vmcnt(0)", ngll


def test_nll_copies_wait_on_no_load(exit_src):
    """The NGLL ahead of each NLL, and the preloop's skip to NLL, enter it with
    every load drained, so the NLL has no vmcnt; its first MFMA waits on no LDS
    read issued in the body."""
    for nll in ("NLL_C1", "NLL_C0"):
        body = _region_lines(exit_src, nll)
        first = next(k for k, c in enumerate(body) if c.startswith("v_mfma"))
        assert not any(c.startswith("ds_read") for c in body[:first]), nll
        assert not any("vmcnt" in c for c in body), nll


def _preloop_mt1_arm(src):
    """(MT0 loads as (tensor, tile), MT1 load count, the MT1 arm's vmcnt,
    (tensor, tile) of the preloop's MT0 LDS reads)."""
    lines = src.splitlines()
    start = lines.index("/* PRELOOP start */")
    noMt1 = lines.index("label_SubtilePreloopNoMT1:", start)
    nll = next(k for k in range(noMt1, len(lines)) if "label_SkipToNLL" in lines[k])
    loads = [re.search(r"// (A|B|SA|SB) MT=(n|n\+1) tile=(\d+)", ln)
             for ln in lines[start:noMt1] if ln.startswith("buffer_load")]
    mt0 = [(m[1], int(m[3])) for m in loads if m[2] == "n"]
    wait = next(int(re.search(r"vmcnt\((\d+)\)", ln)[1])
                for ln in lines[start:noMt1] if ln.startswith("s_waitcnt vmcnt"))
    reads = set()
    for ln in lines[noMt1:nll]:
        m = re.search(r"// (A|B|SA|SB) MT=n tile=(\d+)", ln)
        if ln.startswith("ds_read") and m:
            reads.add((m[1], int(m[2])))
    return mt0, sum(m[2] == "n+1" for m in loads), wait, reads


def test_preloop_leaves_the_loads_its_reads_skip_in_flight(any_src):
    """The preloop issues the MT0 loads its own reads use first, so its MT1 arm
    waits for those alone. MAINLOOP_C0 and the NGLL behind SkipToNGLL retire
    the rest behind their opening wait and barrier, before any LDS read."""
    src = any_src
    mt0, mt1, wait, reads = _preloop_mt1_arm(src)
    deferred = wait - mt1
    assert 0 < deferred < len(mt0)
    assert all(t in ("A", "B") and (t, tile) not in reads for t, tile in mt0[-deferred:])
    for region in ("MAINLOOP_C0", "NGLL_C1"):
        body = _region_lines(src, region)
        first_read = next(k for k, c in enumerate(body) if c.startswith("ds_read"))
        vm = next(k for k, c in enumerate(body) if "vmcnt" in c)
        assert vm < first_read, region
        assert int(re.search(r"vmcnt\((\d+)\)", body[vm])[1]) <= mt1, region
        assert "s_barrier" in body[vm:first_read], region


def test_c1_tail_takes_every_entry_refresh(late_reader_6x4_src):
    """Each entry scale is refreshed behind its last C1 reader, so none spills
    into the next C0, whose entry opens on the one LDS drain."""
    assert "prior C1 shadow" in late_reader_6x4_src
    assert "next C0 prologue" not in late_reader_6x4_src
    for region in ("MAINLOOP_C0", "NGLL_C1"):
        body = [c for c in _region_lines(late_reader_6x4_src, region) if c and not c.startswith("/*")]
        first = next(k for k, c in enumerate(body) if c.startswith("v_mfma"))
        assert sum("lgkmcnt" in c for c in body[:first]) == 1, region


def test_preloop_drains_mt0_when_an_entry_reads_before_its_wait(monkeypatch):
    """When MAINLOOP_C0 or the NGLL could read ahead of the wait for the
    deferred loads, the MT1 arm waits for every MT0 load again."""
    from tensilelite.Components.Subtile import ScheduleChecks
    monkeypatch.setattr(ScheduleChecks, "readsBehindVmemWait", lambda *a, **k: False)
    src = _emit_dual_period_kernel()
    _mt0, mt1, wait, _reads = _preloop_mt1_arm(src)
    assert wait == mt1


def test_8x10_balanced_reads_follow_their_opening_barrier(balanced_8x10):
    """Each balanced read follows the barrier that publishes its tile. An NLL
    has dropped its opening barrier, so that is the NGLL's last one, and no LDS
    write may come between the body's entry and the read."""
    from tensilelite.Components.Subtile.InstructionPredicates import _isBarrier
    from tensilelite.Components.Subtile.SchedulePasses import _writesLds
    for body, reads, _split in balanced_8x10[1]:
        items = list(body.flatitems())
        at = [next(k for k, inst in enumerate(items) if inst is read) for read in reads]
        if body.name.startswith("NLL"):
            assert not any(_writesLds(inst) for inst in items[:max(at)]), body.name
            continue
        barrier = next(k for k, inst in enumerate(items) if _isBarrier(inst))
        assert all(k > barrier for k in at), (body.name, barrier, at)


def test_8x10_balanced_reads_have_one_covering_wait(balanced_8x10):
    """Between each balanced read and its first consumer MFMA exactly one
    lgkm wait retires it: none is missing and none is redundant."""
    from rocisa.instruction import SWaitCnt
    from tensilelite.Components.Subtile.InstructionPredicates import (
        _incrementsLgkm, _instructionRegisterSpans, _isMfma,
    )
    from tensilelite.Components.Subtile.InstructionPredicates import _spansOverlap

    def _readsSpans(inst, spans):
        return any(_spansOverlap(span, mine) for span in spans
                   for role, mine in _instructionRegisterSpans(inst) if role != "dst")

    def lgkm(wait):
        counts = [c for c in (wait.dscnt, wait.kmcnt) if c >= 0]
        return min(counts) if counts else (0 if getattr(wait, "waitAll", False) else None)

    for body, reads, _split in balanced_8x10[1]:
        items = list(body.flatitems())
        for read in reads:
            at = next(k for k, inst in enumerate(items) if inst is read)
            dests = [span for role, span in _instructionRegisterSpans(read) if role == "dst"]
            consumer = next(k for k in range(at + 1, len(items))
                            if _isMfma(items[k]) and _readsSpans(items[k], dests))
            covering, issued, scalar = 0, 0, False
            for inst in items[at + 1:consumer]:
                count = lgkm(inst) if isinstance(inst, SWaitCnt) else None
                if count is not None and count < 15 and issued >= count and (
                        count == 0 or not scalar):
                    covering += 1
                if _incrementsLgkm(inst):
                    issued += 1
                    scalar = scalar or not type(inst).__name__.startswith("DS")
            assert covering == 1, (body.name, read.comment, covering, issued)


def _vmcnt_sequence(src):
    return re.findall(r"vmcnt\((\d+)\)", "\n".join(
        ln.split("//")[0] for ln in _mainloop_lines(src)))


def test_8x10_balance_keeps_the_vmcnt_sequence(balanced_8x10, unbalanced_8x10_src):
    """The last wait retires the scale loads ahead of the entry scale reads,
    so it counts only the loads issued behind them.  Balancing moves loads
    across that point, so its count is positional; the test below checks it."""
    balanced = _vmcnt_sequence(balanced_8x10[0])
    assert balanced
    assert balanced[:-1] == _vmcnt_sequence(unbalanced_8x10_src)[:-1]
    assert "balanced current-cell" not in "\n".join(_mainloop_lines(unbalanced_8x10_src))


@pytest.mark.parametrize("which", ["8x4", "8x10", "8x10-unbalanced"])
def test_scale_loads_retire_before_the_c0_entry_scale_refreshes(
        which, dual_src, balanced_8x10, unbalanced_8x10_src):
    """The preloop seeds one scale epoch, so the load C0 issues is the epoch
    the C0-entry refreshes read, in the C1 tail or the next C0 prologue.
    vmcnt is one in-order counter: the last VMEM wait ahead of the first
    refresh has to count no more than the VMEM ops issued after the last
    scale load, or the refresh can read LDS the load has not written yet."""
    src = {"8x4": dual_src, "8x10": balanced_8x10[0],
           "8x10-unbalanced": unbalanced_8x10_src}[which]
    body = _mainloop_lines(src)
    scale = [i for i, ln in enumerate(body)
             if "buffer_load" in ln.split("//")[0] and "SrdMXS" in ln.split("//")[0]]
    assert scale, "no main-loop scale load"
    # One trip round the loop, starting after the last scale load.
    trip = body[scale[-1] + 1:] + body[:scale[-1]]
    issued, wait, refreshed = 0, None, False
    for ln in trip:
        code = ln.split("//")[0]
        if "ds_read" in code and "refresh next C0 entry scale" in ln:
            refreshed = True
            break
        if "buffer_load" in code or "buffer_store" in code:
            issued += 1
        count = re.search(r"vmcnt\((\d+)\)", code)
        if count:
            wait = (int(count.group(1)), issued)
    assert refreshed, "no C0-entry scale refresh in the main loop"
    assert wait is not None, "no VMEM wait between the scale loads and their refresh"
    assert wait[0] <= wait[1], wait


# The library's dual-period kernels are persistent StreamK kernels.
_PERSISTENT = {"TileProcessingStrategy": "StreamK", "StreamK": 3}


@pytest.fixture(scope="module")
def persistent_src():
    res = _codegen_kernel(extra=_PERSISTENT)
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src
    return src.decode(errors="replace") if isinstance(src, (bytes, bytearray)) else src


def _persistent_back_edge(src):
    """Code of the persistent loop close: (taken side, exit side).

    The taken side runs from the exit test's branch to the jump back to
    label_PersistentLoopStart; the exit side from its target to the next jump."""
    code = [ln.split("//")[0].strip()
            for ln in src[src.index("label_PersistentLoopClose:"):].splitlines()]
    code = [c for c in code if c and not c.startswith("/*")]
    branch = next(i for i, c in enumerate(code)
                  if c.startswith("s_cbranch_scc1 label_StaticGrid_CloseDone"))
    exit_at = code.index(code[branch].split()[1] + ":")
    exit_end = next(i for i in range(exit_at, len(code)) if code[i].startswith("s_setpc_b64"))
    return code[branch + 1:exit_at], code[exit_at + 1:exit_end + 1]


def test_persistent_back_edge_drains_lds_reads_and_syncs_before_reentry(persistent_src):
    """The next tile's preloop DirectToLds loads overwrite LDS a slower wave may
    still be reading in this tile's tail, so the taken back edge drains this
    wave's LDS reads and meets the other waves first."""
    taken, _exit = _persistent_back_edge(persistent_src)
    ops = [c.split()[0] for c in taken]
    assert ops.count("s_barrier") == 1, taken
    barrier = ops.index("s_barrier")
    assert "s_waitcnt lgkmcnt(0)" in taken[:barrier], taken
    assert any("label_PersistentLoopStart" in c for c in taken[barrier + 1:]), taken
    assert ops[-1] == "s_setpc_b64", taken


def test_persistent_exit_path_skips_the_back_edge_sync(persistent_src):
    _taken, exit_side = _persistent_back_edge(persistent_src)
    assert not [c for c in exit_side if c.startswith(("s_barrier", "s_waitcnt"))], exit_side


def test_back_edge_sync_stays_out_of_the_main_loop(persistent_src, dual_src):
    def barriers(src):
        return sum(1 for ln in _mainloop_lines(src) if ln.split("//")[0].strip() == "s_barrier")
    assert barriers(persistent_src) == barriers(dual_src)
    assert persistent_src.count("Sync before persistent re-entry") == 1


def test_nonpersistent_kernel_has_no_back_edge_sync(dual_src):
    assert "label_PersistentLoopClose:" not in dual_src
    assert "Sync before persistent re-entry" not in dual_src


_EPOCH_ASSERT = "assert: local start on a scale epoch"


def test_streamk_local_start_is_asserted_on_a_scale_epoch():
    """The tail takes its scale phase from global K, which is only this
    workgroup's phase when its StreamK range starts on a whole scale epoch."""
    res = _codegen_kernel(extra=_PERSISTENT, debug={"enableAsserts": True})
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
    code = [_code(ln) for ln in src.splitlines() if _code(ln)]
    at = [i for i, ln in enumerate(src.splitlines()) if _EPOCH_ASSERT in ln]
    assert at, "no epoch assert in the StreamK tile index"
    for ln in (src.splitlines()[i] for i in at):
        assert re.match(r"s_and_b32 s\S+, s\[sgprStreamKLocalStart\], 1$", _code(ln)), ln
    start = code.index(_code(src.splitlines()[at[0]]))
    assert any(c.startswith("v_cmpx_ne_u32") for c in code[start + 1:start + 4]), \
        code[start:start + 4]


def test_streamk_epoch_assert_is_absent_without_asserts(persistent_src):
    assert _EPOCH_ASSERT not in persistent_src


def test_main_loop_has_no_lgkm_drain_that_retires_nothing(every_src):
    """A second lgkmcnt(0) with no LDS read or scalar load since the first
    retires nothing; dropDominatedLgkmWaits removes it from each body."""
    names = re.findall(r"^/\* (MAINLOOP_C\d+) start \*/$", every_src, re.M)
    assert names
    for name in names:
        drained = False
        for code in _region_lines(every_src, name):
            op = code.split()[0] if code and not code.startswith("/*") else ""
            if op == "s_waitcnt" and "lgkmcnt(0)" in code:
                assert not drained, "%s: lgkmcnt(0) follows another with nothing issued" % name
                drained = True
            elif op.startswith(("ds_read", "s_load")) or (
                    op == "s_waitcnt" and "lgkmcnt" in code):
                drained = False


def test_nll_keeps_a_barrier_behind_its_last_lds_read(every_src):
    """The next macro tile's loads overwrite the LDS the NLL reads, so the NLL
    ends its reads with a barrier (build_nll keepLastSync)."""
    names = re.findall(r"^/\* (NLL_C\d+) start \*/$", every_src, re.M)
    assert names
    for name in names:
        body = [c.split()[0] for c in _region_lines(every_src, name)
                if c and not c.startswith("/*")]
        reads = [k for k, op in enumerate(body) if op.startswith("ds_read")]
        barriers = [k for k, op in enumerate(body) if op == "s_barrier"]
        assert reads, name
        assert barriers and barriers[-1] > reads[-1], name


def test_follower_slots_come_from_the_writers_mfma_latency_model(monkeypatch):
    """Every half-disjoint body takes its slot count from states.miLatencyLeft
    (6 quad-cycles for a gfx950 MXFP8 MFMA), not from a constant."""
    from tensilelite.Components.Subtile import InstructionScheduler
    real = InstructionScheduler.mxFollowerSlots
    seen = []

    def spy(miLatencyLeft):
        seen.append((miLatencyLeft, real(miLatencyLeft)))
        return seen[-1][1]

    monkeypatch.setattr(InstructionScheduler, "mxFollowerSlots", spy)
    _emit_dual_period_kernel()
    assert seen and set(seen) == {(6, 5)}


def test_relaxed_drains_reach_their_pass_from_the_schedule_that_won(monkeypatch):
    """instructionScheduleHalf tries several schedules and restores the wait
    counts between them. The drains handed to
    dropRelaxedFencesThatRetireNothing are the ones the kept schedules
    relaxed: each still waits with a count above zero. The NGLL copies
    contribute theirs too; the pass only looks at the main-loop bodies."""
    from tensilelite.Components.Subtile import SchedulePasses
    real = SchedulePasses.dropRelaxedFencesThatRetireNothing
    seen = []

    def spy(bodies, relaxedFences):
        inBodies = {id(inst) for body in bodies for inst in body.flatitems()}
        seen.append([(id(inst) in inBodies, inst.dscnt) for inst in relaxedFences])
        assert len({id(inst) for inst in relaxedFences}) == len(relaxedFences)
        return real(bodies, relaxedFences)

    monkeypatch.setattr(SchedulePasses, "dropRelaxedFencesThatRetireNothing", spy)
    _emit_dual_period_kernel()
    assert len(seen) == 1 and seen[0]
    assert all(count > 0 for _present, count in seen[0]), seen[0]
    assert any(present for present, _count in seen[0]), seen[0]


@pytest.mark.parametrize("mi", [_MI_8X4, (16, 16, 128, 1, 1, 6, 4, 2, 2), _MI_8X10],
                         ids=["8x4", "6x4", "8x10"])
def test_entry_scale_ranks_are_checked_against_both_scheduled_bodies(monkeypatch, mi):
    """place_LRs gives each entry scale its first and last consuming MFMA from
    the logical order. Building the kernel checks the first use against the
    scheduled C0 and the last use against the scheduled C1, for every scale."""
    from tensilelite.Components.Subtile import ScheduleChecks
    real = ScheduleChecks.checkEntryScaleUses
    seen = []

    def spy(module, entries, bound):
        seen.append((module.name, bound, len(entries)))
        return real(module, entries, bound)

    monkeypatch.setattr(ScheduleChecks, "checkEntryScaleUses", spy)
    _emit_dual_period_kernel(mi=mi)
    assert [(name, bound) for name, bound, _n in seen] == [
        ("MAINLOOP_C0", "firstC0Mfma"), ("MAINLOOP_C1", "lastC1Mfma")]
    assert all(n > 0 for _name, _bound, n in seen)


def test_fused_nll_arms_weave_the_same_mfmas_into_the_store(fused_6x4_src):
    """The store planner leaves an MFMA in the loop when a later read
    overwrites its source.  NLL_C0's arm issues no entry scale read, so it
    must be planned without them and keep no more MFMAs than NLL_C1's arm."""
    def loop_mfmas(name):
        return sum("v_mfma" in line for line in _region_lines(fused_6x4_src, name))
    assert loop_mfmas("NLL_C1_FUSED") > 0
    assert loop_mfmas("NLL_C0_FUSED") == loop_mfmas("NLL_C1_FUSED")


def test_fused_arms_are_scheduled_from_the_waits_their_plain_arms_were_given(monkeypatch):
    """Scheduling writes a wait's count on the instruction.  A fused-store
    arm is scheduled after its plain arm, from a copy of the same emitted
    schedule; the copy must not carry the counts the plain arm's schedule
    left (a drain relaxed for the plain arm's read order)."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    from tensilelite.Components.Subtile.InstructionPredicates import _isWaitCnt
    real = ls.LogicalScheduler._emitLoop
    given = {}

    def spy(self, writer, kernel, label, emitted_3d, *args, **kwargs):
        given[label] = [
            (inst.vlcnt, inst.dscnt) for partition in emitted_3d for cell in partition
            for em in cell for inst in em.instructions if _isWaitCnt(inst)]
        return real(self, writer, kernel, label, emitted_3d, *args, **kwargs)

    monkeypatch.setattr(ls.LogicalScheduler, "_emitLoop", spy)
    res = _codegen_kernel(mi=(16, 16, 128, 1, 1, 6, 6, 2, 2), extra={"StreamK": 3})
    assert res.err == 0
    src = res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
    relaxed = [line for line in _region_lines(src, "NGLL_C0")
               if line.startswith("s_waitcnt lgkmcnt") and "lgkmcnt(0)" not in line]
    assert relaxed, "the plain arm relaxed no drain: the test shows nothing"
    for plain, fused in (("NGLL_C1", "NGLL_C1_INIT"), ("NGLL_C0", "NGLL_C0_INIT"),
                         ("NLL_C0", "NLL_C0_FUSED"), ("NLL_C1", "NLL_C1_FUSED")):
        assert given[fused] == given[plain], fused


@pytest.mark.parametrize("mi, count", [
    (_MI_8X4, 7), ((16, 16, 128, 1, 1, 6, 4, 2, 2), 9), (_MI_8X10, 13)],
    ids=["8x4", "6x4", "8x10"])
def test_the_wait_ahead_of_the_entry_scale_reads_has_the_logical_count(monkeypatch, mi, count):
    """The logical schedule sizes the wait that retires C0's scale loads
    ahead of the entry scale reads. Building the kernel holds the final
    order to that count both ways, and the count is what the body emits."""
    from tensilelite.Components.Subtile import ScheduleChecks
    real = ScheduleChecks.checkScaleLoadsRetireBeforeEntryReads
    seen = []

    def spy(c0Schedule, c1Module, entryRegisters):
        seen.append(real(c0Schedule, c1Module, entryRegisters))
        return seen[-1]

    monkeypatch.setattr(ScheduleChecks, "checkScaleLoadsRetireBeforeEntryReads", spy)
    src = _emit_dual_period_kernel(mi=mi)
    assert seen == [count]
    assert _vmcnt_sequence(src)[-1] == str(count)


def test_a_partial_local_read_wait_on_the_way_in_fails_the_build(monkeypatch):
    """Only the half scheduler relaxes a local-read drain, for the read order
    it builds. A body handed a schedule whose wait already carries a partial
    count (one written while scheduling another body) must not be built."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    from tensilelite.Components.Subtile.InstructionPredicates import _isFullLgkmDrain
    real = ls.LogicalScheduler._emitLoop
    raised = []

    def spy(self, writer, kernel, label, emitted_3d, *args, **kwargs):
        if label != "MAINLOOP_C1":
            return real(self, writer, kernel, label, emitted_3d, *args, **kwargs)
        drains = [inst for partition in emitted_3d for cell in partition
                  for em in cell for inst in em.instructions if _isFullLgkmDrain(inst)]
        drains[-1].dscnt = 2
        try:
            return real(self, writer, kernel, label, emitted_3d, *args, **kwargs)
        except RuntimeError as error:
            raised.append(str(error))
            raise

    monkeypatch.setattr(ls.LogicalScheduler, "_emitLoop", spy)
    # Kernel generation reports a failed body as a failed kernel.
    assert _codegen_kernel().err != 0
    assert len(raised) == 1 and "partial local-read wait (lgkmcnt 2)" in raised[0]


def test_exit_paths_through_the_fused_arms_are_checked(monkeypatch):
    """Building a fused-store kernel checks the exits through its fused arms
    like the plain ones: each MFMA's operand reads have retired, the store
    section's MFMAs included."""
    from tensilelite.Components.Subtile import ScheduleChecks
    real = ScheduleChecks.checkLocalReadsRetireBeforeMfmas
    seen = []

    def spy(bodies):
        seen.append(([name for name, _module in bodies], real(bodies)))
        return seen[-1][1]

    monkeypatch.setattr(ScheduleChecks, "checkLocalReadsRetireBeforeMfmas", spy)
    res = _codegen_kernel(mi=(16, 16, 128, 1, 1, 6, 6, 2, 2), extra={"StreamK": 3})
    assert res.err == 0
    tails = {tuple(names[-2:]): count for names, count in seen}
    assert tails[("NGLL_C0_INIT", "NLL_C0_FUSED")] == tails[("NGLL_C0", "NLL_C0")] > 0
    assert tails[("NGLL_C1_INIT", "NLL_C1_FUSED")] == tails[("NGLL_C1", "NLL_C1")] > 0


def _emit_loop_errors(monkeypatch, label, before):
    """Wrap _emitLoop so ``before(scheduler, emitted_3d)`` runs ahead of the
    body named ``label``; returns the list its RuntimeErrors are added to."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    real = ls.LogicalScheduler._emitLoop
    raised = []

    def spy(self, writer, kernel, name, emitted_3d, *args, **kwargs):
        if name != label:
            return real(self, writer, kernel, name, emitted_3d, *args, **kwargs)
        before(self, emitted_3d)
        try:
            return real(self, writer, kernel, name, emitted_3d, *args, **kwargs)
        except RuntimeError as error:
            raised.append(str(error))
            raise

    monkeypatch.setattr(ls.LogicalScheduler, "_emitLoop", spy)
    return raised


@pytest.mark.parametrize("spill", [False, True], ids=["tail-has-gaps", "tail-spills"])
def test_entry_scale_reads_with_no_c0_schedule_fail_the_build_by_name(monkeypatch, spill):
    """C1's entry scale reads are held to C0's schedule: the reads its tail
    has no gap for spill into it, and the wait ahead of them is sized from
    its scale loads. A C1 built with no C0 schedule says so, whether or not
    its tail spills."""
    from tensilelite.Components.Subtile import InstructionScheduler, SchedulePasses
    if spill:
        place = InstructionScheduler.placeScaleShadowReads

        def noGap(entries, gaps, start, **kwargs):
            return place(entries, gaps, start, **dict(kwargs, tiers=()))

        monkeypatch.setattr(InstructionScheduler, "placeScaleShadowReads", noGap)
        monkeypatch.setattr(SchedulePasses, "placeScaleShadowReads", noGap)

    def forgetC0(scheduler, _emitted_3d):
        scheduler._mainloopC0Schedule = None

    raised = _emit_loop_errors(monkeypatch, "MAINLOOP_C1", forgetC0)
    assert _codegen_kernel().err != 0
    assert len(raised) == 1 and "entry scale reads with no MAINLOOP_C0 schedule" in raised[0]


def test_a_balance_lead_too_short_for_the_read_gap_fails_the_build(monkeypatch):
    """A balanced read takes a gap behind the opener and stays the minimum
    read-to-wait gap ahead of its consumer's wait, so the lead the balance
    plans with has to leave room for both. One that does not is refused
    before the cell is split."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    from tensilelite.Components.Subtile.InstructionScheduler import (
        _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT)

    def shorten(_scheduler, _emitted_3d):
        # After planning: the reads are placed with the real lead.
        monkeypatch.setattr(
            ls, "BALANCE_MIN_LEAD_MFMAS", _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT + 1)

    raised = _emit_loop_errors(monkeypatch, "MAINLOOP_C0", shorten)
    assert _codegen_kernel(mi=_MI_8X10).err != 0
    assert raised == ["BALANCE_MIN_LEAD_MFMAS leaves no gap for a balanced read"]


def test_a_short_balance_lead_is_no_error_without_a_balanced_read(monkeypatch):
    from tensilelite.Components.Subtile import LogicalScheduler as ls
    raised = _emit_loop_errors(
        monkeypatch, "MAINLOOP_C0",
        lambda _scheduler, _emitted_3d: monkeypatch.setattr(ls, "BALANCE_MIN_LEAD_MFMAS", 0))
    assert _codegen_kernel().err == 0
    assert not raised


@pytest.mark.parametrize("check, message", [
    ("checkMainLoopLdsOverwrites", "the main-loop LDS overwrite check found no tagged load"),
    ("checkMainLoopLdsReads", "the main-loop LDS read check found no tagged read"),
    ("checkBarriersFollowLocalReadDrain", "the main-loop barrier check found no s_barrier"),
    ("checkLocalReadsRetireBeforeMfmas", "the main-loop MFMA operand check found no MFMA"),
])
def test_a_main_loop_check_that_finds_nothing_to_check_fails_the_build(
        monkeypatch, check, message):
    """Each main-loop check returns how much it checked. A pass that rebuilt
    or dropped what a check looks for would leave it with nothing to look
    at, so a count of zero fails the build instead of passing it."""
    from tensilelite.Components.Subtile import LogicalScheduler as ls, ScheduleChecks
    real = getattr(ScheduleChecks, check)
    emit = ls.LogicalScheduler.emitMainAndExitLoops
    raised = []

    def findsNothing(*args, **kwargs):
        assert real(*args, **kwargs) > 0
        return 0

    def spy(self, *args, **kwargs):
        try:
            return emit(self, *args, **kwargs)
        except RuntimeError as error:
            raised.append(str(error))
            raise

    monkeypatch.setattr(ScheduleChecks, check, findsNothing)
    monkeypatch.setattr(ls.LogicalScheduler, "emitMainAndExitLoops", spy)
    assert _codegen_kernel().err != 0
    assert raised == [message]


def test_exit_bodies_schedule_the_two_cells_of_a_split_partition_together(monkeypatch):
    """A partition cut at a balanced read's consumer is two cells. The
    steady bodies (the main loop and its NGLL copies) schedule them with
    the rest of the first half. The other exit bodies schedule each
    partition on its own, so there the two cells go through the half
    scheduler as a group of their own: the plain NLLs and both fused-store
    arms."""
    from tensilelite.Components.Subtile import InstructionScheduler, LogicalScheduler as ls
    emitLoop = ls.LogicalScheduler._emitLoop
    scheduleHalf = InstructionScheduler.instructionScheduleHalf
    labels, groups = [], {}

    def emit(self, writer, kernel, label, *args, **kwargs):
        labels.append(label)
        try:
            return emitLoop(self, writer, kernel, label, *args, **kwargs)
        finally:
            labels.pop()

    def half(emittedLists, *args, **kwargs):
        balanced = [any(em.opType == "lr" and em.source.balancedCurrentCell for em in cell)
                    for cell in emittedLists]
        if any(balanced):
            mfmas = [sum(len(em.instructions) for em in cell if em.opType == "mfma")
                     for cell in emittedLists]
            groups.setdefault(labels[-1], []).append((balanced, mfmas))
        return scheduleHalf(emittedLists, *args, **kwargs)

    monkeypatch.setattr(ls.LogicalScheduler, "_emitLoop", emit)
    monkeypatch.setattr(InstructionScheduler, "instructionScheduleHalf", half)
    # MIWT 12x6: a balanced kernel whose fused-store arms fit the VGPR cap.
    res = _codegen_kernel(mi=(16, 16, 128, 1, 1, 12, 6, 2, 2), extra={"StreamK": 3})
    assert res.err == 0
    steady = ["MAINLOOP_C0", "MAINLOOP_C1", "NGLL_C0", "NGLL_C1"]
    alone = ["NLL_C0", "NLL_C1", "NGLL_C0_INIT", "NGLL_C1_INIT", "NLL_C0_FUSED", "NLL_C1_FUSED"]
    assert sorted(groups) == sorted(steady + alone)
    (_balanced, (head, tail, _next)), = groups["MAINLOOP_C0"]
    assert head >= 2 and tail >= 2
    for label in steady:
        assert groups[label] == [([True, False, False], [head, tail, _next])], label
    for label in alone:
        assert groups[label] == [([True, False], [head, tail])], label


# ── the uniform-epoch kernel, pre-#15157 (an odd MIWaveTile) ────────────────
# "Uniform" below is the uniform-epoch cohort schedule and the kernel around it
# as they were before the half-disjoint schedule (#15157). It is not "what
# develop does now": develop has the half-disjoint kernel. 42f50b64e15 is the
# last commit that generates the uniform kernel for an even tile.
# halfDisjointLdsForWaveTile gives an odd MIWaveTile the uniform kernel; the
# odd MXFP8 kernels that take that side are covered in
# test_subtile_mxfp8_odd_wavetile_schedule.py. The tests below FORCE it on
# even-tile kernels (_force_uniform_side), which no real even-tile kernel
# gets, because those are the kernels 42f50b64e15 builds and can be compared
# with.

_LOOP_REGIONS = ("PRELOOP", "MAINLOOP_C0", "MAINLOOP_C1",
                 "NGLL_C0", "NLL_C0", "NGLL_C1", "NLL_C1")

# sha256 prefix of each region's instructions (comments and blank lines
# dropped) as 42f50b64e15, the last commit before #15157, emits them. A pin
# that moves means the uniform side is no longer that loop: either a later
# develop change moved it on both sides (re-derive and say which), or it is a
# regression.
_PRE_15157_LOOP_DIGESTS = {
    "2x6": {
        "PRELOOP": "52a5ac1d72fe", "MAINLOOP_C0": "ee5cc8f9ac06",
        "MAINLOOP_C1": "d6a3d9ce7e8f", "NGLL_C0": "68b31950c44a",
        "NLL_C0": "9c9297d88c7a", "NGLL_C1": "f612a0c901eb",
        "NLL_C1": "0324bd2ed43a"},
    "8x4": {
        "PRELOOP": "a2e285a17d50", "MAINLOOP_C0": "a5a5cd264491",
        "MAINLOOP_C1": "3d0886d16f0d", "NGLL_C0": "f226ae0258dd",
        "NLL_C0": "15c6bcbf50c4", "NGLL_C1": "35ff4e218b6e",
        "NLL_C1": "9148cb129108"},
    "8x10": {
        "PRELOOP": "b0f26f2b16b8", "MAINLOOP_C0": "5c5c9b0ed657",
        "MAINLOOP_C1": "c71fdbe6ebcd", "NGLL_C0": "7babfc313891",
        "NLL_C0": "67731078964d", "NGLL_C1": "300e7a452ed2",
        "NLL_C1": "86ed3940b5a6"},
    "8x4-streamk": {
        "PRELOOP": "80f27ebd3791", "MAINLOOP_C0": "0114d15875ae",
        "MAINLOOP_C1": "603650ea62fd", "NGLL_C0": "f226ae0258dd",
        "NLL_C0": "15c6bcbf50c4", "NGLL_C1": "35ff4e218b6e",
        "NLL_C1": "9148cb129108"},
    "6x6-streamk": {
        "PRELOOP": "933d0c13f713", "MAINLOOP_C0": "8ee7d183ab9c",
        "MAINLOOP_C1": "8b35c6db794a", "NGLL_C0": "0ffc3dfa6103",
        "NLL_C0": "c599002cefeb", "NGLL_C1": "4baadf30516c",
        "NLL_C1": "c24e9d7a70a1"},
}

# sha256 prefix of the whole kernel's instructions and labels (comments and
# blank lines dropped, see _kernel_digest). "uniform" is what 42f50b64e15
# (pre-#15157) emits and what the uniform side must emit: the loop, the
# tail, the fused exit arms and the stores.  These five kernels are also
# unchanged by the develop commits between #15157 and 4c9884839ab, so the
# pins hold there too; where a later develop commit changes a kernel on both
# sides (it did for 28 of the 112 shipped ones: tail scratch SGPRs), the
# pin to re-derive is the uniform side's on that tree. "half-disjoint" is the default
# side; it moves with every intended change to the half-disjoint kernel and
# is pinned (to develop 4c9884839ab's kernel) so that work on the
# uniform side cannot move it unnoticed.
# The two StreamK kernels (and the persistent one with asserts below) are
# pinned with the StreamK partials staging fix on both sides: the fix moves
# the partials block only, and the "uniform" pins are what the pre-#15157
# tree emits with that fix applied.
_KERNEL_DIGESTS = {
    "2x6": {"uniform": "66094f38390b5158", "half-disjoint": "5ade2615dc9fe217"},
    "8x4": {"uniform": "17dc2927e2befb95", "half-disjoint": "fc28b8d70949cb73"},
    "8x10": {"uniform": "9c77abc5f2955719", "half-disjoint": "380f2a93212c46ac"},
    "8x4-streamk": {"uniform": "b3d1bab04ca7ae77", "half-disjoint": "71181fa86ecfd209"},
    "6x6-streamk": {"uniform": "46a0f3cf323a502b", "half-disjoint": "5df78a22311925dc"},
}
# The persistent 8x4 with asserts enabled: the uniform kernel has no StreamK epoch assert.
_KERNEL_DIGESTS_WITH_ASSERTS = {
    "uniform": "89ab4e9e40cbf605", "half-disjoint": "ddba877167f93e11"}

# MT128x96, MI wave tile 2x6: two partitions. The cohort schedule follows the frontier
# barrier with the next epoch's reads and a second barrier.
_MI_2X6 = (16, 16, 128, 1, 1, 2, 6, 4, 1)

_UNIFORM_KERNELS = {
    "2x6": dict(mi=_MI_2X6),
    "8x4": dict(mi=_MI_8X4),
    "8x10": dict(mi=_MI_8X10),
    "8x4-streamk": dict(mi=_MI_8X4, extra={"StreamK": 3}),
    # MI wave tile 6x6: the exits go through the fused NGLL/NLL arms.
    "6x6-streamk": dict(mi=(16, 16, 128, 1, 1, 6, 6, 2, 2), extra={"StreamK": 3}),
}


def _region_code(src, name):
    """A loop region's instructions: no comments, no blank lines."""
    return [code for code in _region_lines(src, name)
            if code and not code.startswith("/*")]


def _region_digests(src):
    import hashlib
    return {name: hashlib.sha256(
                "\n".join(_region_code(src, name)).encode()).hexdigest()[:12]
            for name in _LOOP_REGIONS}


def _kernel_digest(src):
    """Digest of every instruction and label of a kernel, in order: block and
    line comments, blank lines and spacing are dropped, nothing else."""
    import hashlib
    code = []
    for line in re.sub(r"/\*.*?\*/", "", src, flags=re.S).splitlines():
        line = " ".join(line.split("//")[0].split())
        if line:
            code.append(line)
    return hashlib.sha256("\n".join(code).encode()).hexdigest()[:16]


def _force_uniform_side(mp):
    """Make halfDisjointLdsForWaveTile answer as for an odd MIWaveTile, in
    every module that holds the name. Real even-tile kernels never get this."""
    import sys
    import tensilelite.KernelWriterAssembly  # noqa: F401  (first: import order)
    import tensilelite.Components.GlobalWriteBatch  # noqa: F401
    import tensilelite.Components.StreamK  # noqa: F401
    import tensilelite.Components.Subtile.Kernel  # noqa: F401
    import tensilelite.SolutionStructs.Solution  # noqa: F401
    holders = [module for name, module in list(sys.modules.items())
               if name.startswith("tensilelite.")
               and hasattr(module, "halfDisjointLdsForWaveTile")]
    assert len(holders) >= 5
    for module in holders:
        mp.setattr(module, "halfDisjointLdsForWaveTile", lambda miWaveTile: False)


def _emit_uniform_kernel(**kernel):
    """Emit an even-tile kernel FORCED onto the uniform side, recording what
    scheduled it.

    Returns the assembly, the halfDisjoint value each _emitLoop call saw and
    the number of half-scheduler calls."""
    from tensilelite.Components.Subtile import InstructionScheduler, LogicalScheduler as ls
    emitLoop = ls.LogicalScheduler._emitLoop
    scheduleHalf = InstructionScheduler.instructionScheduleHalf
    seen, halves = [], []

    def record(self, *args, **kwargs):
        seen.append(self.halfDisjoint)
        return emitLoop(self, *args, **kwargs)

    def recordHalf(*args, **kwargs):
        halves.append(1)
        return scheduleHalf(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        _force_uniform_side(mp)
        mp.setattr(ls.LogicalScheduler, "_emitLoop", record)
        mp.setattr(InstructionScheduler, "instructionScheduleHalf", recordHalf)
        res = _codegen_kernel(**kernel)
    assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
    src = res.src
    src = src.decode(errors="replace") if isinstance(src, (bytes, bytearray)) else src
    return src, seen, len(halves)


@pytest.fixture(scope="module", params=sorted(_UNIFORM_KERNELS))
def uniform_kernel(request):
    return (request.param,) + _emit_uniform_kernel(**_UNIFORM_KERNELS[request.param])


def test_uniform_schedule_has_no_half_openers(uniform_kernel):
    """Forced onto the uniform side no body is half-disjoint: the half scheduler
    never runs, and each main-loop body has the cohort schedule's one frontier
    VMEM wait instead of one per half."""
    _name, src, seen, halves = uniform_kernel
    assert seen and not any(seen)
    assert halves == 0
    assert [vmem for _barriers, vmem in _body_sync(src)] == [1, 1]


def test_forced_uniform_side_emits_the_pre_15157_loop(uniform_kernel):
    """Forced onto the uniform side the preloop, both main-loop bodies and the
    four exit bodies are 42f50b64e15's (pre-#15157), instruction for instruction."""
    name, src, _seen, _halves = uniform_kernel
    assert _region_digests(src) == _PRE_15157_LOOP_DIGESTS[name]


def test_forced_uniform_side_emits_the_pre_15157_kernel(uniform_kernel):
    """Forced onto the uniform side (the side of an odd MIWaveTile, which
    these even-tile kernels do not take on their own) the whole kernel is
    42f50b64e15's (pre-#15157), not only its loop: every instruction and label, tail
    and stores included."""
    name, src, _seen, _halves = uniform_kernel
    assert _kernel_digest(src) == _KERNEL_DIGESTS[name]["uniform"]


@pytest.mark.parametrize("name", sorted(_UNIFORM_KERNELS))
def test_even_wave_tile_kernel_is_the_half_disjoint_kernel(name):
    """What an even-tile kernel really gets: the half-disjoint kernel."""
    res = _codegen_kernel(**_UNIFORM_KERNELS[name])
    assert res.err == 0
    src = res.src
    assert _kernel_digest(
        src.decode(errors="replace") if isinstance(src, (bytes, bytearray)) else src) \
        == _KERNEL_DIGESTS[name]["half-disjoint"]


@pytest.mark.parametrize("side", ["uniform", "half-disjoint"])
def test_streamk_epoch_assert_is_half_disjoint_only(monkeypatch, side):
    """With asserts enabled the half-disjoint kernel asserts that its StreamK
    range starts on a scale epoch; the uniform kernel (forced here on an
    even-tile kernel) has no such assert."""
    if side == "uniform":
        _force_uniform_side(monkeypatch)
    res = _codegen_kernel(extra=_PERSISTENT, debug={"enableAsserts": True})
    assert res.err == 0
    src = res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
    assert (_EPOCH_ASSERT in src) == (side == "half-disjoint")
    assert _kernel_digest(src) == _KERNEL_DIGESTS_WITH_ASSERTS[side]


_TAIL_SCALE_PAD = "VALU scale write -> MFMA scale read"


def _stores_are_grouped(src):
    """Whether the first post-loop store block has all of its C work ahead of
    its first N group's skip label: nothing from that label to the end of the
    block reads the accumulators or waits on a C load."""
    start = src.index("\nlabel_subtile_skip_store_N0_end:")
    rest = src[start:src.index("\nlabel_subtile_all_stores_end:", start)]
    return "v_accvgpr_read" not in rest and "s_waitcnt vmcnt" not in rest


def test_forced_uniform_side_has_no_change_outside_the_loop(uniform_kernel, dual_src):
    """What the half-disjoint kernel changed outside the loop bodies follows
    the same decision: the tail's scale wait states, and the post-loop
    stores grouped behind the beta math."""
    _name, src, _seen, _halves = uniform_kernel
    assert _TAIL_SCALE_PAD not in src and _TAIL_SCALE_PAD in dual_src
    assert not _stores_are_grouped(src)
    assert _stores_are_grouped(dual_src)


def test_forced_uniform_side_keeps_the_pre_15157_comments(uniform_kernel):
    """The MT-tagged load and read comments belong to the half-disjoint
    kernel; on the uniform side the text is the pre-#15157 text as well."""
    _name, src, _seen, _halves = uniform_kernel
    assert " MT=n" not in src
    assert "Subtile" in src and "grBaseId = " in src


@pytest.mark.parametrize("miWaveTile, expected", [
    ((8, 4), True), ((2, 6), True), ([6, 6], True), ((8, 4, 1), True),
    ((3, 4), False), ((8, 5), False), ((3, 3), False), ((1, 2), False)])
def test_wave_tile_parity_picks_the_side(miWaveTile, expected):
    """Odd in either dimension is the uniform kernel, even in both half-disjoint."""
    from tensilelite.Common.Utilities import halfDisjointLdsForWaveTile
    assert halfDisjointLdsForWaveTile(miWaveTile) is expected


def test_the_side_is_decided_in_one_function():
    """Every gate calls Common.Utilities.halfDisjointLdsForWaveTile (or reads
    the SchedulerConfig field Kernel.mainLoop fills from it)."""
    import tensilelite
    root = os.path.dirname(tensilelite.__file__)
    definers, callers = [], []
    for folder, _dirs, files in os.walk(root):
        if os.sep + "Tests" in folder:
            continue
        for name in files:
            if not name.endswith(".py"):
                continue
            with open(os.path.join(folder, name), errors="replace") as source:
                text = source.read()
            path = os.path.relpath(os.path.join(folder, name), root)
            if "def halfDisjointLdsForWaveTile(" in text:
                definers.append(path)
            if re.search(r"halfDisjointLdsForWaveTile\((?:self\.)?(?:kernel|state)\[", text):
                callers.append(path)
    assert definers == [os.path.join("Common", "Utilities.py")]
    assert sorted(callers) == sorted([
        os.path.join("Components", "GlobalWriteBatch.py"),
        os.path.join("Components", "StreamK.py"),
        os.path.join("Components", "Subtile", "Kernel.py"),
        os.path.join("SolutionStructs", "Solution.py")])


def test_the_half_disjoint_loop_is_not_the_pre_15157_loop(dual_src):
    """The digest test above can tell the two schedules apart."""
    digests = _region_digests(dual_src)
    assert all(digests[name] != _PRE_15157_LOOP_DIGESTS["8x4"][name]
               for name in ("MAINLOOP_C0", "MAINLOOP_C1"))


def test_uniform_schedule_runs_the_lds_checks(monkeypatch):
    """The main-loop LDS checks and the MFMA operand check hold the uniform
    schedule too: each runs during its build and finds work to do."""
    from tensilelite.Components.Subtile import ScheduleChecks
    counts = {}
    names = ("checkMainLoopLdsOverwrites", "checkMainLoopLdsReads",
             "checkLocalReadsRetireBeforeMfmas")
    for name in names + ("checkBarriersFollowLocalReadDrain",):
        def spy(*args, _real=getattr(ScheduleChecks, name), _name=name, **kwargs):
            checked = _real(*args, **kwargs)
            counts[_name] = counts.get(_name, 0) + checked
            return checked
        monkeypatch.setattr(ScheduleChecks, name, spy)
    _force_uniform_side(monkeypatch)
    assert _codegen_kernel().err == 0
    assert all(counts.get(name, 0) > 0 for name in names), counts
    # A rule of the half-disjoint schedule only; see the next test.
    assert "checkBarriersFollowLocalReadDrain" not in counts


def test_uniform_two_partition_loop_reads_across_its_second_barrier():
    """The cohort schedule's two-partition loop issues the next epoch's reads behind the
    frontier barrier and passes a second barrier with them in flight. That
    is legal, since the loads behind it fill the other LDS buffer, and it is
    why checkBarriersFollowLocalReadDrain holds half-disjoint loops only: it
    would refuse this pre-#15157 loop, as it would 11 of the shipped DU128
    kernels. The per-tile overwrite and read checks still run on it."""
    from tensilelite.Components.Subtile import ScheduleChecks
    drained = []
    real = ScheduleChecks.checkBarriersFollowLocalReadDrain

    def spy(bodies):
        drained.append(1)
        return real(bodies)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ScheduleChecks, "checkBarriersFollowLocalReadDrain", spy)
        src, seen, halves = _emit_uniform_kernel(mi=_MI_2X6)
    assert not drained and not any(seen) and halves == 0
    code = _region_code(src, "MAINLOOP_C0")
    frontier = next(i for i, c in enumerate(code) if c.startswith("s_waitcnt vmcnt"))
    assert code[frontier + 1] == "s_barrier"
    second = code.index("s_barrier", frontier + 2)
    between = code[frontier + 2:second]
    assert sum(c.startswith("ds_read") for c in between) > 0
    assert not any(c.startswith("s_waitcnt") for c in between)
    assert _lgkm_hazards(src) == []


def test_uniform_schedule_refuses_no_partition_candidate(monkeypatch):
    """A layout with no half-disjoint plan fails the even-tile build and builds
    on the cohort schedule (forced here), which makes no such plan."""
    _refuse_half_disjoint_plans(monkeypatch)
    assert _codegen_kernel().err != 0
    _force_uniform_side(monkeypatch)
    assert _codegen_kernel().err == 0
