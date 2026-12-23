# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tail folding of the K tail into the TDM unroll loop (gfx1250), fixed at codegen.

Every kernel whose structure allows it (any input type, TDM A/B, PGR 1 or 2, ...) folds: the unroll loop runs
ceil(K/DU) iterations, the TDM K dim (shrunk at every address step) zero-fills the partial last k-tile, and
no tail loop is emitted. Any other kernel keeps the develop tail loop. With GSU the folded k-tile count is
distributed; each split's K dim starts at its own first k-tile (GSUC 0: interleaved, GSUC 1: contiguous).
A K-contiguous tensor's K dim step is its TDM address increment shifted into the field, so a kernel whose step cannot
be derived that way (swizzled / mirrored K, non-unit K stride, ...) keeps the tail loop. A tensor with K in dim1
(NN / NT / TT) counts rows and steps (GSUC ? 1 : GSU) * DU, clamped at zero. Members of one descriptor set that step
differently (NN / TT, A/B element sizes that differ) update on their own waves; one wave and every-wave pairs
(TDMFuse 1-3) update each tensor's own set. A TDM iterate-mode tensor folds too: its load walks whole rows (dim1)
and keeps K in dim0. RAP still rejects it.
MX kernels (F4/F6/F8 data with E8M0 scales on A, B or both) fold: the data K dim counts bytes and steps by the
address increment, the scale K dim counts MatrixInstK groups and steps (GSUC ? 1 : GSU) * DU/MatrixInstK, clamped
at zero.
"""

import re
import shutil
import subprocess

import pytest
import yaml

from config_harness import emit_kernels_from_config


pytestmark = pytest.mark.unit


def _config(extra=(), mi=(16, 16, 32, 1, 1, 1, 1, 2, 1), wg=(32, 1, 1)):
    # bf16 TN, TDM + SIA4 + PGR2 + PLR1, DepthU 128, cluster 2x2 (no StaggerU code).
    fork_parameters = [
        {"MatrixInstruction": [list(mi)]},
        {"WorkGroup": [list(wg)]},
        {"DepthU": [128]},
        {"LdsBlockSizePerPadA": [256]},
        {"LdsBlockSizePerPadB": [256]},
        {"PrefetchLocalRead": [1]},
        {"PrefetchGlobalRead": [2]},
        {"ScheduleIterAlg": [4]},
        {"TDMInst": [3]},
        {"TransposeLDS": [1]},
        {"LdsPadA": [8]},
        {"LdsPadB": [8]},
        {"GlobalReadVectorWidthA": [1]},
        {"GlobalReadVectorWidthB": [1]},
        {"VectorWidthA": [1]},
        {"VectorWidthB": [1]},
        {"LocalReadVectorWidth": [8]},
        {"StoreVectorWidth": [1]},
        {"SourceSwap": [True]},
        {"MIArchVgpr": [True]},
        {"InitCIterWmma": [1]},
        {"WavefrontSize": [32]},
        {"ExpandPointerSwap": [False]},
        {"ClusterDim": [[2, 2]]},
    ]
    fork_parameters = [p for p in fork_parameters if next(iter(p)) not in dict(extra)] + [{k: [v]} for k, v in extra]
    return {
        "GlobalParameters": {"Architecture": "gfx1250", "PrintLevel": 0},
        "BenchmarkProblems": [[
            {
                "OperationType": "GEMM",
                "DataType": "b",
                "DestDataType": "b",
                "ComputeDataType": "s",
                "HighPrecisionAccumulate": True,
                "TransposeA": True,
                "TransposeB": False,
                "UseBeta": True,
                "Batched": True,
                "SupportUserArgs": True,
            },
            {
                "InitialSolutionParameters": None,
                "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
                "ForkParameters": fork_parameters,
                "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [720, 432, 1, 1248]}]}],
            },
        ]],
    }


def _emit(tmp_path, config, name, limit=1, overrides=None):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(config))
    return emit_kernels_from_config(path, limit=limit, arch="gfx1250", global_overrides=overrides)


def _emit_one(tmp_path, config, name, overrides=None):
    results = _emit(tmp_path, config, name, overrides=overrides)
    assert len(results) == 1
    _, assembly, error = results[0]
    assert error == 0
    return assembly


def _assemble(tmp_path, asm, name="tf_asm"):
    # the gfx1250 assembler accepts the kernel (SGPR pair alignment, operand types); skipped without amdclang++
    cxx = shutil.which("amdclang++") or "/opt/rocm/bin/amdclang++"
    if not shutil.which(cxx):
        pytest.skip("amdclang++ unavailable")
    src = tmp_path / (name + ".s")
    src.write_text(asm)
    res = subprocess.run([cxx, "-x", "assembler", "--target=amdgcn-amd-amdhsa", "-mcode-object-version=4", "-c", "-Xclangas",
                          "-target-feature", "-Xclangas", "+real-true16", "-mcpu=gfx1250", "-mno-wavefrontsize64", str(src),
                          "-o", str(tmp_path / (name + ".o"))], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[:2000]


def _kernel_name(assembly):
    return re.search(r"^\.amdhsa_kernel (\S+)", assembly, re.M).group(1)


CEIL = "// TailFolding: loop count = ceil(K / DU)"


def _steps(asm):
    return asm.count("// TDM increment hi (carry)")


def _instructions(asm):
    return [l.strip() for l in asm.split("\n") if l.strip() and not l.strip().startswith(("//", ".", "label_")) and not l.strip().endswith(":")]


_SCC_SAFE = re.compile(r"s_(wait\w*|nop|delay_alu|mov_b32|mov_b64|setprio|barrier\w*|sleep|set_vgpr_msb|add_u64|sub_u64|mul_i32|mul_hi_u32)\b")  # s_add_u64 = s_add_nc_u64, s_mul*: SCC unchanged


def _check_borrow_pairs(asm):
    # the scheduler may interleave other work between a K dim low-half subtract and its borrow, but no SALU
    # that writes SCC (VALU / DS / VMEM / TDM and waits leave it alone); an s_branch (the InitCIterWmma clone
    # jumping into the loop body) keeps SCC, so the borrow may follow its target label
    lines = [l.strip() for l in asm.split("\n") if l.strip() and not l.strip().startswith(("//", "."))]
    labels = {l.split(":")[0]: i for i, l in enumerate(lines) if re.match(r"label_\w+:", l)}
    lows = [i for i, l in enumerate(lines) if re.match(r"s_sub_u32 .*// TailFolding: K dim -= .*\(low half\)", l)]
    assert lows
    for i in lows:
        j = i + 1
        while not lines[j].startswith("s_subb_u32"):
            branch = re.match(r"s_branch (label_\w+)", lines[j])
            if branch:
                j = labels[branch.group(1)] + 1
                continue
            assert re.match(r"label_\w+:", lines[j]) or not lines[j].startswith("s_") or _SCC_SAFE.match(lines[j]), \
                (lines[i], lines[j])
            j += 1
        assert re.match(r"s_subb_u32 .*// TailFolding: K dim -= .*\(high half\)", lines[j]), (lines[i], lines[j])


@pytest.mark.parametrize("hplr", [0, 2], ids=["noloadloop", "halfplr"])
def test_fold_codegen(tmp_path, hplr):
    # fixed fold: ceil(K/DU) before the first TDM issue, a K dim shrink at every address step, no tail loop.
    extra = [("HalfPLR", hplr)] if hplr else []
    kw = dict(mi=(16, 16, 32, 1, 1, 2, 2, 2, 2), wg=(32, 4, 1)) if hplr else {}
    asm = _emit_one(tmp_path, _config(extra, **kw), "tf_%u.yaml" % hplr)
    assert "_TF" not in _kernel_name(asm) and "label_TailLoopBeginL" not in asm
    for tag in (CEIL, "// TailFolding: r == 0, K dim unchanged", "// TailFolding: K dim = K - split start (low half)"):
        assert tag in asm, tag
    for gone in ("TailFoldOn", "fold ?", "skip the tail loop"):
        assert gone not in asm, gone
    first_tdm = asm.index("tensor_load_to_lds")
    assert asm.index(CEIL) < first_tdm
    shrink = re.findall(r"// TailFolding: K dim -= \S.* \(low half\)", asm)
    assert _steps(asm) and len([x for x in shrink if "stagger" not in x]) == _steps(asm)


def test_fold_8bit(tmp_path):
    # 8-bit inputs fold like 16-bit ones.
    config = _config([(k, -1) for k in ("LdsBlockSizePerPadA", "LdsBlockSizePerPadB", "LdsPadA", "LdsPadB", "LocalReadVectorWidth")])
    config["BenchmarkProblems"][0][0].update(DataType="f8", DestDataType="b")
    for p in config["BenchmarkProblems"][0][1]["ForkParameters"]:
        if "MatrixInstruction" in p:
            p["MatrixInstruction"] = [[16, 16, 64, 1, 1, 1, 1, 2, 1]]
    asm = _emit_one(tmp_path, config, "tf_f8.yaml")
    assert CEIL in asm and "label_TailLoopBeginL" not in asm


@pytest.mark.parametrize("dtype,mik,shift", [("f8", 64, 16), ("b", 32, 15), ("s", 4, 14)], ids=["f8", "bf16", "fp32"])
def test_fold_step_shift_per_type(tmp_path, dtype, mik, shift):
    # the K dim counts elements (bytes for 1-byte types): step = increment << (16 - log2(bpe)), high half >> (16 + log2(bpe))
    extra = [("GlobalSplitU", 2), ("GlobalSplitUAlgorithm", "MultipleBuffer")]
    if dtype != "b":
        extra += [(k, -1) for k in ("LdsBlockSizePerPadA", "LdsBlockSizePerPadB", "LdsPadA", "LdsPadB", "LocalReadVectorWidth")]
    config = _config(extra, mi=(16, 16, mik, 1, 1, 1, 1, 2, 1))
    config["BenchmarkProblems"][0][0].update(DataType=dtype, DestDataType="b" if dtype != "s" else "s")
    asm = _emit_one(tmp_path, config, "tf_shift_%s.yaml" % dtype)
    assert CEIL in asm and "label_TailLoopBeginL" not in asm and "sgprTailFold" not in asm
    lo = re.findall(r"^s_lshl_b32 s\d+, s\[sgprtdmABIncs\], %s +// TailFolding: K dim step" % hex(shift), asm, re.M)
    hi = re.findall(r"^s_lshr_b32 s\d+, s\[sgprtdmABIncs\], %s +// TailFolding: K dim step" % hex(32 - shift), asm, re.M)
    assert len(lo) == len(hi) == _steps(asm) > 0
    _check_borrow_pairs(asm)


def _f6_config():
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1] / "common" / "gemm" / "gfx12" / "f6_tdm_gfx1250.yaml"
    config = yaml.safe_load(src.read_text())
    config["BenchmarkProblems"] = config["BenchmarkProblems"][:1]
    return config


def _record_fold(monkeypatch):
    # The _TailFolding each kernel reaches codegen with, i.e. what Solution decided.
    from tensilelite.KernelWriter import KernelWriter
    seen = []
    source = KernelWriter._getKernelSource

    def recording(self, kernel):
        seen.append(kernel.get("_TailFolding", False))
        return source(self, kernel)

    monkeypatch.setattr(KernelWriter, "_getKernelSource", recording)
    return seen


def test_fold_subbyte_single_wave(tmp_path):
    # Packed sub-byte inputs (F6 here) fold on one wave too: each tensor has a descriptor set of its own, whose K dim
    # steps by that tensor's own increment.
    results = _emit(tmp_path, _f6_config(), "tf_f6.yaml", limit=64)
    def waves(a):
        x, y, z = map(int, re.search(r"_WG(\d+)_(\d+)_(\d+)", _kernel_name(a)).groups())
        return x * y * z // 32
    single = [a for _, a, e in results if e == 0 and waves(a) == 1]
    multi = [a for _, a, e in results if e == 0 and waves(a) > 1]
    assert all(e == 0 for _, _, e in results) and single and multi
    assert all(CEIL in a and "label_TailLoopBeginL" not in a for a in single + multi)
    for a in single:
        for tc in "AB":
            assert re.search(r"^s_sub_u32 s\[sgprtdm%sGroup1\+1\], .*// TailFolding: K dim -= %s step \(low half\)" % (tc, tc), a, re.M)
        _check_borrow_pairs(a)
        _assemble(tmp_path, a)


def test_fold_gate_gap_is_an_error(tmp_path, monkeypatch, capsys):
    # A kernel Solution folds although the writer cannot derive its K dim step (simulated here) is an
    # internal error.
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    monkeypatch.setattr(KernelWriterAssembly, "tailFoldTensorShift", lambda self, kernel, tc: None)
    seen = _record_fold(monkeypatch)
    results = _emit(tmp_path, _config(), "tf_gap.yaml")
    out = capsys.readouterr().out
    assert any(seen)
    assert len(results) == 1 and results[0][2] != 0
    assert "a K dim step cannot be derived" in out


@pytest.mark.parametrize("extra", [[("PrefetchGlobalRead", 0), ("ClusterDim", [1, 1])],
                                   [("PrefetchGlobalRead", 1), ("SuppressNoLoadLoop", True), ("GlobalSplitU", 1)]],
                         ids=["pgr0", "pgr1_suppress_nll"])
def test_fold_off_when_illegal(tmp_path, extra):
    # PGR 0, and PGR 1 without a NoLoadLoop (its last iteration loads a k-tile past K) unless HalfPLR
    # disables that load, keep the plain tail loop; never a reject.
    asm = _emit_one(tmp_path, _config(extra), "tf_illegal.yaml")
    assert "TailFold" not in asm and "label_TailLoopBeginL" in asm


_PGR1_CASES = {
    "noloadloop": ([], {}),
    "halfplr": ([("HalfPLR", 2)], dict(mi=(16, 16, 32, 1, 1, 2, 2, 2, 2), wg=(32, 4, 1))),
    "gsu_gl2": ([("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer"), ("PrefetchGL2", 2)], {}),
    "stagger_gsu": ([("ClusterDim", [1, 1]), ("GlobalSplitU", 3), ("GlobalSplitUAlgorithm", "MultipleBuffer")], {}),
}


@pytest.mark.parametrize("case", list(_PGR1_CASES))
def test_fold_pgr1_codegen(tmp_path, case):
    # PGR 1 folds like PGR 2: the prologue issues k-tile 0 and one address step, each loop iteration issues the
    # next k-tile and one address step, the NoLoadLoop (or HalfPLR's disabled last iteration) issues nothing.
    # Every address step shrinks the K dim, so k-tile t is issued after t shrinks.
    extra, kw = _PGR1_CASES[case]
    asm = _emit_one(tmp_path, _config([("PrefetchGlobalRead", 1)] + extra, **kw), "tf_pgr1_%s.yaml" % case)
    assert "label_TailLoopBeginL" not in asm and "toPGR1:" not in asm
    assert asm.index(CEIL) < asm.index("tensor_load_to_lds")
    shrink = re.findall(r"// TailFolding: K dim -= \S.* \(low half\)", asm)
    if case == "stagger_gsu":
        assert asm.count("TailFolding: K dim -= stagger start (low half)") == 2
        assert asm.count("TailFolding: K dim -= wrapIter ? -(splitIters-1)*step : step (low half)") \
            == asm.count("TDM addr += inc (with wrap, 64-bit)") > 0
    else:
        assert _steps(asm) and len(shrink) == _steps(asm)
    if case == "halfplr":
        assert "is this the last iters" in asm
    else:
        # the NoLoadLoop issues no TDM load
        assert "tensor_load_to_lds" not in asm[asm.index("label_LoopEndL:"):]
    if case == "gsu_gl2":
        assert "// TailFolding: split start = start k-tile * DU, in the K dim field" in asm
        assert re.search(r"^s_addc_u32 (s\d+), 1, 0 +// TailFolding: pre-loop GL2 threshold = PGR \(\+1 if K tail\)", asm, re.M)
        assert re.search(r"^s_addc_u32 (s\d+), 3, 0 +// TailFolding: GL2 threshold = PGR\+GL2 \(\+1 if K tail\)", asm, re.M)
    _check_borrow_pairs(asm)


def _simulate_issue(K, DU, pgr):
    """Issue order of the generated unroll loop (no GSU): the prologue issues k-tiles 0..pgr-1 with an address
    step after k-tile 0 only (PGR 2 issues k-tile 1 from the stepped address), every loop iteration steps the
    address (PGR 2: before its issue; PGR 1: after it) and issues the next k-tile, the loop leaves at
    counter == pgr (PGR 2 with count 1 jumps to toPGR1), and the drain issues nothing. Returns the issued
    (k-tile, K dim) pairs and the number of k-tiles computed."""
    n = -(-K // DU)
    kdim, addr, issued = K, 0, []

    def step():
        nonlocal kdim, addr
        addr += 1; kdim -= DU

    def issue():
        if addr < n:                                            # the prologue's 2nd PGR stage skips past the count
            issued.append((addr, kdim))

    issue(); step()
    if pgr == 2:
        issue()
    counter, computed = n, 0
    if counter > pgr:
        while True:
            if pgr == 2:
                step()
            issue()
            if pgr == 1:
                step()
            computed += 1; counter -= 1
            if counter <= pgr:
                break
    computed += min(counter, pgr)                               # NGLL + NLL (or toPGR1: NLL only)
    return n, issued, computed


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("DU", [32, 128, 256])
def test_fold_issue_model(DU, pgr):
    # every k-tile 0..ceil(K/DU)-1 is issued once, with the K dim measured from its base (so the partial last
    # one is clamped at K), none past it, and ceil(K/DU) k-tiles are computed: K < DU, r = 0, floor 0 / 1 / 2
    for K in list(range(1, 4 * DU + 3)) + [65535, 65601, 70001]:
        n, issued, computed = _simulate_issue(K, DU, pgr)
        assert [t for t, _ in issued] == list(range(n)), (K, DU, pgr)
        assert all(kd == K - t * DU for t, kd in issued), (K, DU, pgr)
        assert computed == n, (K, DU, pgr)


@pytest.mark.parametrize("gsu", [1, 3])
def test_fold_stagger(tmp_path, gsu):
    # No cluster -> StaggerU: the split starts StaggerUIter steps in and the wrap back to its first k-tile adds
    # (splitIters-1)*step to the K dim. Both are the stagger offset / the selected increment (WrapU on the
    # wrapIter) in K dim units: no SGPR is kept for them.
    asm = _emit_one(tmp_path, _config([("ClusterDim", [1, 1]), ("GlobalSplitU", gsu), ("GlobalSplitUAlgorithm", "MultipleBuffer")]),
                    "tf_stagger.yaml")
    tags = ("// TailFolding: stagger start = stagger offset << 15", "// TailFolding: K dim step = (wrapIter ? WrapU : inc) << 15")
    assert "sgprTailFold" not in asm
    assert len(re.findall(r"^s_lshl_b64 .*// TailFolding: K dim step = \(wrapIter \? WrapU : inc\) << 15", asm, re.M)) \
        == asm.count("TailFolding: K dim -= wrapIter ? -(splitIters-1)*step : step (low half)")
    for tag in tags + ("// TailFolding: K dim -= stagger start (low half)", CEIL):
        assert tag in asm, tag
    _check_borrow_pairs(asm)
    assert "label_TailLoopBeginL" not in asm and "TailFoldOn" not in asm
    assert asm.index(CEIL) < asm.index("tensor_load_to_lds")
    assert asm.count("TailFolding: K dim -= wrapIter ? -(splitIters-1)*step : step (low half)") >= 1


@pytest.mark.parametrize("gsu", [2, 3, 4, -1])
def test_fold_gsu(tmp_path, gsu):
    # GSUC is a run-time bit: the k-tile step is GSUC ? 1 : GSU k-tiles and every GSUC == 1 start offset is
    # taken from the folded count ceil(K/DU). The step is the wave's TDM address increment
    # ((GSUC ? 1 : GSU) * DU * 2 bytes) << 15, low and high half, at every address step; no SGPR is kept for it.
    asm = _emit_one(tmp_path, _config([("GlobalSplitU", gsu), ("GlobalSplitUAlgorithm", "MultipleBuffer"), ("PrefetchGL2", 1)]), "tf_gsu.yaml")
    assert "sgprTailFold" not in asm
    lo = re.findall(r"^s_lshl_b32 (s\d+), s\[sgprtdmABIncs\], 0xf +// TailFolding: K dim step = address increment << 15 \(low half\)", asm, re.M)
    hi = re.findall(r"^s_lshr_b32 (s\d+), s\[sgprtdmABIncs\], 0x11 +// TailFolding: K dim step = address increment << 15 \(high half\)", asm, re.M)
    assert len(lo) == len(hi) == _steps(asm) > 0
    _check_borrow_pairs(asm)
    for tag in (CEIL,
                "// TailFolding: split start = start k-tile * DU, in the K dim field",
                "// TailFolding: last K index from the split start"):
        assert tag in asm, tag
    assert "label_TailLoopBeginL" not in asm
    # the fold is added to the k-tile count before GSU distributes it
    assert asm.index(CEIL) < asm.index("tensor_load_to_lds")
    # the TDM start offset and the GL2 prefetch start both take the folded count (calculateGsuNumIter)
    for label in ("TDM_GSUC_", "GL2PrefetchGSUC"):
        blocks = re.findall(r"^label_%s\w*:.*?^label_%s\w*_End\w*:" % (label, label), asm, re.M | re.S)
        assert blocks, label
        for block in blocks:
            assert "// TailFolding: numIter = ceil(SizesSum / DepthU(128))" in block, label
    assert "numIter = SizesSum / DepthU" not in asm


@pytest.mark.parametrize("pgl", [1, 2])
def test_fold_gl2_threshold(tmp_path, pgl):
    # A partial last k-tile moves every GL2 prefetch threshold up by one: SCC = (K & (DU-1) != 0), threshold =
    # s_addc(PGR(+GL2), 0), recomputed in the loop (no SGPR kept across it).
    asm = _emit_one(tmp_path, _config([("PrefetchGL2", pgl), ("DepthU", 64), ("LdsBlockSizePerPadA", 128), ("LdsBlockSizePerPadB", 128),
                                       ("GlobalSplitU", 2), ("GlobalSplitUAlgorithm", "MultipleBuffer")]), "tf_pgl%u.yaml" % pgl)
    assert "GL2FoldThreshold" not in asm
    assert re.search(r"^s_addc_u32 (s\d+), %u, 0 +// TailFolding: GL2 threshold = PGR\+GL2 \(\+1 if K tail\)" % (2 + pgl), asm, re.M)
    assert re.search(r"^s_addc_u32 (s\d+), 2, 0 +// TailFolding: pre-loop GL2 threshold = PGR \(\+1 if K tail\)", asm, re.M)
    assert len(re.findall(r"^s_cmp_le_u32 s\[sgprLoopCounterL\], s\d+ +// TailFolding: counterL <= PGR(\+1)? \(\+1 if K tail\)", asm, re.M)) == pgl
    assert re.search(r"^s_cmp_le_u32 s\[sgprLoopCounterL\], s\d+ +// TailFolding: counterL <= PGR\+GL2 \(\+1 if K tail\)", asm, re.M)
    _check_borrow_pairs(asm)
    # K < DepthU still prefetches k-tile 0 in the folded iteration: its K index is clamped to K - 1
    assert "// TailFolding: past K?" in asm and "// TailFolding: last K index from the split start" in asm


def _split_model(K, DU, G, gsuc):
    """Per-split start k-tile and count of the generated arithmetic: GSU distributes n = ceil(K/DU) k-tiles."""
    n = -(-K // DU)
    q, rem = divmod(n, G)
    out = []
    for idx in range(G):
        count = q + (idx < rem)
        start = idx if not gsuc else q * idx + min(idx, rem)     # calculateLoopNumIterOffsetGsu on the folded n
        out.append((start, count))
    return out


def _check_cover(covered, K, ctx):
    covered.sort(); end = 0
    for a, b in covered:
        assert a == end, (ctx, covered); end = b
    assert end == K, ctx


def _simulate(K, DU, G, gsuc):
    """K dim at every TDM issue (GSUC 0: split idx reads k-tiles idx + j*G, GSUC 1: a contiguous block)."""
    r = K % DU
    covered = []
    tile_step = 1 if (gsuc or G == 1) else G
    for idx, (start, count) in enumerate(_split_model(K, DU, G, gsuc)):
        kdim = K - start * DU if r else K                      # split K dim init (skipped when r == 0)
        for j in range(count):
            t = start + j * tile_step
            remaining = K - t * DU
            assert remaining > 0, (K, DU, G, gsuc, idx, j)
            if r:
                assert kdim == remaining                       # the K dim measures from the k-tile base
            else:
                assert kdim >= remaining >= DU                 # unchanged init: never clamps a full k-tile
            covered.append((t * DU, t * DU + min(DU, kdim)))
            kdim -= tile_step * DU                             # the K dim step
        if count and r and start + (count - 1) * tile_step == -(-K // DU) - 1:
            assert idx == max(i for i, (_, c) in enumerate(_split_model(K, DU, G, gsuc)) if c) or not gsuc
    _check_cover(covered, K, (K, DU, G, gsuc))


@pytest.mark.parametrize("gsuc", [0, 1], ids=["gsuc0", "gsuc1"])
@pytest.mark.parametrize("DU", [32, 64, 128, 256, 512])
@pytest.mark.parametrize("G", [1, 2, 3, 4, 7])
def test_fold_split_k_model(DU, G, gsuc):
    for K in list(range(1, 6 * DU + 3)) + [65601, 70000, 100003]:
        _simulate(K, DU, G, gsuc)


def test_fold_gsuc1_partial_tile_on_last_split():
    # GSUC 1: the partial k-tile is the last k-tile of the last split that has any.
    for DU in (64, 128):
        for G in (2, 3, 4):
            for K in range(1, 9 * DU, 5):
                m = _split_model(K, DU, G, 1)
                last = max(i for i, (_, c) in enumerate(m) if c)
                s, c = m[last]
                assert s + c == -(-K // DU)


def _simulate_stagger(K, DU, G, stagger):
    """Stagger model (GSUC 0): split idx runs its count k-tiles from position s = stagger % count, wraps to its
    first k-tile; K dim measured from the k-tile base at every issue."""
    r = K % DU
    covered = []
    for idx, (start, count) in enumerate(_split_model(K, DU, G, 0)):
        s = stagger % count if count else 0
        step = G * DU
        kdim = (K - idx * DU if r else K) - s * step              # init: K - split start - stagger start
        wrapk = -(count - 1) * step
        for j in range(count):
            pos = (s + j) % count
            t = idx + pos * G
            if r:
                assert kdim == K - t * DU, (K, DU, G, stagger, idx, j)
            else:
                assert kdim >= K - t * DU >= DU
            covered.append((t * DU, t * DU + min(DU, kdim)))
            kdim -= wrapk if pos == count - 1 else step              # the wrap step happens after the last k-tile
    _check_cover(covered, K, (K, DU, G, stagger))


@pytest.mark.parametrize("DU", [32, 128, 256])
@pytest.mark.parametrize("G", [1, 2, 3, 4])
def test_fold_stagger_model(DU, G):
    for K in list(range(1, 6 * DU + 3, 7)) + [65601]:
        for stagger in (0, 1, 2, 3, 5, 31):
            _simulate_stagger(K, DU, G, stagger)


@pytest.mark.parametrize("bpe", [1, 2, 4, 8])
def test_fold_step_from_inc_model(bpe):
    # the K dim step derived from the address increment inc = k * DU * bpe bytes (k = GSUC ? 1 : GSU, up to the
    # 12/14-bit GSU field) equals k * DU in the 32-bit field at bit 16 of a dword pair, high half included
    # (k * DU >= 2^16); the StaggerU wrap WrapU = -(n - 1) * inc (64-bit) shifted the same way is -(n - 1) * k * DU.
    shift = 16 - (bpe.bit_length() - 1)
    for DU in (16, 32, 64, 128, 256, 512):
        for k in (1, 2, 3, 127, 128, 255, 256, 4095, 16383):
            inc = k * DU * bpe
            assert inc < 2 ** 32
            lo, hi = (inc << shift) & 0xFFFFFFFF, inc >> (32 - shift)
            assert (hi << 32) | lo == (k * DU) << 16
            for n in (0, 1, 2, 7, 1000):
                wrap = (inc - n * inc) & (2 ** 64 - 1)
                assert (wrap << shift) & (2 ** 64 - 1) == (-(n - 1) * k * DU << 16) & (2 ** 64 - 1)


def test_rap_keeps_its_k_dim_shrink(tmp_path):
    # ReuseAcrossPersistent folds on its own: its per-step K dim shrink stays.
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1] / "common" / "gemm" / "gfx12" / "rap_gfx1250.yaml"
    config = yaml.safe_load(src.read_text())
    problem = config["BenchmarkProblems"][0]
    for p in problem[1]["ForkParameters"]:
        if "ReuseAcrossPersistent" in p:
            p["ReuseAcrossPersistent"] = [1]
    config["BenchmarkProblems"] = [problem]
    results = _emit(tmp_path, config, "rap.yaml")
    assert results
    for _, assembly, error in results:
        assert error == 0
        assert "RAP: K dim -=" in assembly and "TailFolding:" not in assembly


# TDM iterate mode on A: each load walks MT rows of A in LdsBlockSizePerPadA / (DU * bpe) = 8 row steps along dim1.
_ITER = [("TDMIterateMode", 1), ("VectorWidthA", 8), ("LdsBlockSizePerPadA", 2048)]
_ITER_MI = dict(mi=(16, 16, 32, 1, 1, 8, 2, 2, 2), wg=(32, 4, 1))


def _k_dim_fields(asm, what):
    # the descriptor SGPRs written by the TailFolding K dim updates whose comment starts with `what`: ({low}, {high})
    tag = r"\], .*// TailFolding: K dim " + re.escape(what)
    lo = set(re.findall(r"^s_sub_u32 s\[(sgprtdm[AB]Group1\+\d)" + tag + r".*\(low half\)", asm, re.M))
    hi = set(re.findall(r"^s_subb_u32 s\[(sgprtdm[AB]Group1\+\d)" + tag + r".*\(high half\)", asm, re.M))
    return lo, hi


_DIM0 = ({"sgprtdmAGroup1+1"}, {"sgprtdmAGroup1+2"})
_DIM0_AB = ({"sgprtdmAGroup1+1", "sgprtdmBGroup1+1"}, {"sgprtdmAGroup1+2", "sgprtdmBGroup1+2"})


@pytest.mark.parametrize("case", ["gsu", "stagger_gsu"])
def test_fold_iterate_mode(tmp_path, case):
    # An iterate-mode tensor keeps K in dim0 (group 1 dwords 1-2) like any unroll-major tensor: the per-step shrink,
    # the GSU split start and the stagger start all update that field, and no tail loop is emitted.
    extra = [("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer")] if case == "gsu" else \
            [("ClusterDim", [1, 1]), ("GlobalSplitU", 3), ("GlobalSplitUAlgorithm", "MultipleBuffer")]
    asm = _emit_one(tmp_path, _config(_ITER + extra, **_ITER_MI), "tf_iter_%s.yaml" % case)
    assert re.search(r"^s_or_b32 s\[sgprtdmAGroup1\], s\[sgprtdmAGroup1\], 0x80000 +// set iterate_enable", asm, re.M)
    assert asm.index(CEIL) < asm.index("tensor_load_to_lds") and "label_TailLoopBeginL" not in asm
    shrink = "-= (GSUC" if case == "gsu" else "-= wrapIter"
    assert _k_dim_fields(asm, shrink) == _DIM0
    assert len(re.findall(r"// TailFolding: K dim %s.* \(low half\)" % re.escape(shrink), asm)) > 0
    if case == "gsu":
        assert len(re.findall(r"// TailFolding: K dim -= \S.* \(low half\)", asm)) == _steps(asm)
    starts = ["= K - split start"] + (["-= stagger start"] if case == "stagger_gsu" else [])
    for what in starts:
        lo, hi = _k_dim_fields(asm, what)
        assert lo and lo <= _DIM0_AB[0] and hi and hi <= _DIM0_AB[1], what
    _check_borrow_pairs(asm)


def test_rap_iterate_mode_k_tail_still_rejected(tmp_path, capsys):
    # RAP keeps rejecting an iterate-mode tensor when it would fold a K remainder (F8xF4 forces ASEM 32 < DepthU).
    import pathlib
    from tensilelite.Components.TDMFuse import tdmKDimTrackable
    src = pathlib.Path(__file__).resolve().parents[1] / "common" / "gemm" / "gfx12" / "rap_gfx1250.yaml"
    config = yaml.safe_load(src.read_text())
    problem = config["BenchmarkProblems"][0]
    keep = ("MatrixInstruction", "ReuseAcrossPersistent", "PrefetchAcrossPersistent")
    problem[1]["ForkParameters"] = [p for p in problem[1]["ForkParameters"] if next(iter(p)) not in keep] + [
        {"MatrixInstruction": [[16, 16, 128, 1, 1, 8, 2, 2, 2]]}, {"ReuseAcrossPersistent": [1]}, {"PrefetchAcrossPersistent": [0]},
        {"TDMIterateMode": [1]}, {"VectorWidthA": [8]}, {"LdsBlockSizePerPadA": [2048]}, {"LdsPadA": [16]}]
    config["BenchmarkProblems"] = [problem]
    config["GlobalParameters"]["PrintSolutionRejectionReason"] = True
    assert _emit(tmp_path, config, "rap_iter.yaml") == []
    assert "ReuseAcrossPersistent with AssertSummationElementMultiple % DepthU != 0 requires TDM descriptor sets that keep K " \
           "in one field (TDMFuse = 0, K-contiguous A and B that step K alike or by bytes, no sparse, no TDM iterate mode)" \
           in capsys.readouterr().out
    # the descriptor-level answer RAP asks for is unchanged; only tail folding allows iterate mode
    from tensilelite.Common.DataType import DataType
    kernel = {"TDMFuse": 0, "NumWaves": 4, "DepthU": 256, "MatrixInstK": 128, "_TDMIterateModeA": True,
              "ProblemType": {"DataTypeA": DataType("F8"), "DataTypeB": DataType("F8"), "TLUA": False, "TLUB": False, "Sparse": 0,
                              "MXBlockA": 0, "MXBlockB": 0}}
    assert tdmKDimTrackable(kernel) is False and tdmKDimTrackable(kernel, allowIterate=True) is True


def _next_free_sgpr(asm):
    return int(re.search(r"\.amdhsa_next_free_sgpr (\d+)", asm).group(1))


def _store_kernarg_config(pgl, amaxd):
    # bias + ScaleAlphaVec + activation (+ amaxD): the store loads 13 kernarg SGPRs after the loop into the SGPRs
    # endSummation frees
    config = _config([("PrefetchGL2", pgl), ("PrefetchGL2SAddr", bool(pgl)), ("MatrixInstruction", [16, 16, 32, 1, 1, 4, 4, 2, 2])])
    problem = config["BenchmarkProblems"][0][0]
    problem.update(UseBias=1, BiasDataTypeList=["b"], UseScaleAB="Scalar", UseScaleAlphaVec=1, Activation=True,
                   ActivationType="all")
    if amaxd:
        problem.update(OutputAmaxD=True, DataTypeAmaxD="s", UseScaleCD=True)
    config["BenchmarkProblems"][0][1]["BenchmarkFinalParameters"] += [{"BiasTypeArgs": ["b"]}, {"ActivationArgs": [[{"Enum": "none"}]]}]
    return config


_SGPR_CASES = {
    "cluster": lambda: _config(),
    "cluster_gsu_gl2": lambda: _config([("GlobalSplitU", 3), ("GlobalSplitUAlgorithm", "MultipleBuffer"), ("PrefetchGL2", 1)]),
    "stagger_gsu": lambda: _config([("ClusterDim", [1, 1]), ("GlobalSplitU", 3), ("GlobalSplitUAlgorithm", "MultipleBuffer")]),
    "bias_sav_act": lambda: _store_kernarg_config(0, 0),
    "bias_sav_act_gl2_amaxd": lambda: _store_kernarg_config(1, 1),
    "iterate": lambda: _config(_ITER, **_ITER_MI),
    "iterate_stagger_gsu": lambda: _config(_ITER + [("ClusterDim", [1, 1]), ("GlobalSplitU", 3), ("GlobalSplitUAlgorithm", "MultipleBuffer")], **_ITER_MI),
    "dim1_nn_gsu": lambda: _dim1_config("NN", 4, "gsu"),
    "dim1_tt_stagger_gsu": lambda: _dim1_config("TT", 2, "stagger_gsu"),
    "dim1_nt_one_wave_stagger_gsu": lambda: _dim1_config("NT", 1, "stagger_gsu"),
    "every_wave_pair_stagger_gsu": lambda: _config([("TDMFuse", 1), ("ClusterDim", [1, 1]), ("StaggerU", 32), ("GlobalSplitU", -1),
                                                    ("GlobalSplitUAlgorithm", "MultipleBuffer")], mi=(16, 16, 32, 1, 1, 1, 1, 2, 1), wg=(32, 2, 1)),
    "mixed_bytes": lambda: _mixed_bytes_config(),
}


@pytest.mark.parametrize("case", list(_SGPR_CASES))
def test_fold_sgprs_match_tail_loop_kernel(tmp_path, monkeypatch, case):
    # Folding keeps no SGPR across the loop (only short-lived temporaries), so a folding kernel uses as many
    # SGPRs as the same kernel with the tail loop.
    config = _SGPR_CASES[case]()
    fold = _emit_one(tmp_path, config, "tf_sgpr_fold.yaml")
    assert CEIL in fold and "label_TailLoopBeginL" not in fold
    import sys
    import tensilelite.SolutionStructs.Solution  # noqa: F401  (the package re-exports the class under the same name)
    monkeypatch.setattr(sys.modules["tensilelite.SolutionStructs.Solution"], "tailFoldable", lambda state: False)   # tail loop -> develop code
    dev = _emit_one(tmp_path, config, "tf_sgpr_dev.yaml")
    assert CEIL not in dev and "label_TailLoopBeginL" in dev
    assert _next_free_sgpr(fold) == _next_free_sgpr(dev)


def _next_free_vgpr(asm):
    return int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", asm).group(1))


def _mt32x128x32_bias_sav_config():
    # MT32x128x32 bf16 TN + bias + ScaleAlphaVec + activation: holding the tail-loop VGPRs took it from 144 to
    # 148 VGPRs, one allocation granule (16) more, and cost 32x207648x64 21% on gfx1250
    config = _store_kernarg_config(0, 0)
    problem = config["BenchmarkProblems"][0][0]
    problem.pop("UseScaleAB")
    problem["ActivationType"] = "hipblaslt_all"
    over = {"MatrixInstruction": [16, 16, 32, 1, 1, 2, 2, 1, 4], "WorkGroup": [16, 8, 1], "DepthU": 32, "VectorWidthA": 2,
            "VectorWidthB": 2, "StoreVectorWidth": 2, "ClusterDim": [1, 1]}
    fork = config["BenchmarkProblems"][0][1]["ForkParameters"]
    fork[:] = [p for p in fork if next(iter(p)) not in over] + [{k: [v]} for k, v in over.items()]
    return config


_VGPR_CASES = dict(_SGPR_CASES, mt32x128x32_bias_sav=_mt32x128x32_bias_sav_config)


@pytest.mark.parametrize("case", list(_VGPR_CASES))
def test_fold_vgprs_match_tail_loop_kernel(tmp_path, monkeypatch, case):
    # The tail loop releases the misc and LocalReadAddr VGPRs before the store; a folding kernel has no tail loop
    # and must release them too, or the store's VGPR peak rises and can cost occupancy.
    config = _VGPR_CASES[case]()
    fold = _emit_one(tmp_path, config, "tf_vgpr_fold.yaml")
    assert CEIL in fold and "label_TailLoopBeginL" not in fold
    import sys
    import tensilelite.SolutionStructs.Solution  # noqa: F401
    monkeypatch.setattr(sys.modules["tensilelite.SolutionStructs.Solution"], "tailFoldable", lambda state: False)   # tail loop -> develop code
    dev = _emit_one(tmp_path, config, "tf_vgpr_dev.yaml")
    assert CEIL not in dev and "label_TailLoopBeginL" in dev
    assert _next_free_vgpr(fold) == _next_free_vgpr(dev)


def _excluded(kind):
    config = _config()
    problem = config["BenchmarkProblems"][0][0]
    if kind == "mirror_k":
        problem["MirrorDimsA"] = [3]                       # 3 = the unroll (K) index of a batched GEMM
    return config


@pytest.mark.parametrize("kind", ["mirror_k"])
def test_fold_step_not_derivable_keeps_tail_loop(tmp_path, monkeypatch, kind):
    # Solution does not fold a kernel whose K dim step cannot be derived from its TDM address increment: it
    # keeps the tail loop (never a reject). (Swizzled tensors also need
    # DirectToVgpr, UseInitialStridesAB is rejected on gfx1250 and BufferLoad 0 rejects PGR 2, so those
    # never reach the gate in a valid config.)
    seen = _record_fold(monkeypatch)
    results = _emit(tmp_path, _excluded(kind), "tf_excl_%s.yaml" % kind)
    assert results and seen and not any(seen)
    for _, assembly, error in results:
        assert error == 0
        assert CEIL not in assembly and "TailFolding:" not in assembly and "label_TailLoopBeginL" in assembly


def test_mirrored_k_keeps_its_increment_sgpr(tmp_path):
    # StreamK with buffer loads and PrefetchGL2 has no StaggerU code and takes the constant global-read
    # increments: B's is an assembler symbol, A's, whose K is mirrored, stays in an SGPR.
    config = _config([("TDMInst", 0), ("PrefetchGL2", 1), ("ClusterDim", [1, 1]), ("TileProcessingStrategy", "StreamK"),
                      ("WorkAssignment", "StaticGrid")])
    config["BenchmarkProblems"][0][0]["MirrorDimsA"] = [3]
    asm = _emit_one(tmp_path, config, "mirror_k_gl2.yaml")
    assert "sgprStaggerUIter" not in asm
    assert re.search(r"^\.set GlobalReadIncsB,", asm, re.M) and not re.search(r"^\.set GlobalReadIncsA,", asm, re.M)
    assert re.search(r"^s_mov_b32 s\[sgprGlobalReadIncsA\+0\], -\d+", asm, re.M)
    _assemble(tmp_path, asm)


def _mixed_bytes_config():
    config = _config()
    config["BenchmarkProblems"][0][0].update(DataTypeA="f8", DataTypeB="b")
    return config


def test_fold_mixed_element_sizes(tmp_path):
    # f8 x bf16: A's K dim counts bytes (increment << 16), B's elements (increment << 15). The paired set's two
    # updates each run on their own waves.
    asm = _emit_one(tmp_path, _mixed_bytes_config(), "tf_mixed_bytes.yaml")
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    for tc, shift in (("A", 16), ("B", 15)):
        steps = re.findall(r"^s_lshl_b32 s\d+, \S+, (0x\w+) +// TailFolding: %s K dim step = address increment << \d+ \(low half\)" % tc, asm, re.M)
        assert steps and all(int(sh, 16) == shift for sh in steps)
        assert asm.count("// TailFolding: no %s step on the waves not carrying it" % tc) == 2 * len(steps)
    _check_borrow_pairs(asm)
    _assemble(tmp_path, asm)


_DIM1_AUTO = [("TransposeLDS", -1), ("LdsPadA", -1), ("LdsPadB", -1), ("LdsBlockSizePerPadA", -1), ("LdsBlockSizePerPadB", -1),
              ("VectorWidthA", -1), ("VectorWidthB", -1), ("GlobalReadVectorWidthA", -1), ("GlobalReadVectorWidthB", -1),
              ("LocalReadVectorWidth", -1), ("LDSTrInst", True)]
_DIM1_WAVES = {1: ((16, 16, 32, 1, 1, 1, 1, 1, 1), (32, 1, 1)), 2: ((16, 16, 32, 1, 1, 1, 1, 2, 1), (32, 2, 1)),
               4: ((16, 16, 32, 1, 1, 2, 2, 2, 2), (32, 4, 1))}
_DIM1_MODES = {"cluster": [], "gsu": [("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer")],
               "stagger_gsu": [("ClusterDim", [1, 1]), ("StaggerU", 32), ("StaggerUStride", 256),
                               ("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer")]}


def _dim1_config(transpose, waves, mode):
    mi, wg = _DIM1_WAVES[waves]
    config = _config(_DIM1_AUTO + _DIM1_MODES[mode], mi=mi, wg=wg)
    config["BenchmarkProblems"][0][0].update(TransposeA=transpose[0] == "T", TransposeB=transpose[1] == "T")
    return config


@pytest.mark.parametrize("mode", list(_DIM1_MODES))
@pytest.mark.parametrize("waves", [1, 2, 4])
@pytest.mark.parametrize("transpose", ["NN", "NT", "TT"])
def test_fold_k_in_dim1(tmp_path, transpose, waves, mode):
    # A tensor with K in dim1 (not K-contiguous) counts K rows: each step takes (GSUC ? 1 : GSU) * DU rows off its
    # dim1 field (dwords 2-3), clamped at zero, and the split / stagger starts likewise. On more than one wave a
    # paired set whose members keep K in different fields (NN, TT) updates each member on its own waves only.
    asm = _emit_one(tmp_path, _dim1_config(transpose, waves, mode), "tf_dim1_%s_%u_%s.yaml" % (transpose, waves, mode))
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    rows = re.findall(r"^s_or_b64 s\[sgprtdm([AB])Group1\+2:\S+, .*// TailFolding: scale K dim = (\S.*) result", asm, re.M)
    assert rows and all(int(n, 16) == 7 for n in re.findall(r"^s_lshl_b32 s\d+, \S+, (0x\w+) +// TailFolding: \* DU\(128\) K rows", asm, re.M))
    whats = [w for _, w in rows]
    assert whats.count("step") > 0
    if mode != "cluster":
        assert whats.count("split start") == (2 if transpose == "NT" and waves == 1 else 1)
    if mode == "stagger_gsu":
        assert whats.count("stagger start") == (2 if transpose == "NT" else 1)
        # on the wrapIter the rows go back to the split's first k-tile: K bounds them (0xFFFF would cut K > 65535)
        assert re.search(r"^s_cselect_b32 s\d+, s\[sgprSizesSum\+0\], s\d+ +// TailFolding: wrapIter -> full k-tiles only, K dim = K rows",
                         asm, re.M)
        assert "scale K dim = 0xFFFF" not in asm
    mixed = transpose != "NT" and waves > 1
    gated = asm.count("// TailFolding: K dim step only on the waves carrying")
    assert (gated > 0) == mixed
    if mixed:
        # in the loop body (the InitCIterWmma clone holds a prefix of one iteration) every step updates both members
        k_contig = "B" if transpose == "NN" else "A"
        body = asm.split("\nlabel_LoopBeginL:")[1].split("\nlabel_LoopEndL:")[0]
        assert body.count("// TailFolding: no %s step on the waves not carrying it" % k_contig) \
            == 2 * body.count("// TailFolding: K dim step only on the waves carrying") > 0
    if any(re.search(r"\bTailFolding: K dim -= ", l) for l in asm.split("\n")):
        _check_borrow_pairs(asm)
    _assemble(tmp_path, asm)


@pytest.mark.parametrize("fuse", [1, 2, 3])
def test_fold_every_wave_pair(tmp_path, fuse):
    # TDMFuse 1-3 without MX give A and B a set each, both riding every wave: each set's K dim steps by its own
    # increment (and its own WrapU on the wrapIter), with no wave gate.
    extra = [("TDMFuse", fuse), ("ClusterDim", [1, 1]), ("StaggerU", 32), ("StaggerUStride", 256),
             ("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer")]
    asm = _emit_one(tmp_path, _config(extra, mi=(16, 16, 32, 1, 1, 1, 1, 2, 1), wg=(32, 2, 1)), "tf_every_wave_%u.yaml" % fuse)
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    for tc in "AB":
        assert re.search(r"^s_sub_u32 s\[sgprtdm%sGroup1\+1\], .*// TailFolding: K dim -= %s step \(low half\)" % (tc, tc), asm, re.M)
        assert re.search(r"// TailFolding: %s K dim step = \(wrapIter \? WrapU : inc\)" % tc, asm)
    assert "waves not carrying it" not in asm and "waves carrying" not in asm
    _check_borrow_pairs(asm)
    _assemble(tmp_path, asm)


def _single_loop_optnll_config():
    # The OOB kernel MT256x128x32 (bf16 TN, PGR2, PLR1, SIA4) whose fold failed only in the hipblaslt build:
    # K <= DU folds to one unroll iteration, which takes the PGR2 one-tile escape to toPGR1, and an edge
    # tile then enters the ordinary NLL behind the OptNLL dispatch, which has no barrier of its own.
    return _config([("DepthU", 32), ("LdsBlockSizePerPadA", 512), ("VectorWidthA", 8), ("VectorWidthB", 4),
                    ("StoreVectorWidth", 8), ("ClusterDim", [1, 1]), ("ClusterLocalRead", 0), ("LDSTrInst", True),
                    ("LocalReadVectorWidth", -1), ("StaggerU", 32), ("StaggerUStride", 256)],
                   mi=(16, 16, 32, 1, 1, 8, 4, 2, 2), wg=(32, 4, 1))


@pytest.mark.parametrize("no_comment", [False, True], ids=["comments", "disable_asm_comments"])
def test_fold_single_loop_escape_keeps_its_sync(tmp_path, no_comment):
    # The barrier planner keeps the one-tile escape barrier, a scaffold-owned sync. It once matched the
    # barrier's text, and the hipblaslt build passes --disable-asm-comments, under which str() of the
    # barrier has no comment: the planner dropped the barrier and its tensorcnt drain, so the ordinary
    # NLL of an edge tile read LDS before the TDM tile landed (K <= DU with the fold; K in [DU, 2*DU)
    # without it).
    from rocisa import rocIsa
    ri = rocIsa.getInstance()
    opts = ri.getOutputOptions()
    previous = opts.outputNoComment
    opts.outputNoComment = no_comment
    ri.setOutputOptions(opts)
    try:
        # The escape barrier is the writer's, which GIR's fences replace in a kernel GIR owns.
        asm = _emit_one(tmp_path, _single_loop_optnll_config(), "tf_single_loop_%u.yaml" % no_comment,
                        overrides={"StinkyTofuGirFrameOwnFamilies": []})
    finally:
        opts = ri.getOutputOptions()
        opts.outputNoComment = previous
        ri.setOutputOptions(opts)
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    assert "label_OptNLL_End:" in asm, "no ordinary NLL behind an OptNLL dispatch"
    ins = _instructions(asm)
    i = next(n for n, l in enumerate(ins) if l.startswith("s_cbranch_scc0 label_AfterSingleLoopPGRSync"))
    j = next(n for n in range(i, len(ins)) if ins[n].startswith("s_branch label_toPGR1"))
    escape = [l.split("//")[0].strip() for l in ins[i + 1:j]]
    assert "s_wait_tensorcnt 0" in escape and escape[-2:] == ["s_barrier_signal -1", "s_barrier_wait -1"], escape


# ---- MX (F4 / F6 data with E8M0 scales) ----

def _mx_config(dtype="F4", side="AB", extra=(), mi=(16, 16, 128, 1, 1, 2, 2, 2, 2), du=256):
    # MX TN, TDM + SIA4 + PGR2 + PLR1, MT64x64 on 4 waves (scale K-split at DU 256), no cluster (StaggerU code),
    # as Tests/common/gemm/gfx12/mxf4_gfx1250.yaml / mxf6_tdm_gfx1250.yaml.
    pad = 0 if dtype == "F6" else -1
    fork = {"MatrixInstruction": [list(mi)], "DepthU": [du], "TDMInst": [3], "LocalReadVectorWidth": [32], "ScheduleIterAlg": [4],
            "PrefetchGlobalRead": [2], "PrefetchLocalRead": [1], "VectorWidthA": [1], "VectorWidthB": [-1 if dtype == "F4" else 1],
            "GlobalReadVectorWidthA": [32], "GlobalReadVectorWidthB": [32], "LdsBlockSizePerPadA": [pad], "LdsBlockSizePerPadB": [pad],
            "LdsPadA": [pad], "LdsPadB": [pad], "TransposeLDS": [1], "1LDSBuffer": [0], "SourceSwap": [True], "WavefrontSize": [32],
            "UseSgprForGRO": [0], "ForceDisableShadowInit": [True], "ClusterDim": [[1, 1]]}
    fork.update({k: [v] for k, v in extra})
    problem = {"OperationType": "GEMM", "DataType": dtype, "DestDataType": "s", "ComputeDataType": "s", "HighPrecisionAccumulate": True,
               "TransposeA": True, "TransposeB": False, "UseBeta": True, "Batched": True, "SupportUserArgs": True}
    for tc in side:
        problem.update({"MXBlock%s" % tc: 32, "DataTypeMXS%s" % tc: "E8"})
    return {
        "GlobalParameters": {"Architecture": "gfx1250", "PrintLevel": 0},
        "BenchmarkProblems": [[problem, {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": [{k: v} for k, v in fork.items()],
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [512, 512, 1, 1056]}]}],
        }]],
    }


_SCALE_STEP = "// TailFolding: scale K dim = step result"
_SCALE_FIELD = re.compile(r"^s_or_b64 s\[(sgprtdmMXS[AB]Group1\+2):sgprtdmMXS[AB]Group1\+2\+1\], .*// TailFolding: scale K dim = (\S.*) result", re.M)


def _scale_steps(asm):
    # address steps of the scale descriptors: their own increment (lone scale) or the parity-selected one
    return len(re.findall(r"^s_add(_u32|c_u32|_u64) s\[sgprtdmMXS[AB]Group0\+2(\+1)?(:\S+)?\], .*// TDM (increment lo|addr \+= inc)", asm, re.M))


def _check_scc_producers(asm, producer, consumer):
    # the scheduler may interleave other work between an SCC producer and the s_cselect reading it, but no SALU
    # that writes SCC; the first s_cselect after the producer is its reader
    ins = _instructions(asm)
    starts = [i for i, l in enumerate(ins) if producer in l]
    assert starts, producer
    for i in starts:
        j = i + 1
        while not ins[j].startswith("s_cselect"):
            assert not ins[j].startswith("s_") or _SCC_SAFE.match(ins[j]), (ins[i], ins[j])
            j += 1
        assert any(c in ins[j] for c in consumer), (ins[i], ins[j])


_MX_DIM1_AUTO = [("TransposeLDS", -1), ("LdsPadA", -1), ("LdsPadB", -1), ("LdsBlockSizePerPadA", -1), ("LdsBlockSizePerPadB", -1),
                 ("LDSTrInst", True), ("VectorWidthA", -1), ("VectorWidthB", -1), ("GlobalReadVectorWidthA", -1),
                 ("GlobalReadVectorWidthB", -1), ("LocalReadVectorWidth", -1)]


# A block row seats both scales on ONE data tensor, so with a single live scale only the row whose
# tensor owns it keeps a set any grouping names -- 2 ({A,MXSA,MXSB}) for a scale on A, 3 for B.
# The other block row would seat a tensor with the peer's scale and is declined; rows 0 and 1 take
# either side. See Solution.tdmOneSidedBlockFuse.
_MX_DIM1_CELLS = [(side, transpose, fuse)
                  for side, transpose, block in (("A", "TT", 2), ("B", "NN", 3))
                  for fuse in (0, 1, block)]


@pytest.mark.parametrize("side,transpose,fuse", _MX_DIM1_CELLS,
                         ids=["%s-%s-%d" % cell for cell in _MX_DIM1_CELLS])
@pytest.mark.parametrize("dtype", ["F4", "F6", "F8"])
def test_fold_mx_k_in_dim1(tmp_path, dtype, side, transpose, fuse):
    # MX with the scale on the K-contiguous tensor and the other data tensor's K in dim1 (scale A + TT, scale B + NN;
    # a scale on a dim1 data tensor is rejected on gfx1250: its M-major scale read needs VectorWidth >= 4, LDS
    # transpose clamps it to 1). The dim1 data tensor steps its K rows, the scale its K groups -- never from the
    # data increment (tailFoldScaleStepFromInc reads tdmABIncs, which is the rows tensor's on its waves) -- and the
    # StaggerU wrap resets the rows to K.
    extra = _MX_DIM1_AUTO + [("TDMFuse", fuse), ("StaggerU", 32), ("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer")]
    config = _mx_config("F4" if dtype == "F8" else dtype, side, extra=extra)
    problem = config["BenchmarkProblems"][0][0]
    problem.update(TransposeA=transpose[0] == "T", TransposeB=transpose[1] == "T")
    if dtype == "F8":
        problem["DataType"] = "F8"
    asm = _emit_one(tmp_path, config, "tf_mx_dim1_%s_%s_%u.yaml" % (dtype, side, fuse))
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    assert "scale step = data increment" not in asm
    assert re.search(r"// TailFolding: \* DU\(256\) K rows", asm) and re.search(r"// TailFolding: \* DU/MatrixInstK\(2\) scale K groups", asm)
    assert "TailFolding: wrapIter -> full k-tiles only, K dim = K rows" in asm
    assert "TailFolding: wrapIter -> full k-tiles only, scale K dim = 0xFFFF" in asm
    _check_borrow_pairs(asm)
    _assemble(tmp_path, asm)


@pytest.mark.parametrize("side", ["AB", "A", "B"])
@pytest.mark.parametrize("dtype", ["F4", "F6"])
def test_fold_mx(tmp_path, dtype, side):
    # MXFP4 / MXFP6 with scales on A, B or both fold: ceil(K/DU) before the first TDM issue, no tail loop. The data
    # K dim (dim0, bytes) steps by the address increment << 16; each scale set's K dim (dim1, Group1 dwords 2-3,
    # MatrixInstK groups) is updated at every scale address step, StaggerU wrap included, and clamped at zero.
    asm = _emit_one(tmp_path, _mx_config(dtype, side), "tf_mx_%s_%s.yaml" % (dtype, side))
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    assert asm.index(CEIL) < asm.index("tensor_load_to_lds")
    assert re.findall(r"^s_lshl_b64 .*// TailFolding: K dim step = \(wrapIter \? WrapU : inc\) << 16", asm, re.M)
    steps = re.findall(r"^s_or_b64 .*// TailFolding: scale K dim = step result", asm, re.M)
    assert len(steps) == _scale_steps(asm) > 0
    # dim1 of the scale set (MXSB's Group1 is an alias of MXSA's when both scales share the TDMFuse=0 scale set)
    # (one scale set: whichever of MXSA/MXSB owns it, the other name is an alias of its Group1)
    assert {f for f, _ in _SCALE_FIELD.findall(asm)} <= {"sgprtdmMXSAGroup1+2", "sgprtdmMXSBGroup1+2"}
    if len({f for f, _ in _SCALE_FIELD.findall(asm)}) > 1:
        assert re.search(r"^\.set sgprtdmMXSBGroup1, sgprtdmMXSAGroup1", asm, re.M)
    whats = [w for _, w in _SCALE_FIELD.findall(asm)]
    # one stagger start per live scale, one per address step
    assert whats.count("stagger start") == len(side) and whats.count("step") == len(steps)
    # the wrap sets the K dim to 0xffff groups at every (staggered) scale address step
    assert len(re.findall(r"^s_cselect_b32 s\d+, 0xffff, s\d+ +// TailFolding: wrapIter", asm, re.M)) == len(steps)
    assert len(re.findall(r"^s_max_i32 s\d+, s\d+, 0 +// TailFolding: scale K dim >= 0", asm, re.M)) == len(whats)
    _check_borrow_pairs(asm)
    _check_scc_producers(asm, "// TailFolding: GSUC?", ("// TailFolding: k-tiles per step = GSUC ? 1 : GSU",))
    _check_scc_producers(asm, "// Is this the wrapIter?", ("select WrapU or normal inc (lo)", "// TailFolding: wrapIter -> full k-tiles only"))


@pytest.mark.parametrize("dtype,du,unit", [
    ("F4", 256, r"^s_lshl_b64 s\[\d+:\d+\], s\[\d+:\d+\], 0x17 +// TailFolding: split start = start k-tile \* 128, in the K dim field"),
    ("F6", 256, r"^s_mul_i32 s\d+, s\d+, 192 +// TailFolding: start k-tile \* 192, the K dim units per k-tile"),
    ("F4", 128, r"^s_lshl_b64 s\[\d+:\d+\], s\[\d+:\d+\], 0x16 +// TailFolding: split start = start k-tile \* 64, in the K dim field")])
def test_fold_mx_gsu_split_start(tmp_path, dtype, du, unit):
    # GSU (cluster, no StaggerU): each split's data K dim starts S * (DU/2 bytes for F4, DU*3/4 for F6) short, its
    # scale K dim S * DU/MatrixInstK groups short (clamped at zero); the scale step is (GSUC ? 1 : GSU) * DU/MatrixInstK.
    extra = [("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer"), ("ClusterDim", [2, 2])]
    asm = _emit_one(tmp_path, _mx_config(dtype, "AB", extra, du=du), "tf_mx_gsu_%s_%u.yaml" % (dtype, du))
    assert CEIL in asm and "label_TailLoopBeginL" not in asm and "wrapIter" not in asm
    assert len(re.findall(unit, asm, re.M)) == 1                              # A and B: one paired set, one split start
    # the data and scale split starts are applied once after the paired inits, from one GSU offset, and skip on
    # r = K & (DU-1) == 0 (not the scale's DU/MXBlock)
    assert len(re.findall(r"^s_and_b32 s\d+, s\[sgprSizesSum\+0\], %u +// TailFolding: r = K & \(DU-1\)" % (du - 1), asm, re.M)) == 1
    assert len(re.findall(r"^label_TDM_GSUC_TF:", asm, re.M)) == 1
    assert "split start = start k-tile * DU, in the K dim field" not in asm   # the element step of 1+-byte types
    whats = [w for _, w in _SCALE_FIELD.findall(asm)]
    assert whats.count("split start") == 1 and whats.count("step") == _scale_steps(asm) > 0
    g = du // 128
    shift = re.findall(r"^s_lshl_b32 s\d+, s\d+, (0x\w+) +// TailFolding: \* DU/MatrixInstK\((\d+)\) scale K groups", asm, re.M)
    if g > 1:
        assert shift and all(int(sh, 16) == g.bit_length() - 1 and int(n) == g for sh, n in shift)
    else:
        assert not shift
    _check_borrow_pairs(asm)


def test_fold_mx_lone_scale_gl2(tmp_path):
    # A lone scale (MX on A only) rides every wave by its own increment: its K dim is updated at each of its steps.
    # GL2 prefetch: the scale's K index (its perp index) is clamped to the last MatrixInstK group from the split start.
    extra = [("GlobalSplitU", 2), ("GlobalSplitUAlgorithm", "MultipleBuffer"), ("ClusterDim", [2, 2]), ("PrefetchGL2", 2)]
    asm = _emit_one(tmp_path, _mx_config("F4", "A", extra), "tf_mx_lone.yaml")
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    assert "sgprtdmMXSAMXSBIncs" not in asm
    assert _scale_steps(asm) == len(re.findall(r"// TailFolding: scale K dim = step result", asm)) > 0
    assert "// TailFolding: last scale K group = (K-1) / MatrixInstK(128)" in asm
    assert "// TailFolding: split start = start k-tile * DU / MatrixInstK" in asm
    assert re.search(r"^v_cmp_gt_u32 vcc_lo, v\[vgprGL2PrefetchAddrMXSA_0\], s\d+ +// TailFolding: past K\?", asm, re.M)
    # the clamp's SGPRs are not the scale's perp stride (Size * mxUnit), which the address math reads after it
    m = re.search(r"^s_mul_i32 (s\d+), s\[sgprSize[IJ]\], \d+ +// MX perp stride", asm, re.M)
    sec = asm[m.end():asm.index("// perp *= stride", m.end())]
    written = set(re.findall(r"^s_\w+ (s\d+), .*// TailFolding: ", sec, re.M))
    assert written and m.group(1) not in written
    assert re.search(r"^v_mul_hi_u32 v\[vgprGL2PrefetchAddrMXSA_0\+1\], v\[vgprGL2PrefetchAddrMXSA_0\], %s +// perp \*= stride" % m.group(1),
                     asm, re.M)


# With both scales every row seats them; with one, only the block row whose data tensor owns it
# (2 for a scale on A, 3 for B) survives -- the other names no set. See _MX_DIM1_CELLS.
_MIXED_SET_CELLS = [(side, fuse) for side, block in (("AB", None), ("A", 2), ("B", 3))
                    for fuse in (1, 2, 3) if block is None or fuse in (1, block)]


@pytest.mark.parametrize("side,fuse", _MIXED_SET_CELLS,
                         ids=["%s-%d" % cell for cell in _MIXED_SET_CELLS])
def test_fold_mx_mixed_sets(tmp_path, fuse, side):
    # TDMFuse 1-3 seat a scale on a data tensor's descriptor set. Each wave carries one member, so at every address
    # step of such a set the data waves shrink dim0 (dwords 1-2) by their increment and the scale waves dim1
    # (dwords 2-3) by the scale step; each half's step is zero on the other half's waves.
    asm = _emit_one(tmp_path, _mx_config("F4", side, [("TDMFuse", fuse)]), "tf_mx_fuse%u_%s.yaml" % (fuse, side))
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    data_gates = re.findall(r"^s_cselect_b32 s\d+, \S+, \S+ +// TailFolding: no (A|B) step on the waves not carrying it", asm, re.M)
    scale_gates = re.findall(r"^s_cselect_b32 s\d+, \S+, \S+ +// TailFolding: no scale step on the waves carrying (A|B)", asm, re.M)
    steps = re.findall(r"^s_or_b64 .*// TailFolding: scale K dim = step result", asm, re.M)
    assert scale_gates and len(scale_gates) == len(steps) and len(data_gates) == 2 * len(scale_gates)
    # every staggered mixed step lets the wrap reach the scale waves only
    assert asm.count("// TailFolding: the wrap applies on the scale waves only") == len(steps)
    _check_borrow_pairs(asm)


def test_fold_mx_stashed_scale(tmp_path):
    # TDMFuse=2 with both scales on two waves: MXSB is stashed on wave 1 behind MXSA and issues through MXSA's
    # Group1, whose K dim (shared by both scales) MXSA's update shrinks; the stash gets no K dim update of its own.
    asm = _emit_one(tmp_path, _mx_config("F4", "AB", [("TDMFuse", 2)], mi=(16, 16, 128, 1, 1, 2, 4, 2, 1)), "tf_mx_stash.yaml")
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    assert "sgprtdmMXSBGroup0" in asm and "sgprtdmMXSBGroup1" not in asm        # the stash has no Group1 of its own
    fields = re.findall(r"^s_or_b64 s\[(sgprtdm\w+Group1)\+2:\S+, .*// TailFolding: scale K dim = (\S.*) result", asm, re.M)
    # MXSB (stashed) never updates a K dim; MXSA's split / stagger start and the per-step updates of the shared set do
    assert fields and all(f in ("sgprtdmAGroup1", "sgprtdmMXSAGroup1") for f, _ in fields)
    assert sum(1 for _, w in fields if w == "stagger start") == 1


_MX_REG_CASES = {
    "f4_ab_stagger": lambda: _mx_config("F4", "AB", [("GlobalSplitU", 3), ("GlobalSplitUAlgorithm", "MultipleBuffer")]),
    "f4_ab_gsu_cluster_gl2": lambda: _mx_config("F4", "AB", [("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer"),
                                                             ("ClusterDim", [2, 2]), ("PrefetchGL2", 2)]),
    "f4_a": lambda: _mx_config("F4", "A"),
    "f6_ab_pgr1": lambda: _mx_config("F6", "AB", [("PrefetchGlobalRead", 1)]),
    "f4_b_du128": lambda: _mx_config("F4", "B", du=128),
    "f4_ab_fuse2_stagger": lambda: _mx_config("F4", "AB", [("TDMFuse", 2), ("GlobalSplitU", 3), ("GlobalSplitUAlgorithm", "MultipleBuffer")]),
    "f4_a_fuse1": lambda: _mx_config("F4", "A", [("TDMFuse", 1)]),
}


@pytest.mark.parametrize("case", list(_MX_REG_CASES))
def test_fold_mx_registers_not_above_tail_loop_kernel(tmp_path, monkeypatch, case):
    # The scale K dim updates use short-lived temporaries only: the SGPR and VGPR peaks of a folding MX kernel are
    # not above those of the same kernel with the tail loop.
    config = _MX_REG_CASES[case]()
    fold = _emit_one(tmp_path, config, "tf_mx_reg_fold.yaml")
    assert CEIL in fold and "label_TailLoopBeginL" not in fold
    import sys
    import tensilelite.SolutionStructs.Solution  # noqa: F401
    solution = sys.modules["tensilelite.SolutionStructs.Solution"]
    monkeypatch.setattr(solution, "tailFoldable", lambda state: False)   # tail loop -> develop code
    dev = _emit_one(tmp_path, config, "tf_mx_reg_dev.yaml")
    assert CEIL not in dev and "label_TailLoopBeginL" in dev
    assert _next_free_sgpr(fold) <= _next_free_sgpr(dev)
    assert _next_free_vgpr(fold) <= _next_free_vgpr(dev)


def _simulate_scale(K, DU, MIK, G, gsuc, stagger, nc):
    """Scale K dim model for every K-split wave c (it reads DU/MIK/nc groups starting c*DU/nc elements into each k-tile):
    init ceil((K - c*DU/nc)/MIK) clamped at 0, minus the split start (r != 0) and the stagger start, then at every issue
    minus one step, clamped at 0; the wrap sets it to 0xFFFF. Returns the covered K groups."""
    r = K % DU
    g = DU // MIK
    per = g // nc
    covered = set()
    for idx, (start, count) in enumerate(_split_model(K, DU, G, gsuc)):
        tile_step = 1 if (gsuc or G == 1) else G
        s = stagger % count if count else 0
        for c in range(nc):
            off = c * DU // nc
            kd = max(-(-(K - off) // MIK), 0)
            if r:
                kd = max(kd - start * g, 0)
            kd = max(kd - s * tile_step * g, 0)
            for j in range(count):
                pos = (s + j) % count
                t = start + pos * tile_step
                valid = max(-(-(K - t * DU - off) // MIK), 0)
                if pos >= s:                                       # before the wrap
                    if r:
                        assert kd == valid, (K, DU, G, gsuc, stagger, nc, idx, c, j)
                    else:
                        assert kd >= min(valid, per)
                else:                                              # after the wrap: full k-tiles only
                    assert valid >= per and kd >= per
                base = (t * DU + off) // MIK
                covered |= set(range(base, base + min(kd, per)))
                kd = 0xFFFF if (pos == count - 1) else max(kd - tile_step * g, 0)
    return covered


@pytest.mark.parametrize("nc", [1, 2])
@pytest.mark.parametrize("DU", [128, 256, 512])
@pytest.mark.parametrize("G", [1, 2, 3])
@pytest.mark.parametrize("gsuc", [0, 1], ids=["gsuc0", "gsuc1"])
def test_fold_mx_scale_k_dim_model(DU, G, gsuc, nc):
    # every scale K group 0..ceil(K/MIK)-1 is loaded exactly where the tail loop would load it, and none past it
    MIK = 128
    if DU // MIK < nc:
        pytest.skip("M-split: one K group per k-tile")
    for K in list(range(32, 5 * DU + 33, 32)) + [131104]:
        for stagger in (0, 1, 2, 5):
            covered = _simulate_scale(K, DU, MIK, G, gsuc, stagger, nc)
            assert covered == set(range(-(-K // MIK))), (K, DU, G, gsuc, stagger, nc)


@pytest.mark.parametrize("dtype", ["F4", "F6"])
def test_fold_subbyte_no_mx(tmp_path, dtype):
    # Non-MX F4 / F6 fold through the same byte K dim as their MX kind: a step of DU/2 or DU*3/4 bytes is the
    # address increment << 16, and the GSU split start is in bytes (F4 << 16 + log2(DU/2), F6 * DU*3/4).
    extra = [("GlobalSplitU", -1), ("GlobalSplitUAlgorithm", "MultipleBuffer"), ("ClusterDim", [2, 2])]
    asm = _emit_one(tmp_path, _mx_config(dtype, "", extra), "tf_nomx_%s.yaml" % dtype)
    assert CEIL in asm and "label_TailLoopBeginL" not in asm and "scale K dim" not in asm
    lo = re.findall(r"^s_lshl_b32 s\d+, s\[sgprtdmABIncs\], 0x10 +// TailFolding: K dim step = address increment << 16 \(low half\)", asm, re.M)
    assert len(lo) == _steps(asm) > 0
    unit = r"0x17 +// TailFolding: split start = start k-tile \* 128" if dtype == "F4" else r"192 +// TailFolding: start k-tile \* 192"
    assert len(re.findall(unit, asm)) == 1                                    # A and B share one descriptor set: one split start
    _check_borrow_pairs(asm)


@pytest.mark.parametrize("dtype,lite", [("F4", True), ("F6", False)])
def test_fold_mx_scale_step_from_data_increment(tmp_path, dtype, lite):
    # TDMFuse=0 with one power-of-2 bpe: a scale step is the wave's data increment >> log2(MatrixInstK * bpe)
    # (F4: 128 * 0.5 = 64 -> >> 6), one SALU without the per-step GSU decode; F6 (bpe 0.75) keeps the decode.
    asm = _emit_one(tmp_path, _mx_config(dtype, "AB"), "tf_mx_lite_%s.yaml" % dtype)
    lites = re.findall(r"^s_lshr_b32 s\d+, s\[sgprtdmABIncs\], (0x\w+) +// TailFolding: scale step = data increment", asm, re.M)
    steps = re.findall(r"// TailFolding: scale K dim = step result", asm)
    if lite:
        assert lites and set(lites) == {"0x6"} and len(lites) == len(steps)
        assert "TailFolding: k-tiles per step = GSUC ? 1 : GSU" not in asm.split("label_LoopBeginL:")[1]
    else:
        assert not lites and "TailFolding: k-tiles per step = GSUC ? 1 : GSU" in asm


def _nll_ds_config(plr, tf):
    # MT80x192 bf16 TN + bias + ScaleAlphaVec (15 WMMAs and 16 ds_loads per 32-deep k-step, PGR2). PLR1 takes
    # DepthU 64: with one k-step per tile (DepthU 32) the local-read prefetch has nothing to prefetch and the
    # kernel is PLR0. TF0 asserts K % DepthU == 0, so nothing is folded.
    config = _mt32x128x32_bias_sav_config()
    over = {"MatrixInstruction": [16, 16, 32, 1, 1, 5, 3, 1, 4], "VectorWidthA": 1, "VectorWidthB": 1, "StoreVectorWidth": 1,
            "PrefetchLocalRead": plr, "DepthU": 64 if plr else 32}
    if not tf:
        over["AssertSummationElementMultiple"] = over["DepthU"]
    fork = config["BenchmarkProblems"][0][1]["ForkParameters"]
    fork[:] = [p for p in fork if next(iter(p)) not in over] + [{k: [v]} for k, v in over.items()]
    return config


def _wmmas_between_ds_loads(lines):
    """WMMAs issued between a section's first and last ds_load."""
    ds = [i for i, line in enumerate(lines) if line.startswith("ds_load")]
    return sum(line.startswith("v_wmma") for line in lines[ds[0]:ds[-1]])


@pytest.mark.parametrize("tf", [0, 1], ids=["tf0", "tf1"])
@pytest.mark.parametrize("plr", [0, 1], ids=["plr0", "plr1"])
def test_nll_issues_ds_loads_before_first_wmma_wait(tmp_path, plr, tf):
    # The no-load loop runs once and every ds_load feeds its own WMMAs. StinkyTofu's DsSpread paced them over the
    # WMMAs in batches of DsBatchWmmas (4), which exposes an s_wait_dscnt 0 per batch (80x3616x16 b23009,
    # MT80x192x32, runs only the NLL: +58k wait cycles). The NLL issues them as soon as a credit is free instead:
    # all before its first WMMA with PLR0, as the NGLL of a PLR0 kernel, which consumes its own loads too. A kernel
    # with local-read prefetch (PLR1) is left alone: its NGLL prefetches the NLL's data and both keep the spread.
    asm = _emit_one(tmp_path, _nll_ds_config(plr, tf), "nll_ds_plr%u_tf%u.yaml" % (plr, tf))
    assert (CEIL in asm) == bool(tf)
    lines = [line.split("//")[0].strip() for line in asm.split("\n")]
    def section(begin, end):
        b = lines.index(begin)
        return lines[b:lines.index(end, b)]
    ngll = section("label_LoopEndL:", "label_toPGR1:")
    for nll in (section("label_toPGR1:", "label_toPGR1end_OptNLL:"), section("label_OptNLL_End:", "label_toPGR1end_OrdNLL:")):
        assert sum(line.startswith("ds_load") for line in nll) == 16
        if plr:
            assert _wmmas_between_ds_loads(nll) >= 4, nll
        else:
            first_wait = next(i for i, line in enumerate(nll) if line.startswith("s_wait_dscnt"))
            assert not any(line.startswith("ds_load") for line in nll[first_wait:]), nll
    if plr:
        assert _wmmas_between_ds_loads(ngll) >= 4, ngll
    else:
        assert _wmmas_between_ds_loads(ngll) == 0, ngll


@pytest.mark.parametrize("plr", [0, 1], ids=["plr0", "plr1"])
def test_plr0_unroll_loop_does_not_spread_ds_loads(tmp_path, plr):
    # Without local-read prefetch (PLR0, DepthU 32) a trip of the unroll loop reads the k-tile it multiplies, so DsSpread
    # pacing its ds_loads only delays the WMMAs that wait for them: the loop is not paced, as the NLL. Here (16 ds_loads,
    # 15 WMMAs) DsSpread made the first WMMA wait for every load (s_wait_dscnt 0) and kept the barrier and the next
    # k-tile's tensor_load behind the last WMMA. PLR1 (DepthU 64) prefetches the next k-step's reads under the WMMAs and
    # keeps the spread.
    asm = _emit_one(tmp_path, _nll_ds_config(plr, 0), "loop_ds_plr%u.yaml" % plr)
    lines = [line.split("//")[0].strip() for line in asm.split("\n")]
    b = lines.index("label_LoopBeginL:")
    loop = lines[b:lines.index("label_LoopEndL:", b)]
    assert sum(line.startswith("ds_load") for line in loop) == 16 * (2 if plr else 1)
    if plr:
        assert _wmmas_between_ds_loads(loop) >= 4, loop
        return
    assert _wmmas_between_ds_loads(loop) == 0, loop
    first_wait = next(line for line in loop if line.startswith("s_wait_dscnt"))
    assert first_wait != "s_wait_dscnt 0", loop
    wmma = [i for i, line in enumerate(loop) if line.startswith("v_wmma")]
    tdm = [i for i, line in enumerate(loop) if line.startswith("tensor_load_to_lds")]
    assert tdm and max(tdm) < wmma[-1], loop
