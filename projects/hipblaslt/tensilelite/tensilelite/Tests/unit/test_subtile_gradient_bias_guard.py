# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# ISA-level regression for the gradient bias output (Gradient, UseBias,
# BiasSrc D) of UseSubtileImpl kernels.
#
# The kernel stores one compute-type value per element of D into the bias
# workspace, which a helper kernel then sums along N.  The workspace is
# addressed with SizeI as its column stride, so a row past SizeI aliases the
# first rows of the next column and a column past SizeJ lies behind the
# workspace.  In the subtile NonEdge store path a workgroup whose macrotile is
# cut by the problem skips or exec-masks the D store of each block; the bias
# store of that block needs the same, or it overwrites valid bias terms.
#
# The scan below walks the NonEdge store sections and requires every bias store
# to sit behind an N and an M skip branch of its own and under an exec mask.
#
# It needs the gfx950 assembly toolchain (amdclang++); it skips otherwise.
################################################################################

import re
import shutil

import pytest

_NONEDGE_BEGIN = re.compile(r"^label_GW_\w+_NonEdge:")
_NONEDGE_END = re.compile(r"^label_GW_\w+_NonEdgeEnd:")
_SKIP_BIAS = re.compile(r"^s_cbranch_scc0 (label_subtile_skip_bias_\w+)")
_LABEL = re.compile(r"^(label_\w+):")

# name: (problem type overrides, MatrixInstruction, DepthU, extra parameters)
_GRADIENT = {"Gradient": True, "UseBias": 1, "BiasSrc": "D", "ActivationFuncCall": True}
_CONFIGS = {
    "mxfp8-f32":  (dict(_GRADIENT, DestDataType="s"), [16, 16, 128, 1, 1, 4, 4, 2, 2], 256, {}),
    "mxfp8-bf16": (dict(_GRADIENT, DestDataType="b"), [16, 16, 128, 1, 1, 4, 4, 2, 2], 256, {}),
    "mxfp8-f32-1wave": (dict(_GRADIENT, DestDataType="s"), [16, 16, 128, 1, 1, 2, 2, 1, 1], 256, {}),
    "fp8-f32":    (dict(_GRADIENT, DestDataType="s", MXBlockA=0, MXBlockB=0),
                   [16, 16, 128, 1, 1, 4, 4, 2, 2], 256, {}),
    "mxfp8-f32-streamk": (dict(_GRADIENT, DestDataType="s"), [16, 16, 128, 1, 1, 4, 4, 2, 2], 256,
                          {"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid"}),
}


def _emit(ptOver, mi, depthU, extra, validOnly=False):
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

    pt = {"OperationType": "GEMM", "DataType": "F8", "DestDataType": "s",
          "ComputeDataType": "s", "HighPrecisionAccumulate": True,
          "TransposeA": True, "TransposeB": False, "UseBeta": True,
          "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32}
    pt.update(ptOver)
    params = {"ProblemType": pt, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": depthU,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "DirectToLds": 1, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": True, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 4}
    params.update(extra)
    params.update(matrixInstructionToMIParameters(
        mi, isa, 64, pt, params["WorkGroup"], iim))
    sol = Solution(params, False, True, False, asm, iim)
    if validOnly:
        return sol.get("Valid")
    assert sol.get("Valid"), "subtile solution did not validate"

    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions, processKernelSource)
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Common.Types import DebugConfig
    import rocisa

    kwa = KernelWriterAssembly(asm, DebugConfig())
    for kernel in generateKernelObjectsFromSolutions([sol]):
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kernel["BaseName"] = "subtile_gradient_bias_probe"
        try:
            kernel.duplicate = False
        except Exception:
            pass
        res = processKernelSource(
            kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
        assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
        src = res.src
        if isinstance(src, (bytes, bytearray)):
            src = src.decode(errors="replace")
        return src
    pytest.skip("no kernel object generated")


def _scan(src):
    """Return (bias stores in NonEdge sections, [(line, reason)] of unguarded ones).

    A bias store is guarded when, since the last label, the straight-line code in
    front of it tests SubtileNGuard and SubtileMGuard, each followed by a branch to
    one subtile_skip_bias label that is placed behind the store, and the last write
    of exec in front of it is a mask (not -1).
    """
    lines = src.splitlines()
    stores, bad = 0, []
    inNonEdge = False
    tested, targets, masked = set(), set(), False
    lastCmp = None
    for n, line in enumerate(lines, 1):
        code = line.split("//")[0].strip()
        if not code:
            continue
        if _NONEDGE_END.match(code):
            inNonEdge = False
            continue
        if _NONEDGE_BEGIN.match(code):
            inNonEdge = True
            tested, targets, masked, lastCmp = set(), set(), False, None
            continue
        if not inNonEdge:
            continue
        if _LABEL.match(code):
            # A label is a join point: nothing proved in front of it holds behind it.
            # The labels inside the exec-mask computation are joined only from that
            # computation, which starts behind the skip branches.
            if not code.startswith("label_align8_"):
                tested, targets, lastCmp = set(), set(), None
            continue
        if code.startswith("s_cmpk_gt_u32 s[sgprSubtileNGuard]"):
            lastCmp = "N"
        elif code.startswith("s_cmpk_gt_u32 s[sgprSubtileMGuard]"):
            lastCmp = "M"
        elif _SKIP_BIAS.match(code):
            if lastCmp:
                tested.add(lastCmp)
            targets.add(_SKIP_BIAS.match(code)[1])
            lastCmp = None
        elif code.startswith("s_mov_b64 exec,") or code.startswith("s_mov_b32 exec,"):
            masked = not code.endswith("-1")
        elif code.startswith("buffer_store") and "store Bias" in line:
            stores += 1
            reasons = []
            if tested != {"N", "M"}:
                reasons.append("no N and M skip branch (has %s)" % sorted(tested))
            if not masked:
                reasons.append("exec is not masked")
            if len(targets) != 1:
                reasons.append("skip branches go to %d labels" % len(targets))
            else:
                label = next(iter(targets)) + ":"
                behind = [l.split("//")[0].strip() for l in lines[n:n + 4]]
                if not any(b.startswith(label) for b in behind):
                    reasons.append("skip label is not right behind the store")
            if reasons:
                bad.append((n, "; ".join(reasons)))
            tested, targets = set(), set()
        else:
            if not code.startswith(("s_", "label_")):
                lastCmp = None
    return stores, bad


@pytest.mark.parametrize("name", sorted(_CONFIGS))
def test_nonedge_bias_store_is_guarded_and_masked(name):
    src = _emit(*_CONFIGS[name])
    stores, bad = _scan(src)
    assert stores, "no bias store in a subtile NonEdge section: the scan no longer matches the kernel"
    assert not bad, "%d of %d NonEdge bias stores unguarded, first at line %d: %s" % (
        len(bad), stores, bad[0][0], bad[0][1])


def test_bias_row_advance_is_outside_of_the_skip():
    """SrdBias advances relatively, so the advance must run even when the store is skipped."""
    src = _emit(*_CONFIGS["mxfp8-f32"])
    lines = [l.split("//")[0].strip() for l in src.splitlines()]
    advances = [i for i, l in enumerate(lines) if l.startswith("s_add_u32 s[sgprSrdBias+0], s[sgprSrdBias+0]")]
    assert advances
    for i in advances:
        # Walk back to the previous label: no bias skip branch may sit in between.
        j = i
        while j > 0 and not _LABEL.match(lines[j]):
            assert not _SKIP_BIAS.match(lines[j]), "SrdBias advance at line %d is behind a bias skip branch" % (i + 1)
            j -= 1


def test_kernel_without_gradient_bias_is_untouched():
    src = _emit({"DestDataType": "s", "UseBias": 1, "ActivationFuncCall": True},
                [16, 16, 128, 1, 1, 4, 4, 2, 2], 256, {})
    assert "subtile_skip_bias" not in src
    assert "store Bias" not in src


@pytest.mark.parametrize("src,valid", [("A", False), ("B", False), ("D", True)])
def test_gradient_bias_from_a_or_b_is_refused(src, valid):
    """The subtile loops have no sum of A or B: such a solution must not validate.

    It used to validate and fail in generation (KeyError in SumUnroll.storeSumLDS).
    """
    pt = dict(_GRADIENT, DestDataType="s", BiasSrc=src)
    assert bool(_emit(pt, [16, 16, 128, 1, 1, 4, 4, 2, 2], 256, {}, validOnly=True)) == valid
