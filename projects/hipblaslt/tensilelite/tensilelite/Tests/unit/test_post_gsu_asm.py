# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The assembly PostGSU kernels (KernelWriterConversionAsm) assemble for every
variant the HIP writer emits for their problem types (plain and with the fused
bias / ScaleAlphaVec / activation epilogue), keep its kernel argument sizes, and
are only used for the problem types they cover. With preloaded kernel arguments,
every argument is read from the SGPR the hardware puts it in, and only the
pointer-array batch offsets and the workgroup size are ever loaded."""

import re
import subprocess

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.KernelWriterConversionAsm import (
    ASM_GLOBAL_SPLIT_U_PGR, PostGSUAsmSpec, PostGSUAsmWriter, globalSplitUPGR,
    supportsBiasDataType, supportsProblemType,
)
from tensilelite.SolutionStructs.Problem import ProblemType

GFX1250 = (12, 5, 0)

_PLAIN = {"OperationType": "GEMM", "DataType": "F8", "DestDataType": "B", "ComputeDataType": "S",
          "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
          "UseBeta": True, "Batched": True}
# The ZeroGPUDay epilogue: bias of index 0, ScaleAlphaVec, hipblaslt_all activation in f32.
_FUSED = dict(_PLAIN, DataType="B", UseBias=1, UseScaleAlphaVec=1, Activation=True,
              ActivationType="hipblaslt_all", ActivationComputeDataType="S")

# epilogue -> (name part, PostGSUAsmSpec arguments, non-GG kernarg size)
_EPILOGUES = {
    "biasOnly": ("BiasS_", dict(biasDataType=DataType("S")), 112),
    "biasSav": ("BiasS_ScaleAlphaVec_", dict(biasDataType=DataType("S"), scaleAlphaVec=True), 120),
    "plain": ("", {}, 96),
    "biasS": ("BiasS_HAS_ScaleAlphaVec_",
              dict(biasDataType=DataType("S"), scaleAlphaVec=True, activation="hipblaslt_all"), 128),
    "biasB": ("BiasB_HAS_ScaleAlphaVec_",
              dict(biasDataType=DataType("B"), scaleAlphaVec=True, activation="hipblaslt_all"), 128),
}


def _argOffsets(src):
    """Kernel argument name -> byte offset, from the code object metadata."""
    return {m.group(1): int(m.group(2)) for m in
            re.finditer(r"- \.name:\s+(\w+)\n\s+\.size:\s+\d+\n\s+\.offset:\s+(\d+)", src)}


def _sgprs(src):
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^\.set sgpr(\w+), (\d+)$", src, re.M)}


def _checkArgumentRegisters(src, groupedGemm, explicit, kernargSize):
    """Every argument is read from the SGPRs its metadata offset says: s[2 + offset / 4]
    with preloaded arguments, else the block they are loaded to; the kernel loads
    only what the hardware does not preload."""
    offsets, sgprs = _argOffsets(src), _sgprs(src)
    explicitArgs = {n: o for n, o in offsets.items() if o < explicit}
    preload = re.search(r"\.amdhsa_user_sgpr_kernarg_preload_length (\d+)", src)
    body = src.split(".end_amdhsa_kernel")[1]
    loads = [int(m.group(1)) for m in
             re.finditer(r"s_load_\w+ s\[[^\]]+\], s\[sgprKernArgAddress:sgprKernArgAddress\+1\], (\d+)", body)]
    if preload:
        n = int(preload.group(1))
        assert n == min(30, kernargSize // 4)
        assert re.search(r"\.amdhsa_user_sgpr_count %u\n" % (n + 2), src)
        for name, offset in explicitArgs.items():
            assert sgprs[name] == 2 + offset // 4, name
            if offset >= 4 * n:
                assert name in ("BatchOffsetD", "BatchOffsetC"), name
        assert all(o >= 4 * n for o in loads), loads
        wgDword = (kernargSize - 4) // 4
        if wgDword >= n:
            # Past the preloaded arguments: from batch_mode [31:16], or loaded if not packed.
            assert "s_lshr_b32 s[sgprWGSize], s[sgprBatchMode], 16" in body
            assert kernargSize - 4 in loads
        else:
            assert "s_and_b32 s[sgprWGSize], s%u, 0xffff" % (2 + wgDword) in body
    else:
        first = min(explicitArgs, key=explicitArgs.get)
        for name, offset in explicitArgs.items():
            assert sgprs[name] - sgprs[first] == offset // 4, name
    if not groupedGemm:
        # The batch mode is masked before its use: [31:16] may hold the workgroup size.
        mask = body.index("s_and_b32 s[sgprBatchMode], s[sgprBatchMode], 0xffff")
        assert mask < body.index("s_cmp_eq_u32 s[sgprBatchMode], 0")


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("epilogue", list(_EPILOGUES))
@pytest.mark.parametrize("groupedGemm", [False, True])
@pytest.mark.parametrize("vw", [1, 2, 4])
@pytest.mark.parametrize("gsu", [2, 4, 8, 16, 32, 64])
def test_variant_assembles(gfx1250_iim, cxx_compiler, tmp_path, gsu, vw, groupedGemm, epilogue, preload):
    namePart, epilogueArgs, kernargSize = _EPILOGUES[epilogue]
    name = "Cijk_SB_%s%sPostGSU%u_VW%u" % ("GG_" if groupedGemm else "", namePart, gsu, vw)
    # PostGSU16 and the largest, PostGSU64, reload; the others load one batch.
    reloads = gsu in (16, ASM_GLOBAL_SPLIT_U_PGR)
    spec = PostGSUAsmSpec(kernelName=name, isa=GFX1250, vw=vw, gsu=gsu, unrollOnly=not reloads,
                          groupedGemm=groupedGemm, destDataType=DataType("B"), preloadKernArgs=preload,
                          **epilogueArgs)
    src = PostGSUAsmWriter(spec).generate()

    assert ".amdhsa_kernel %s\n" % name in src
    # The HIP kernels' explicit arguments: the packed struct plus batch_mode,
    # additionalPaddingPerBatch, batchOffsetD, batchOffsetC; or wiTablePtr,
    # deviceUserArgsPtr, argsPtr, gemm_count. Then hidden_group_size_x where the
    # HIP kernels have it: 12 bytes into the hidden arguments.
    explicit = 32 if groupedGemm else kernargSize
    size = int(re.search(r"\.kernarg_segment_size:\s+(\d+)", src).group(1))
    assert size == explicit + 16
    hidden = re.search(r"\.offset:\s+(\d+)\n\s+\.size:\s+2\n\s+\.value_kind:\s+hidden_group_size_x", src)
    assert hidden and int(hidden.group(1)) == explicit + 12
    assert ("label_GSULoop" in src) == reloads
    _checkArgumentRegisters(src, groupedGemm, explicit, size)

    path = tmp_path / (name + ".s")
    path.write_text(src)
    subprocess.run([str(cxx_compiler), "-x", "assembler", "-target", "amdgcn-amd-amdhsa",
                    "-mcpu=gfx1250", "-c", str(path), "-o", str(tmp_path / (name + ".o"))],
                   check=True, capture_output=True)


def test_supported_problem_types(gp_gfx1250):
    for supported in (_PLAIN, dict(_PLAIN, GroupedGemm=True), _FUSED, dict(_FUSED, GroupedGemm=True),
                      dict(_FUSED, ActivationType="none", Activation=False), dict(_FUSED, UseBias=0)):
        assert supportsProblemType(ProblemType(dict(supported), False)), supported
    for extra in ({"UseScaleAB": "Scalar"}, {"UseScaleCD": True}, {"DestDataType": "H"},
                  {"DataType": "I8", "DestDataType": "I8", "ComputeDataType": "I"}):
        assert not supportsProblemType(ProblemType(dict(_PLAIN, **extra), False)), extra
    assert not supportsProblemType(ProblemType(dict(_FUSED, UseBias=2), False))


def test_supported_bias_data_types():
    assert supportsBiasDataType(DataType("S")) and supportsBiasDataType(DataType("B"))
    assert not supportsBiasDataType(DataType("H"))


def test_global_split_u_pgr(gp_gfx1250, monkeypatch):
    """PostGSU32/64 exist, and the host names them, only where every PostGSU kernel of
    the problem type is assembly."""
    from tensilelite.Common.GlobalParameters import globalParameters
    fused, plain = ProblemType(dict(_FUSED), False), ProblemType(dict(_PLAIN), False)
    halfBias = ProblemType(dict(_FUSED, BiasDataTypeList=["s", "h"]), False)
    monkeypatch.setitem(globalParameters, "PostGSUKernelLanguage", "Assembly")
    assert globalSplitUPGR(fused, GFX1250) == ASM_GLOBAL_SPLIT_U_PGR
    assert globalSplitUPGR(plain, GFX1250) == ASM_GLOBAL_SPLIT_U_PGR
    assert globalSplitUPGR(halfBias, GFX1250) == 16
    assert globalSplitUPGR(fused, (9, 5, 0)) == 16
    monkeypatch.setitem(globalParameters, "PostGSUKernelLanguage", "Source")
    assert globalSplitUPGR(fused, GFX1250) == 16
