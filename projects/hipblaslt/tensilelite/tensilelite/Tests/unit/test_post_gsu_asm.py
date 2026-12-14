# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The assembly PostGSU kernels (KernelWriterConversionAsm) assemble for every
variant the HIP writer emits for their problem types (plain and with the fused
bias / ScaleAlphaVec / activation epilogue), keep its kernel argument sizes, and
are only used for the problem types they cover."""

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
    "plain": ("", {}, 96),
    "biasS": ("BiasS_HAS_ScaleAlphaVec_",
              dict(biasDataType=DataType("S"), scaleAlphaVec=True, activation="hipblaslt_all"), 128),
    "biasB": ("BiasB_HAS_ScaleAlphaVec_",
              dict(biasDataType=DataType("B"), scaleAlphaVec=True, activation="hipblaslt_all"), 128),
}


@pytest.mark.parametrize("epilogue", list(_EPILOGUES))
@pytest.mark.parametrize("groupedGemm", [False, True])
@pytest.mark.parametrize("vw", [1, 2, 4])
@pytest.mark.parametrize("gsu", [2, 4, 8, 16, 32, 64])
def test_variant_assembles(gfx1250_iim, cxx_compiler, tmp_path, gsu, vw, groupedGemm, epilogue):
    namePart, epilogueArgs, kernargSize = _EPILOGUES[epilogue]
    name = "Cijk_SB_%s%sPostGSU%u_VW%u" % ("GG_" if groupedGemm else "", namePart, gsu, vw)
    # PostGSU16 and the largest, PostGSU64, reload; the others load one batch.
    reloads = gsu in (16, ASM_GLOBAL_SPLIT_U_PGR)
    spec = PostGSUAsmSpec(kernelName=name, isa=GFX1250, vw=vw, gsu=gsu, unrollOnly=not reloads,
                          groupedGemm=groupedGemm, destDataType=DataType("B"), **epilogueArgs)
    src = PostGSUAsmWriter(spec).generate()

    assert ".amdhsa_kernel %s\n" % name in src
    # The gfx12.5 kernel entry: a defined SADDR, a first VALU, a first VMEM outside a clause.
    entry = [line.split("//")[0].strip() for line in src.split("\n%s:\n" % name)[1].splitlines()]
    entry = [line for line in entry if line and not line.startswith(".")][:3]
    base = re.fullmatch(r"s_mov_b64 (s\[[^\]]+\]), 0", entry[0])
    assert base and entry[1] == "v_nop", entry
    assert entry[2].startswith("global_prefetch_b8 v0, %s " % base.group(1)), entry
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
