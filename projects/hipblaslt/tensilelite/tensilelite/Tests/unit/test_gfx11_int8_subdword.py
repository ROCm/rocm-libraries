# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx11 (WMMA_V1, no ECC-half) 8-bit GEMM kernels whose A/B are read with a dimension other than K contiguous (NT):

- sub-dword global reads (GlobalReadVectorWidth 1 or 2 for int8) must stage every load in its own register, as on
  gfx12: before, the 4 byte loads of a dword shared one register and 3 of every 4 bytes were lost (wrong results);
- the pack buffer that rebuilds int8 WMMA operands from M/N-major LDS needs one region per block on gfx11 (bytes 1 and 3
  share one temp), not 4/bpe - 1 = 3: the 128x128x16 4-wave int8 NT tile overflowed 256 VGPRs (277) before;
- 16-bit operands need no pack region at all on gfx11 (both halves load straight into the operand register): the
  128x128x16 4-wave f16/bf16 NT tile overflowed 256 VGPRs (289) before;
- with VectorWidthA > 1 (wide C stores) the operands are still read one tile row per load: a wider read put
  VectorWidth tile rows of one K into an operand register, which the WMMA took as K values (wrong results).

CPU-only: the kernels are emitted, not run.
"""
import re
from copy import deepcopy

import pytest

from toolchain_test_helpers import shared_isa_info_map_or_skip

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def gfx1151_iim():
    return shared_isa_info_map_or_skip("gfx1151")


@pytest.fixture(scope="module")
def gp_gfx1151(gfx1151_iim):
    """globalParameters, validParameters and defaultSolution for gfx1151, restored afterwards."""
    from tensilelite.Common.GlobalParameters import assignGlobalParameters, defaultSolution, globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(params, deepcopy(dict(params))) for params in (globalParameters, validParameters, defaultSolution)]
    assignGlobalParameters({}, gfx1151_iim)
    yield
    for params, snapshot in saved:
        params.clear()
        params.update(snapshot)


def _int8NTParams(iim, waveTile, waveGroup, workGroup, depthU, grvw, **extra):
    """An int8-in, int32-out NT GEMM kernel for gfx1151 (16x16x16 WMMA, M/N-major LDS)."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa = gfxToIsa("gfx1151")
    mi = [16, 16, 16, 1, 1, waveTile[0], waveTile[1], waveGroup[0], waveGroup[1]]
    problemType = {
        "OperationType": "GEMM", "DataType": "I8", "DestDataType": "I", "ComputeDataType": "I",
        "HighPrecisionAccumulate": True, "TransposeA": False, "TransposeB": True, "UseBeta": True, "Batched": True,
    }
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": workGroup, "WavefrontSize": 32,
        "DepthU": depthU, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1, "TransposeLDS": 0, "LdsPadA": 8,
        "LdsPadB": 8, "1LDSBuffer": 1, "VectorWidthA": 1, "VectorWidthB": 1, "GlobalReadVectorWidthA": grvw[0],
        "GlobalReadVectorWidthB": grvw[1], "LocalReadVectorWidth": -1, "ClusterLocalRead": 0, "SourceSwap": True,
        "WorkGroupMapping": 1,
    }
    params.update(extra)
    params.update(matrixInstructionToMIParameters(mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], iim))
    return params


def _mainLoop(asm):
    return asm[asm.index("label_LoopBeginL:"):asm.index("label_LoopEndL:")]


@pytest.mark.parametrize("grvw", [(1, 1), (1, 4), (4, 1), (2, 2)], ids=lambda g: "grvw%d_%d" % g)
def test_gfx11_int8_subdword_global_reads_use_distinct_registers(gp_gfx1151, gfx1151_iim, assembler, capsys, grvw):
    """Every sub-dword global load in the main loop writes its own register: none overwrites one whose data the
    matching LDS store has not consumed yet (the gfx12 one-register-per-load staging, now also on gfx11)."""
    from emit_test_helpers import emit_asm

    sol, asm = emit_asm(gfx1151_iim, assembler, _int8NTParams(gfx1151_iim, [1, 1], [2, 1], [32, 2, 1], 16, grvw))
    assert sol.get("Valid"), capsys.readouterr().out
    loop = _mainLoop(asm)
    dests = re.findall(r"buffer_load_(?:d16_(?:hi_)?u8|d16_(?:hi_)?b16|u8|u16)\s+([^,]+),", loop)
    assert dests, "no sub-dword global loads in the main loop"
    assert len(set(dests)) == len(dests), f"sub-dword loads share destination registers: {dests}"


def test_gfx11_int8_nt_128x128_tile_fits_vgprs(gp_gfx1151, gfx1151_iim, assembler, capsys):
    """The 128x128x16 4-wave int8 NT tile (rocBLAS Tensile's shape for this layout) fits in 256 VGPRs."""
    from emit_test_helpers import emit_asm

    params = _int8NTParams(gfx1151_iim, [4, 4], [2, 2], [32, 4, 1], 16, (16, 16), PrefetchGlobalRead=1,
                           ScheduleIterAlg=1, LdsPadA=0, LdsPadB=0, **{"1LDSBuffer": 0})
    sol, asm = emit_asm(gfx1151_iim, assembler, params)
    out = capsys.readouterr().out
    assert sol.get("Valid"), out
    assert "overflowed max VGPRS" not in out, out
    nextFree = int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm).group(1))
    assert nextFree <= 256


@pytest.mark.parametrize("dataType, computeType", [("H", "S"), ("B", "S")], ids=["f16", "bf16"])
def test_gfx11_16bit_nt_128x128_tile_fits_vgprs(gp_gfx1151, gfx1151_iim, assembler, capsys, dataType, computeType):
    """The 128x128x16 4-wave f16/bf16 NT tile (rocBLAS Tensile's shape for this layout) fits in 256 VGPRs, and its
    operands are loaded straight into ValuA/B (no pack registers used)."""
    from emit_test_helpers import emit_asm

    params = _int8NTParams(gfx1151_iim, [4, 4], [2, 2], [32, 4, 1], 16, (8, 8), PrefetchGlobalRead=1,
                           ScheduleIterAlg=1, LdsPadA=0, LdsPadB=0, LocalReadVectorWidth=16, **{"1LDSBuffer": 0})
    params["ProblemType"] = dict(params["ProblemType"], DataType=dataType, DestDataType=dataType, ComputeDataType=computeType)
    sol, asm = emit_asm(gfx1151_iim, assembler, params)
    out = capsys.readouterr().out
    assert sol.get("Valid"), out
    assert "overflowed max VGPRS" not in out, out
    assert int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm).group(1)) <= 256
    loop = _mainLoop(asm)
    assert "ds_load_u16_d16_hi v[vgprValuA_X0_I0" in loop
    assert not re.search(r"vgprValu[AB]_X\d_I\d_D\d", loop), "16-bit gfx11 NT kernels must not use pack registers"


@pytest.mark.parametrize("hasWmmaV1, hasEccHalf, bpeDS, expected", [
    (True, False, 1, 1),   # gfx11 int8: bytes 1 and 3 share one temp region
    (True, False, 2, 0),   # gfx11 16-bit: both halves load straight into the operand register
    (False, False, 1, 3),  # gfx12 int8: unchanged
    (True, True, 1, 3),    # ECC-half pack path: unchanged
])
def test_num_pack_data_regs(hasWmmaV1, hasEccHalf, bpeDS, expected):
    from types import SimpleNamespace
    from tensilelite.KernelWriter import KernelWriter

    writer = SimpleNamespace(states=SimpleNamespace(asmCaps={"HasWMMA_V1": hasWmmaV1}, archCaps={"HasEccHalf": hasEccHalf}))
    assert KernelWriter._numPackDataRegs(writer, {"bpeDS": bpeDS}) == expected


@pytest.mark.parametrize("dataType, computeType, destType, grvw, loadOp, bpe", [
    ("H", "S", "H", (8, 8), "ds_load_u16", 2),
    ("B", "S", "B", (8, 8), "ds_load_u16", 2),
    ("I8", "I", "I", (16, 16), "ds_load_u8", 1),
], ids=["f16", "bf16", "int8"])
@pytest.mark.parametrize("vw", [2, 4])
def test_gfx11_nt_wide_store_reads_one_row_per_load(gp_gfx1151, gfx1151_iim, assembler, capsys, dataType, computeType,
                                                    destType, grvw, loadOp, bpe, vw):
    """VectorWidthA > 1 on the Tensile-like 128x128x16 4-wave NT tile: A is still read one tile row per load (no
    dword read of VectorWidth rows into an operand register, no v_perm regrouping), the VW rows of a group sit bpe bytes
    apart in LDS, and the tile still fits 256 VGPRs."""
    from emit_test_helpers import emit_asm

    params = _int8NTParams(gfx1151_iim, [4, 4], [2, 2], [32, 4, 1], 16, grvw, PrefetchGlobalRead=1, ScheduleIterAlg=1,
                           LdsPadA=0, LdsPadB=0, VectorWidthA=vw, **{"1LDSBuffer": 0})
    params["ProblemType"] = dict(params["ProblemType"], DataType=dataType, DestDataType=destType, ComputeDataType=computeType)
    sol, asm = emit_asm(gfx1151_iim, assembler, params)
    out = capsys.readouterr().out
    assert sol.get("Valid"), out
    assert "overflowed max VGPRS" not in out, out
    assert int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm).group(1)) <= 256
    loop = _mainLoop(asm)
    reads = re.findall(r"(ds_load_\w+) v\[vgprValuA_X0_I0(?:_D\d+)?\+(\d+)\], v\[vgprLocalReadAddrA\+0\] offset:(\d+)", loop)
    assert reads, "no A local reads in the main loop"
    assert all(op.startswith(loadOp) for op, _, _ in reads), sorted({op for op, _, _ in reads})
    assert "v_perm_b32" not in loop
    # the first read of each MI block (K = 0): block b of a VW group reads row b, bpe * b bytes after block 0
    regsPerBlock = 8 if bpe == 2 else 4
    first = {}
    for _, reg, offset in reads:
        first.setdefault(int(reg) // regsPerBlock, int(offset))
    assert [first[b] - first[0] for b in range(vw)] == [bpe * b for b in range(vw)], first
