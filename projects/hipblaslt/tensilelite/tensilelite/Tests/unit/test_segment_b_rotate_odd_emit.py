# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import copy
import re
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution, globalParameters
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def _gp_gfx1250(gfx1250_iim):
    from tensilelite.Common.GlobalParameters import assignGlobalParameters

    saved = (copy.deepcopy(dict(globalParameters)), copy.deepcopy(dict(validParameters)),
             copy.deepcopy(dict(defaultSolution)))
    assignGlobalParameters({}, gfx1250_iim)
    yield
    for target, state in zip((globalParameters, validParameters, defaultSolution), saved):
        target.clear()
        target.update(state)


def _params(iim, miwt1, vwb, rotate, pad):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    mi = [16, 16, 32, 1, 1, 4, miwt1, 2, 2]
    problem_type = {
        "OperationType": "GEMM", "DataType": "b", "DestDataType": "b", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
        "UseBeta": True, "Batched": True,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 128 if miwt1 == 7 else 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": -1, "LdsPadA": 0, "LdsPadB": pad,
        "LdsBlockSizePerPadA": 0, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
        "VectorWidthA": 4, "VectorWidthB": vwb, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": True,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3,
        "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": 1,
        "LDSSegmentBRotate": rotate, "StreamK": 0, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": False, "StoreRemapVectorWidth": 0, "DirectToVgprA": False,
        "DirectToVgprB": False, "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
        "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim))
    return params


def _emit_asm(iim, assembler, miwt1, vwb, rotate, pad):
    import rocisa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import (generateKernelObjectsFromSolutions,
                                                  processKernelSource)
    from rocisa_test_state import preserve_rocisa_kernel_state

    sol = Solution(_params(iim, miwt1, vwb, rotate, pad), False, True, False, assembler, iim)
    assert sol.get("Valid"), "solution did not validate"
    pieces = []
    with preserve_rocisa_kernel_state():
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        for kernel in generateKernelObjectsFromSolutions([sol]):
            ri = rocisa.rocIsa.getInstance()
            ri.init(tuple(kernel["ISA"]),
                    shutil.which("amdclang++") or "/usr/bin/amdclang++")
            ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
            kernel.duplicate = False
            kernel["BaseName"] = getKernelFileBase(False, kernel)
            res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
            assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
            src = res.src
            if isinstance(src, (bytes, bytearray)):
                src = src.decode(errors="replace")
            pieces.append(src or "")
    return "\n".join(pieces)


@pytest.fixture(scope="module")
def asm_cache(_gp_gfx1250, gfx1250_iim, assembler):
    cache = {}

    def get(miwt1, vwb, rotate, pad=0):
        key = (miwt1, vwb, rotate, pad)
        if key not in cache:
            cache[key] = _emit_asm(gfx1250_iim, assembler, miwt1, vwb, rotate, pad)
        return cache[key]

    return get


def _sgpr_const(asm, comment):
    m = re.search(r"s_\w+ s\S+, (?:s\S+, )?(-?\d+)(?:, s\S+)? +// B-rotate: " + re.escape(comment) + r"\s*$", asm, re.M)
    assert m, comment
    return int(m.group(1))


def _b_reads(asm):
    reads = {}
    pattern = (r"ds_load_\w+ v\[vgprValuB_X0_I0[^\]]*\], v\[vgprLocalReadAddrB\+(\d)[^\]]*\]"
               r"(?: offset:(\d+))? +// L -> Reg lro=0 swapByteOffset=0 ti=\d+ "
               r"vIdx=(\d+) eIdx=(\d+) rIdx=(\d+) oIdx=0 buffer=0 iui=0")
    for reg, off, v, e, r in re.findall(pattern, asm):
        reads.setdefault((int(v), int(e), int(r)), (int(reg), int(off or 0)))
    return reads


def _address_model(asm):
    d = _sgpr_const(asm, "pair * D")
    two_d = _sgpr_const(asm, "pair * 2D")
    base_delta = _sgpr_const(asm, "component delta minus pair*2D")
    wn_mul = _sgpr_const(asm, "wn * (S - component columns)")
    assert two_d == 2 * d

    def reg_value(reg, pair, wn):
        plus0 = pair * d
        return {0: plus0, 1: plus0 + base_delta - pair * two_d, 2: plus0 + wn * wn_mul - pair * d}[reg]

    return reg_value


@pytest.mark.parametrize("miwt1, vwb, pad", [(5, 1, 0), (5, 1, -1), (6, 2, 0), (7, 1, 0)])
def test_odd_vidx_rotation_and_middle_group(asm_cache, miwt1, vwb, pad):
    asm = asm_cache(miwt1, vwb, 1, pad)
    nV = miwt1 // vwb
    h = nV // 2
    assert re.search(r"^\.set sgprBRotateMidDelta,", asm, re.M)
    reg_value = _address_model(asm)
    reads = _b_reads(asm)
    assert {v for v, _, _ in reads} == set(range(nV))
    assert {reads[k][0] for k in reads if k[0] == h} == {2}
    assert {reads[k][0] for k in reads if k[0] != h} <= {0, 1}

    def addr(pair, wn, key):
        reg, off = reads[key]
        return reg_value(reg, pair, wn) + off

    def rot(v):
        return v if v == h else (v + h + 1 if v < h else v - h - 1)

    wave_bytes = (reads[(1, 0, 0)][1] - reads[(0, 0, 0)][1]) // 2
    for (v, e, r) in reads:
        for wn in (0, 1):
            assert addr(1, wn, (v, e, r)) == addr(0, wn, (rot(v), e, r)), (v, e, r, wn)
        if v == h:
            comp1_start = addr(0, 0, (h + 1, e, r)) - wave_bytes
            assert wave_bytes + addr(0, 1, (v, e, r)) == comp1_start, (e, r)
            assert addr(0, 0, (v, e, r)) == reads[(v, e, r)][1]


@pytest.mark.parametrize("miwt1, vwb", [(5, 1), (6, 2), (7, 1)])
def test_odd_vidx_unswap_pairs(asm_cache, miwt1, vwb):
    asm = asm_cache(miwt1, vwb, 1)
    h = miwt1 // vwb // 2
    swaps = {(int(j), int(k)) for _, j, _, k in
             re.findall(r"B-rotate: acc\((\d+),(\d+)\) <-> acc\((\d+),(\d+)\)", asm)}
    assert swaps == {(j, j + (h + 1) * vwb) for j in range(h * vwb)}


def test_even_vidx_keeps_two_read_addresses(asm_cache):
    asm = asm_cache(6, 1, 1)
    assert "BRotateMidDelta" not in asm
    assert "LocalReadAddrB+2" not in asm
    assert "B-rotate: pair * 2S" in asm


def test_odd_vidx_without_rotate_has_no_rotation_code(asm_cache):
    asm = asm_cache(5, 1, 0)
    assert "B-rotate" not in asm
    assert "LocalReadAddrB+2" not in asm


def _lsu2_params(iim, miwt1):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    mi = [16, 16, 128, 1, 1, 8, miwt1, 1, 2]
    problem_type = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "s", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
        "UseBeta": True, "Batched": True,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 2], "WavefrontSize": 32, "DepthU": 256, "TDMIterateMode": -1,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
        "VectorWidthA": 8, "VectorWidthB": 1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": True,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3,
        "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": 1,
        "LDSSegmentBRotate": 1, "StreamK": 0, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": False, "StoreRemapVectorWidth": 0, "DirectToVgprA": False,
        "DirectToVgprB": False, "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
        "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim))
    return params


@pytest.mark.parametrize("miwt1", [3, 5])
def test_lsu2_middle_group_uses_n_wave_bit(_gp_gfx1250, gfx1250_iim, assembler, monkeypatch, miwt1):
    import sys
    monkeypatch.setattr(sys.modules[__name__], "_params", lambda iim, *args: _lsu2_params(iim, miwt1))
    asm = _emit_asm(gfx1250_iim, assembler, miwt1, 1, 1, 0)
    assert re.search(r"^\.set sgprBRotateMidDelta,", asm, re.M)
    assert re.search(r"s_and_b32 s\S+, s\S+, 1 +// B-rotate: wn = wave id & 1", asm)
    assert "B-rotate: wave id >> 1" not in asm


def test_2x2_middle_group_keeps_wave_bit_one(asm_cache):
    asm = asm_cache(5, 1, 1)
    assert "B-rotate: wn = (wave id >> 1) & 1" in asm
