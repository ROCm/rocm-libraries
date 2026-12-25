# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# Codegen regression for LDSSegmentBRotate on a full-wave MXSB tile: MXF4 32x16x128
# with SourceSwap=True (effective MatrixInstN == wave size), where the MXSB scales have
# no half-wave select to flip. The kernel keeps two MXSB read addresses
# (LocalReadAddrMXSB+0/+1) that address the two vIdx halves; per SIMD pair they are
# swapped through MXSBRotateLRDelta so the scales follow the rotated B columns.
# CPU-only gfx1250 codegen (stinkytofu); no GPU is touched.
################################################################################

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


def _params(iim, vwb, rotate, tilespan=False, miwt1=4, interleave=1):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    mi = [16, 16, 128, 1, 1, 8, int(tilespan), 2, 2] if tilespan else [32, 16, 128, 1, 1, 8, miwt1, 2, 2]
    problem_type = {
        "OperationType": "GEMM", "DataType": "F4", "DestDataType": "s", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False,
        "UseBeta": True, "Batched": True, "MXBlockA": 32, "MXBlockB": 32,
        "DataTypeMXSA": "E8", "DataTypeMXSB": "E8",
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
        "VectorWidthA": 8, "VectorWidthB": vwb, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": not tilespan, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3, "TDMIterateMode": -1,
        "HalfPLR": 1, "_HalfPLR": 1, "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": interleave,
        "LDSSegmentBRotate": rotate, "StreamK": 0, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": False, "StoreRemapVectorWidth": 0, "DirectToVgprA": False,
        "DirectToVgprB": False, "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
        "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim))
    return params


def _emit_asm(iim, assembler, vwb, rotate, tail=False, tilespan=False, miwt1=4, interleave=1):
    import contextlib
    import sys
    import unittest.mock
    import rocisa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import (generateKernelObjectsFromSolutions,
                                                  processKernelSource)
    from rocisa_test_state import preserve_rocisa_kernel_state

    # tail=True keeps the K tail loop (no tail folding), whose increments a test reads
    solutionModule = sys.modules[Solution.__module__]
    with unittest.mock.patch.object(solutionModule, "tailFoldable", lambda state: False) if tail \
            else contextlib.nullcontext():
        sol = Solution(_params(iim, vwb, rotate, tilespan, miwt1, interleave),
                       False, True, False, assembler, iim)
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
    return "\n".join(pieces), sol


@pytest.fixture(scope="module")
def asm_cache(_gp_gfx1250, gfx1250_iim, assembler):
    cache = {}

    def get(vwb, rotate, tail=False, tilespan=False, miwt1=4, interleave=1, with_solution=False):
        key = (vwb, rotate, tail, tilespan, miwt1, interleave)
        if key not in cache:
            cache[key] = _emit_asm(gfx1250_iim, assembler, vwb, rotate, tail, tilespan, miwt1,
                                   interleave)
        return cache[key] if with_solution else cache[key][0]

    return get


def _mxsb_loads(asm):
    """Address register of every MXSB ds_load, in program order."""
    return re.findall(r"ds_load_b\d+ v\[vgprValuMXSB\S*?\], v\[vgprLocalReadAddrMXSB\+(\d)", asm)


@pytest.mark.parametrize("vwb, nV", [(2, 2), (1, 4)])
def test_split_mxsb_rotate_uses_two_read_addresses(asm_cache, vwb, nV):
    asm = asm_cache(vwb, 1)
    assert re.search(r"^\.set sgprMXSBRotateLRDelta,", asm, re.M)
    # Pair p reads the vIdx halves in order (p, 1-p): delta = H - p*2H.
    assert re.search(r"s_mul_i32 s\[sgprMXSBRotateLRDelta\], \S+, \d+ +// MXSB-rotate: pair \* 2H", asm)
    assert re.search(r"s_sub_u32 s\[sgprMXSBRotateLRDelta\], \d+, s\[sgprMXSBRotateLRDelta\]", asm)
    loads = _mxsb_loads(asm)
    # The first half of the vIdx range reads +0, the second half reads +1.
    assert set(loads) == {"0", "1"}
    assert loads.count("0") >= 1 and loads.count("1") >= 1


@pytest.mark.parametrize("vwb", [2, 1])
def test_split_mxsb_fan_out_rebuilds_second_address(asm_cache, vwb):
    asm = asm_cache(vwb, 1, tail=True)
    fan_outs = re.findall(
        r"v_add_nc_u32 v\[vgprLocalReadAddrMXSB\+1[^\]]*\], s\[sgprMXSBRotateLRDelta\], "
        r"v\[vgprLocalReadAddrMXSB\+0[^\]]*\]", asm)
    # Init plus one rebuild after every LDS buffer swap in the loops.
    assert len(fan_outs) >= 3
    # The tail increment moves both addresses by the same step, so the delta stays valid.
    incs = re.findall(r"v_add_co_u32 v\[vgprLocalReadAddrMXSB\+(\d)[^\]]*\], vcc_lo, \S+, "
                      r"v\[vgprLocalReadAddrMXSB\+\1[^\]]*\] +// lrMXSB \+=", asm)
    assert sorted(incs) == ["0", "1"]


def test_no_rotate_keeps_single_mxsb_address(asm_cache):
    asm = asm_cache(2, 0)
    assert "MXSBRotateLRDelta" not in asm
    assert "LocalReadAddrMXSB+1" not in asm


def _hi_offset(asm):
    return [int(x) for x in re.findall(r"wOffset \+= hi \* hiOffset\((\d+)\)", asm)]


def _mxsb_imms(asm):
    return re.findall(r"ds_load_\w+ v\[vgprValuMXSB_X0_I0[^\]]*\], v\[vgprLocalReadAddrMXSB[^\]]*\] offset:(\d+)", asm)


@pytest.mark.parametrize("miwt1, vwb, groups", [(8, 4, 1), (8, 2, 2), (8, 1, 4), (6, 1, 3)])
def test_tilespan_mxsb_rotate_flips_half_wave_for_any_group_count(asm_cache, miwt1, vwb, groups):
    asm = asm_cache(vwb, 1, tilespan=miwt1)
    assert "MXSBRotateLRDelta" not in asm
    assert "LocalReadAddrMXSB+1" not in asm
    assert "(B-rotate) hiSel ^= wave id" in asm
    # Group g holds vectors g / g + G: the upper half-wave sits G vectors away and group g reads at g * U.
    unit = 16 * 2 * vwb * (128 // 32)
    assert set(_hi_offset(asm)) == {groups * unit}
    imms = sorted({int(x) for x in _mxsb_imms(asm)})
    assert imms == [g * unit for g in range(groups)]


@pytest.mark.parametrize("interleave,contiguous_b,hi_offset", [(0, False, 256), (1, False, 256), (2, True, 128)])
def test_tilespan_no_rotate_keeps_adjacent_pairing(asm_cache, interleave, contiguous_b, hi_offset):
    asm, sol = asm_cache(2, 0, tilespan=8, interleave=interleave, with_solution=True)
    assert sol["LDSSegmentInterleave"] == interleave
    assert sol["_WaveTileContiguousB"] is contiguous_b
    assert sol["LDSSegmentBRotate"] == 0
    assert "(B-rotate) hiSel ^= wave id" not in asm
    assert "MXSBRotateLRDelta" not in asm
    # The two halves still load adjacent vectors. Contiguous B removes the
    # wave-group factor from their separation and from successive group offsets.
    assert set(_hi_offset(asm)) == {hi_offset}
    assert sorted({int(x) for x in _mxsb_imms(asm)}) == [0, 2 * hi_offset]


def _mxsb_first_loads(asm, nV):
    loads = re.findall(r"ds_load_b\d+ v\[vgprValuMXSB_X0_I0(?:_P(\d+))?\+(\d+)[^\]]*\], v\[vgprLocalReadAddrMXSB\+(\d)[^\]]*\]"
                       r"(?: offset:(\d+))?", asm)
    first = {}
    for part, dst, reg, off in loads:
        first.setdefault(int(part or 0) * 64 + int(dst), (int(reg), int(off or 0)))
    keys = sorted(first)
    assert len(keys) == nV and len({keys[i + 1] - keys[i] for i in range(nV - 1)}) == 1
    return {v: first[k] for v, k in enumerate(keys)}


@pytest.mark.parametrize("vwb, tilespan, miwt1", [(1, False, 3), (1, False, 5), (1, 5, 4), (1, 7, 4), (2, 6, 4)])
def test_split_mxsb_odd_vidx_rotation(asm_cache, vwb, tilespan, miwt1):
    asm = asm_cache(vwb, 1, tilespan=tilespan, miwt1=miwt1)
    nV = (int(tilespan) if tilespan else miwt1) // vwb
    h = nV // 2
    assert re.search(r"^\.set sgprMXSBRotateMidDelta,", asm, re.M)
    H = int(re.search(r"s_mul_i32 s\S+, s\S+, (\d+) +// MXSB-rotate: pair \* H\s*$", asm, re.M).group(1))
    assert int(re.search(r"s_mul_i32 s\[sgprMXSBRotateLRDelta\], \S+, (\d+) +// MXSB-rotate: pair \* 2H", asm).group(1)) == 2 * H
    assert re.search(r"s_sub_u32 s\[sgprMXSBRotateMidDelta\], 0, s\S+ +// MXSB-rotate: middle group delta = -pair \* H", asm)
    loads = _mxsb_first_loads(asm, nV)
    assert [loads[v][0] for v in range(nV)] == [0] * h + [2] + [1] * h

    def addr(pair, v):
        reg, off = loads[v]
        return {0: pair * H, 1: H - pair * H, 2: 0}[reg] + off

    def rot(v):
        return v if v == h else (v + h + 1 if v < h else v - h - 1)

    vstep = loads[1][1] - loads[0][1]
    for v in range(nV):
        assert addr(0, v) == v * vstep
        assert addr(1, v) == addr(0, rot(v))
