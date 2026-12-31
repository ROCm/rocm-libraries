# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import re

import pytest

from test_segment_rotate_auto import _gp_gfx1250, _params
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

MI_6X4 = [16, 16, 128, 1, 1, 6, 4, 1, 4]
MI_10X4 = [16, 16, 128, 1, 1, 10, 4, 1, 4]
GROUP_BYTES = {256: 8448, 128: 4352}


def _emit_asm(iim, assembler, params):
    import rocisa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import (generateKernelObjectsFromSolutions,
                                                  processKernelSource)
    from rocisa_test_state import preserve_rocisa_kernel_state
    from toolchain_test_helpers import cxx_compiler

    sol = Solution(params, False, True, False, assembler, iim)
    assert sol.get("Valid"), "solution did not validate"
    pieces = []
    with preserve_rocisa_kernel_state():
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        for kernel in generateKernelObjectsFromSolutions([sol]):
            ri = rocisa.rocIsa.getInstance()
            ri.init(tuple(kernel["ISA"]), cxx_compiler())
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

    def get(mi, vwa, vwb, du):
        key = (tuple(mi), vwa, vwb, du)
        if key not in cache:
            cache[key] = _emit_asm(gfx1250_iim, assembler,
                                   _params(gfx1250_iim, mi, vwa, vwb, 1, 1, DepthU=du))
        return cache[key]

    return get


def _a_reads(asm):
    pattern = (r"ds_load_\w+ v\[vgprValuA_X0_I0[^\]]*\], v\[vgprLocalReadAddrA\+(\d)[^\]]*\]"
               r"(?: offset:(\d+))? +// L -> Reg lro=0 swapByteOffset=0 ti=\d+ "
               r"vIdx=(\d+) eIdx=(\d+) rIdx=(\d+) oIdx=0 buffer=0 iui=0")
    reads = {}
    for reg, off, v, e, r in re.findall(pattern, asm):
        reads.setdefault((int(v), int(e), int(r)), set()).add((int(reg), int(off or 0)))
    return reads


def _sgpr_const(asm, comment):
    m = re.search(r"s_\w+ s\S+, (?:s\S+, )?(-?\d+)(?:, s\S+)? +// A-rotate: " + re.escape(comment) + r"\s*$",
                  asm, re.M)
    assert m, comment
    return int(m.group(1))


@pytest.mark.parametrize("mi, vwa, h, du", [
    (MI_6X4, 2, 1, 256),
    (MI_6X4, 2, 1, 128),
    (MI_10X4, 2, 2, 256),
])
def test_odd_na_reads_use_register_by_vidx_class(asm_cache, mi, vwa, h, du):
    asm = asm_cache(mi, vwa, 2, du)
    G = GROUP_BYTES[du]
    D = (h + 1) * G
    reads = _a_reads(asm)
    assert reads
    nA = mi[5] // vwa
    seen = {}
    for (v, e, r), regs in reads.items():
        assert len(regs) == 1, (v, e, r, regs)
        reg, off = next(iter(regs))
        seen.setdefault(v, set()).add(reg)
        if v < h:
            assert reg == 0 and v * G <= off < (v + 1) * G, (v, e, r, reg, off)
        elif v == h:
            assert reg == 2 and h * G <= off < (h + 1) * G, (v, e, r, reg, off)
        else:
            assert reg == 1 and (v - h - 1) * G <= off < (v - h) * G, (v, e, r, reg, off)
    assert sorted(seen) == list(range(nA))
    assert all(len(regs) == 1 for regs in seen.values())
    assert asm.count("sgprARotateMidDelta") > 0
    assert _sgpr_const(asm, "pair * 2D") == 2 * D
    assert _sgpr_const(asm, "pair * D") == D
    assert _sgpr_const(asm, "D - pair*2D") == D


def test_odd_na_unswap_pairs_and_middle_band(asm_cache):
    asm = asm_cache(MI_6X4, 2, 2, 256)
    wt0, wt1, accs = 6, 4, 8
    pairs = set()
    for a, b in re.findall(r"v_swap_b32 v\[vgprValuC\+(\d+)\], v\[vgprValuC\+(\d+)\]", asm):
        pairs.add((int(a), int(b)))
    expected = set()
    shift = 4
    for j in range(wt1):
        for i in range(wt0):
            v = i // 2
            i1 = i + shift if v < 1 else i - shift if v > 1 else i
            j1 = (j + wt1 // 2) % wt1
            a, b = (j * wt0 + i) * accs, (j1 * wt0 + i1) * accs
            if a < b:
                for r in range(accs):
                    expected.add((a + r, b + r))
    assert pairs == expected
    middle = {(a, b) for a, b in pairs if (a // accs) % wt0 in (2, 3)}
    assert middle and all((b // accs) % wt0 == (a // accs) % wt0 for a, b in middle)


def test_odd_na_b_reads_unchanged(asm_cache):
    asm = asm_cache(MI_6X4, 2, 2, 256)
    regs = set(re.findall(r"ds_load_\w+ v\[vgprValuB_X0_I0[^\]]*\], v\[vgprLocalReadAddrB\+(\d)", asm))
    assert regs == {"0", "1"}
    assert "sgprBRotateMidDelta" not in asm


MI_8X3 = [16, 16, 128, 1, 1, 8, 3, 1, 4]
MI_8X5 = [16, 16, 128, 1, 1, 8, 5, 1, 4]
B_GROUP_BYTES = {256: 17408, 128: 8704}
B_HALF_BYTES = {256: 8704, 128: 4352}


@pytest.fixture(scope="module")
def b_asm_cache(_gp_gfx1250, gfx1250_iim, assembler):
    cache = {}

    def get(mi, rotate_a, du):
        key = (tuple(mi), rotate_a, du)
        if key not in cache:
            cache[key] = _emit_asm(gfx1250_iim, assembler,
                                   _params(gfx1250_iim, mi, 4, 1, rotate_a, 1, DepthU=du))
        return cache[key]

    return get


def _b_reads(asm):
    pattern = (r"ds_load_\w+ v\[vgprValuB_X0_I0[^\]]*\], v\[vgprLocalReadAddrB\+(\d)[^\]]*\]"
               r"(?: offset:(\d+))? +// L -> Reg lro=0 swapByteOffset=0 ti=\d+ "
               r"vIdx=(\d+) eIdx=(\d+) rIdx=(\d+) oIdx=0 buffer=0 iui=0")
    reads = {}
    for reg, off, v, e, r in re.findall(pattern, asm):
        reads.setdefault((int(v), int(e), int(r)), set()).add((int(reg), int(off or 0)))
    return reads


@pytest.mark.parametrize("mi, rotate_a, du", [
    (MI_8X5, 1, 256),
    (MI_8X3, 1, 256),
    (MI_8X5, 0, 128),
])
def test_odd_nv_reads_use_register_by_vidx_class(b_asm_cache, mi, rotate_a, du):
    asm = b_asm_cache(mi, rotate_a, du)
    nV = mi[6]
    h = nV // 2
    reads = _b_reads(asm)
    assert reads
    for (v, e, r), regs in reads.items():
        assert len(regs) == 1, (v, e, r, regs)
        reg, _ = next(iter(regs))
        assert reg == (0 if v < h else 2 if v == h else 1), (v, e, r, reg)
    assert sorted({v for v, _, _ in reads}) == list(range(nV))
    D = 65536 + B_HALF_BYTES[du]
    assert re.search(r"s_mul_i32 s\S+, s\d+, %d +// B-rotate: pair \* D" % D, asm)
    assert re.search(r"s_mul_i32 s\S+, s\d+, %d +// B-rotate: pair \* 2D" % (2 * D), asm)
    assert "wn * (S - component columns)" in asm


def _swap_pairs(asm):
    return {(int(a), int(b)) for a, b in re.findall(
        r"v_swap_b32 v\[vgprValuC\+(\d+)(?:-\d+)?\], v\[vgprValuC\+(\d+)(?:-\d+)?\]", asm)}


def _expected_swaps(wt0, wt1, rotate_a):
    accs = 8
    h = wt1 // 2
    expected = set()
    for j in range(wt1):
        j1 = j + h + 1 if j < h else j - h - 1 if j > h else j
        for i in range(wt0):
            i1 = (i + wt0 // 2) % wt0 if rotate_a else i
            a, b = (j * wt0 + i) * accs, (j1 * wt0 + i1) * accs
            if a < b:
                expected.update((a + r, b + r) for r in range(accs))
    return expected


@pytest.mark.parametrize("mi, rotate_a, du", [(MI_8X5, 1, 256), (MI_8X3, 1, 256), (MI_8X5, 0, 128)])
def test_odd_nv_unswap_pairs(b_asm_cache, mi, rotate_a, du):
    asm = b_asm_cache(mi, rotate_a, du)
    assert _swap_pairs(asm) == _expected_swaps(mi[5], mi[6], rotate_a)
