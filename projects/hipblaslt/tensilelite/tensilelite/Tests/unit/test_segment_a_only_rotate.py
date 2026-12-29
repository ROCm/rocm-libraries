# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import re

import pytest

from test_segment_a_rotate_odd_emit import _a_reads, _emit_asm, _swap_pairs
from test_segment_rotate_auto import _gp_gfx1250, _params, _resolved, build

pytestmark = pytest.mark.unit

MI_8X2 = [16, 16, 128, 1, 1, 8, 2, 1, 4]
MI_6X2 = [16, 16, 128, 1, 1, 6, 2, 1, 4]
MI_8X4_LSU2 = [16, 16, 128, 1, 1, 8, 4, 1, 2]
LSU2 = {"WorkGroup": [16, 16, 2], "LocalSplitU": 2}
CASES = [(MI_8X2, 4, 2, {}), (MI_6X2, 2, 2, {}), (MI_8X4_LSU2, 4, 4, LSU2)]
IDS = ["1x4_even", "1x4_odd", "1x2_lsu2"]


def test_a_only_valid(build):
    sol = build(MI_8X2, 4, 2, 1, 0)
    assert sol["Valid"] and _resolved(sol) == (1, 0)
    assert build(MI_8X4_LSU2, 4, 4, 1, 0, **LSU2)["Valid"]


def test_a_only_rejects_fine_b_and_single_a_group(build):
    assert not build(MI_8X2, 4, 1, 1, 0)["Valid"]
    assert not build(MI_8X2, 8, 2, 1, 0)["Valid"]


def test_a_only_caps_auto_vwa(build):
    sol = build(MI_8X2, -1, 2, 1, 0)
    assert sol["Valid"] and sol["VectorWidthA"] == 4


@pytest.fixture(scope="module")
def aonly_asm(_gp_gfx1250, gfx1250_iim, assembler):
    cache = {}

    def get(mi, vwa, vwb, ovr):
        key = (tuple(mi), vwa, vwb, tuple(sorted(ovr)))
        if key not in cache:
            cache[key] = _emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, mi, vwa, vwb, 1, 0, **ovr))
        return cache[key]

    return get


def _b_regs(asm):
    return set(re.findall(r"ds_load_\w+ v\[vgprValuB_X0_I0[^\]]*\], v\[vgprLocalReadAddrB\+(\d)", asm))


@pytest.mark.parametrize("mi, vwa, vwb, ovr", CASES, ids=IDS)
def test_a_only_b_reads_unrotated(aonly_asm, mi, vwa, vwb, ovr):
    asm = aonly_asm(mi, vwa, vwb, ovr)
    assert _b_regs(asm) == {"0"}
    assert "sgprBRotate" not in asm
    assert re.search(r"^\.set sgprARotateLRDelta,", asm, re.M)


def test_a_only_b_component_by_wave(aonly_asm):
    assert "seg interleave: compId = wtid0 // wavesPerComp(2)" in aonly_asm(MI_8X2, 4, 2, {})
    assert "seg interleave: component byte offset = wtid0 * (fA+fB)" in aonly_asm(MI_8X4_LSU2, 4, 4, LSU2)


@pytest.mark.parametrize("mi, vwa, vwb, ovr", CASES, ids=IDS)
def test_a_only_a_reads_by_vidx_class(aonly_asm, mi, vwa, vwb, ovr):
    reads = _a_reads(aonly_asm(mi, vwa, vwb, ovr))
    assert reads
    nA = mi[5] // vwa
    h = nA // 2
    for (v, _, _), regs in reads.items():
        assert len(regs) == 1, (v, regs)
        reg, _ = next(iter(regs))
        if nA % 2:
            assert reg == (0 if v < h else 2 if v == h else 1), (v, reg)
        else:
            assert reg == (0 if v < h else 1), (v, reg)
    assert sorted({v for v, _, _ in reads}) == list(range(nA))


@pytest.mark.parametrize("mi, vwa, vwb, ovr", CASES, ids=IDS)
def test_a_only_unswap_moves_a_tiles_only(aonly_asm, mi, vwa, vwb, ovr):
    asm = aonly_asm(mi, vwa, vwb, ovr)
    wt0, wt1, accs = mi[5], mi[6], 8
    nA = wt0 // vwa
    h = nA // 2 if nA % 2 else 0
    shift = (h + 1) * vwa if h else wt0 // 2
    numSwap = h * vwa if h else wt0 // 2
    expected = set()
    for j in range(wt1):
        for i in range(numSwap):
            a, b = (j * wt0 + i) * accs, (j * wt0 + i + shift) * accs
            expected |= {(a + r, b + r) for r in range(accs)}
    assert _swap_pairs(asm) == expected
    assert "A-rotate: SIMD pair 1 (odd wave)?" in asm


MX_F4 = {"DataType": "F4", "MXBlockA": 32, "MXBlockB": 32, "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"}
MI_32X16 = [32, 16, 128, 1, 1, 4, 4, 1, 4]


@pytest.fixture(scope="module")
def mx32_asm(_gp_gfx1250, gfx1250_iim, assembler):
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
    cache = {}

    def get(ss, ra, rb, vwa, vwb):
        key = (ss, ra, rb, vwa, vwb)
        if key not in cache:
            p = _params(gfx1250_iim, MI_32X16, vwa, vwb, ra, rb, SourceSwap=ss)
            p["ProblemType"] = {**p["ProblemType"], **MX_F4}
            p.update(matrixInstructionToMIParameters(
                MI_32X16, p["ISA"], p["WavefrontSize"], p["ProblemType"], p["WorkGroup"], gfx1250_iim))
            cache[key] = _emit_asm(gfx1250_iim, assembler, p)
        return cache[key]

    return get


def _mxs_regs(asm, tc):
    return sorted(set(re.findall(r"ds_load_\w+ v\[vgprValu%s\S*?\], v\[vgprLocalReadAddr%s\+(\d)" % (tc, tc), asm)))


@pytest.mark.parametrize("rb, vwb", [(0, 4), (1, 1)])
def test_full_wave_mxsa_rotation_uses_split_reads(mx32_asm, rb, vwb):
    asm = mx32_asm(False, 1, rb, 2, vwb)
    assert _mxs_regs(asm, "MXSA") == ["0", "1"]
    assert re.search(r"^\.set sgprMXSARotateLRDelta,", asm, re.M)
    assert not re.search(r"^\.set sgprMXSARotateMidDelta,", asm, re.M)
    assert re.search(r"s_sub_u32 s\[sgprMXSARotateLRDelta\], \d+, s\[sgprMXSARotateLRDelta\] +// MXSA-rotate: H - pair\*2H", asm)


def test_full_wave_mxsb_rotation_on_1x4_uses_split_reads(mx32_asm):
    asm = mx32_asm(True, 1, 1, 2, 1)
    assert _mxs_regs(asm, "MXSB") == ["0", "1"]
    assert re.search(r"^\.set sgprMXSBRotateLRDelta,", asm, re.M)
