# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Emitted gfx950 MXFP6 subtile kernels: how canonical tiles are copied to LDS.

A 16x128 fp6 tile is 1536 B, its rows packed at 96 B.  A 64-lane load copies
1 KB, so a tile is two loads, the second placed 512 B in so both stay inside
the tile (ldsLoadBackoff); where they overlap they copy the same bytes.
"""

import re

import pytest

from subtile_fp6_test_helpers import emit

pytestmark = pytest.mark.unit

_MT32x32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]    # one wave, 2 tiles per operand
_MT64x64 = [16, 16, 128, 1, 1, 2, 2, 2, 2]    # 2x2 waves
_MT320x64 = [16, 16, 128, 1, 1, 10, 2, 2, 2]  # 2x2 waves, 20 tiles of A


def _ldsDests(src, tc):
    """LDS byte addresses (m0 plus the load immediate) of tc's direct-to-LDS
    loads, in emission order (other instructions may sit between a load and
    the m0 write it uses)."""
    m0 = None
    dests = []
    for l in src.splitlines():
        m = re.search(r"s_add_u32 m0, s\[sgprLocalWriteBaseAddr(\w+)\], (-?\d+)", l)
        if m:
            m0 = (m.group(1), int(m.group(2)))
            continue
        m = re.search(r"buffer_load_dwordx4 .*Srd%s.* offset:(\d+) lds" % tc, l)
        if m:
            assert m0 is not None and m0[0] == tc, l
            dests.append(m0[1] + int(m.group(1)))
    return dests


def test_tile_copies_as_two_overlapping_loads(gp_gfx950, gfx950_iim, assembler):
    # Without prefetch the kernel copies each of DepthU 256's two K steps once.
    src = emit(gfx950_iim, assembler, _MT32x32, PrefetchGlobalRead=0, PrefetchLocalRead=0)
    for tc in "AB":
        assert "%s: fp6 packed-row GR offsets" % tc in src
        # K step k's tiles at 3 KB * k; a tile's loads at +0 and +512.
        assert sorted(_ldsDests(src, tc)) == [3072 * k + 1536 * t + 512 * i
                                              for k in (0, 1) for t in (0, 1) for i in (0, 1)]


@pytest.mark.parametrize("mi", [_MT32x32, _MT64x64, _MT320x64])
def test_prefetched_kernels_emit(gp_gfx950, gfx950_iim, assembler, mi):
    src = emit(gfx950_iim, assembler, mi)
    for tc in "AB":
        assert "%s: fp6 packed-row GR offsets" % tc in src


@pytest.mark.parametrize("problem,cbsz,blgp", [
    ({}, 2, 2),                                                              # E2M3
    ({"DataType": "B6"}, 3, 3),                                              # E3M2
    ({"DataType": "B6", "MacDataTypeA": "F6", "MacDataTypeB": "B6"}, 2, 3),  # E2M3 A x E3M2 B
    ({"DataType": "F6", "MacDataTypeA": "B6", "MacDataTypeB": "F6"}, 3, 2),  # E3M2 A x E2M3 B
])
def test_e3m2_and_mixed_types(gp_gfx950, gfx950_iim, assembler, problem, cbsz, blgp):
    # E3M2 shares E2M3's 6-bit layout, so its tiles copy and read the same
    # way; only the MFMA's A and B formats (cbsz, blgp) follow each operand.
    src = emit(gfx950_iim, assembler, _MT64x64, problem=problem)
    assert "A: fp6 packed-row GR offsets" in src and "B: fp6 packed-row GR offsets" in src
    formats = set(re.findall(r"v_mfma_scale_f32_16x16x128_f8f6f4 .* cbsz:(\d) blgp:(\d)", src))
    assert formats == {(str(cbsz), str(blgp))}


_STA = {"SwizzleTensorA": True}
_STB = {"SwizzleTensorB": True}


def _dtlLoads(src, tc):
    return [l for l in src.splitlines() if re.search(r"buffer_load_dwordx4 .*Srd%s.* lds" % tc, l)]


@pytest.mark.parametrize("mi,problem,tc,other", [
    (_MT32x32, _STA, "A", "B"),
    (_MT64x64, _STB, "B", "A"),
])
def test_pre_shuffled_operand_reads_by_panel(gp_gfx950, gfx950_iim, assembler, mi, problem, tc, other):
    # A lane's global offset is its tile's panel plus its chunk.
    src = emit(gfx950_iim, assembler, mi, problem=problem)
    stride = "StrideA0I" if tc == "A" else "StrideB1J"
    assert "s_mul_i32 s[sgprFp6PanelBytes%s], s[sgpr%s], 12" % (tc, stride) in src
    assert re.search(r"v_mul_lo_u32 v\d+, s\[sgprFp6PanelBytes%s\], v\d+" % tc, src)
    assert "Fp6PanelBytes%s" % other not in src


def test_pre_shuffled_operand_reads_its_lane_bytes(gp_gfx950, gfx950_iim, assembler):
    src = emit(gfx950_iim, assembler, _MT32x32, problem=_STA)
    assert "A: pre-shuffled operand = 24 * lane" in src
    assert "B: canonical operand" in src
    assert "A: canonical operand" not in src


def test_pre_shuffled_k_step_past_the_immediate(gp_gfx950, gfx950_iim, assembler):
    # A pre-shuffled K step is 1536 B: at DepthU 512, K steps 1 and 2 fit the
    # 12-bit load immediate and K step 3 (4608 B) takes an SGPR soffset.
    src = emit(gfx950_iim, assembler, _MT64x64, depth_u=512, problem=_STA)
    loads = _dtlLoads(src, "A")
    assert any("offset:1536 lds" in l for l in loads)
    assert any("offset:3072 lds" in l for l in loads)
    assert "s_mov_b32 s[sgprFp6KStepBytesA3], 4608" in src
    assert any("s[sgprFp6KStepBytesA3] offen offset:0 lds" in l for l in loads)
