# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Emitted gfx950 MXFP6 subtile kernels: how tiles are copied to LDS.

A 16x128 fp6 tile is 1536 B per K step, its rows packed at 96 B.  A 64-lane
load copies 1 KB, so a canonical tile's two K steps, 3 KB, are three loads
with no overlap: a slot holds each tile's two K-step images in turn, and the
waves share its chunks, a last round that is not every wave's starting early.
Pre-shuffled tiles are copied in pairs, 1 KB chunks of two tiles.
"""

import re

import pytest

from subtile_fp6_test_helpers import emit, solve

pytestmark = pytest.mark.unit

_MT32x32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]    # one wave, 2 tiles per operand
_MT64x64 = [16, 16, 128, 1, 1, 2, 2, 2, 2]    # 2x2 waves
_MT320x64 = [16, 16, 128, 1, 1, 10, 2, 2, 2]  # 2x2 waves, 20 tiles of A
_MT32x128 = [16, 16, 128, 1, 1, 2, 2, 1, 4]   # 1x4 waves, 2 tiles of A
_MT96x128 = [16, 16, 128, 1, 1, 6, 2, 1, 4]   # 1x4 waves, 6 tiles of A: 18 chunks over 4 waves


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


def _paired(src, tc):
    return "%s: fp6 packed-row paired GR offsets" % tc in src


def test_tile_k_steps_copy_as_three_loads(gp_gfx950, gfx950_iim, assembler):
    # Without prefetch the kernel copies the DepthU once: one wave, 2 tiles,
    # 6 chunks at 0, 1, ... 5 KB.
    src = emit(gfx950_iim, assembler, _MT32x32, PrefetchGlobalRead=0, PrefetchLocalRead=0)
    for tc in "AB":
        assert _paired(src, tc)
        assert sorted(_ldsDests(src, tc)) == [1024 * c for c in range(6)]


def test_uneven_last_round_starts_early(gp_gfx950, gfx950_iim, assembler):
    # 18 chunks over 4 waves: rounds at 0, 4, 8 and 12 KB, then the last at
    # chunk 18 - 4 = 14 rather than 16, repeating chunks 14 and 15.
    src = emit(gfx950_iim, assembler, _MT96x128, PrefetchGlobalRead=0, PrefetchLocalRead=0)
    assert _paired(src, "A")
    assert _ldsDests(src, "A") == [1024 * c for c in (0, 4, 8, 12, 14)]


def test_pairs_without_a_load_saving(gp_gfx950, gfx950_iim, assembler):
    # MT32x128 in 1x4 waves: A's 2 tiles are 6 chunks over 4 waves, two
    # loads a wave, its rounds at chunks 0 and 6 - 4 = 2.
    src = emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 2, 1, 4],
               PrefetchGlobalRead=0, PrefetchLocalRead=0)
    assert _paired(src, "A") and _paired(src, "B")
    assert _ldsDests(src, "A") == [0, 2048]


@pytest.mark.parametrize("mi", [_MT32x32, _MT64x64, _MT320x64])
def test_prefetched_kernels_pair(gp_gfx950, gfx950_iim, assembler, mi):
    src = emit(gfx950_iim, assembler, mi)
    for tc in "AB":
        assert _paired(src, tc)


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
    assert _paired(src, "A") and _paired(src, "B")
    formats = set(re.findall(r"v_mfma_scale_f32_16x16x128_f8f6f4 .* cbsz:(\d) blgp:(\d)", src))
    assert formats == {(str(cbsz), str(blgp))}


_STA = {"SwizzleTensorA": True}
_STB = {"SwizzleTensorB": True}


@pytest.mark.parametrize("mi,problem,tc,other", [
    (_MT32x32, _STA, "A", "B"),
    (_MT64x64, _STB, "B", "A"),
])
def test_pre_shuffled_operand_reads_by_panel(gp_gfx950, gfx950_iim, assembler, mi, problem, tc, other):
    # A lane's global offset is its tile's panel plus its chunk.
    src = emit(gfx950_iim, assembler, mi, problem=problem)
    stride = "StrideA0I" if tc == "A" else "StrideB1J"
    panel = re.search(r"s_mul_i32 (s\d+), s\[sgpr%s\], 12 +// %s: bytes of a 16-row panel" % (stride, tc), src)
    assert panel
    assert re.search(r"v_mul_lo_u32 v\d+, %s, v\d+" % panel.group(1), src)
    assert "%s: bytes of a 16-row panel" % other not in src


def test_pre_shuffled_operand_reads_its_planes(gp_gfx950, gfx950_iim, assembler):
    src = emit(gfx950_iim, assembler, _MT32x32, problem=_STA)
    assert "A: 16 B plane = 16 * lane" in src
    assert "A: 8 B plane = 1024 + 8 * lane" in src
    assert "B: canonical operand" in src
    assert "A: canonical operand" not in src


@pytest.mark.parametrize("mi,chunks", [(_MT64x64, 6), (_MT320x64, 30), (_MT32x128, 3)],
                         ids=["MT64x64", "MT320x64", "MT32x128"])
def test_pre_shuffled_k_step_copies_every_chunk(gp_gfx950, gfx950_iim, assembler, mi, chunks):
    # 2n tiles are 3n whole 1 KB chunks.  Wave w's load lands w KB past the
    # destination below (LocalWriteBase), so a K step's rounds of 4 waves cover
    # each chunk, in a slot of just those chunks, or of one per wave when the
    # chunks are fewer.
    slot = max(chunks, 4)
    src = emit(gfx950_iim, assembler, mi, problem=_STA, PrefetchGlobalRead=0, PrefetchLocalRead=0)
    dests = _ldsDests(src, "A")
    assert len(dests) == 2 * -(-chunks // 4) and all(d % 1024 == 0 for d in dests)
    for k in (0, 1):
        starts = [d // 1024 - slot * k for d in dests if d // 1024 // slot == k]
        assert {s + w for s in starts for w in range(4)} == set(range(slot))


def test_pre_shuffled_depth_u_stops_at_the_load_immediate(gfx950_iim, assembler):
    # A pre-shuffled K step is 1536 B; at DepthU 512 the fourth passes the 12-bit load immediate.
    assert solve(gfx950_iim, assembler, _MT64x64, 256, _STA).get("Valid")
    assert not solve(gfx950_iim, assembler, _MT64x64, 512, _STA).get("Valid")


@pytest.mark.parametrize("mi,problem", [
    ([16, 16, 128, 1, 1, 10, 2, 2, 2], _STA),
    ([16, 16, 128, 1, 1, 2, 10, 2, 2], _STB),
], ids=["MT320x64_A", "MT64x320_B"])
def test_pre_shuffled_uneven_last_round_fits_lds(gp_gfx950, gfx950_iim, assembler, mi, problem):
    # 20 tiles pair into 30 chunks over 4 waves: the last round starts early
    # rather than padding the slot, so the kernel fits LDS at DepthU 256.
    emit(gfx950_iim, assembler, mi, problem=problem)
