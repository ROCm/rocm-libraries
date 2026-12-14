# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The plain (post-loop) store of a gfx950 mxfp8 subtile kernel and the store cacheline align.

An mxfp8 kernel without the fused store -- every DepthU 256 kernel, which runs at
PrefetchGlobalRead 1 -- stores D from the post-loop paired store.  On gfx950 that store now
uses the permlane16 layout and, for even tile counts, the guard-free interior body, which is
where the plain store cacheline align blends two half-line pairs into full-line stores.
The align follows the D store: on with a non-temporal store, off with a cached one.
None of this fails a build when it is missing; the kernel is correct and writes each line in
two pieces, so the generated code is pinned here.
"""

import re

import pytest

from subtile_mxfp8_odd_test_helpers import emit as _emit

pytestmark = pytest.mark.unit

# MIWaveTile [M, N] at mi[5], mi[6]; MIWaveGroup at mi[7], mi[8].
_EVEN = [
    [16, 16, 128, 1, 1, 4, 6, 2, 2],
    [16, 16, 128, 1, 1, 6, 6, 2, 2],
    [16, 16, 128, 1, 1, 4, 8, 2, 2],
    [16, 16, 128, 1, 1, 8, 4, 1, 2],
]
_ODD = [
    [16, 16, 128, 1, 1, 5, 4, 2, 2],   # odd in M
    [16, 16, 128, 1, 1, 4, 5, 2, 2],   # odd in N
]


def _emit256(gfx950_iim, assembler, mi, ntd=4):
    """DepthU 256 at PGR1; non-temporal D store by default, as every shipped DepthU 256 mxfp8 kernel."""
    src = _emit(gfx950_iim, assembler, mi, depth_u=256, PrefetchGlobalRead=1, PrefetchLocalRead=1, NonTemporalD=ntd)
    assert "PostLoopFusedStore" not in src, "a DepthU 256 PGR1 mxfp8 kernel has no fused store"
    return src


@pytest.mark.parametrize("mi", _EVEN)
def test_even_kernel_aligns_its_interior_store(gp_gfx950, gfx950_iim, assembler, mi):
    src = _emit256(gfx950_iim, assembler, mi)
    assert "v_permlane16_swap" in src
    assert "subtile_peel_boundary" in src, "no guard-free interior store body"
    assert "align d0:" in src, "the interior body does not blend half-line pairs"
    assert "(align store 1)" in src and "(align store 2)" in src


@pytest.mark.parametrize("mi", _EVEN)
def test_even_kernel_with_a_cached_store_has_the_interior_body_and_no_align(gp_gfx950, gfx950_iim, assembler, mi):
    """With a cached D store the L2 merges the half lines; the align is held off on fp8."""
    src = _emit256(gfx950_iim, assembler, mi, ntd=0)
    assert "v_permlane16_swap" in src
    assert "subtile_peel_boundary" in src
    assert "align d0:" not in src
    stores = [l.split("//")[0] for l in src.split("\n") if l.lstrip().startswith("buffer_store")]
    assert stores and not any(re.search(r"\bnt\b", l) for l in stores)


def test_wave_two_tiles_tall_has_the_interior_body_and_nothing_to_align(gp_gfx950, gfx950_iim, assembler):
    src = _emit256(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 6, 2, 2])
    assert "subtile_peel_boundary" in src
    assert "align d0:" not in src


@pytest.mark.parametrize("mi", _ODD)
def test_odd_kernel_keeps_the_guarded_store_only(gp_gfx950, gfx950_iim, assembler, mi):
    """The interior body does not know the mod tile or a column's unpaired last tile."""
    src = _emit256(gfx950_iim, assembler, mi)
    assert "v_permlane16_swap" in src
    assert "subtile_peel_boundary" not in src
    assert "align d0:" not in src


# The fused store of a DepthU 128 kernel follows the same rule.
_FUSED = [
    [16, 16, 128, 1, 1, 4, 4, 2, 2],
    [16, 16, 128, 1, 1, 8, 4, 2, 2],
    [16, 16, 128, 1, 1, 5, 4, 2, 2],
]


@pytest.mark.parametrize("mi", _FUSED)
@pytest.mark.parametrize("ntd, aligned", [(4, True), (0, False)])
def test_fused_store_aligns_only_with_a_non_temporal_store(gp_gfx950, gfx950_iim, assembler, mi, ntd, aligned):
    src = _emit(gfx950_iim, assembler, mi, GlobalSplitUAlgorithm="SingleBuffer", NonTemporalD=ntd)
    assert "PostLoopFusedStore" in src
    assert ("align d0:" in src) is aligned
