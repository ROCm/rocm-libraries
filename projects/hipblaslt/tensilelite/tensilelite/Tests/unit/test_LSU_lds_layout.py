# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the LDS layout of the LocalSplitU reduction."""
import pytest

from tensilelite.Components.LSU import LSUOn
from tensilelite.SolutionStructs.segment_interleave import SEG

GFX1250 = (12, 5, 0)
KIB = 1024
BIG_LDS = 256 * KIB


def _store_ranges(isa, dataPerWave, numWaves, lsu, ldsNumBytes=BIG_LDS, ldsOffset=0):
    """{(wave_id, writer lsu_id, reader lsu_id): (begin, end)} of every written block."""
    mode, waveStride, lsuStride = LSUOn.ldsLayout(isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset)
    size = dataPerWave // lsu
    out = {}
    for w in range(numWaves):
        for src in range(lsu):
            if mode == "lsu4":
                base = ldsOffset + (src & 1) * SEG + (src >> 1) * dataPerWave
            else:
                base = ldsOffset + w * waveStride + src * lsuStride
            for dst in range(lsu):
                begin = base + dst * size
                out[w, src, dst] = (begin, begin + size)
    return mode, out


@pytest.mark.parametrize("isa", [GFX1250, (9, 5, 0)])
@pytest.mark.parametrize("lsu", [2, 4])
@pytest.mark.parametrize("numWaves", [1, 2, 4])
@pytest.mark.parametrize("dataPerWave", [8 * KIB, 16 * KIB, 24 * KIB, 32 * KIB])
def test_blocks_do_not_overlap_and_stay_within_lds(isa, lsu, numWaves, dataPerWave):
    lds = max(BIG_LDS, dataPerWave * numWaves * lsu)
    _, ranges = _store_ranges(isa, dataPerWave, numWaves, lsu, ldsNumBytes=lds)
    blocks = sorted(ranges.values())
    assert all(prev[1] <= cur[0] for prev, cur in zip(blocks, blocks[1:]))
    assert blocks[-1][1] <= lds


@pytest.mark.parametrize("dataPerWave", [8 * KIB, 12 * KIB, 16 * KIB])
def test_lsu2_small_scratch_separates_even_and_odd_waves_across_segments(dataPerWave):
    mode, ranges = _store_ranges(GFX1250, dataPerWave, 2, 2)
    assert mode == "wave"
    segs = {0: set(), 1: set()}
    for (w, _, _), (begin, end) in ranges.items():
        segs[w].update(range(begin // SEG, (end - 1) // SEG + 1))
    assert not segs[0] & segs[1]


@pytest.mark.parametrize("dataPerWave", [8 * KIB, 16 * KIB])
def test_lsu4_small_scratch_separates_ports_for_both_store_and_load(dataPerWave):
    mode, ranges = _store_ranges(GFX1250, dataPerWave, 1, 4)
    assert mode == "lsu4"
    # Store: even writers (0, 2) in seg0, odd writers (1, 3) in seg1
    store_segs = {0: set(), 1: set()}
    for (_, src, _), (begin, end) in ranges.items():
        store_segs[src & 1].update(range(begin // SEG, (end - 1) // SEG + 1))
    assert not store_segs[0] & store_segs[1]
    # Load: at each step r in 0..3, even readers (0, 2) and odd readers (1, 3) read disjoint segments
    size = dataPerWave // 4
    for r in range(4):
        load_segs = {0: set(), 1: set()}
        for dst in range(4):
            addr0 = dst * size + (dst & 1) * SEG
            addr = addr0 if (r >> 1) == 0 else (addr0 ^ SEG)
            begin = addr + (r & 1) * dataPerWave
            load_segs[dst & 1].update(range(begin // SEG, (begin + size - 1) // SEG + 1))
        assert not load_segs[0] & load_segs[1]


@pytest.mark.parametrize("isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset", [
    ((9, 5, 0), 8 * KIB, 2, 2, BIG_LDS, 0),        # non-gfx1250
    (GFX1250, 18 * KIB, 2, 2, BIG_LDS, 0),         # total 72K > 64K
    (GFX1250, 32 * KIB, 2, 2, BIG_LDS, 0),         # total 128K > 64K
    (GFX1250, 24 * KIB, 1, 4, BIG_LDS, 0),         # total 96K > 64K
    (GFX1250, 16 * KIB, 2, 2, 80 * KIB, 0),        # seg1 would exceed ldsNumBytes (64K+32K > 80K)
    (GFX1250, 16 * KIB, 1, 4, 80 * KIB, 0),        # seg1 would exceed ldsNumBytes (64K+32K > 80K)
    (GFX1250, 8 * KIB, 2, 2, BIG_LDS, 16 * KIB),   # nonzero ldsOffset (PAP)
])
def test_default_layout_is_kept_when_relayout_does_not_apply(isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset):
    assert LSUOn.ldsLayout(isa, dataPerWave, numWaves, lsu, ldsNumBytes, ldsOffset) == (
        "default", dataPerWave, dataPerWave * numWaves
    )
