# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: UsesWaveTileContiguousAMapping mirrors the gfx1250 wave-tile-contiguous-A gate.

gfx1250's wave-tile-contiguous-A mapping assigns one M half per wave with consecutive A rows
(see SolutionStructs/segment_interleave.py). Solution.py's depthUIteration selects it only on
this arch, AND-ed with orthogonal shape params (LDSSegmentInterleave, MIWaveGroup == [2,2], not
TDMSplit, MIWaveTile[0] > VectorWidthA). It used to spell the arch part as
tuple(state["ISA"]) == (12, 5, 0); it now reads the UsesWaveTileContiguousAMapping archCap.

Exact (12,5,0). The cap models only the arch literal; the orthogonal shape conditions stay in
Python, and the _WaveTileContiguousA reject() guards downstream read the derived flag, not the
arch, so they are unaffected.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The A/B
harness runs gfx1250 ((12,5,0)), so the cap True branch is exercised directly; every other arch
(cap False) is pinned here.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected UsesWaveTileContiguousAMapping (True only on exact gfx1250 (12,5,0))
_CASES = [
    ((9, 4, 2),  0),
    ((9, 5, 0),  0),
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 1),  # gfx1250: the wave-tile-contiguous-A mapping
    ((12, 5, 1), 0),  # exact (12,5,0) only -- minor must match
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_uses_wave_tile_contiguous_a_mapping_mirrors_gfx1250(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["UsesWaveTileContiguousAMapping"] == expected, (
        f"UsesWaveTileContiguousAMapping on gfx{isa} = {caps['UsesWaveTileContiguousAMapping']}, "
        f"expected {expected} (True only on exact gfx1250 (12,5,0))"
    )
