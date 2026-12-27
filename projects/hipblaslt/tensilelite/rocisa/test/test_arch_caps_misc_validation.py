# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 bucket-A (A5): misc-validation reject-guard capabilities.

Solution.py gates two more validation rejects on the ISA; each is now a named archCap (one cap per
feature, both positive-polarity):

  - SupportsOutputPeerD (exact (12,5,0))
      outputPeerDUnmet lists OutputPeerD's second-D (system-scope) store as validated only on
      gfx1250. Mirrors state["ISA"] == (12,5,0), so True only on exactly (12,5,0). Read via the pure
      rocisa.archCapsForIsa (outputPeerDUnmet is a @staticmethod with no isaInfoMap).

  - AppliesFp4Fp6WmmaRestrictions (positive, (12,5) wide)
      assignDerivedParameters applies the gfx1250 Assembly fp4/fp6 (WMMA) edge/tail restrictions
      (element-multiple pins, LDSTr requirements, fp4 32x16 opcode gate). Mirrors isa[:2] == (12,5),
      so True on all of (12,5).

The third A5 site (depthUIteration's _WaveTileContiguousA "supported" check) reuses the existing
UsesWaveTileContiguousAMapping cap (same exact (12,5,0) feature), covered by
test_arch_caps_wave_tile_contiguous_a.py -- no new cap here.

The A/B harness is gfx1250-only; both caps take their gfx1250 value there (SupportsOutputPeerD and
AppliesFp4Fp6WmmaRestrictions both True on (12,5,0)), so the non-gfx1250 False side is pinned here.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the caps are read directly.
"""

import pytest

import rocisa

_ISAS = [
    (9, 0, 10),
    (9, 4, 2),
    (9, 5, 0),
    (10, 3, 0),
    (11, 0, 0),
    (12, 0, 0),
    (12, 5, 0),
    (12, 5, 1),
]


def _expected_output_peer_d(isa):
    # positive, exact (12,5,0): True only on exactly (12,5,0)
    return 1 if isa == (12, 5, 0) else 0


def _expected_fp4fp6_restrictions(isa):
    # positive, (12,5) wide: True on all of (12,5)
    return 1 if isa[:2] == (12, 5) else 0


_CAPS = [
    ("SupportsOutputPeerD", _expected_output_peer_d),
    ("AppliesFp4Fp6WmmaRestrictions", _expected_fp4fp6_restrictions),
]


@pytest.mark.parametrize("cap, expected_fn", _CAPS, ids=lambda v: v if isinstance(v, str) else "")
@pytest.mark.parametrize("isa", _ISAS, ids=lambda v: str(v))
def test_misc_validation_caps(cap, expected_fn, isa):
    caps = rocisa.archCapsForIsa(isa)
    expected = expected_fn(isa)
    assert caps[cap] == expected, (
        f"{cap} on gfx{isa} = {caps[cap]}, expected {expected}"
    )
