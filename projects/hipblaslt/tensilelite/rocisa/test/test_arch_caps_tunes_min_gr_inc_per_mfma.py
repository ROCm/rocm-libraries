# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 (bucket-B straggler): TunesMinGRIncPerMfma mirrors the gfx950 MinGRIncPerMfma gate.

gfx950 raises the minimum global-read-increment instructions per MFMA (to 2, or 3 for MX /
small MI16 tiles) so the GR advance keeps pace with the MFMA issue rate; other archs keep the
default of 1. SolutionStructs/Solution.py's MinGRIncPerMfma auto-derivation used to gate this on
isa == (9, 5, 0); it now reads the TunesMinGRIncPerMfma archCap.

Exact (9,5,0). This is a version-gated (mirror) cap, byte-identical to the old literal by
construction. The A/B harness is gfx1250-only (cap False), so the gfx950 True branch is covered
here instead.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected TunesMinGRIncPerMfma (True only on exact gfx950 (9,5,0))
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950: raise min GR-inc per MFMA
    ((9, 5, 1),  0),  # exact (9,5,0) only
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_tunes_min_gr_inc_per_mfma_mirrors_gfx950(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["TunesMinGRIncPerMfma"] == expected, (
        f"TunesMinGRIncPerMfma on gfx{isa} = {caps['TunesMinGRIncPerMfma']}, "
        f"expected {expected} (True only on exact gfx950 (9,5,0))"
    )
