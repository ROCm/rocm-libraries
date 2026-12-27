# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: UsesNaviWmmaInputPerThread mirrors the Navi WMMA MIInputPerThread range gate.

Navi (gfx10 / gfx11, up to and including (11,5,3)) WMMA reads MIInputPerThread == mi[2]
(MatrixInstK) per thread, instead of the MFMA mi[0]*mi[2]*mi[3]/wavefrontSize formula used
everywhere else. SolutionStructs/Validators/MatrixInstruction.py used to spell this as
IsaVersion(10,0,0) <= isa <= IsaVersion(11,5,3) in three places (the derivation and its two
validation asserts); it now reads the UsesNaviWmmaInputPerThread archCap.

gfx12 WMMA (HasWMMA_V3) is deliberately EXCLUDED by the (11,5,3) upper bound -- it takes the
MFMA-style count. The cap models only the version range; the orthogonal (not HasMFMA) && HasWMMA
gate stays in Python.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The A/B
harness is gfx1250-only (cap False), so the gfx10/gfx11 True branch is covered here instead,
pinning the inclusive (10,0,0)..(11,5,3) range and both boundaries.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected UsesNaviWmmaInputPerThread (True only on (10,0,0) <= isa <= (11,5,3))
_CASES = [
    ((9, 4, 2),  0),
    ((9, 5, 0),  0),
    ((10, 0, 0), 1),  # lower bound, inclusive
    ((10, 3, 0), 1),
    ((11, 0, 0), 1),
    ((11, 5, 0), 1),
    ((11, 5, 3), 1),  # upper bound, inclusive
    ((11, 5, 4), 0),  # just past the upper bound
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),  # gfx12 WMMA_V3 takes the MFMA-style count, not this path
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_uses_navi_wmma_input_per_thread_mirrors_range(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["UsesNaviWmmaInputPerThread"] == expected, (
        f"UsesNaviWmmaInputPerThread on gfx{isa} = {caps['UsesNaviWmmaInputPerThread']}, "
        f"expected {expected} (True only on (10,0,0) <= isa <= (11,5,3))"
    )
