# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 bucket-A (A1): gfx1250 problem-shape reject-guard capabilities.

Solution.py's assignProblemIndependentDerivedParameters rejects four problem shapes on gfx1250
(its TDM kernel / kernarg-loader / conversion helpers cannot express them):
  - StridedBatched=False (general batch)   -> SupportsNonStridedBatched
  - Batched=False                          -> SupportsNonBatched
  - ProblemType UseInitialStridesCD=True   -> SupportsInitialStridesCD
  - ProblemType UseInitialStridesAB=True   -> SupportsInitialStridesAB

Each used to be spelled as tuple(state["ISA"])[:2] == (12, 5); the guards now read these
negative-polarity archCaps (True everywhere EXCEPT gfx1250 (12,5)). One cap per feature so they
can diverge; today they share the same arch condition.

These are version-gated (mirror) caps, byte-identical to the old literals by construction. The
A/B harness is gfx1250-only, so it exercises exactly the False branch (where the rejects fire);
every other arch (cap True, no reject) is pinned here.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the caps are checked directly.
"""

import pytest

import rocisa

_CAPS = [
    "SupportsNonStridedBatched",
    "SupportsNonBatched",
    "SupportsInitialStridesCD",
    "SupportsInitialStridesAB",
]

# isa, expected (True everywhere except gfx1250 (12,5), minor-wide)
_CASES = [
    ((9, 0, 10), 1),
    ((9, 4, 2),  1),
    ((9, 5, 0),  1),
    ((10, 3, 0), 1),
    ((11, 0, 0), 1),
    ((12, 0, 0), 1),  # gfx1200 is NOT gfx1250 -> still supported
    ((12, 5, 0), 0),  # gfx1250: the four shapes are rejected
    ((12, 5, 1), 0),  # (12,5) is minor-wide
]


@pytest.mark.parametrize("cap", _CAPS)
@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_gfx1250_problem_shape_caps(cap, isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps[cap] == expected, (
        f"{cap} on gfx{isa} = {caps[cap]}, expected {expected} "
        f"(True everywhere except gfx1250 (12,5))"
    )
