# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 bucket-A (A2): MX-scale / swizzle reject-guard capabilities.

Solution.py gates three MX-scale / swizzle rejects on the ISA; each is now a named archCap
(one cap per feature, mixed polarity):

  - SupportsNoSwizzleMxScale (negative, (12,5,0) and (12,5,1))
      _deriveAndValidateMXScaleLayoutAndTransport rejects MXScaleFormat=NoSwizzle on gfx1250/gfx1251:
      their MX scales must be swizzled (InMemorySwizzle via TDM). Mirrors
      state["ISA"] in {(12,5,0),(12,5,1)}, so it is False on (12,5,0) and (12,5,1) and True everywhere else.

  - SupportsSubtileSwizzleTensor (negative, (12,5) wide)
      assignProblemIndependentDerivedParameters rejects SwizzleTensorA/B under UseSubtileImpl on
      gfx1250 (that combination is validated on gfx950 only). Mirrors isa[:2] == (12,5), so it is
      False on all of (12,5) and True everywhere else.

  - SupportsOneSidedMxScale (positive, (12,5) wide)
      assignDerivedParameters rejects one-sided (decoupled) MX scales off gfx1250: only gfx1250 TDM
      kernels implement them. Mirrors isa[:2] != (12,5), so it is True only on (12,5).

The A/B harness is gfx1250-only, so it exercises the gfx1250 side of all three directly; the
other arches (cap True for the two negative caps, cap False for the positive one) are pinned here.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the caps are read directly.
"""

import pytest

import rocisa

# The arches the three MX/swizzle caps are checked against.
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


def _expected_no_swizzle(isa):
    # negative: both (12,5,0) and (12,5,1) must swizzle -> False on both
    return 0 if isa in ((12, 5, 0), (12, 5, 1)) else 1


def _expected_subtile_swizzle(isa):
    # negative, (12,5) wide: False on all of (12,5)
    return 0 if isa[:2] == (12, 5) else 1


def _expected_one_sided(isa):
    # positive, (12,5) wide: True only on (12,5)
    return 1 if isa[:2] == (12, 5) else 0


_CAPS = [
    ("SupportsNoSwizzleMxScale", _expected_no_swizzle),
    ("SupportsSubtileSwizzleTensor", _expected_subtile_swizzle),
    ("SupportsOneSidedMxScale", _expected_one_sided),
]


@pytest.mark.parametrize("cap, expected_fn", _CAPS, ids=lambda v: v if isinstance(v, str) else "")
@pytest.mark.parametrize("isa", _ISAS, ids=lambda v: str(v))
def test_mx_scale_swizzle_caps(cap, expected_fn, isa):
    caps = rocisa.archCapsForIsa(isa)
    expected = expected_fn(isa)
    assert caps[cap] == expected, (
        f"{cap} on gfx{isa} = {caps[cap]}, expected {expected}"
    )
