# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 bucket-A (A3): gfx950 MX host-pipeline reject-guard capabilities.

Solution.py gates the gfx950 MX (HostPreSwizzle) pipeline on the ISA; each behaviour is now a
named archCap (one cap per feature, both positive-polarity):

  - SupportsHostPreSwizzleMxScale (exact (9,5,0))
      _deriveAndValidateMXScaleLayoutAndTransport both picks HostPreSwizzle as the default MX scale
      format (hasMXBlock + this cap) and rejects HostPreSwizzle off this arch ("only implemented on
      the gfx950 host pipeline"). Mirrors state["ISA"] == (9,5,0), so True only on exactly (9,5,0)
      (NOT (9,5,1)).

  - RequiresSubtileImplForMxScale ((9,5) wide)
      assignProblemIndependentDerivedParameters rejects gfx950 MX solutions that do not set
      UseSubtileImpl ("gfx950 MX requires UseSubtileImpl"). Mirrors isa[:2] == (9,5), so True on all
      of (9,5).

The A/B harness is gfx1250-only (both caps False there), so the gfx950 True side is pinned here;
A/B confirms the gfx1250 branch stays byte-identical.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the caps are read directly.
"""

import pytest

import rocisa

_ISAS = [
    (9, 0, 10),
    (9, 4, 2),
    (9, 5, 0),
    (9, 5, 1),
    (10, 3, 0),
    (11, 0, 0),
    (12, 0, 0),
    (12, 5, 0),
]


def _expected_host_preswizzle(isa):
    # positive, exact (9,5,0): True only on exactly (9,5,0)
    return 1 if isa == (9, 5, 0) else 0


def _expected_requires_subtile(isa):
    # positive, (9,5) wide: True on all of (9,5)
    return 1 if isa[:2] == (9, 5) else 0


_CAPS = [
    ("SupportsHostPreSwizzleMxScale", _expected_host_preswizzle),
    ("RequiresSubtileImplForMxScale", _expected_requires_subtile),
]


@pytest.mark.parametrize("cap, expected_fn", _CAPS, ids=lambda v: v if isinstance(v, str) else "")
@pytest.mark.parametrize("isa", _ISAS, ids=lambda v: str(v))
def test_mx_host_pipeline_caps(cap, expected_fn, isa):
    caps = rocisa.archCapsForIsa(isa)
    expected = expected_fn(isa)
    assert caps[cap] == expected, (
        f"{cap} on gfx{isa} = {caps[cap]}, expected {expected}"
    )
