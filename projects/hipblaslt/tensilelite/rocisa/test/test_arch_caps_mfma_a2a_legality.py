# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 bucket-A (A4): MFMA / FusedA2A instruction-legality reject-guard capabilities.

Solution.py's assignDerivedParameters gates three instruction-legality rejects on the ISA; each is
now a named archCap (one cap per feature, mixed polarity):

  - SupportsFusedA2A (positive, (9,4)/(9,5)/(12,5) wide)
      the non-Gemm (A2AGemm) FusedA2A variant. The SdmaPacketEmitter packet layout started gfx9-only
      (gfx94x/gfx95x); gfx1250 was admitted via its TDM-load / gfx1250 SdmaPacketEmitter arms
      (#17369), so it now mirrors isa[:2] in {(9,4),(9,5),(12,5)}, True on gfx94x/gfx95x/gfx1250.

  - SupportsGemmA2A (positive, (9,4)/(9,5)/(12,5) wide)
      the GemmA2A variant additionally runs on gfx1250. Mirrors isa[:2] in {(9,4),(9,5),(12,5)},
      so True on gfx94x/gfx95x/gfx1250.

  - SupportsSmallKInt8Mfma (negative, (9,4) wide)
      v_mfma_i32_32x32x8 / v_mfma_i32_16x16x16 were deprecated on gfx94x. Mirrors isa[:2]==(9,4),
      so False only on gfx94x and True everywhere else.

  - SupportsMfma4x4x4x4 (positive, exact (9,0,10))
      the [4,4,4,4] MFMA shape (double, ScheduleIterAlg=3) is enabled only on gfx90a. Mirrors
      state["ISA"]==(9,0,10), so True only on exactly (9,0,10).

The A/B harness is gfx1250-only; gfx1250 now admits A2AGemm (SupportsFusedA2A=True, as GemmA2A),
with SupportsSmallKInt8Mfma=True and SupportsMfma4x4x4x4=False, so the gfx9 sides are pinned here
while A/B confirms the gfx1250 branch stays byte-identical.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the caps are read directly.
"""

import pytest

import rocisa

_ISAS = [
    (9, 0, 10),
    (9, 4, 0),
    (9, 4, 2),
    (9, 5, 0),
    (9, 5, 1),
    (10, 3, 0),
    (11, 0, 0),
    (12, 0, 0),
    (12, 5, 0),
]


def _expected_fused_a2a(isa):
    # positive, (9,4)/(9,5)/(12,5) wide (A2AGemm admitted on gfx1250 via TDM loads, #17369)
    return 1 if isa[:2] in ((9, 4), (9, 5), (12, 5)) else 0


def _expected_gemm_a2a(isa):
    # positive, (9,4)/(9,5)/(12,5) wide
    return 1 if isa[:2] in ((9, 4), (9, 5), (12, 5)) else 0


def _expected_small_k_int8(isa):
    # negative, (9,4) wide: False only on gfx94x
    return 0 if isa[:2] == (9, 4) else 1


def _expected_mfma_4x4x4x4(isa):
    # positive, exact (9,0,10)
    return 1 if isa == (9, 0, 10) else 0


_CAPS = [
    ("SupportsFusedA2A", _expected_fused_a2a),
    ("SupportsGemmA2A", _expected_gemm_a2a),
    ("SupportsSmallKInt8Mfma", _expected_small_k_int8),
    ("SupportsMfma4x4x4x4", _expected_mfma_4x4x4x4),
]


@pytest.mark.parametrize("cap, expected_fn", _CAPS, ids=lambda v: v if isinstance(v, str) else "")
@pytest.mark.parametrize("isa", _ISAS, ids=lambda v: str(v))
def test_mfma_a2a_legality_caps(cap, expected_fn, isa):
    caps = rocisa.archCapsForIsa(isa)
    expected = expected_fn(isa)
    assert caps[cap] == expected, (
        f"{cap} on gfx{isa} = {caps[cap]}, expected {expected}"
    )
