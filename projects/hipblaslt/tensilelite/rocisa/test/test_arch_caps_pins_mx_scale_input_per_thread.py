# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: PinsMxScaleInputPerThread mirrors the gfx950 MXF4-subtile scale-input gate.

gfx950's MXF4 subtile scale path reads exactly one scale per thread per MFMA, so
SolutionStructs/Solution.py pins MIInputPerThreadMXSA/B to 1 (which collapses
LocalReadVectorWidthMXS). Doing this for every MX kernel would drop gfx1250 MX-fp8 below one
tile per scale read and make those kernels fail to generate, so it is restricted to gfx950. It
used to gate this on tuple(state["ISA"])[:2] == (9, 5) (alongside isMxf4SubtilePath); it now
reads the PinsMxScaleInputPerThread archCap.

This is kept distinct from HasUnpackedMXScale (MX block-scale operand layout) and
HasUnpackedMFMALocalRead (MFMA local-read tile layout) even though all three key on gfx950 (9,5)
today -- three behaviors that happen to share one arch condition now but may diverge later, so
each has its own named cap.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The A/B
harness is gfx1250-only, so it exercises ONLY the non-gfx950 derivation (cap False); the gfx950
branch is covered here instead, pinning the cap True on gfx950 (9,5) and False everywhere else.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected PinsMxScaleInputPerThread (True only on gfx950 (9,5), minor-wide)
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950: pin one scale per thread on the MXF4 subtile path
    ((9, 5, 1),  1),  # (9,5) is minor-wide, mirroring the old [:2] == (9, 5)
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),  # gfx1250 MX-fp8 must NOT be pinned (would fail to generate)
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_pins_mx_scale_input_per_thread_mirrors_gfx950(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["PinsMxScaleInputPerThread"] == expected, (
        f"PinsMxScaleInputPerThread on gfx{isa} = {caps['PinsMxScaleInputPerThread']}, "
        f"expected {expected} (True only on gfx950 (9,5))"
    )
