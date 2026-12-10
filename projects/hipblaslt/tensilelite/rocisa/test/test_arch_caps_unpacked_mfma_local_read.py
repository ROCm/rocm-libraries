# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: HasUnpackedMFMALocalRead mirrors the gfx950 MFMA local-read tile-layout gate.

gfx950's MFMA local-read uses an unpacked/per-element tile layout, so Components/LraTileAssignment
keeps the unroll offset (noUnrollOffset forced False), bumps the fp4 input-per-thread to
MIInputPerThread, and takes the MX unpacked local-read path. It used to gate this on
kernel["ISA"][:2] == (9, 5); it now reads the HasUnpackedMFMALocalRead archCap.

This is kept distinct from HasUnpackedMXScale (which is specifically the MX block-scale operand
layout) even though both key on gfx950 (9,5) today -- two behaviors that happen to share one
arch condition now but may diverge later, so each has its own named cap.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The A/B
harness is gfx1250-only, so it exercises ONLY the non-gfx950 LRA path (cap False); the gfx950
branch is covered here instead, pinning the cap True on gfx950 (9,5) and False everywhere else.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected HasUnpackedMFMALocalRead (True only on gfx950 (9,5))
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950: the unpacked/per-element MFMA local-read tile layout
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_has_unpacked_mfma_local_read_mirrors_gfx950(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["HasUnpackedMFMALocalRead"] == expected, (
        f"HasUnpackedMFMALocalRead on gfx{isa} = {caps['HasUnpackedMFMALocalRead']}, "
        f"expected {expected} (True only on gfx950 (9,5))"
    )
