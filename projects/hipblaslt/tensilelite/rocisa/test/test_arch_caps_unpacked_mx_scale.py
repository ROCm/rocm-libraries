# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: HasUnpackedMXScale mirrors the gfx950 (9,5) MX block-scale layout gate.

gfx950 stores MX (micro-scaling) block-scale operands unpacked (one scale per VGPR), so the
tail-loop K-edge mask zeroes whole scale registers and the MX local-read uses the per-element
layout. gfx1250 packs multiple scales per register (InMemorySwizzle), needing a bit-shift fill
and a different local-read. KernelWriterAssembly's shiftK (the 13190/13286 gfx950 branches and
the 13529/13548/13561 non-gfx950 branches) and Components/LocalRead (isgfx950 -> isgfx950mx)
used to gate this on kernel["ISA"][:2] == (9, 5); they now read the HasUnpackedMXScale archCap.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The
A/B harness is gfx1250-only, so it exercises ONLY the packed (non-gfx950) branches; the gfx950
unpacked branches are covered here instead, pinning the cap True on gfx950 and False everywhere
else (including gfx1250 (12,5,0) and the other gfx9 steppings).

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected HasUnpackedMXScale (True only on gfx950 (9,5))
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950: the only arch with the unpacked MX scale layout
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),  # gfx1250 packs MX scales (InMemorySwizzle) -> False
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_has_unpacked_mx_scale_mirrors_gfx950(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["HasUnpackedMXScale"] == expected, (
        f"HasUnpackedMXScale on gfx{isa} = {caps['HasUnpackedMXScale']}, "
        f"expected {expected} (True only on gfx950 (9,5); gfx1250 packs its MX scales)"
    )
