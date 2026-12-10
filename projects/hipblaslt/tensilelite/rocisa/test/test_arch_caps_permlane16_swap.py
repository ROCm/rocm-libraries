# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: HasPermlane16Swap mirrors the gfx950 permlane16 paired-store shuffle gate.

gfx950 has v_permlane16_swap_b32, so its wave64 MI16 paired dwordx4 stores can assemble the
eight rows with two in-place permlane16 swaps instead of ds_bpermute x4 + s_waitcnt +
v_permlane32_swap x2. Other archs lack the instruction (or the matching lane layout) and keep
the ds_bpermute path. Components/GlobalWriteBatch's plsinStorePermlane16Active used to gate this
on kernel["ISA"] == (9, 5, 0); it now reads the HasPermlane16Swap archCap.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The
A/B harness is gfx1250-only, so it exercises ONLY the ds_bpermute fallback (cap False); the
gfx950 permlane16 branch is covered here instead, pinning the cap True on gfx950 (9,5,0) and
False everywhere else -- including gfx1250 (12,5,0)/(12,5,1) and the other gfx9 steppings.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected HasPermlane16Swap (True only on gfx950 (9,5,0))
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950: the only arch with v_permlane16_swap_b32 paired-store shuffle
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),  # gfx1250 keeps the ds_bpermute + v_permlane32_swap path
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_has_permlane16_swap_mirrors_gfx950(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["HasPermlane16Swap"] == expected, (
        f"HasPermlane16Swap on gfx{isa} = {caps['HasPermlane16Swap']}, "
        f"expected {expected} (True only on gfx950 (9,5,0))"
    )
