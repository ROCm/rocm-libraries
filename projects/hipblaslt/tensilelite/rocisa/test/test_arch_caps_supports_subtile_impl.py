# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: SupportsSubtileImpl mirrors the gfx950/gfx1250 UseSubtileImpl availability gate.

The subtile implementation (its own main-loop scheduler, edge masking and storeD path, see
Components/Subtile) is only implemented on gfx950 and gfx1250, so SolutionStructs/Solution.py
forces UseSubtileImpl off (ignoring the user request) on every other arch. It used to spell this
as (isa[:2] == (9,5)) or (isa[:2] == (12,5)); it now reads the SupportsSubtileImpl archCap.

Minor-wide on each: (9,5) and (12,5). The gfx950-MX and gfx1250-SwizzleTensor reject() guards
nearby read the *derived* UseSubtileImpl, not the arch, so they are unaffected.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The A/B
harness is gfx1250-only (cap True there), so the gfx1250 enable path is exercised directly; the
gfx950 True branch and every other-arch False branch are pinned here.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected SupportsSubtileImpl (True only on gfx950 (9,5) and gfx1250 (12,5), minor-wide)
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950
    ((9, 5, 1),  1),  # (9,5) is minor-wide
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 1),  # gfx1250
    ((12, 5, 1), 1),  # (12,5) is minor-wide
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_supports_subtile_impl_mirrors_gfx950_gfx1250(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["SupportsSubtileImpl"] == expected, (
        f"SupportsSubtileImpl on gfx{isa} = {caps['SupportsSubtileImpl']}, "
        f"expected {expected} (True only on gfx950 (9,5) and gfx1250 (12,5))"
    )
