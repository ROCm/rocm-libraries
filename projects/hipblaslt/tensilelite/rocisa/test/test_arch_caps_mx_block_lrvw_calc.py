# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 bucket-B straggler: the gfx950 MX-block LocalReadVectorWidth derivation capability.

depthUIteration picks calLRVWFor950MX() (the gfx950 MX-block LocalReadVectorWidth derivation:
6-bit-float widths + MIInputPerThread tie-in) over the generic calLRVW() when the ISA is gfx950
and the problem has MX blocks. The ISA half of that choice is now the UsesMxBlockLrvwCalc archCap:

    if archCaps["UsesMxBlockLrvwCalc"] and (MXBlockA or MXBlockB): calLRVWFor950MX() else calLRVW()

It mirrors state["ISA"] == (9,5,0), so it is True only on exactly (9,5,0) (NOT (9,5,1)). This is a
codegen derivation (not a reject). The A/B harness is gfx1250-only (cap False there), so the
gfx950 True side is pinned here while A/B confirms the gfx1250 branch stays byte-identical.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is read directly.
"""

import pytest

import rocisa

# isa, expected (True only on exactly (9,5,0))
_CASES = [
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),
    ((9, 5, 1),  0),
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_uses_mx_block_lrvw_calc(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["UsesMxBlockLrvwCalc"] == expected, (
        f"UsesMxBlockLrvwCalc on gfx{isa} = {caps['UsesMxBlockLrvwCalc']}, expected {expected} "
        f"(True only on exactly (9,5,0))"
    )
