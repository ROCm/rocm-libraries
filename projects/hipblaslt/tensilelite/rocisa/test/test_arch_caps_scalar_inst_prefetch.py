# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: HasScalarInstPrefetch mirrors the exact (12,5,0) scalar-prefetch gate.

gfx1250 has s_prefetch_inst[_pc_rel] software instruction prefetch, a no-op unless
MODE.SCALAR_PREFETCH_EN (hwreg 1, bit 24) is set. KernelWriter used to gate -- on
self.states.version == (12, 5, 0) -- four things: the scalarPrefetchEnable s_setreg,
two resolveSwInstructionPrefetch isGfx1250 arguments, and the abs-base SGPR-triple
reservation. They now read the HasScalarInstPrefetch archCap from initArchCaps.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction.
gfx1250 is covered by the A/B harness; this test covers the equivalence on the arches the
harness cannot reach. The important distinction vs the (12,5)-wide caps (NeedsLdsNoopAtomic,
PacksSrdNumRecordsIntoSrd1) is that scalar prefetch is pinned to the SINGLE stepping
(12,5,0): gfx1251 (12,5,1) is NOT treated as having it, so this test pins (12,5,1) -> False.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected HasScalarInstPrefetch (True ONLY on exactly gfx1250 (12,5,0))
_CASES = [
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  0),
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 0, 1), 0),
    ((12, 5, 0), 1),  # gfx1250: the only arch with s_prefetch_inst
    ((12, 5, 1), 0),  # gfx1251: explicitly NOT gfx1250 -- exact-stepping gate
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_has_scalar_inst_prefetch_mirrors_12_5_0(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["HasScalarInstPrefetch"] == expected, (
        f"HasScalarInstPrefetch on gfx{isa} = {caps['HasScalarInstPrefetch']}, "
        f"expected {expected} (True only on exactly (12,5,0); gfx1251 must be False)"
    )
