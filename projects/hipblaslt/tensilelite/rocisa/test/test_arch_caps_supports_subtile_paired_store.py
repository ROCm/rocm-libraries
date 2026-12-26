# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 (bucket-B straggler): SupportsSubtilePairedStore mirrors the gfx950 paired-store gate.

gfx950 can emit the 16-bit subtile fused paired store (_emit16bitSubtilePairedStore: HPA on wave64
via ds_bpermute / permlane16). Other archs cannot, so PostLoopStoreInNll's structural eligibility
requires it. SolutionStructs/Solution.py's assignPostLoopStoreInNll used to gate this on
isa[:2] == (9, 5); it now reads the SupportsSubtilePairedStore archCap.

Minor-wide (9,5). Distinct from HasPermlane16Swap (exact (9,5,0), GlobalWriteBatch's
plsinStorePermlane16Active) -- a related gfx950 store path but a different gate/arch-set, so each
has its own named cap.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The A/B
harness is gfx1250-only (cap False), so the gfx950 True branch is covered here instead.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected SupportsSubtilePairedStore (True only on gfx950 (9,5), minor-wide)
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950: the 16-bit subtile fused paired store
    ((9, 5, 1),  1),  # (9,5) is minor-wide
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_supports_subtile_paired_store_mirrors_gfx950(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["SupportsSubtilePairedStore"] == expected, (
        f"SupportsSubtilePairedStore on gfx{isa} = {caps['SupportsSubtilePairedStore']}, "
        f"expected {expected} (True only on gfx950 (9,5))"
    )
