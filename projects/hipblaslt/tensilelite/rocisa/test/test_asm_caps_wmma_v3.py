# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4/② LocalRead LDS-offset gate: HasWMMA_V3 is the capability behind (12, 5).

Components/LocalRead.py used to pick the WMMA-V3 LDS-offset formula with a
``kernel["ISA"][:2] == (12, 5)`` literal -- which selects gfx1250 AND gfx1251, both
being gfx125x -- and it now gates on the ``HasWMMA_V3`` asm cap
(``tryAssembler("v_wmma_f32_16x16x32_bf16 ...")`` in rocisa hardware_caps.hpp).

That swap is behaviour-preserving (equivalent to develop) only if the cap is true on
exactly the arches the literal selected: the whole (12, 5) pair, not just gfx1250.
gfx1250 is covered by the byte-identical A/B harness; this test covers the equivalence
on gfx1251 (the other (12, 5) stepping) plus the arches the harness cannot reach
(gfx9xx / gfx10 / gfx11 / gfx117x / gfx1200), asserting
``HasWMMA_V3 <=> isa[:2] == (12, 5)``.
"""

import os
import shutil

import pytest

import rocisa

# The (major, minor) the old ``kernel["ISA"][:2] == (12, 5)`` literal selected: it is a
# *pair* of steppings, gfx1250 (12, 5, 0) and gfx1251 (12, 5, 1), not just gfx1250.
_WMMA_V3_ISA = (12, 5)

# The arches the literal selected (gfx1250 AND gfx1251) plus the ones A/B cannot reach.
_ISAS = [
    (9, 0, 10),
    (9, 4, 2),
    (9, 5, 0),
    (10, 3, 0),
    (11, 0, 0),
    (11, 7, 0),
    (12, 0, 0),
    (12, 5, 0),
    (12, 5, 1),
]


def _assembler():
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    found = shutil.which("amdclang++", path=search_path)
    if not found:
        pytest.skip("no amdclang++ under ROCM_PATH")
    return found


@pytest.mark.parametrize("isa", _ISAS, ids=lambda v: "gfx%d%d%d" % v)
def test_has_wmma_v3_iff_gfx125x(isa):
    ri = rocisa.rocIsa.getInstance()
    prev = ri.getKernel()
    ri.init(isa, _assembler(), False)
    try:
        caps = dict(ri.getIsaInfo(isa).asmCaps)
        has_v3 = bool(caps.get("HasWMMA_V3", 0))
        expected = tuple(isa)[:2] == _WMMA_V3_ISA
        assert has_v3 == expected, (
            f"HasWMMA_V3 on gfx{isa} = {has_v3}, expected {expected} "
            f"(must mirror the old kernel['ISA'][:2] == (12, 5) LocalRead gate, "
            f"which selected gfx1250 AND gfx1251)"
        )
    finally:
        ri.setKernel(tuple(prev.isa), prev.wavefrontSize)
