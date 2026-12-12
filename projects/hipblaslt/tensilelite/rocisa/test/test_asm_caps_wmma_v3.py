# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4/② LocalRead LDS-offset gate: HasWMMA_V3 is the capability behind (12,5).

Components/LocalRead.py used to pick the gfx1250 WMMA-V3 LDS-offset formula with a
``kernel["ISA"][:2] == (12, 5)`` literal; it now gates on the ``HasWMMA_V3`` asm cap
(``tryAssembler("v_wmma_f32_16x16x32_bf16 ...")`` in rocisa hardware_caps.hpp).

That swap is behaviour-preserving only if the cap is true on exactly the arch the
literal selected. gfx1250 is covered by the byte-identical A/B harness; this test
covers the equivalence on the other arches (gfx9xx / gfx10 / gfx11 / gfx117x /
gfx1200) the harness cannot reach, asserting ``HasWMMA_V3 <=> isa == gfx1250``.
"""

import os
import shutil

import pytest

import rocisa

_GFX1250 = (12, 5, 0)

# The arch the literal selected (gfx1250) plus the ones A/B cannot reach.
_ISAS = [
    (9, 0, 10),
    (9, 4, 2),
    (9, 5, 0),
    (10, 3, 0),
    (11, 0, 0),
    (11, 7, 0),
    (12, 0, 0),
    (12, 5, 0),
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
def test_has_wmma_v3_iff_gfx1250(isa):
    ri = rocisa.rocIsa.getInstance()
    prev = ri.getKernel()
    ri.init(isa, _assembler(), False)
    try:
        caps = dict(ri.getIsaInfo(isa).asmCaps)
        has_v3 = bool(caps.get("HasWMMA_V3", 0))
        assert has_v3 == (tuple(isa) == _GFX1250), (
            f"HasWMMA_V3 on gfx{isa} = {has_v3}, expected {tuple(isa) == _GFX1250} "
            f"(must mirror the old (12,5) LocalRead gate)"
        )
    finally:
        ri.setKernel(tuple(prev.isa), prev.wavefrontSize)
