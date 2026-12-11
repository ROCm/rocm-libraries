# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 (13a): HasDotInstructionHalf / HasDotInstructionBF16 mirror the UseDotInstruction gate.

The non-MFMA HPA dot2 (v_dot2) path is available per data type on different arch sets:
  - half: gfx942 (9,4,2), gfx950 (9,5,0), and any gfx11 (Navi3)
  - bf16: gfx950 (9,5,0) and any gfx11 -- gfx942 has NO bf16 dot2
SolutionStructs/Solution.py's UseDotInstruction derivation used to spell this as
(ISA==(9,4,2) && half) || ((ISA==(9,5,0) || ISA[0]==11) && (bf16||half)); it now reads the two
HasDotInstruction{Half,BF16} archCaps so the arch literals live only in hardware_caps.hpp.

These are version-gated (mirror) caps, byte-identical to the old literal split by construction.
The A/B harness is gfx1250-only (both caps False there, EnableMatrixInstruction path), so the
dot2-enabling arches (gfx942/gfx950/gfx11) are covered here instead.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the caps are checked directly.
"""

import pytest

import rocisa

# isa, expected (HasDotInstructionHalf, HasDotInstructionBF16)
_CASES = [
    ((9, 0, 8),  (0, 0)),
    ((9, 0, 10), (0, 0)),
    ((9, 4, 2),  (1, 0)),  # gfx942: half dot2 only, no bf16
    ((9, 5, 0),  (1, 1)),  # gfx950: half + bf16
    ((10, 3, 0), (0, 0)),
    ((11, 0, 0), (1, 1)),  # gfx11 (Navi3): half + bf16
    ((11, 7, 0), (1, 1)),
    ((12, 0, 0), (0, 0)),
    ((12, 5, 0), (0, 0)),  # gfx1250 uses MFMA/WMMA, not dot2
    ((12, 5, 1), (0, 0)),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_dot_instruction_caps_mirror_arch_dtype_matrix(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    got = (caps["HasDotInstructionHalf"], caps["HasDotInstructionBF16"])
    assert got == expected, (
        f"(HasDotInstructionHalf, HasDotInstructionBF16) on gfx{isa} = {got}, expected {expected} "
        f"(half: gfx942/gfx950/gfx11; bf16: gfx950/gfx11)"
    )
