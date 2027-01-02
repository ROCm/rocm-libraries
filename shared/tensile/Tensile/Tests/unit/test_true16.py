# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for true16 half-select support (mirrors tensilelite rocisa test_true16).

Covers:
  * vgprHalf() / t16() half-select rendering and NoSDWA gating,
  * the cvt*Args / cvt*F8* helpers picking true16 (NoSDWA) vs legacy (SDWA) syntax,
  * the NoSDWA arch cap and the +real-true16 assembler flag,
  * (when an assembler is available) that the emitted text assembles.
"""

import pytest

from Tensile.AsmUtils import HighBitSel, inst, vgpr, sgpr, vgprHalf, t16, \
    cvtF16toF32Args, cvtF32toF16Args, cvtF8toF32, cvtPkF8toF32
from Tensile.Common import GetArchCaps, true16AsmArgs, tryAssembler

TRUE16 = True    # gfx11 / gfx12
LEGACY = False   # gfx9 / gfx10


def test_half_select_render():
    assert vgprHalf(vgpr(0), HighBitSel.LOW) == "v0.l"
    assert vgprHalf(vgpr(0), HighBitSel.HIGH) == "v0.h"
    assert vgprHalf(vgpr("ValuC+3"), HighBitSel.HIGH) == "v[vgprValuC+3].h"
    assert vgprHalf(vgpr(0), HighBitSel.NONE) == "v0"
    assert vgprHalf(vgpr(0), None) == "v0"
    with pytest.raises(AssertionError):
        vgprHalf(vgpr(0, 2), HighBitSel.LOW)        # multi-register range
    with pytest.raises(AssertionError):
        vgprHalf("v0.l", HighBitSel.HIGH)           # already tagged


def test_t16_gating():
    assert t16(vgpr(1), HighBitSel.HIGH, TRUE16) == "v1.h"
    assert t16(vgpr(1), HighBitSel.LOW, TRUE16) == "v1.l"
    # legacy targets and non-VGPR operands pass through untouched
    assert t16(vgpr(1), HighBitSel.HIGH, LEGACY) == "v1"
    assert t16(sgpr(1), HighBitSel.LOW, TRUE16) == "s1"
    assert t16("0x10", HighBitSel.LOW, TRUE16) == "0x10"
    assert t16(1, HighBitSel.LOW, TRUE16) == 1


def test_cvt_f16_to_f32_true16_vs_legacy():
    text = inst(*cvtF16toF32Args(vgpr(0), vgpr(1), HighBitSel.HIGH, TRUE16, "c"))
    assert text.startswith("v_cvt_f32_f16 v0, v1.h")
    assert "src0_sel" not in text

    # legacy output is byte-identical to the pre-true16 emission
    assert inst(*cvtF16toF32Args(vgpr(0), vgpr(1), HighBitSel.HIGH, LEGACY, "")) == \
        inst("v_cvt_f32_f16", vgpr(0), vgpr(1), "src0_sel:WORD_1", "")
    assert inst(*cvtF16toF32Args(vgpr(0), vgpr(1), HighBitSel.LOW, LEGACY, "")) == \
        inst("v_cvt_f32_f16", vgpr(0), vgpr(1), "")


def test_cvt_f32_to_f16_true16_vs_legacy():
    # no sel on true16 defaults to the low half
    assert inst(*cvtF32toF16Args(vgpr(0), vgpr(1), TRUE16)).startswith("v_cvt_f16_f32 v0.l, v1")
    assert inst(*cvtF32toF16Args(vgpr(0), vgpr(1), TRUE16, sel=HighBitSel.HIGH)).startswith("v_cvt_f16_f32 v0.h, v1")

    # no sel on legacy is the plain cvt (unchanged emission)
    assert inst(*cvtF32toF16Args(vgpr(0), vgpr(1), LEGACY, comment="c")) == \
        inst("v_cvt_f16_f32", vgpr(0), vgpr(1), "c")
    assert "dst_sel:WORD_1" in inst(*cvtF32toF16Args(vgpr(0), vgpr(1), LEGACY, sel=HighBitSel.HIGH))


def test_cvt_f8_true16_vs_legacy():
    for b in range(4):
        assert "byte_sel:%u" % b in cvtF8toF32(vgpr(0), vgpr(1), b, False, TRUE16)
        assert "src0_sel:BYTE_%u" % b in cvtF8toF32(vgpr(0), vgpr(1), b, False, LEGACY)
    assert cvtF8toF32(vgpr(0), vgpr(1), 0, True, TRUE16).startswith("v_cvt_f32_bf8 ")

    assert cvtPkF8toF32(vgpr(4, 2), vgpr(1), HighBitSel.HIGH, False, TRUE16).startswith("v_cvt_pk_f32_fp8 v[4:5], v1.h")
    assert cvtPkF8toF32(vgpr(4, 2), vgpr(1), HighBitSel.LOW, True, TRUE16).startswith("v_cvt_pk_f32_bf8 v[4:5], v1.l")
    legacyHi = cvtPkF8toF32(vgpr(4, 2), vgpr(1), HighBitSel.HIGH, False, LEGACY)
    assert "src0_sel:WORD_1" in legacyHi and ".h" not in legacyHi
    assert "src0_sel" not in cvtPkF8toF32(vgpr(4, 2), vgpr(1), HighBitSel.LOW, False, LEGACY)


@pytest.mark.parametrize("isa,noSDWA", [((9, 4, 2), False), ((10, 3, 0), False),
                                         ((11, 0, 0), True), ((12, 0, 1), True)])
def test_arch_caps_and_asm_flags(isa, noSDWA):
    assert GetArchCaps(isa)["NoSDWA"] == noSDWA
    assert ("+real-true16" in true16AsmArgs(isa)) == noSDWA


def _assembles(isa, lines):
    src = ".text\n.set vgprValuC, 8\n" + "".join(lines)
    return tryAssembler(isa, src, False, "-mno-wavefrontsize64")


def test_emitted_text_assembles(useGlobalParameters):
    with useGlobalParameters() as g:
        if not g.get("AssemblerPath"):
            pytest.skip("no assembler available")
        f16 = [
            inst(*cvtF16toF32Args(vgpr(0), vgpr(1), HighBitSel.HIGH, TRUE16, "")),
            inst(*cvtF16toF32Args(vgpr(0), vgpr(1), HighBitSel.LOW, TRUE16, "")),
            inst(*cvtF32toF16Args(vgpr("ValuC+1"), vgpr("ValuC+1"), TRUE16, comment="")),
            inst("v_cmp_ne_u16", "vcc_lo", t16(vgpr(2), HighBitSel.LOW, TRUE16),
                 t16(vgpr(3), HighBitSel.LOW, TRUE16), ""),
        ]
        f8 = [cvtF8toF32(vgpr(0), vgpr(1), b, bf8, TRUE16) for b in range(4) for bf8 in (False, True)] + \
             [cvtPkF8toF32(vgpr(4, 2), vgpr(1), s, bf8, TRUE16)
              for s in (HighBitSel.LOW, HighBitSel.HIGH) for bf8 in (False, True)]
        assert _assembles((11, 0, 0), f16)
        assert _assembles((12, 0, 1), f16 + f8)

        legacy = [
            inst(*cvtF16toF32Args(vgpr(0), vgpr(1), HighBitSel.HIGH, LEGACY, "")),
            inst(*cvtF32toF16Args(vgpr(0), vgpr(1), LEGACY, sel=HighBitSel.HIGH)),
        ] + [cvtF8toF32(vgpr(0), vgpr(1), b, False, LEGACY) for b in range(4)] + \
            [cvtPkF8toF32(vgpr(4, 2), vgpr(1), s, False, LEGACY) for s in (HighBitSel.LOW, HighBitSel.HIGH)]
        assert _assembles((9, 4, 2), legacy)
