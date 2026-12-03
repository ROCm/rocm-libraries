# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the fp8->f16 convert composites (W5-S3).

``Components/LocalRead.py`` (ConvertAfterDS + bpe!=bpeDS) emits three arch-neutral
pseudo ops instead of per-site ``if asmCaps`` branches; each composite's
``setupInstructions()`` picks the real convert sequence from ``getAsmCaps()``:

  * ``CvtFp8ToF16Pack``      - UnrollMajorLDS main site (paired Pk, dstLo+dstHi).
  * ``CvtFp8ToF16Single``    - lrvwTile==1 (single element, byte/half parity).
  * ``CvtFp8ToF16PkInplace`` - lrvwTile==2/4/8 (in-place Pk; sfOpSel distinguishes
                               lrvwTile==2 (explicit op_sel) from 4/8 (no op_sel)).

Three caps branches, checked in this priority order (mirrors the C++):
  1. ``Hascvtf16_fp8_sf32`` (gfx950) -> v_cvt_scalef32_* with unit scale 0x3f800000.
  2. ``HasCvtFP8toF16``     (gfx12/gfx1250, not sf32) -> v_cvt_f16_fp8 /
     v_cvt_scalef32_pk_f16_fp8 (legacy no-scale path, unit scale substituted).
  3. otherwise             (gfx942) -> emulated v_cvt_pk_f32_fp8 + v_cvt_f16_f32.

The composites read the *C++* rocIsa singleton caps (populated by init_rocisa via
the real assembler), so this test initializes each arch, reads its actual caps,
and asserts the expansion matches whichever branch those caps select -- robust to
toolchain differences while still verifying the C++ branch logic end to end.
CPU-only (codegen, no GPU).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

import rocisa  # noqa: E402
from rocisa.container import vgpr  # noqa: E402
from rocisa.instruction import (  # noqa: E402
    CvtFp8ToF16Pack,
    CvtFp8ToF16PkInplace,
    CvtFp8ToF16Single,
)

pytestmark = pytest.mark.unit

# (arch, wavesize) -- one per expected caps branch.
_ARCHES = [("gfx950", 64), ("gfx942", 64), ("gfx1250", 32)]

# Expected mnemonic sequence per branch for each composite.
_PACK = {
    "sf32": ["v_cvt_scalef32_pk_f16_fp8"] * 2,
    "cvtfp8": ["v_cvt_scalef32_pk_f16_fp8"] * 2,
    "fallback": ["v_cvt_pk_f32_fp8", "v_cvt_f16_f32", "v_cvt_f16_f32",
                 "v_cvt_pk_f32_fp8", "v_cvt_f16_f32", "v_cvt_f16_f32"],
}
_SINGLE = {
    "sf32": ["v_cvt_scalef32_f16_fp8"],
    "cvtfp8": ["v_cvt_f16_fp8"],
    "fallback": ["v_cvt_f32_fp8", "v_cvt_f16_f32"],
}
_PKINPLACE = {
    "sf32": ["v_cvt_scalef32_pk_f16_fp8"],
    "cvtfp8": ["v_cvt_scalef32_pk_f16_fp8"],
    "fallback": ["v_cvt_pk_f32_fp8", "v_cvt_f16_f32", "v_cvt_f16_f32"],
}


def _caps():
    return dict(rocisa.rocIsa.getInstance().getAsmCaps())


def _branch(caps):
    """Which setupInstructions() branch the caps select (C++ priority order)."""
    if caps.get("Hascvtf16_fp8_sf32"):
        return "sf32"
    if caps.get("HasCvtFP8toF16"):
        return "cvtfp8"
    return "fallback"


def _expand(op):
    return [str(i) for i in op.getInstructions()]


def _mnemonics(insts):
    return [s.split()[0] for s in insts]


def _norm(insts):
    """Strip spaces so op_sel/byte_sel substring checks are spacing-insensitive."""
    return [s.replace(" ", "") for s in insts]


def _pack():
    return CvtFp8ToF16Pack(dstLo=vgpr(0), dstHi=vgpr(1), src=vgpr(4),
                           cvtTemp=vgpr(10, 2), comment="convert fp8 to f16")


def _single(isEven):
    return CvtFp8ToF16Single(dst=vgpr(0), src=vgpr(4), isEven=isEven,
                             comment="convert fp8 to f16")


def _pkinplace(sfOpSel):
    return CvtFp8ToF16PkInplace(dst=vgpr(0), cvtTemp=vgpr(10, 2), sfOpSel=sfOpSel,
                                comment="convert F8 to F16")


# ---------------------------------------------------------------------------
# Coverage guard: the three arches must collectively exercise all three
# branches, so none silently goes untested if a toolchain changes the mapping.
# ---------------------------------------------------------------------------
def test_all_three_branches_reachable():
    seen = {}
    for arch, wave in _ARCHES:
        init_rocisa(arch, wave)
        seen[arch] = _branch(_caps())
    assert set(seen.values()) == {"sf32", "cvtfp8", "fallback"}, seen


# ---------------------------------------------------------------------------
# Per-op mnemonic sequence, every arch/branch.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_pack_sequence(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps())
    insts = _expand(_pack())
    assert _mnemonics(insts) == _PACK[branch], (arch, branch, insts)


@pytest.mark.parametrize("arch,wave", _ARCHES)
@pytest.mark.parametrize("isEven", [True, False])
def test_single_sequence(arch, wave, isEven):
    init_rocisa(arch, wave)
    branch = _branch(_caps())
    insts = _expand(_single(isEven))
    assert _mnemonics(insts) == _SINGLE[branch], (arch, branch, isEven, insts)


@pytest.mark.parametrize("arch,wave", _ARCHES)
@pytest.mark.parametrize("sfOpSel", [[], [0, 0, 0, 0]])
def test_pkinplace_sequence(arch, wave, sfOpSel):
    init_rocisa(arch, wave)
    branch = _branch(_caps())
    insts = _expand(_pkinplace(sfOpSel))
    assert _mnemonics(insts) == _PKINPLACE[branch], (arch, branch, sfOpSel, insts)


# ---------------------------------------------------------------------------
# Modifier detail: op_sel (Hi/Lo) on the paired Pack main site.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_pack_op_sel(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps())
    norm = _norm(_expand(_pack()))
    if branch == "sf32":
        assert "op_sel:[1,0,0,0]" in norm[0], norm
        assert "op_sel:[0,0,0,0]" in norm[1], norm
    elif branch == "cvtfp8":
        assert "op_sel:[1,0]" in norm[0], norm
        assert "op_sel:[0,0]" in norm[1], norm


# ---------------------------------------------------------------------------
# Unit scale (0x3f800000 == 1.0f) substituted on both scale paths.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_pack_unit_scale(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps())
    if branch in ("sf32", "cvtfp8"):
        joined = " ".join(_expand(_pack()))
        # Rendered either as hex or its u32 decimal (1065353216).
        assert "0x3f800000" in joined or "1065353216" in joined, joined


# ---------------------------------------------------------------------------
# Single: even/odd parity picks a different source byte / dst half.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_single_parity(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps())
    even = _norm(_expand(_single(True)))
    odd = _norm(_expand(_single(False)))
    if branch == "sf32":
        assert "op_sel:[0,0,0,0]" in even[0], even
        assert "op_sel:[0,0,1,0]" in odd[0], odd
    elif branch == "cvtfp8":
        assert "byte_sel" in even[0], even
        assert even[0] != odd[0], (even, odd)
    else:  # fallback: dst half (f32->f16) differs between even/odd
        assert even[-1] != odd[-1], (even, odd)


# ---------------------------------------------------------------------------
# PkInplace sfOpSel: empty (lrvwTile 4/8) => NO op_sel modifier; [0,0,0,0]
# (lrvwTile 2) => explicit op_sel. This pins the byte-identity split the
# writer relied on (VOP3PModifiers prints op_sel only when non-empty).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_pkinplace_sfopsel_split(arch, wave):
    init_rocisa(arch, wave)
    if _branch(_caps()) != "sf32":
        pytest.skip("sfOpSel only steers the Hascvtf16_fp8_sf32 branch")
    empty = _norm(_expand(_pkinplace([])))
    explicit = _norm(_expand(_pkinplace([0, 0, 0, 0])))
    assert "op_sel" not in empty[0], empty
    assert "op_sel:[0,0,0,0]" in explicit[0], explicit
