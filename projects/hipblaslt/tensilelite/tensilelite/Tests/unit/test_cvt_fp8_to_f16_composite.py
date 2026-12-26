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

Scalar and packed composites have independent scaled/unscaled caps. gfx950
selects the scaled form with unit scale, gfx125x selects the unscaled form, and
gfx942 uses the FP32 intermediate.

The composites read the *C++* rocIsa singleton caps (populated by init_rocisa via
the real assembler), so this test initializes each arch, reads its actual caps,
and asserts the expansion matches whichever branch those caps select -- robust to
toolchain differences while still verifying the C++ branch logic end to end.
CPU-only (codegen, no GPU).
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from config_harness import assert_assembles, emit_kernels_from_config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

import rocisa  # noqa: E402
from rocisa.container import vgpr  # noqa: E402
from rocisa.instruction import (  # noqa: E402
    CvtFp8ToF16Pack,
    CvtFp8ToF16PkInplace,
    CvtFp8ToF16Single,
)
from tensilelite.Common.Architectures import gfxToIsa  # noqa: E402
from tensilelite.Common.GlobalParameters import globalParameters  # noqa: E402

pytestmark = pytest.mark.unit

# gfx1200 has a packed fallback without SDWA. Its scalar fallback is separate.
_ARCHES = [("gfx950", 64), ("gfx942", 64), ("gfx1250", 32), ("gfx1251", 32)]
_PACKED_ARCHES = [*_ARCHES, ("gfx1200", 32)]
_SCALED_PK = "HasCvtScalePkFP8toF16"
_UNSCALED_PK = "HasCvtPkFP8toF16"

# Expected mnemonic sequence per branch for each composite.
_PACK = {
    "sf32": ["v_cvt_scalef32_pk_f16_fp8"] * 2,
    "cvtfp8": ["v_cvt_pk_f16_fp8"] * 2,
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
    "cvtfp8": ["v_cvt_pk_f16_fp8"],
    "fallback": ["v_cvt_pk_f32_fp8", "v_cvt_f16_f32", "v_cvt_f16_f32"],
}


def _caps():
    return dict(rocisa.rocIsa.getInstance().getAsmCaps())


def _branch(caps, *, packed):
    """Which setupInstructions() branch the caps select (C++ priority order)."""
    if caps[_SCALED_PK if packed else "Hascvtf16_fp8_sf32"]:
        return "sf32"
    if caps[_UNSCALED_PK if packed else "HasCvtFP8toF16"]:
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
@pytest.mark.parametrize("packed", [False, True], ids=["scalar", "packed"])
def test_all_three_branches_reachable(packed):
    seen = {}
    for arch, wave in _PACKED_ARCHES if packed else _ARCHES:
        init_rocisa(arch, wave)
        seen[arch] = _branch(_caps(), packed=packed)
    expected = {"gfx950": "sf32", "gfx942": "fallback", "gfx1250": "cvtfp8", "gfx1251": "cvtfp8"}
    if packed:
        expected["gfx1200"] = "fallback"
    assert seen == expected


@pytest.mark.parametrize("scalar,packed", [
    ("sf32", "fallback"), ("cvtfp8", "fallback"),
    ("fallback", "sf32"), ("fallback", "cvtfp8"),
    ("sf32", "cvtfp8"), ("cvtfp8", "sf32"),
])
def test_scalar_and_packed_select_independently(scalar, packed):
    # Real hardware generally advertises both widths together. Inject opposing
    # caps to catch a packed composite accidentally consulting either scalar cap.
    init_rocisa("gfx942", 64)
    ri = rocisa.rocIsa.getInstance()
    data = ri.getData()
    isa = next(key for key in data if tuple(key) == (9, 4, 2))
    caps, *state = data[isa].__getstate__()
    caps.update({
        "Hascvtf16_fp8_sf32": int(scalar == "sf32"),
        "HasCvtFP8toF16": int(scalar == "cvtfp8"),
        _SCALED_PK: int(packed == "sf32"),
        _UNSCALED_PK: int(packed == "cvtfp8"),
    })
    info = rocisa.IsaInfo.__new__(rocisa.IsaInfo)
    info.__setstate__((caps, *state))
    try:
        ri.setData({**data, isa: info})
        assert _mnemonics(_expand(_pack())) == _PACK[packed]
        assert _mnemonics(_expand(_pkinplace([]))) == _PKINPLACE[packed]
        assert _mnemonics(_expand(_single(True))) == _SINGLE[scalar]
    finally:
        ri.setData(data)


# ---------------------------------------------------------------------------
# Per-op mnemonic sequence, every arch/branch.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _PACKED_ARCHES)
def test_pack_sequence(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps(), packed=True)
    insts = _expand(_pack())
    assert _mnemonics(insts) == _PACK[branch], (arch, branch, insts)


@pytest.mark.parametrize("arch,wave", _ARCHES)
@pytest.mark.parametrize("isEven", [True, False])
def test_single_sequence(arch, wave, isEven):
    init_rocisa(arch, wave)
    branch = _branch(_caps(), packed=False)
    insts = _expand(_single(isEven))
    assert _mnemonics(insts) == _SINGLE[branch], (arch, branch, isEven, insts)


@pytest.mark.parametrize("arch,wave", _PACKED_ARCHES)
@pytest.mark.parametrize("sfOpSel", [[], [0, 0, 0, 0]])
def test_pkinplace_sequence(arch, wave, sfOpSel):
    init_rocisa(arch, wave)
    branch = _branch(_caps(), packed=True)
    insts = _expand(_pkinplace(sfOpSel))
    assert _mnemonics(insts) == _PKINPLACE[branch], (arch, branch, sfOpSel, insts)


# ---------------------------------------------------------------------------
# Modifier detail: op_sel (Hi/Lo) on the paired Pack main site.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_pack_op_sel(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps(), packed=True)
    norm = _norm(_expand(_pack()))
    if branch == "sf32":
        assert "op_sel:[1,0,0,0]" in norm[0], norm
        assert "op_sel:[0,0,0,0]" in norm[1], norm
    elif branch == "cvtfp8":
        assert "op_sel:[1,0]" in norm[0], norm
        assert "op_sel:[0,0]" in norm[1], norm


# ---------------------------------------------------------------------------
# Scale operand: the sf32 path carries a unit scale (0x3f800000 == 1.0f); the
# cvtfp8 path uses the native unscaled v_cvt_pk_f16_fp8 and must carry NO scale.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_pack_scale(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps(), packed=True)
    joined = " ".join(_expand(_pack()))
    # Rendered either as hex or its u32 decimal (1065353216).
    has_unit_scale = "0x3f800000" in joined or "1065353216" in joined
    if branch == "sf32":
        assert has_unit_scale, joined
    elif branch == "cvtfp8":
        assert not has_unit_scale, joined


# ---------------------------------------------------------------------------
# Single: each LDS load puts its FP8 in byte 0; even/odd selects the dst half.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch,wave", _ARCHES)
def test_single_parity(arch, wave):
    init_rocisa(arch, wave)
    branch = _branch(_caps(), packed=False)
    even = _norm(_expand(_single(True)))
    odd = _norm(_expand(_single(False)))
    if branch == "sf32":
        assert "op_sel:[0,0,0,0]" in even[0], even
        assert "op_sel:[0,0,1,0]" in odd[0], odd
    elif branch == "cvtfp8":
        assert ".l," in even[0] and "byte_sel:[0]" in even[0], even
        assert ".h," in odd[0] and "byte_sel:[0]" in odd[0], odd
    else:  # fallback: dst half (f32->f16) differs between even/odd
        assert even[-1] != odd[-1], (even, odd)


# ---------------------------------------------------------------------------
# PkInplace sfOpSel: empty (lrvwTile 4/8) => NO op_sel modifier; [0,0,0,0]
# (lrvwTile 2) => explicit op_sel. This pins the byte-identity split the
# writer relied on (VOP3PModifiers prints op_sel only when non-empty).
# ---------------------------------------------------------------------------
def test_pkinplace_sfopsel_split():
    init_rocisa("gfx950", 64)
    empty = _norm(_expand(_pkinplace([])))
    explicit = _norm(_expand(_pkinplace([0, 0, 0, 0])))
    assert "op_sel" not in empty[0], empty
    assert "op_sel:[0,0,0,0]" in explicit[0], explicit


# ---------------------------------------------------------------------------
# Real-assembly guard. A string-compare test (above) cannot catch an opcode the
# target GPU does not actually implement -- that is exactly how the original
# gfx1250 bug hid: the composites emitted v_cvt_scalef32_pk_f16_fp8, which
# gfx1250 lacks, while the expected-mnemonic table happily agreed. Here we feed
# every instruction each composite emits to that arch's REAL assembler (same
# amdclang++ + command shape rocisa's tryAssembler/hardware_caps.hpp use) and
# require it to accept them. Pre-fix, gfx1250 Pack/PkInplace lines are rejected.
# ---------------------------------------------------------------------------
def _assembler():
    return shutil.which("amdclang++") or "/usr/bin/amdclang++"


def _assembler_rejections(arch, wave, lines):
    """Assemble each instruction line standalone with the arch's real assembler.

    Use the wave size and true16 mode that TensileLite uses for the kernel.
    Returns a list of (line, first-error) for every rejected instruction.
    """
    isa = gfxToIsa(arch)
    cmd = [_assembler(), "-x", "assembler", "-target", "amdgcn-amdhsa",
           f"-mcpu={arch}", "-c", "-o", os.devnull, "-"]
    if isa[0] >= 10:
        cmd.insert(-1, "-mwavefrontsize64" if wave == 64 else "-mno-wavefrontsize64")
    if isa[0] >= 11:
        cmd[-1:-1] = ["-Xclangas", "-target-feature", "-Xclangas", "+real-true16"]
    failures = []
    for ln in lines:
        if not ln.strip():
            continue
        proc = subprocess.run(cmd, input=ln + "\n", capture_output=True, text=True)
        if proc.returncode != 0:
            err = next((l for l in proc.stderr.splitlines() if "error:" in l), "")
            failures.append((ln.strip(), err.strip()))
    return failures


@pytest.mark.parametrize("arch,wave", _PACKED_ARCHES)
def test_packed_caps_match_assembler(arch, wave):
    init_rocisa(arch, wave)
    caps = _caps()
    scaled = [
        "v_cvt_scalef32_pk_f16_fp8 v0, v2, 0x3f800000 op_sel:[1,0,0,0]",
        "v_cvt_scalef32_pk_f16_fp8 v1, v2, 0x3f800000 op_sel:[0,0,0,0]",
        "v_cvt_scalef32_pk_f16_fp8 v3, v3, 0x3f800000",
    ]
    unscaled = [
        "v_cvt_pk_f16_fp8 v0, v2 op_sel:[1,0]",
        "v_cvt_pk_f16_fp8 v1, v2 op_sel:[0,0]",
        "v_cvt_pk_f16_fp8 v3, v3 op_sel:[0]",
    ]
    assert caps[_SCALED_PK] == (not _assembler_rejections(arch, wave, scaled))
    assert caps[_UNSCALED_PK] == (not _assembler_rejections(arch, wave, unscaled))


@pytest.mark.parametrize("arch,wave", _PACKED_ARCHES)
def test_emitted_instructions_assemble(arch, wave):
    if not os.path.exists(_assembler()):
        pytest.skip(f"assembler not available: {_assembler()}")
    init_rocisa(arch, wave)
    lines = list(_expand(_pack()))
    if (arch, wave) in _ARCHES:
        for isEven in (True, False):
            lines += _expand(_single(isEven))
    for sfOpSel in ([], [0, 0, 0, 0]):
        lines += _expand(_pkinplace(sfOpSel))
    failures = _assembler_rejections(arch, wave, lines)
    assert not failures, f"{arch}: assembler rejected emitted converts: {failures}"


_CONVERT_AFTER_DS = (Path(__file__).resolve().parents[1] /
                     "common/gemm/gfx12/fp8_f16_nt_convert_after_ds_gfx1250.yaml")
_CONVERT_A = re.compile(
    r"^\s*(v_cvt_(?:pk_)?f16_fp8) (v\[vgprValuA[^\]]+\](?:\.[lh])?), "
    r"(v\[vgprValuA[^\]]+\])", re.M)


def _normalize_labels(source):
    labels = {}
    return re.sub(r"\blabel_[A-Za-z0-9_]+\b",
                  lambda m: labels.setdefault(m[0], f"label_{len(labels)}"), source)


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1251"])
def test_convert_after_ds_kernels_assemble(arch, monkeypatch):
    # Only gfx1250 creates eager leaves; gfx1251 still exercises lazy lowering.
    routes = ["lazy", "trial", "direct"] if arch == "gfx1250" else ["lazy", "direct"]
    sources = {}
    for route in routes:
        monkeypatch.setitem(globalParameters, "StinkyTofuModuleOptions",
                            {"LowerViaLogicalIR": route != "direct"})
        if route == "trial":
            monkeypatch.setenv("TENSILELITE_LOGICALIR_TRIAL", "1")
        else:
            monkeypatch.delenv("TENSILELITE_LOGICALIR_TRIAL", raising=False)

        kernels = emit_kernels_from_config(
            _CONVERT_AFTER_DS, arch=arch, canonical=False, expected_fork_count=2)
        assert len(kernels) == 2, (arch, route)
        sources[route] = {}
        converts = set()
        for name, source, error in kernels:
            assert error == 0, (arch, route, name, error)
            # A is read from LDS, converted, then consumed by FP16 WMMA.
            convert = _CONVERT_A.search(source)
            assert convert, (arch, route, name)
            opcode, dst, src = convert.groups()
            lds_read = re.search(r"(?m)^\s*ds_(?:load|read)_\w+ " + re.escape(src) + ",",
                                 source[:convert.start()])
            assert lds_read, (arch, route, name, src)
            if opcode == "v_cvt_pk_f16_fp8":
                assert src == dst, (arch, route, name)
            else:
                # Both destination halves must survive lowering into the final kernel.
                assert {m[2][-2:] for m in _CONVERT_A.finditer(source)} == {".l", ".h"}
            assert re.search(r"(?m)^\s*v_wmma_f32_16x16x32_f16 ", source[convert.end():])
            assert_assembles(source, f"{arch}/{route}/{name}")
            converts.add(opcode)
            sources[route][name] = _normalize_labels(source)
        assert converts == {"v_cvt_f16_fp8", "v_cvt_pk_f16_fp8"}, (arch, route, converts)
    if "trial" in sources:
        assert sources["lazy"] == sources["trial"]
