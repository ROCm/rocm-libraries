# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The wide-store data hazard on generated gfx950 mxfp8 kernels, and the serial store cacheline align.

LLVM's GCNHazardRecognizer (createsVALUHazard, checkSOFFSETWindowVALUHazardsHelper): on a target
with the gfx940 instructions, a VALU that writes a register of the data operand of a MUBUF store
wider than 8 bytes must be at least two wait states behind the store when the store's soffset is
a literal, and one when it is an SGPR.  Every instruction in between is one wait state and
``s_nop N`` is N + 1.  The paired 16-bit store reuses its pack registers for the next pair, so
the generated code is checked against that rule here: a kernel that breaks it assembles, and
passes most runs.
"""

import re

import pytest

from subtile_mxfp8_odd_test_helpers import emit as _emit
from test_subtile_mxfp8_odd_store_batch import _fused_store_body

pytestmark = pytest.mark.unit

_STORE = re.compile(r"^\s*buffer_store_dwordx[34]\s+v\[([^\]]+)\]\s*,\s*[^,]+,\s*[^,]+,\s*([^\s,]+)")
_NOP = re.compile(r"^\s*s_nop\s+(\d+)")


def _reg_range(text):
    """(base name, first, last) of ``v12``, ``v[12:15]``, ``v[vgprValuC+28]`` or ``v[vgprValuC+28:vgprValuC+28+3]``."""
    text = text.strip()
    if text.startswith("v["):
        text = text[2:].rstrip("]")
    else:
        text = text[1:]
    def one(t):
        m = re.fullmatch(r"(?:(\w+)\+)?(\d+)((?:\+\d+)*)", t.strip())
        if not m:
            return None
        return m.group(1) or "", int(m.group(2)) + sum(int(x) for x in m.group(3).split("+") if x)
    lo = one(text.split(":")[0]); hi = one(text.split(":")[-1])
    if lo is None or hi is None or lo[0] != hi[0]:
        return None
    return lo[0], lo[1], hi[1]


def _valu_def(line):
    code = line.split("//")[0].strip()
    if not code.startswith("v_") or code.startswith("v_cmp"):
        return None
    operands = code.split(None, 1)
    if len(operands) < 2 or not operands[1].lstrip().startswith("v"):
        return None
    return _reg_range(operands[1].split(",")[0])


def wide_store_hazards(src):
    """(store line, offending line, wait states found, wait states required) for every violation."""
    code = [l for l in src.split("\n")
            if l.strip() and not l.strip().startswith(("//", ".", "/*")) and not re.match(r"^\s*[\w.$]+:", l)]
    found = []
    for j, line in enumerate(code):
        m = _STORE.match(line)
        if not m:
            continue
        data = _reg_range("v[" + m.group(1) + "]")
        assert data is not None, f"unparsed store data operand: {line.strip()}"
        need = 1 if m.group(2).startswith("s") else 2
        ws = 0
        for nxt in code[j + 1:j + 1 + need]:
            if ws >= need:
                break
            d = _valu_def(nxt)
            if d and d[0] == data[0] and d[1] <= data[2] and d[2] >= data[1]:
                found.append((line.strip(), nxt.strip(), ws, need))
                break
            n = _NOP.match(nxt)
            ws += int(n.group(1)) + 1 if n else 1
    return found


def test_the_checker_sees_a_one_wait_state_fence():
    bad = "\n".join(["buffer_store_dwordx4 v[20:23], v26, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0",
                     "s_nop 0", "v_cvt_pk_bf16_f32 v20, v[vgprValuC+28], v[vgprValuC+29]"])
    assert [(ws, need) for _s, _o, ws, need in wide_store_hazards(bad)] == [(1, 2)]
    assert wide_store_hazards(bad.replace("s_nop 0", "s_nop 1")) == []
    assert wide_store_hazards(bad.replace(", 0 offen", ", s40 offen")) == []           # SGPR soffset: one is enough
    assert wide_store_hazards(bad.replace("v_cvt_pk_bf16_f32 v20", "v_cvt_pk_bf16_f32 v24")) == []
    named = bad.replace("v[20:23]", "v[vgprValuC+28:vgprValuC+28+3]").replace("f32 v20,", "f32 v[vgprValuC+30],")
    assert len(wide_store_hazards(named)) == 1


# MIWaveTile [M, N] at mi[5], mi[6]; MIWaveGroup at mi[7], mi[8].
_DU128 = [
    [16, 16, 128, 1, 1, 4, 4, 2, 2],    # woven fused store
    [16, 16, 128, 1, 1, 8, 4, 2, 2],
    [16, 16, 128, 1, 1, 6, 4, 2, 2],    # a wave that is an odd number of half lines tall
    [16, 16, 128, 1, 1, 5, 4, 2, 2],    # odd tile count
    [16, 16, 128, 1, 1, 9, 8, 2, 2],    # macrotile above 256: serial fused store
    [16, 16, 128, 1, 1, 10, 8, 2, 2],
]
_DU256 = [
    [16, 16, 128, 1, 1, 2, 6, 2, 2],    # plain store, nothing to align
    [16, 16, 128, 1, 1, 4, 6, 2, 2],    # plain store, aligned interior body
    [16, 16, 128, 1, 1, 6, 6, 2, 2],    # plain store, one body per line-start parity
    [16, 16, 128, 1, 1, 5, 4, 2, 2],    # plain store, guarded only
]


@pytest.mark.parametrize("ntd", [0, 4])
@pytest.mark.parametrize("mi", _DU128)
def test_fused_store_kernels_respect_the_wide_store_hazard(gp_gfx950, gfx950_iim, assembler, mi, ntd):
    src = _emit(gfx950_iim, assembler, mi, GlobalSplitUAlgorithm="SingleBuffer", NonTemporalD=ntd)
    assert "PostLoopFusedStore" in src
    assert wide_store_hazards(src) == []


@pytest.mark.parametrize("mi", _DU256)
def test_plain_store_kernels_respect_the_wide_store_hazard(gp_gfx950, gfx950_iim, assembler, mi):
    src = _emit(gfx950_iim, assembler, mi, depth_u=256, PrefetchGlobalRead=1, PrefetchLocalRead=1, NonTemporalD=4)
    assert "PostLoopFusedStore" not in src
    assert wide_store_hazards(src) == []


def _blends(body):
    """Store cacheline aligns in a store body: each blends the four dwords of two pack quads."""
    n = len(re.findall(r"^\s*v_cndmask_b32 [^/\n]*quad_perm:\[0,0,2,2\]", body, re.M))
    assert n % 4 == 0
    return n // 4


def _stores(body, width):
    return len(re.findall(r"^\s*buffer_store_%s\s" % width, body, re.M))


@pytest.mark.parametrize("mi", [[16, 16, 128, 1, 1, 9, 8, 2, 2], [16, 16, 128, 1, 1, 11, 4, 2, 2]])
def test_serial_fused_store_aligns_every_line_a_wave_holds(gp_gfx950, gfx950_iim, assembler, mi):
    """A generated kernel on the serial arm (macrotile above 256, neither woven nor staged).

    Pairs 0 and 1, 2 and 3, ... of a column are the halves of the same lines; with an odd
    tile count the last pair of some columns, and the column's last tile, have no partner."""
    tiles_m, tiles_n = mi[5], mi[6]
    src = _emit(gfx950_iim, assembler, mi, GlobalSplitUAlgorithm="SingleBuffer", NonTemporalD=4)
    assert mi[5] * 16 * mi[7] > 256
    body = _fused_store_body(src)
    pairs = tiles_m // 2
    assert _blends(body) == (pairs // 2) * tiles_n
    assert _stores(body, "dwordx4") == pairs * tiles_n, "an aligned line is two stores, as its two pairs were"
    assert len(re.findall(r"\bnt\b", "\n".join(l.split("//")[0] for l in body.split("\n")
                                                 if "buffer_store_dwordx4" in l))) == pairs * tiles_n


# ---------------------------------------------------------------- fused store, half-line waves

_HALF_LINE_WAVES = [
    [16, 16, 128, 1, 1, 6, 4, 2, 2],     # woven fused store
    [16, 16, 128, 1, 1, 6, 4, 4, 1],     # serial fused store (macrotile 384)
    [16, 16, 128, 1, 1, 10, 4, 2, 2],    # serial fused store (macrotile 320)
]


@pytest.mark.parametrize("mi", _HALF_LINE_WAVES)
def test_fused_store_does_not_align_when_every_other_wave_starts_mid_line(gp_gfx950, gfx950_iim, assembler, mi):
    """MIWaveTile[0] % 4 == 2: the fused store's one body would blend halves of different lines
    in every other wave, which measured slower than no align.  The plain store of the same
    kernel has a body per line-start parity and keeps the align."""
    tiles_m, tiles_n = mi[5], mi[6]
    src = _emit(gfx950_iim, assembler, mi, GlobalSplitUAlgorithm="SingleBuffer", NonTemporalD=4)
    body = _fused_store_body(src)
    assert _blends(body) == 0
    assert _stores(body, "dwordx4") == (tiles_m // 2) * tiles_n
    assert wide_store_hazards(src) == []
    assert "subtile_cacheline_align_midline" in src, "the plain store lost its per-wave align"
    assert _blends(src) > 0


@pytest.mark.parametrize("mi", [[16, 16, 128, 1, 1, 4, 4, 2, 2], [16, 16, 128, 1, 1, 8, 4, 2, 2]])
def test_fused_store_still_aligns_when_every_wave_starts_on_a_line(gp_gfx950, gfx950_iim, assembler, mi):
    src = _emit(gfx950_iim, assembler, mi, GlobalSplitUAlgorithm="SingleBuffer", NonTemporalD=4)
    assert _blends(_fused_store_body(src)) > 0
