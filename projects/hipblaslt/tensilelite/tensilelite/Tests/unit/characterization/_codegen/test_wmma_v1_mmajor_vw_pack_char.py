# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx11 WMMA V1: M/N-major 16-bit operand with VectorWidth > 1 is repacked (CPU-only).

With VectorWidth=2 on an M-major A (or N-major B), each ds_load returns M/N-adjacent
elements while v_wmma wants K-pairs. KernelWriter.wmmaV1VWPack routes these loads into
_D temporaries and v_perm_b32 builds the WMMA operand from them. Without the repack
the loads land directly in the WMMA operand registers and the GEMM is wrong.

Config: data/test_data/_designed/gfx1151/wmma_v1_mmajor_vw_pack.yaml, BBS. A: NN
MT128x16x32, VectorWidthA 1 and 2. B: TT MT64x32x32, VectorWidthB 1 and 2. Each under
SIA2 and SIA3 (the pack code is scheduled by different code in each).
"""

import functools
import os
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_ARCH = "gfx1151"
_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    _ARCH,
    "wmma_v1_mmajor_vw_pack.yaml",
)
# (repacked operand, ScheduleIterAlg) -> BenchmarkProblems entry
_PROBLEM_INDEX = {("A", 2): 0, ("A", 3): 1, ("B", 2): 2, ("B", 3): 3}
# SourceSwap: v_wmma dst, B, A, C
_WMMA_SRC = {"A": 2, "B": 1}

# Minimum issue slots from the last v_perm_b32 writing a WMMA operand register to that
# v_wmma: the SIA2/SIA3 pack schedulers reserve two slots after the packs a WMMA needs.
_MIN_PACK_GAP = 2

_REG_RE = re.compile(r"\bv\[([^\]:]+)(?::([^\]]+))?\]")
_SYM_RE = re.compile(r"\s*([A-Za-z_]\w*)")
_INT_RE = re.compile(r"[+-]\s*\d+")
_S_NOP_RE = re.compile(r"s_nop\s+(\d+)")
_TEMP_RE = re.compile(r"_D\d+$")

_CASES = sorted(_PROBLEM_INDEX)
_IDS = ["%s-sia%d" % c for c in _CASES]


@functools.lru_cache(maxsize=None)
def _kernels(tc, sia):
    """{VectorWidth<tc>: assembly} for the problem repacking ``tc`` under SIA ``sia``."""
    results = emit_kernels_from_config(
        _CONFIG, limit=8, arch=_ARCH, problem_index=_PROBLEM_INDEX[(tc, sia)]
    )
    assert [err for (_b, _s, err) in results] == [0, 0], [(b, e) for (b, _s, e) in results]
    out = {}
    for _base, src, _err in results:
        vw = int(re.search(r"/\* VectorWidth%s=(\d+) \*/" % tc, src).group(1))
        out[vw] = src
    assert sorted(out) == [1, 2]
    return out


def _reg(expr):
    """``vgprValuA_X0_I0+0+8`` -> ("vgprValuA_X0_I0", 8)."""
    m = _SYM_RE.match(expr)
    return m.group(1), sum(int(x.replace(" ", "")) for x in _INT_RE.findall(expr[m.end():]))


def _instructions(src):
    """(mnemonic, [(lo_expr, hi_expr)], issue_slot) for every instruction line."""
    slot = 0
    for line in src.splitlines():
        code = line.split("//", 1)[0].strip()
        if not code or code.startswith(("/*", ".")) or code.endswith(":"):
            continue
        yield code.split()[0], _REG_RE.findall(code), slot
        nop = _S_NOP_RE.match(code)
        slot += int(nop.group(1)) + 1 if nop else 1


def _operand_writes(src, tc):
    """Count writes of operand ``tc``: ds_load/v_perm into WMMA regs or _D temporaries."""
    valu = "vgprValu%s" % tc
    counts = {"ds_load->W": 0, "ds_load->D": 0, "v_perm->W": 0}
    for mnemonic, regs, _slot in _instructions(src):
        if not regs or valu not in regs[0][0]:
            continue
        isTemp = _TEMP_RE.search(_reg(regs[0][0])[0]) is not None
        if mnemonic.startswith("ds_load"):
            counts["ds_load->D" if isTemp else "ds_load->W"] += 1
        elif mnemonic == "v_perm_b32" and not isTemp:
            counts["v_perm->W"] += 1
    return counts


def _pack_gaps(src, tc):
    """Issue-slot distance from the last v_perm writing a v_wmma's ``tc`` operand to it."""
    valu = "vgprValu%s" % tc
    lastWrite = {}
    gaps = []
    for mnemonic, regs, slot in _instructions(src):
        if mnemonic.startswith("v_wmma"):
            lo_expr, hi_expr = regs[_WMMA_SRC[tc]]
            assert valu in lo_expr, (tc, lo_expr)
            name, lo = _reg(lo_expr)
            _, hi = _reg(hi_expr)
            writes = [lastWrite[(name, r)] for r in range(lo, hi + 1) if (name, r) in lastWrite]
            if writes:
                gaps.append(slot - max(writes))
        elif mnemonic == "v_perm_b32" and regs and valu in regs[0][0]:
            name, lo = _reg(regs[0][0])
            lastWrite[(name, lo)] = slot
    return gaps


@pytest.mark.parametrize("tc, sia", _CASES, ids=_IDS)
def test_vw2_operand_is_built_by_vperm(tc, sia):
    """VectorWidth=2: loads go to _D temporaries, only v_perm writes the WMMA registers."""
    counts = _operand_writes(_kernels(tc, sia)[2], tc)
    assert counts["ds_load->W"] == 0, counts
    assert counts["ds_load->D"] > 0, counts
    assert counts["v_perm->W"] > 0, counts


@pytest.mark.parametrize("tc, sia", _CASES, ids=_IDS)
def test_vw1_operand_is_loaded_directly(tc, sia):
    """VectorWidth=1 is already K-contiguous: no temporaries and no repack."""
    counts = _operand_writes(_kernels(tc, sia)[1], tc)
    assert counts["ds_load->W"] > 0, counts
    assert counts["ds_load->D"] == 0, counts
    assert counts["v_perm->W"] == 0, counts


@pytest.mark.parametrize("tc, sia", _CASES, ids=_IDS)
def test_vw2_pack_scheduled_ahead_of_wmma(tc, sia):
    """The scheduler counts the repack: every v_wmma sees its packs >= 2 slots earlier."""
    gaps = _pack_gaps(_kernels(tc, sia)[2], tc)
    assert gaps, "no v_wmma consumes a v_perm result"
    assert min(gaps) >= _MIN_PACK_GAP, sorted(gaps)[:8]
