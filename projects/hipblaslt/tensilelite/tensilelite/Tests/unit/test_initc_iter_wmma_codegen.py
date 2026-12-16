# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""InitCIterWmma=2 codegen (gfx1250): K bounded to DepthU by an Assert, so the no-load loop is the one K iteration.

The first WMMA of every accumulator in both no-load loops (OptNLL and ordinary) reads src C = 0, the initC v_mov
runs only when LoopCounter == 0, and the main-loop clone of InitCIterWmma=1 is gone. Without the Assert, or with a
kernel whose one iteration is not the TensileLite no-load loop, auto keeps 1 and an explicit 2 is rejected.
"""

import re

import pytest

from test_tail_folding import _assemble, _config, _emit, _emit_one

pytestmark = pytest.mark.unit

_WMMA = re.compile(r"^\s*v_wmma\S*\s+(v\[[^\]]+\]),\s*\S+,\s*\S+,\s*(\S+)", re.M)


def _iciw_config(extra, k=64, **kw):
    config = _config(list(dict([("InitCIterWmma", -1)] + list(extra)).items()), **kw)
    config["BenchmarkProblems"][0][1]["BenchmarkFinalParameters"] = [{"ProblemSizes": [{"Exact": [720, 432, 1, k]}]}]
    return config


def _regions(asm):
    opt_start = asm.index("\nlabel_toPGR1:")
    nll_start = asm.index("\nlabel_OptNLL_End:")
    return {"OptNLL": (opt_start, asm.index("\nlabel_toPGR1end_OptNLL:", opt_start)),
            "NLL": (nll_start, asm.index("\nlabel_toPGR1end_OrdNLL:", nll_start))}


def _zero_c_first_mac(asm, start, end):
    # every accumulator's first WMMA in the region takes C = 0 and later ones accumulate onto it
    seen = set()
    for dst, src_c in _WMMA.findall(asm[start:end]):
        if dst in seen:
            assert src_c == dst, (dst, src_c)
        else:
            assert src_c == "0", (dst, src_c)
            seen.add(dst)
    return len(seen)


def _nll_zero_c(asm):
    return [src_c for start, end in _regions(asm).values() for _, src_c in _WMMA.findall(asm[start:end]) if src_c == "0"]


_HALFPLR = dict(mi=(16, 16, 32, 1, 1, 2, 2, 2, 2), wg=(32, 4, 1))


@pytest.mark.parametrize("assert_k,kw", [
    (("AssertSizeLessThan", {3: 129}), {}),
    (("AssertSizeEqual", {3: 1}), {}),
    (("AssertSizeLessThan", {3: 129}), _HALFPLR),
], ids=["lt", "eq", "wavetile2x2"])
def test_single_iter_codegen(tmp_path, assert_k, kw):
    # DepthU 128 over MatrixInstK 32: four MACs per iteration, only the first reads C = 0
    asm = _emit_one(tmp_path, _iciw_config([assert_k], **kw), "iciw2.yaml")
    assert "_ICIW2" in asm
    assert "label_InitCIterWmma_" not in asm
    assert re.search(r"^s_cmp_le_u32 s\[sgprLoopCounterL\], 0x0\b", asm, re.M)
    assert "skip v_mov initC (WMMA initC will run in no-load loop)" in asm
    regions = _regions(asm)
    for name, (start, end) in regions.items():
        assert _zero_c_first_mac(asm, start, end), name
    for m in _WMMA.finditer(asm):
        if m.group(2) == "0":
            assert any(start <= m.start() < end for start, end in regions.values()), asm[m.start():m.end()]
    _assemble(tmp_path, asm, "iciw2")


def test_auto_without_assert_keeps_1(tmp_path):
    asm = _emit_one(tmp_path, _iciw_config([]), "iciw1.yaml")
    assert "_ICIW1" in asm and "label_InitCIterWmma_" in asm
    assert not _nll_zero_c(asm)


@pytest.mark.parametrize("extra,kw", [
    ([], {}),
    ([("AssertSizeLessThan", {3: 130})], {}),
    ([("AssertSizeLessThan", {3: 129}), ("HalfPLR", 2)], _HALFPLR),
], ids=["no_assert", "k_above_depthu", "halfplr"])
def test_explicit_2_rejected(tmp_path, extra, kw):
    assert _emit(tmp_path, _iciw_config([("InitCIterWmma", 2)] + extra, **kw), "iciw2_rej.yaml") == []


def test_auto_halfplr_keeps_1(tmp_path):
    # HalfPLR suppresses the no-load loop after InitCIterWmma resolves, so the K Assert must not pick 2
    asm = _emit_one(tmp_path, _iciw_config([("AssertSizeLessThan", {3: 129}), ("HalfPLR", 2)], **_HALFPLR), "iciw_hplr.yaml")
    assert "_ICIW1" in asm and "label_Summation_End_OptNLL" not in asm
