# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""_PLRwhenLoopIters1: PrefetchLocalRead >= 1 at LoopIters == 1 (DepthU == MatrixInstK) reads the next
k-tile in the current iteration instead of degenerating to effective PLR0."""

import re
import sys

import pytest

from test_tail_folding import CEIL, _config, _emit, _emit_one, _mx_config, _next_free_vgpr
import tensilelite.SolutionStructs.Solution  # noqa: F401  (registers the module for _disable)

pytestmark = pytest.mark.unit

ODD_ENTRY = re.compile(r"label_PLRwhenLoopIters1_OddEntry_\d+")


def _odd_entry(asm):
    """The odd-count entry label of the second loop copy as defined ("label_...:"), or None."""
    m = re.search(ODD_ENTRY.pattern + ":", asm or "")
    return m.group(0) if m else None


def _cfg(du=32, extra=()):
    # bf16 TN, TDM + SIA4 + PGR2 + PLR1 + CLR0, MT256x128 (MIWT 8x4, 4 waves) as the OOB DU32 winners
    over = [("MatrixInstruction", [16, 16, 32, 1, 1, 8, 4, 2, 2]), ("WorkGroup", [32, 4, 1]), ("DepthU", du),
            ("ClusterDim", [1, 1]), ("LocalReadVectorWidth", -1), ("VectorWidthA", 8), ("VectorWidthB", 4),
            ("StoreVectorWidth", 8), ("ClusterLocalRead", 0)] + list(extra)
    return _config(over)


def _section(asm, begin, end):
    a = asm.index(begin)
    return asm[a:asm.index(end, a)]


def _ins(text):
    return [l.split("//")[0].strip() for l in text.split("\n") if l.strip() and not l.strip().startswith(("//", "."))]


def _disable(monkeypatch):
    sol = sys.modules["tensilelite.SolutionStructs.Solution"]
    monkeypatch.setattr(sol, "plrWhenLoopIters1Supported", lambda state: (False, "disabled by the test"))


def test_loop_reads_next_k_tile(tmp_path):
    asm = _emit_one(tmp_path, _cfg(), "ctp.yaml")
    odd = _odd_entry(asm)
    assert odd
    # copy 0 computes set 0 and reads the next k-tile into set 1; copy 1 the other way round
    for begin, end, use, fill in (("label_LoopBeginL:", odd, "X0", "X1"),
                                  (odd, "label_LoopEndL:", "X1", "X0")):
        ins = _ins(_section(asm, begin, end))
        wmma = [i for i, l in enumerate(ins) if l.startswith("v_wmma")]
        ds = [i for i, l in enumerate(ins) if l.startswith("ds_load")]
        assert len(wmma) == 32 and len(ds) == 24
        assert all("ValuB_%s" % use in ins[i] and "ValuA_%s" % use in ins[i] for i in wmma)
        assert all("Valu%s_%s" % (c, fill) in ins[i] for i in ds for c in "AB" if "Valu%s" % c in ins[i])
        # one barrier per k-tile, the tensor load right behind it, and the next-tile reads spread over the
        # WMMAs after it (DsNextTripConsumers), not all behind the last WMMA
        bars = [i for i, l in enumerate(ins) if l.startswith("s_barrier_wait")]
        assert len(bars) == 1
        assert [l for l in ins[bars[0]:] if l.startswith("tensor_load_to_lds")]
        assert wmma[0] < bars[0] < ds[0] and ds[-1] < wmma[-1]


def test_nll_computes_prefetched_set(tmp_path):
    asm = _emit_one(tmp_path, _cfg(), "ctp_nll.yaml")
    ngll = _ins(_section(asm, "label_LoopEndL:", "label_toPGR1:"))
    assert [l for l in ngll if l.startswith("ds_load")] and all("_X1_" in l for l in ngll if l.startswith("ds_load"))
    for begin, end in (("label_toPGR1:", "label_toPGR1end_OptNLL:"), ("label_OptNLL_End:", "label_toPGR1end_OrdNLL:")):
        nll = _ins(_section(asm, begin, end))
        assert not [l for l in nll if l.startswith("ds_load")]
        wmma = [l for l in nll if l.startswith("v_wmma")]
        assert len(wmma) == 32 and all("ValuA_X1" in l for l in wmma)


def test_prologue_parity_and_init_c(tmp_path):
    asm = _emit_one(tmp_path, _cfg(), "ctp_pro.yaml")
    # k-tile 0 goes to set (count & 1); an odd count enters the second copy behind a drain barrier and
    # zeroes C with v_mov, since it skips the first copy's WMMA initC clone
    assert asm.count("s_bitcmp1_b32 s[sgprLoopCounterL], 0") == 3
    entry = _ins(_section(asm, "label_openLoopL:", "label_LoopBeginL:"))
    i = entry.index("s_branch " + _odd_entry(asm)[:-1])
    assert any(l.startswith("s_barrier_wait") for l in entry[i - 3:i])
    assert "label_doInitCVmov" in asm


def test_vgprs_unchanged(tmp_path, monkeypatch):
    # the second operand set is what PLR1 + CLR0 allocates at LoopIters == 1 already
    on = _emit_one(tmp_path, _cfg(), "ctp_vgpr_on.yaml")
    _disable(monkeypatch)
    off = _emit_one(tmp_path, _cfg(), "ctp_vgpr_off.yaml")
    assert _odd_entry(on) and not _odd_entry(off)
    assert _next_free_vgpr(on) == _next_free_vgpr(off)


@pytest.mark.parametrize("case", ["du64", "clr1", "plr0"])
def test_not_applied(tmp_path, monkeypatch, case):
    cfg = {"du64": _cfg(64), "clr1": _cfg(32, [("ClusterLocalRead", 1)]),
           "plr0": _cfg(32, [("PrefetchLocalRead", 0)])}[case]
    asm = _emit_one(tmp_path, cfg, "ctp_%s.yaml" % case)
    assert "PLRwhenLoopIters1" not in asm
    _disable(monkeypatch)
    assert _emit_one(tmp_path, cfg, "ctp_%s_off.yaml" % case) == asm


@pytest.mark.parametrize("no_comment", [False, True], ids=["comments", "disable_asm_comments"])
def test_odd_entry_keeps_its_drain_barrier(tmp_path, no_comment):
    # The barrier planner rebuilds LDS barriers from tokens and keeps only the "PGR bypass sync" ones,
    # matched on the comment attribute, which --disable-asm-comments (the hipblaslt build) leaves intact
    from rocisa import rocIsa
    ri = rocIsa.getInstance()
    opts = ri.getOutputOptions()
    previous = opts.outputNoComment
    opts.outputNoComment = no_comment
    ri.setOutputOptions(opts)
    try:
        asm = _emit_one(tmp_path, _cfg(), "ctp_odd_%u.yaml" % no_comment)
    finally:
        opts = ri.getOutputOptions()
        opts.outputNoComment = previous
        ri.setOutputOptions(opts)
    ins = _ins(asm)
    j = ins.index("s_branch " + _odd_entry(asm)[:-1])
    assert ins[j - 1] == "s_barrier_wait -1" and ins[j - 2] == "s_barrier_signal -1", ins[j - 6:j + 1]


def test_single_wave(tmp_path):
    # one wave: no LDS barriers; the wait pass drains the tensor loads at each consumer
    cfg = _config([("MatrixInstruction", [16, 16, 32, 1, 1, 2, 1, 1, 1]), ("WorkGroup", [16, 2, 1]), ("DepthU", 32),
                   ("ClusterDim", [1, 1]), ("LocalReadVectorWidth", -1), ("VectorWidthA", 1), ("VectorWidthB", 1),
                   ("StoreVectorWidth", 1), ("ClusterLocalRead", 0)])
    asm = _emit_one(tmp_path, cfg, "ctp_w1.yaml")
    odd = _odd_entry(asm)
    assert odd
    # one wave now folds the K tail too: every k-tile copy shrinks the K dims it loads
    assert CEIL in asm and "label_TailLoopBeginL" not in asm
    copy1 = _ins(_section(asm, odd, "label_LoopEndL:"))
    first_ds = next(i for i, l in enumerate(copy1) if l.startswith("ds_load"))
    assert any(l.startswith("s_wait_tensorcnt") for l in copy1[:first_ds])
    assert all("_X0_" in l for l in copy1 if l.startswith("ds_load"))


def test_mx_with_tail_folding(tmp_path):
    # MX at DepthU == MI_K (128) folds the K tail and prefetches the next k-tile: both loop copies step the data
    # and the scale K dims, the prologue reads the scales of k-tile 0 too, and the NLL reads nothing
    asm = _emit_one(tmp_path, _mx_config(du=128, extra=[("ClusterLocalRead", 0)]), "ctp_mx.yaml")
    odd = _odd_entry(asm)
    assert odd and CEIL in asm and "label_TailLoopBeginL" not in asm
    for begin, end in (("label_LoopBeginL:", odd), (odd, "label_LoopEndL:")):
        body = _section(asm, begin, end)
        assert "TailFolding: scale K dim" in body and "TailFolding: K dim -=" in body
        assert [l for l in _ins(body) if l.startswith("ds_load") and "MXS" in l]
    pro = _section(asm, "label_PLRwhenLoopIters1_OddPrefetch", "label_openLoopL:")
    assert [l for l in _ins(pro) if l.startswith("ds_load") and "ValuMXSA_X1" in l]
    nll = _ins(_section(asm, "label_toPGR1:", "label_toPGR1end_OrdNLL:"))
    assert not [l for l in nll if l.startswith("ds_load")]


@pytest.mark.parametrize("ta,tb", [(False, False), (True, True), (False, True)], ids=["nn", "tt", "nt"])
def test_k_in_dim1_with_tail_folding(tmp_path, ta, tb):
    # LDSTrInst keeps NN / NT / TT free of operand packing; these fold the K tail with the K dim in dim1 (rows), and
    # both loop copies step it at their own tensor load
    over = [("MatrixInstruction", [16, 16, 32, 1, 1, 4, 4, 2, 2]), ("WorkGroup", [32, 4, 1]), ("DepthU", 32), ("ClusterDim", [1, 1]),
            ("LocalReadVectorWidth", -1), ("VectorWidthA", -1), ("VectorWidthB", -1), ("StoreVectorWidth", -1),
            ("ClusterLocalRead", 0), ("TransposeLDS", -1), ("LDSTrInst", True), ("LdsPadA", -1), ("LdsPadB", -1),
            ("LdsBlockSizePerPadA", -1), ("LdsBlockSizePerPadB", -1), ("GlobalReadVectorWidthA", -1), ("GlobalReadVectorWidthB", -1)]
    cfg = _config(over)
    cfg["BenchmarkProblems"][0][0].update(TransposeA=ta, TransposeB=tb)
    asm = _emit_one(tmp_path, cfg, "ctp_dim1_%u%u.yaml" % (ta, tb))
    odd = _odd_entry(asm)
    assert odd and CEIL in asm and "label_TailLoopBeginL" not in asm
    for begin, end in (("label_LoopBeginL:", odd), (odd, "label_LoopEndL:")):
        body = _section(asm, begin, end)
        assert "tensor_load_to_lds" in body and "TailFolding:" in body
    nll = _ins(_section(asm, "label_toPGR1:", "label_toPGR1end_OrdNLL:"))
    assert not [l for l in nll if l.startswith("ds_load")]


@pytest.mark.parametrize("option", ["EnableLoopCarriedTokenDeps", "DsNextTripConsumers"])
def test_stinkytofu_overrides_cannot_turn_off_the_loop_options(option):
    # the options are forced after the tuning overrides; an override that turns one off is rejected, not ignored
    from tensilelite.KernelWriter import plrLI1StinkyTofuOptions
    opts = plrLI1StinkyTofuOptions({option: False, "PrefetchLeadWmmas": 4}, {}, {"PrefetchLeadWmmas": 6})
    assert opts[option] is True and opts["PrefetchLeadWmmas"] == 4
    assert plrLI1StinkyTofuOptions({}, {option: True}, {})[option] is True
    for overrides in (({option: False}, {}), ({}, {option: 0})):
        with pytest.raises(RuntimeError, match=option):
            plrLI1StinkyTofuOptions({}, *overrides)


@pytest.mark.parametrize("option", ["EnableLoopCarriedTokenDeps", "DsNextTripConsumers"])
def test_kernel_override_off_fails_the_kernel(tmp_path, option):
    # a StinkyTofuParameters override that turns the option off fails the LI1 kernel instead of emitting a
    # loop with no sync across its back edge; a kernel without the feature, or an override to True, is unaffected
    results = _emit(tmp_path, _cfg(32, [("StinkyTofuParameters", {option: False})]), "ctp_override_%s.yaml" % option)
    assert len(results) == 1
    _, assembly, error = results[0]
    assert error != 0 and not _odd_entry(assembly)
    asm = _emit_one(tmp_path, _cfg(64, [("StinkyTofuParameters", {option: False})]), "ctp_override_du64_%s.yaml" % option)
    assert "PLRwhenLoopIters1" not in asm
    assert _odd_entry(_emit_one(tmp_path, _cfg(32, [("StinkyTofuParameters", {option: True})]), "ctp_override_on_%s.yaml" % option))
