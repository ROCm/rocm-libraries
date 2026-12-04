# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Order of the HalfPLR PAP tests closeLoop emits, and the out-of-line block they enter.

HalfPLR with PrefetchAcrossPersistent folds each middle loop copy's exit test into
its PAP entry test, and applies the last-trip increment mask once in the shared
PAP block. That mask is only correct if every trip that can be the last one enters
the block, so the block refuses a loop shape that leaves an entry out.
"""

import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from test_PrefetchAcrossPersistent import _gp_gfx1250  # noqa: F401  (fixture)
from rocisa.code import Module
from rocisa.instruction import SNop
from rocisa.label import LabelManager

from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit

LOOP_COPIES = 3  # HalfPLR rotates three unrolled-loop copies.
SELECTOR = 96


def _kernel(**over):
    kernel = {
        "ProblemType": {"IndicesSummation": [2]},
        "AdaptiveGemmNTAB": 0,
        "HalfPLR": 1,
        "PrefetchAcrossPersistent": 1,
        "PrefetchGlobalRead": 2,
        "SuppressNoLoadLoop": True,  # HalfPLR forces it.
        "ExpandPointerSwap": False,  # HalfPLR forces it.
        "AssertSummationElementMultiple": 1,
        "DepthU": 256,
        "NumWaves": 4,
        "enableTDMA": False,  # closeLoop's single-block TDM barrier is not under test.
        "enableTDMB": False,
        "UseSubtileImpl": False,
        "UseCustomMainLoopSchedule": False,
        "ReuseAcrossPersistent": False,
    }
    kernel.update(over)
    return kernel


def _writer():
    writer = KernelWriterAssembly.__new__(KernelWriterAssembly)
    writer.states = SimpleNamespace(unrollIdx=0, indexChars="IJK", unrollLoopCopies=LOOP_COPIES,
                                    rapKTileIdx=0)
    writer.labels = LabelManager()
    writer.rapLabelSuffix = ""

    @contextmanager
    def allocTmpSgpr(num, alignment=None, tag=None):
        yield SimpleNamespace(idx=SELECTOR)
    writer.allocTmpSgpr = allocTmpSgpr
    # The shared PAP body and the mask have their own tests; mark where they go.
    writer.papMaskLastTripIncrements = lambda *a, **k: _marker("LAST_TRIP_MASK")
    writer.prefetchAcrossPersistent = lambda *a, **k: _marker("PAP_BODY")
    return writer


def _marker(text):
    module = Module(text)
    module.add(SNop(0, text))
    return module


TPA = {"is_sparse": False}
TPB = {"is_sparse": False, "tpsMetadata": None}


def _closeLoop(writer, kernel, loopCopy):
    return writer.closeLoop(kernel, TPA, TPB, writer.states.unrollIdx,
                            finalLoop=loopCopy == LOOP_COPIES - 1, loopCopy=loopCopy)


def _lines(module):
    """Instructions and labels, without comments or blank lines."""
    out = []
    for line in str(module).splitlines():
        marker = re.search(r"\b(PAP_BODY|LAST_TRIP_MASK)\b", line)
        line = marker.group(1) if marker else line.split("//")[0].strip()
        if line:
            out.append(re.sub(r"\s+", " ", line))
    return out


def _label(writer, kind, copy):
    return getattr(writer.states, kind)[copy].getLabelName()


def _mainLoop(writer, kernel):
    """The unrolled loop's PAP tests the way _kernelBody lays them out."""
    head = writer.callHalfPlrPrefetchAcrossPersistent(kernel, 0)  # openLoop's one-trip entry
    closes = [_closeLoop(writer, kernel, lc) for lc in range(LOOP_COPIES)]
    block = writer.emitHalfPlrPrefetchAcrossPersistentBlock(kernel, TPA, TPB)
    return head, closes, block


def test_middle_copy_folds_its_exit_into_one_pap_entry_test():
    writer, kernel = _writer(), _kernel()
    _, closes, _ = _mainLoop(writer, kernel)
    for lc in range(LOOP_COPIES - 1):
        lines = _lines(closes[lc])
        entry = _label(writer, "halfPlrPapEntryLabels", lc + 1)
        ret = _label(writer, "halfPlrPapReturnLabels", lc + 1)
        dec = lines.index("s_sub_u32 s[sgprLoopCounterK], s[sgprLoopCounterK], 1")
        assert lines[dec + 1:dec + 4] == [
            "s_cmp_le_u32 s[sgprLoopCounterK], 1",
            "s_cbranch_scc1 %s" % entry,
            "%s:" % ret,
        ], lines
        # No exit test of its own: the stub takes the counterL == 0 exit.
        assert not any(l.startswith(("s_cmp_eq_i32", "s_cmp_eq_u32")) for l in lines), lines
        assert not any("LoopEndK" in l for l in lines), lines
        assert lines[-1] == "%s:" % ret, lines


def test_final_copy_keeps_its_back_edge_and_tests_only_the_last_trips():
    writer, kernel = _writer(), _kernel()
    _, closes, _ = _mainLoop(writer, kernel)
    lines = _lines(closes[-1])
    entry = _label(writer, "halfPlrPapEntryLabels", LOOP_COPIES)
    ret = _label(writer, "halfPlrPapReturnLabels", LOOP_COPIES)
    dec = lines.index("s_sub_u32 s[sgprLoopCounterK], s[sgprLoopCounterK], 1")
    assert lines[dec + 1:] == [
        "s_cmp_gt_u32 s[sgprLoopCounterK], 1",
        "s_cbranch_scc1 label_LoopBeginK",
        "s_cmp_eq_u32 s[sgprLoopCounterK], 1",
        "s_cbranch_scc1 %s" % entry,
        "%s:" % ret,
        "s_cmp_eq_i32 s[sgprLoopCounterK], 0x0",
        "s_cbranch_scc0 label_LoopBeginK",
        "label_LoopEndK:",
    ], lines


def test_each_stub_exits_at_zero_or_selects_its_own_return():
    writer, kernel = _writer(), _kernel()
    head, _, block = _mainLoop(writer, kernel)
    assert _lines(head)[-1] == "%s:" % _label(writer, "halfPlrPapReturnLabels", 0)
    lines = _lines(block)
    body = lines.index("PAP_BODY")
    shared = writer.halfPlrPrefetchAcrossPersistentLabel().getLabelName()
    for copy in range(LOOP_COPIES + 1):
        start = lines.index("%s:" % _label(writer, "halfPlrPapEntryLabels", copy))
        stub = lines[start + 1:lines.index("s_branch %s" % shared, start) + 1]
        select = ["s_mov_b32 s%u, %u" % (SELECTOR, copy), "s_branch %s" % shared]
        if 0 < copy < LOOP_COPIES:
            assert stub == ["s_cmp_eq_u32 s[sgprLoopCounterK], 0",
                            "s_cbranch_scc1 label_LoopEndK"] + select, stub
        else:
            # The one-trip entry and the final copy test their exit in the loop.
            assert stub == select, stub
        assert start < body
    # The mask follows the PAP body once, then the dispatch returns by selector.
    assert lines.count("PAP_BODY") == 1 and lines.count("LAST_TRIP_MASK") == 1
    assert lines[body + 1] == "LAST_TRIP_MASK"
    dispatch = lines[body + 2:]
    expect = []
    for copy in range(LOOP_COPIES):
        expect += ["s_cmp_eq_u32 s%u, %u" % (SELECTOR, copy),
                   "s_cbranch_scc1 %s" % _label(writer, "halfPlrPapReturnLabels", copy)]
    expect.append("s_branch %s" % _label(writer, "halfPlrPapReturnLabels", LOOP_COPIES))
    assert dispatch[:len(expect)] == expect, dispatch
    assert "return to the final HalfPLR loop copy" in str(block)


def test_block_refuses_a_last_trip_without_a_pap_entry():
    """A copy boundary with its own exit and no PAP test (UnrollLoopSwapGlobalReadOrder's
    two-body shape registers only entries 0 and 2) would leave that last trip unmasked."""
    writer, kernel = _writer(), _kernel()
    assert writer.halfPlrPapMasksLastTripOutOfLine(kernel)
    writer.callHalfPlrPrefetchAcrossPersistent(kernel, 0)
    _closeLoop(writer, kernel, LOOP_COPIES - 1)  # final body only: entry 3
    with pytest.raises(AssertionError, match="masks the last trip out of line"):
        writer.emitHalfPlrPrefetchAcrossPersistentBlock(kernel, TPA, TPB)



def test_cluster_halfplr_pap_releases_the_bank_before_the_setup(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """The HalfPLR PAP block releases the multicast bank before the next-tile setup and
    waits for the peers only at its end, so their arrivals overlap the setup. The loads
    themselves are the last trip's (test_last_trip_issues_the_pap_group)."""
    from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _emit_asm
    _, asm = _emit_asm(gfx1250_iim, assembler, **_NO_MX_EMIT, ClusterDim=[2, 2], PrefetchAcrossPersistent=1,
                       ForceDisableShadowInit=True, ClusterLocalRead=0, HalfPLR=1)
    assert asm, capsys.readouterr().out
    block = asm[asm.index("No next persistent iteration"):]
    block = block[:re.search(r"^label_PersistentSkipPrefetch\w*:", block, re.M).start()]
    order = [m.group(0) for m in re.finditer(
        r"s_wait_dscnt|s_barrier_(?:signal|wait) -[13]|NGLL decoded the next tile\?|undo the last trip's increment", block)]
    setup = order.index("NGLL decoded the next tile?")
    assert order[:setup] == ["s_wait_dscnt", "s_barrier_signal -1", "s_barrier_wait -1", "s_barrier_signal -3"]
    assert order[setup + 1:].count("s_barrier_wait -3") == 1
    assert order.index("s_barrier_wait -3") < order.index("undo the last trip's increment")


def test_last_trip_issues_the_pap_group():
    # The PAP block issuing its own loads ahead of the last trip's silenced loads made the
    # last trip's tensor wait (all but the newest loads) wait for the next tile's group.
    from pathlib import Path
    from config_harness import emit_kernels_from_config

    config = (Path(__file__).resolve().parents[1] / "common" / "streamk" / "gfx1250" / "core" /
              "data_parallel_static_mxf8_halfplr_tdm_pap.yaml")
    emitted = emit_kernels_from_config(config, arch="gfx1250", limit=None, canonical=False)
    assert emitted
    for name, source, error in emitted:
        assert error == 0, name
        lines = [l.split("//", 1)[0].replace(",", " ").split() for l in source.splitlines()]
        lines = [l for l in lines if l]
        begin = lines.index(["label_HalfPlrPrefetchAcrossPersistent:"])
        skip = next(i for i in range(begin, len(lines)) if lines[i][0].startswith("label_PersistentSkipPrefetch"))
        block = lines[begin:skip]
        assert not [l for l in block if l[0] == "tensor_load_to_lds"], name
        # After the bank is recorded, the block undoes the last trip's increment of each set.
        record = max(i for i, l in enumerate(block) if l[:2] == ["s_or_b32", "s[sgprPersistentPrefetchState]"])
        undo = [l for l in block[record:] if l[0] in ("s_sub_u32", "s_subb_u32") and l[1].startswith("s[sgprtdm")]
        assert {l[1] for l in undo if l[0] == "s_sub_u32"} == {"s[sgprtdmAGroup0+2]", "s[sgprtdmMXSAGroup0+2]"}, name
        # Every last-trip silencing keeps the descriptors enabled once PAP primed.
        silenced = [i for i, l in enumerate(lines) if l[0] == "s_cmov_b32" and l[1].startswith("s[sgprtdm")
                    and l[1].endswith("Group0+0]") and l[2] == "0"]
        kept = [i for i, l in enumerate(lines) if l[0] == "s_cmov_b32" and l[1].startswith("s[sgprtdm")
                and l[1].endswith("Group0+0]") and l[2] == "1"]
        primed = [i for i, l in enumerate(lines) if l == ["s_bitcmp1_b32", "s[sgprPersistentPrefetchState]", "0"]]
        assert silenced and len(kept) == len(silenced), name
        for i in kept:
            assert any(p < i for p in primed), name
