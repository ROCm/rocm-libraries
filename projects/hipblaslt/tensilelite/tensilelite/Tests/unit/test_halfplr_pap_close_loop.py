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
from rocisa.code import Module, TextBlock
from rocisa.container import sgpr
from rocisa.instruction import (SAddCU32, SAddI32, SAddU32, SLShiftRightB64, SMaxI32, SMulI32, SNop,
                                SSubBU32, SSubI32, SSubU32)
from rocisa.label import LabelManager

from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit

LOOP_COPIES = 3  # HalfPLR rotates three unrolled-loop copies.
SELECTOR = 96


def _kernel(**over):
    kernel = {
        "ProblemType": {"IndicesSummation": [2], "FusedA2A": ""},
        "AdaptiveGemmNTAB": 0,
        "HalfPLR": 1,
        "_HalfPLR": 1,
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


def test_each_copy_tests_its_pap_entry_once():
    writer, kernel = _writer(), _kernel()
    _, closes, _ = _mainLoop(writer, kernel)
    for lc, close in enumerate(closes):
        lines = _lines(close)
        entry = _label(writer, "halfPlrPapEntryLabels", lc + 1)
        ret = _label(writer, "halfPlrPapReturnLabels", lc + 1)
        dec = lines.index("s_sub_u32 s[sgprLoopCounterK], s[sgprLoopCounterK], 1")
        if lc < LOOP_COPIES - 1:
            # A middle copy folds its exit into its PAP entry test; the stub takes the counter == 0 exit.
            assert lines[dec + 1:] == ["s_cmp_le_u32 s[sgprLoopCounterK], 1", "s_cbranch_scc1 %s" % entry,
                                       "%s:" % ret], lines
            assert not any(l.startswith(("s_cmp_eq_i32", "s_cmp_eq_u32")) or "LoopEndK" in l for l in lines), lines
        else:
            # The final copy keeps its back edge (taken while trips remain) and enters PAP
            # only at the last trip, before the exit test.
            back = lines.index("s_cbranch_scc1 label_LoopBeginK", dec)
            enter = lines.index("s_cbranch_scc1 %s" % entry, dec)
            assert lines[back - 1] == "s_cmp_gt_u32 s[sgprLoopCounterK], 1", lines
            assert lines[enter - 1] == "s_cmp_eq_u32 s[sgprLoopCounterK], 1", lines
            assert back < enter < lines.index("%s:" % ret) < lines.index("label_LoopEndK:"), lines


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
    # The mask follows the PAP body, once.
    assert lines.count("PAP_BODY") == 1 and lines.count("LAST_TRIP_MASK") == 1
    assert lines[body + 1] == "LAST_TRIP_MASK"


def test_block_refuses_a_last_trip_without_a_pap_entry():
    """A copy boundary with its own exit and no PAP test (UnrollLoopSwapGlobalReadOrder's
    two-body shape registers only entries 0 and 2) would leave that last trip unmasked."""
    writer, kernel = _writer(), _kernel()
    assert writer.halfPlrPapMasksLastTripOutOfLine(kernel)
    writer.callHalfPlrPrefetchAcrossPersistent(kernel, 0)
    _closeLoop(writer, kernel, LOOP_COPIES - 1)  # final body only: entry 3
    with pytest.raises(AssertionError, match="masks the last trip out of line"):
        writer.emitHalfPlrPrefetchAcrossPersistentBlock(kernel, TPA, TPB)


def _cluster_halfplr_pap_asm(gfx1250_iim, assembler, capsys, **params):
    """(solution, the HalfPLR PAP block's text); ProblemType=None keeps the default MX problem."""
    from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _emit_asm
    params = {**_NO_MX_EMIT, **params}
    if params["ProblemType"] is None:
        del params["ProblemType"]
    sol, asm = _emit_asm(gfx1250_iim, assembler, ClusterDim=[2, 2], PrefetchAcrossPersistent=1,
                         ForceDisableShadowInit=True, ClusterLocalRead=0, HalfPLR=1, **params)
    assert asm, capsys.readouterr().out
    block = asm[asm.index("No next persistent iteration"):]
    return sol, block[:re.search(r"^label_PersistentSkipPrefetch\w*:", block, re.M).start()]


def test_cluster_halfplr_pap_releases_the_bank_before_the_setup(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """The HalfPLR PAP block releases the multicast bank before the next-tile setup
    and waits for the peers only at its end, so their arrivals overlap the setup.
    The loads themselves are the last trip's (test_last_trip_issues_the_pap_group)."""
    _, block = _cluster_halfplr_pap_asm(gfx1250_iim, assembler, capsys)
    order = [m.group(0) for m in re.finditer(
        r"s_wait_dscnt|s_barrier_(?:signal|wait) -[13]|NGLL decoded the next tile\?|undo the last trip's increment", block)]
    setup = order.index("NGLL decoded the next tile?")
    assert order[:setup] == ["s_wait_dscnt", "s_barrier_signal -1", "s_barrier_wait -1", "s_barrier_signal -3"]
    assert order[setup + 1:].count("s_barrier_wait -3") == 1
    assert order.index("s_barrier_wait -3") < order.index("undo the last trip's increment")


@pytest.mark.parametrize("cluster,expected", [([2, 2], True), ([1, 1], False)], ids=["cluster", "no-cluster"])
def test_last_trip_issue_needs_a_data_parallel_spatial_cluster(monkeypatch, cluster, expected):
    """The last-trip issue relies on the split cluster handoff, so a kernel without a
    spatial cluster keeps the in-block issue even when it has no StaggerU code."""
    import tensilelite.Components.TDMFuse as tdmfuse
    monkeypatch.setattr(tdmfuse, "tdmStashedMembers", lambda kernel: ())
    writer = KernelWriterAssembly.__new__(KernelWriterAssembly)
    writer.states = SimpleNamespace(staggerUCode=False)
    writer.halfPlrPapMasksLastTripOutOfLine = lambda kernel: True
    writer.papZeroIterGuard = lambda kernel: False
    kernel = _kernel(enableTDMA=True, enableTDMB=True, ClusterDim=cluster, StreamK=3, StreamKForceDPOnly=1,
                     TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid")
    assert writer.halfPlrPapIssuesInLastTrip(kernel) is expected


def test_pgr1_cluster_halfplr_pap_keeps_the_in_block_issue(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """A PGR1 trip loads before it increments and swaps, so undoing its advance would
    move its loads a step back into the bank being read: the block issues the group."""
    _, block = _cluster_halfplr_pap_asm(gfx1250_iim, assembler, capsys, PrefetchGlobalRead=1)
    assert "tensor_load_to_lds" in block
    assert "undo the last trip's increment" not in block
    assert "s_barrier_wait -3" in block


def test_cluster_halfplr_pap_without_a_record_issues_a_stashed_scale_before_the_identity_restore(
        monkeypatch, _gp_gfx1250, gfx1250_iim, assembler, capsys):
    """Without the next-tile record (a kernel generated again without it, papRecordDisabled)
    the block maps the next tile into WorkGroup0/1 and restores the current tile's after the
    setup. MXSB, stashed on MXSA's wave, writes its rows left from WorkGroup0/1 at its issue,
    which waits for the cluster acquire. So the acquire and the issue come before the
    restore; otherwise a full -> edge tile change would pair the next tile's MXSB address
    with the current tile's bounds."""
    from tensilelite.Components.TDMFuse import tdmStashedMembers
    from test_PrefetchAcrossPersistent import _MI_W2
    monkeypatch.setattr(KernelWriterAssembly, "papRecordPossible", lambda self, kernel: False)
    sol, block = _cluster_halfplr_pap_asm(gfx1250_iim, assembler, capsys,
                                          ProblemType=None, mi=_MI_W2, TDMFuse=2, DepthU=256)
    assert tdmStashedMembers(sol._state) == ("MXSB",)
    assert "PapNext" not in block and "tensor_load_to_lds" in block
    acquire = block.index("s_barrier_wait -3")
    rewrite = block.index("MXSB rows left from the tile start")
    restores = [m.start() for m in re.finditer(r"restore current WorkGroup[01] after PAP", block)]
    assert len(restores) == 2
    assert acquire < rewrite < min(restores)


@pytest.fixture(scope="module")
def cluster_halfplr_pap(tmp_path_factory):
    """The kernels of data_parallel_static_mxf8_halfplr_tdm_pap.yaml on a 2x2 cluster.

    The last-trip issue needs the plain last-trip increment, and a kernel without a
    workgroup cluster carries StaggerU code (its wrap), so the cluster pins the shape
    this module tests whatever the stagger default is. The config sweeps K multiples
    of DepthU and not (AssertSummationElementMultiple 1 and 256), so it emits kernels
    with and without tail folding."""
    from pathlib import Path
    from config_harness import emit_kernels_from_config

    source = (Path(__file__).resolve().parents[1] / "common" / "streamk" / "gfx1250" / "core" /
              "data_parallel_static_mxf8_halfplr_tdm_pap.yaml").read_text()
    anchor = "        - ClusterLocalRead: [0]\n"
    assert source.count(anchor) == 1
    config = tmp_path_factory.mktemp("halfplr_pap") / "data_parallel_static_mxf8_halfplr_tdm_pap_cluster.yaml"
    config.write_text(source.replace(anchor, anchor + "        - ClusterDim: [[2, 2]]\n"))
    emitted = emit_kernels_from_config(config, arch="gfx1250", limit=None, canonical=False, cluster_dim=(2, 2))
    assert emitted
    return emitted


def _pap_block(source):
    """The source's instructions as operand lists, and the HalfPLR PAP block's bounds in them."""
    lines = [l.split("//", 1)[0].replace(",", " ").split() for l in source.splitlines()]
    lines = [l for l in lines if l]
    begin = lines.index(["label_HalfPlrPrefetchAcrossPersistent:"])
    skip = next(i for i in range(begin, len(lines)) if lines[i][0].startswith("label_PersistentSkipPrefetch"))
    return lines, begin, skip


# Scalar ops in the emitted loop that leave SCC alone.
_NO_SCC = ("s_cmov_b32", "s_wait", "s_nop", "s_set_vgpr_msb", "s_delay_alu")


def test_last_trip_issues_the_pap_group(cluster_halfplr_pap):
    # The PAP block issuing its own loads ahead of the last trip's silenced loads made the
    # last trip's tensor wait (all but the newest loads) wait for the next tile's group.
    primed = ["s_bitcmp1_b32", "s[sgprPersistentPrefetchState]", "0"]
    for name, source, error in cluster_halfplr_pap:
        assert error == 0, name
        lines, begin, skip = _pap_block(source)
        block = lines[begin:skip]
        assert not [l for l in block if l[0] == "tensor_load_to_lds"], name
        # After the bank is recorded, the block undoes the last trip's increment.
        record = max(i for i, l in enumerate(block) if l[:2] == ["s_or_b32", "s[sgprPersistentPrefetchState]"])
        assert any(l[0] == "s_sub_u32" and l[1].startswith("s[sgprtdm") for l in block[record:]), name
        # Every last-trip silencing keeps the descriptors enabled once PAP primed: the SCC
        # each kept enable reads is the primed bit's (no other scalar op since the test).
        def enables(value):
            return [i for i, l in enumerate(lines) if l[0] == "s_cmov_b32" and l[1].startswith("s[sgprtdm")
                    and l[1].endswith("Group0+0]") and l[2] == value]
        silenced, kept = enables("0"), set(enables("1"))
        assert silenced and len(kept) == len(silenced), name
        for i in kept:
            scalar = next(l for l in reversed(lines[:i]) if l[0].startswith("s_") and not l[0].startswith(_NO_SCC))
            assert scalar == primed, (name, i)


def test_tail_folded_block_undoes_the_k_dim_step(cluster_halfplr_pap):
    # Tail folding also shrinks each set's K dim in the last trip's advance; the block
    # undoes that step with the increment (papUndoLastTripAdvance has its own test).
    folded = 0
    for name, source, error in cluster_halfplr_pap:
        assert error == 0, name
        if "TailFolding: K dim -=" not in source:
            continue
        folded += 1
        lines, begin, skip = _pap_block(source)
        record = max(i for i in range(begin, skip) if lines[i][:2] == ["s_or_b32", "s[sgprPersistentPrefetchState]"])
        undo = [l[:2] for l in lines[record:skip]]
        assert ["s_add_u32", "s[sgprtdmAGroup1+1]"] in undo, name
        assert ["s_addc_u32", "s[sgprtdmAGroup1+2]"] in undo, name
        assert any(l[0] == "s_add_i32" for l in undo), name
    assert folded, "the config emitted no tail-folding kernel"


class _Pair:
    def __init__(self, tc, mx=None):
        self.tc, self.mx = tc, mx

    def __getitem__(self, key):
        assert key == "MX"
        return self.mx


def _undo_writer(advance):
    """A writer whose swap marks its tensor and whose last-trip advance is `advance`."""
    writer = KernelWriterAssembly.__new__(KernelWriterAssembly)
    writer.papTdmRefreshPairs = lambda kernel, tPA, tPB: [(tPA, tPB)]
    writer.tdmSwapLdsOffset = lambda kernel, tP: _marker("SWAP_" + tP.tc)

    def increment(kernel, tPA, tPB):
        module = Module("advance %s%s" % (tPA.tc, tPB.tc))
        for item in advance:
            module.add(item)
        return module
    writer.tdmIncrementABWaveSperated = increment
    return writer


def _undo(writer, mx):
    kernel = {"ProblemType": {"MXBlockA": mx, "MXBlockB": mx}}
    tPA, tPB = _Pair("A", _Pair("MXSA")), _Pair("B", _Pair("MXSB"))
    return writer.papUndoLastTripAdvance(kernel, tPA, tPB).flatitems()


@pytest.mark.parametrize("mx", [False, True], ids=["data", "mx"])
def test_undo_inverts_each_descriptor_step_and_replays_the_rest(mx):
    kdim, step = sgpr(100), sgpr(101)
    advance = [
        SAddU32(dst=sgpr("tdmAGroup0+2"), src0=sgpr("tdmAGroup0+2"), src1=sgpr("tdmABIncs")),
        SAddCU32(dst=sgpr("tdmAGroup0+3"), src0=sgpr("tdmAGroup0+3"), src1=0),
        TextBlock("// K dim\n"),
        SSubU32(dst=sgpr("tdmAGroup1+1"), src0=sgpr("tdmAGroup1+1"), src1=sgpr("tdmABIncs")),
        SSubBU32(dst=sgpr("tdmAGroup1+2"), src0=sgpr("tdmAGroup1+2"), src1=0),
        SLShiftRightB64(dst=sgpr(100, 2), shiftHex=hex(16), src=sgpr("tdmMXSAGroup1+2", 2)),
        SSubI32(dst=kdim, src0=kdim, src1=step),
        SMaxI32(dst=kdim, src0=kdim, src1=0),
    ]
    inverse = {SAddU32: SSubU32, SAddCU32: SSubBU32, SSubU32: SAddU32, SSubBU32: SAddCU32, SSubI32: SAddI32}
    items = _undo(_undo_writer(advance), mx)
    sets = [("A", "B")] + ([("MXSA", "MXSB")] if mx else [])
    per = len(items) // len(sets)
    assert len(items) == len(sets) * (2 + len(advance) - 1)  # the TextBlock is dropped
    for n, (a, b) in enumerate(sets):
        group = items[n * per:(n + 1) * per]
        # The swap (its own inverse) first, then the advance in order.
        assert [g.comment for g in group[:2]] == ["SWAP_" + a, "SWAP_" + b]
        for undone, done in zip(group[2:], [i for i in advance if not isinstance(i, TextBlock)]):
            if type(done) in inverse:
                assert type(undone) is inverse[type(done)]
                assert (str(undone.dst), [str(x) for x in undone.srcs]) == (str(done.dst), [str(x) for x in done.srcs])
            else:
                assert undone is done


def test_undo_refuses_a_step_it_cannot_invert():
    counter = SAddU32(dst=sgpr("LoopCounterL"), src0=sgpr("LoopCounterL"), src1=1)
    with pytest.raises(AssertionError, match="not a descriptor step"):
        _undo(_undo_writer([counter]), False)
    scale = SMulI32(dst=sgpr(100), src0=sgpr(100), src1=2)
    with pytest.raises(AssertionError, match="cannot undo SMulI32"):
        _undo(_undo_writer([scale]), False)
    # The inverse keeps the operand order, so a step that is not in place is refused.
    swapped = SAddU32(dst=sgpr("tdmAGroup0+2"), src0=sgpr("tdmABIncs"), src1=sgpr("tdmAGroup0+2"))
    with pytest.raises(AssertionError, match="not in place"):
        _undo(_undo_writer([swapped]), False)
    kdim = SSubI32(dst=sgpr(100), src0=sgpr(101), src1=sgpr(100))
    with pytest.raises(AssertionError, match="not in place"):
        _undo(_undo_writer([kdim]), False)
