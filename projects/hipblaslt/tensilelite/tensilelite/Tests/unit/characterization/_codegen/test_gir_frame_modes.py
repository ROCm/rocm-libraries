# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Observe imports, dumps and checks the GIR frame contract and then drops it, so the kernel must
come out exactly as with the mode off. CPU-only: gfx1250 assembly is emitted, nothing runs on a
GPU."""

import dataclasses
import os
import re

import pytest

import legacy_gir_corpus as corpus
from config_harness import emit_kernels_from_config
from tensilelite.Components.GirFrame import Families, Mode
from tensilelite.Components.GirFrame.FrameDiff import parse
from tensilelite.Components.GirFrame.Recorder import setMembers

pytestmark = pytest.mark.unit

_ULM = "tensilelite/Tests/common/gemm/gfx12/ulm_bf16_tn_wio1_gfx1250.yaml"
_TDM = "tensilelite/Tests/common/gemm/gfx12/tdm_gfx1250.yaml"
_TDMPLUSLDS = os.path.join(corpus._DESIGNED, "loopmodel_tdmpluslds.yaml")
_OWN_TDM3 = {"StinkyTofuGirFrameMode": "", "StinkyTofuGirFrameOwnFamilies": ["tdm3"]}
_OWN_TDM2_PGR1 = {"StinkyTofuGirFrameMode": "",
                  "StinkyTofuGirFrameOwnFamilies": ["tdm3", "tdm2_pgr1"]}
_OWN_TDM2_PGR2 = {"StinkyTofuGirFrameMode": "",
                  "StinkyTofuGirFrameOwnFamilies": ["tdm3", "tdm2_pgr1", "tdm2_pgr2"]}
_OWN_TDM2_EPS = {"StinkyTofuGirFrameMode": "",
                 "StinkyTofuGirFrameOwnFamilies": ["tdm3", "tdm2_pgr1", "tdm2_pgr2", "tdm2_eps"]}
#: The families of the kernels that prefetch across persistent tiles.
_OWN_PAP = {"StinkyTofuGirFrameMode": "", "StinkyTofuGirFrameOwnFamilies": ["tdm2_pap", "tdm2_eps"]}


def _mode(value):
    return {"StinkyTofuGirFrameMode": value}


def test_loop_model_kernels_come_out_of_observe_as_of_off():
    # The first problem of each config builds UseLoopModel kernels, the only ones with a contract.
    entries = tuple(corpus.configEntries(path)[0] for path in (_ULM, _TDMPLUSLDS))
    off = corpus.digestManifest(entries, tokens=False, overrides=_mode("off"))
    observe = corpus.digestManifest(entries, tokens=False, overrides=_mode("observe"))
    assert not off["failures"] and not observe["failures"]
    assert sum(kernel["family"] == "loop_model" for kernel in off["kernels"]) >= 2
    assert corpus.compareDigests(off, observe, asmOnly=True) == []


def test_a_loop_model_contract_states_every_edge_the_kernel_branches_on(monkeypatch, capfd):
    """StinkyTofu checks the emitted branches against the edges the contract states, so an edge the
    loop model forgets is named: Observe warns, and Own refuses the kernel."""
    from tensilelite.Lowering.gir import frame_contract
    entries, edgesOf, dropped = corpus.configEntries(_ULM)[:1], frame_contract._cfg_edges_of, set()

    def withoutTheBackEdges(prog, plans):
        edges = edgesOf(prog, plans)
        dropped.update((edge.src, edge.dst) for edge in edges if edge.back)
        return [edge for edge in edges if not edge.back]

    def undeclared():
        assert not corpus.digestManifest(entries, tokens=False,
                                         overrides=_mode("observe"))["failures"]
        return [line.split("does not declare:")[1].split()
                for line in capfd.readouterr().err.splitlines() if "does not declare:" in line]

    assert undeclared() == []
    monkeypatch.setattr(frame_contract, "_cfg_edges_of", withoutTheBackEdges)
    named = undeclared()
    assert named and dropped
    assert {word for words in named for word in words if "->" in word} \
        == {"%d->%d" % edge for edge in dropped}


def test_legacy_kernels_come_out_of_observe_as_of_off(tmp_path):
    # Observe imports and drops the contract of every kernel it records, so a legacy kernel must
    # come out as with the mode off, token stream included. A forced mode changes a tdm3 kernel by
    # design: it decides whether the kernel keeps its third LDS buffer.
    entries = tuple(entry for entry in corpus.MANIFEST
                    if all(family != Families.TDM3 for family, _ in entry.expect))
    off = corpus.digestManifest(entries, os.path.join(str(tmp_path), "off"), overrides=_mode("off"))
    observe = corpus.digestManifest(entries, os.path.join(str(tmp_path), "observe"),
                                    overrides=_mode("observe"))
    assert len(entries) > 1 and len(off["kernels"]) >= len(entries)
    assert corpus.compareDigests(off, observe) == []


@pytest.mark.parametrize("skipped", [1, 2])
def test_a_recorded_kernel_whose_read_cursor_misses_a_swap_is_refused(monkeypatch, capsys, skipped):
    """The storage check cannot see this fault: it takes its candidates from the cursor that is
    wrong. K6 compares the tokens with the swaps of the read address."""
    from tensilelite.Components.GirFrame import Recorder
    monkeypatch.setattr(Recorder, "RECORDED_FAMILIES",
                        Recorder.RECORDED_FAMILIES | {Families.TDM2_PGR2})
    entry = next(entry for entry in corpus.MANIFEST
                 if any(family == Families.TDM2_PGR2 for family, _ in entry.expect))
    swapRead, calls = Recorder.LdsCursor.swapRead, []

    def missing(cursor):
        calls.append(cursor)
        if len(calls) != skipped:
            swapRead(cursor)

    monkeypatch.setattr(Recorder.LdsCursor, "swapRead", missing)
    kernels = corpus.digestManifest((entry,), tokens=False, overrides=_mode("observe"))["kernels"]
    assert len(calls) >= skipped
    # The writer turns the refusal into a warning and an error code. One swap is missed, so one
    # kernel of the entry is refused.
    assert sum(kernel["err"] != 0 for kernel in kernels) == 1
    assert "LDS read(s) carry the token of another LDS buffer" in capsys.readouterr().out


@pytest.mark.parametrize("refused", [1, 2])
def test_a_kernel_stinkytofu_refuses_fails_alone(monkeypatch, capsys, refused):
    """StinkyTofu refuses the contract of one of two owned kernels that one writer emits. That
    kernel gets an error code, with the reason, and the other comes out as it does without the
    refusal, also when it is written after the refused one."""
    from tensilelite.Components.GirFrame import Attach
    install, installs = Attach.install_contract, []

    def withoutBackEdges(stModule, contract):
        installs.append(contract)
        if len(installs) == refused:
            assert any(edge.back for edge in contract.cfgEdges)
            contract = dataclasses.replace(
                contract, cfgEdges=[edge for edge in contract.cfgEdges if not edge.back])
        install(stModule, contract)

    def emit():
        return emit_kernels_from_config(corpus.CORPUS_CONFIG, limit=2, arch="gfx1250",
                                        canonical=False, problem_index=0,
                                        global_overrides=_OWN_TDM2_PGR2)

    whole = emit()
    assert len(whole) == 2 and all(err == 0 and src for _, src, err in whole)
    capsys.readouterr()
    monkeypatch.setattr(Attach, "install_contract", withoutBackEdges)
    partial = emit()
    assert len(installs) == 2
    [failed] = [result for result in partial if result[2] != 0]
    assert failed[1] == ""
    assert [result for result in partial if result != failed] \
        == [result for result in whole if result[0] != failed[0]]
    out = capsys.readouterr().out
    assert "StinkyTofu refused the kernel: GirFrameEdgeCheck: " in out
    assert "does not declare:" in out


def test_every_read_ahead_names_the_buffer_the_read_address_moved_to(monkeypatch):
    """A trip that prefetches two or three sub-iterations of the next one moves its read address
    once, so all of those reads name one buffer. K6 refuses a kernel whose tokens move again."""
    from tensilelite.Components.GirFrame import Recorder
    monkeypatch.setattr(Recorder, "RECORDED_FAMILIES",
                        Recorder.RECORDED_FAMILIES | {Families.TDM2_PGR2})
    entry = corpus.configEntries(_TDM)[7]
    seen = set()
    for base, src, err, kernel in emit_kernels_from_config(
            entry.config, limit=entry.limit, arch="gfx1250", canonical=False,
            problem_index=entry.problem, global_overrides=_mode("observe"), with_kernels=True):
        if Families.classify(kernel) == Families.TDM2_PGR2:
            assert err == 0 and src, base
            seen.add(kernel["PrefetchLocalRead"])
    assert seen == {2, 3}


def test_a_recorded_kernel_comes_out_of_observe_unchanged_and_its_frame_dumps_agree(monkeypatch,
                                                                                    tmp_path):
    """Recording tdm2_pgr2 as well takes the recorder, Finalize, the contract StinkyTofu imports and
    both frame dumps through a real kernel of the first tdm2_pgr2 entry, also where no family is
    recorded yet: Observe emits it as Off does, and FrameDiff finds TensileLite's frame
    and StinkyTofu's in agreement."""
    from tensilelite.Components.GirFrame import Recorder
    from tensilelite.Components.GirFrame.FrameDiff import compare_directory
    monkeypatch.setattr(Recorder, "RECORDED_FAMILIES",
                        Recorder.RECORDED_FAMILIES | {Families.TDM2_PGR2})
    entry = next(entry for entry in corpus.MANIFEST
                 if any(family == Families.TDM2_PGR2 for family, _ in entry.expect))
    frames = os.path.join(str(tmp_path), "frames")
    off = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "off"),
                                overrides=_mode("off"))
    observe = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "observe"),
                                    overrides={**_mode("observe"), "StinkyTofuGirFrameDumpDir": frames})
    assert corpus.compareDigests(off, observe) == []
    reports = compare_directory(frames)
    assert reports and not [str(report) for report in reports if report.errors()]


def test_owning_tdm3_changes_the_tdm3_kernels_alone():
    # The corpus's tdm3 entries emit in Observe; owning tdm3 overrides it. Observe keeps the third
    # buffer of every legacy kernel that asks for one, Own only of a kernel GIR can order
    # on three (Mode.keepsLegacyTripleBuffer): a tdm3 kernel of Observe that Own does not take falls back to two buffers,
    # under the name of a two-buffer kernel.
    entries = tuple(entry for entry in corpus.MANIFEST
                    if any(family == Families.TDM3 for family, _ in entry.expect)) \
        + (corpus.MANIFEST[0],)
    observed = corpus.digestManifest(entries, tokens=False, overrides=_mode("observe"))
    owned = corpus.digestManifest(entries, tokens=False, overrides=_OWN_TDM3)
    assert not observed["failures"] and not owned["failures"]

    def tdm3(digest):
        return {(kernel["entry"], kernel["kernel"]) for kernel in digest["kernels"]
                if kernel["family"] == Families.TDM3}

    changes = corpus.compareDigests(observed, owned, asmOnly=True)
    assert tdm3(owned) and tdm3(owned) <= tdm3(observed)
    assert {(entry, kernel) for what, entry, kernel in changes if what != "new"} == tdm3(observed)
    fallbacks = {(entry, kernel) for what, entry, kernel in changes if what == "new"}
    assert not fallbacks & tdm3(owned)
    assert len(fallbacks) == len(tdm3(observed) - tdm3(owned))


@pytest.mark.parametrize("problem", [6, 10, 11])
def test_an_owned_tdm3_kernel_takes_gir_s_fences_in_place_of_the_writer_s(problem):
    # Problems 10 and 11 have LocalSplitU 2. StinkyTofu aborts when a cross-wave hazard of an owned
    # kernel reaches its consumer on a path without a fence, so emitting one checks its fences.
    results = emit_kernels_from_config(corpus.CORPUS_CONFIG, limit=1, arch="gfx1250",
                                       canonical=False, problem_index=problem,
                                       global_overrides=_OWN_TDM3, with_kernels=True)
    [(_base, src, err, kernel)] = results
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    assert "GIR fence" in src
    assert "bypass sync" not in src and "auto token transition barrier" not in src


@pytest.mark.parametrize("problem", [6, 9])
def test_an_owned_tdm3_kernel_keeps_a_fill_in_flight_through_its_main_loop(problem):
    # Each trip reads the buffer filled two trips before, so no wait of the loop drains the tensor
    # counter, the scales' read of MX problem 6 included. A short trip reaches the loop's guard with
    # the first prefetch alone, and the guard sends it to the one-trip exit, which drains: the
    # loop's entry has both prefetches in flight and drains nothing.
    [(_base, src, err, kernel)] = emit_kernels_from_config(
        corpus.CORPUS_CONFIG, limit=1, arch="gfx1250", canonical=False, problem_index=problem,
        global_overrides=_OWN_TDM3, with_kernels=True)
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    start = src.index("\nlabel_LoopBeginL:")
    end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
    waits = re.findall(r"s_wait_tensorcnt (\d+)", src[start:end])
    assert waits and "0" not in waits
    entry = src.index("\nlabel_openLoopL:")
    assert "s_wait_tensorcnt 0" not in src[entry:src.index("s_barrier_signal", entry)]
    assert "s_wait_tensorcnt 0" in src[src.index("\nlabel_toPGR1:"):]


def _emitEntry(entry, overrides=None):
    return emit_kernels_from_config(
        entry.config, limit=entry.limit, arch="gfx1250", canonical=False,
        problem_index=entry.problem,
        global_overrides={**(entry.overrides or {}), **(overrides or {})}, with_kernels=True)


def _severalWaves(kernel):
    """Whether `kernel` has another wave to fence; GIR gives one wave its waits alone."""
    return kernel["NumThreads"] > kernel["WavefrontSize"]


def _ownablePgr1(kernel):
    return Families.classify(kernel) == Families.TDM2_PGR1 and Mode.ownable(kernel)


def test_owning_tdm2_pgr1_changes_its_ownable_kernels_alone():
    # GIR owns a tdm2_pgr1 kernel up to PGR1 (Mode.ownable): the corpus's ScheduleIterAlg 3
    # tdm2_pgr1 kernels, and the kernels of the other families its entries hold, come out as they
    # do when the family is not owned.
    entries = [entry for entry in corpus.MANIFEST
               if any(family == Families.TDM2_PGR1 for family, _ in entry.expect)]
    owned = []
    for entry in entries:
        before = {base: src for base, src, err, _kernel in _emitEntry(entry, _OWN_TDM3) if not err}
        for base, src, err, kernel in _emitEntry(entry, _OWN_TDM2_PGR1):
            assert err == 0 and base in before
            changed = corpus.canonicalAsm(src) != corpus.canonicalAsm(before[base])
            assert changed == _ownablePgr1(kernel), base
            owned += [base] if changed else []
    assert len(owned) >= 2


@pytest.mark.parametrize("name", ["decouple_pgr_tdm_fuse_gfx1250-0", "tdmpluslds_tdm_gfx1250-0"])
def test_an_owned_tdm2_pgr1_kernel_takes_gir_s_fences_in_place_of_the_writer_s(name):
    # The writer syncs twice before a trip reads the tile it loads; GIR fences the refill (WAR) and
    # the reads of what it loads (RAW) instead. Each trip reads the tile it loads, so its loop
    # drains the tensor counter behind the RAW fence, after the refill.
    entry = next(entry for entry in corpus.MANIFEST if corpus.entryName(entry) == name)
    [src] = [src for _base, src, err, kernel in _emitEntry(entry, _OWN_TDM2_PGR1)
             if not err and _ownablePgr1(kernel) and _severalWaves(kernel)]
    assert "PGR, and wait until LW done to sync" not in src
    assert "PGR1 and TDM, another wait to sync" not in src
    assert "bypass sync" not in src and "auto token transition barrier" not in src
    start = src.index("\nlabel_LoopBeginL:")
    end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
    loop = src[start:end]
    assert "GIR fence (WAR)" in loop
    drain = loop.index("s_wait_tensorcnt 0", loop.index("tensor_load_to_lds"))
    assert "GIR fence (RAW)" in loop[drain:]


def test_an_owned_pgr0_kernel_fences_each_trip_from_the_one_before():
    # The loop fills one buffer and reads it in the same trip, and nothing is loaded ahead of it. The
    # next trip's fill has to wait for this trip's reads, which GIR only sees along the back edge.
    config = os.path.join(corpus._COMMON, "cgemm_gfx1250.yaml")
    kernels = [src for _base, src, err, kernel in emit_kernels_from_config(
                   config, limit=8, arch="gfx1250", canonical=False, problem_index=0,
                   global_overrides=_OWN_TDM2_PGR1, with_kernels=True)
               if not err and kernel["PrefetchGlobalRead"] == 0 and _ownablePgr1(kernel)
               and _severalWaves(kernel)]
    assert kernels
    for src in kernels:
        start = src.index("\nlabel_LoopBeginL:")
        end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
        ahead, behind = src[start:end].split("tensor_load_to_lds")
        assert re.findall(r"s_barrier_wait .*?(GIR fence \(\w+\))", ahead) == ["GIR fence (WAR)"]
        assert re.findall(r"s_barrier_wait .*?(GIR fence \(\w+\))", behind) == ["GIR fence (RAW)"]
        assert "auto token transition barrier" not in src[start:end]


def _ownablePgr2(kernel):
    return Families.classify(kernel) == Families.TDM2_PGR2 and Mode.ownable(kernel)


_PGR2_ENTRIES = [entry for entry in corpus.MANIFEST
                 if any(family == Families.TDM2_PGR2 for family, _ in entry.expect)]


def test_owning_tdm2_pgr2_changes_its_ownable_kernels_alone():
    owned = []
    for entry in _PGR2_ENTRIES:
        before = {base: src for base, src, err, _kernel in _emitEntry(entry, _OWN_TDM2_PGR1)
                  if not err}
        for base, src, err, kernel in _emitEntry(entry, _OWN_TDM2_PGR2):
            assert err == 0 and base in before
            changed = corpus.canonicalAsm(src) != corpus.canonicalAsm(before[base])
            assert changed == _ownablePgr2(kernel), base
            owned += [base] if changed else []
    assert len(owned) >= 2


def test_owning_tdm2_eps_changes_its_ownable_kernels_alone():
    # The two copies of an ExpandPointerSwap loop each fill one buffer and read the other, so each
    # needs its own pair of fences: one before its fill, one before it reads what was filled.
    owned = 0
    for entry in corpus.MANIFEST:
        if {family for family, _ in entry.expect} != {Families.TDM2_EPS}:
            continue
        before = {base: src for base, src, err, _kernel in _emitEntry(entry, _OWN_TDM2_PGR2)
                  if not err}
        for base, src, err, kernel in _emitEntry(entry, _OWN_TDM2_EPS):
            assert err == 0 and base in before
            changed = corpus.canonicalAsm(src) != corpus.canonicalAsm(before[base])
            assert changed == Mode.ownable(kernel), base
            if not changed:
                continue
            owned += 1
            assert "bypass sync" not in src and "auto token transition barrier" not in src, base
            start = src.index("\nlabel_LoopBeginL:")
            end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
            copies = src[start:end].split("tensor_load_to_lds")
            assert len(copies) == 3, base
            for beforeFill, after in zip(copies, copies[1:]):
                assert "GIR fence (WAR)" in beforeFill, base
                assert "GIR fence (RAW)" in after, base
    assert owned >= 3


def test_owning_dcp_changes_its_kernels_and_fences_the_single_buffer_on_both_sides_of_its_fill():
    # The side with one buffer fills it again in the trip that reads it. That fill must follow the
    # reads of every wave and come ahead of the next ones, so the loop has a fence for each. With
    # one descriptor set for A and B, half the waves skip a fill: a fence there would hang them.
    others = {"StinkyTofuGirFrameMode": "", "StinkyTofuGirFrameOwnFamilies":
              sorted(Mode.OWNABLE_FAMILIES - {Families.DCP})}
    owned = 0
    for entry in corpus.DCP:
        before = {base: src for base, src, err, _kernel in _emitEntry(entry, others) if not err}
        for base, src, err, kernel in _emitEntry(entry):
            assert err == 0 and base in before and Mode.ownsLegacyLds(kernel), base
            owned += 1
            assert corpus.canonicalAsm(src) != corpus.canonicalAsm(before[base])
            assert "bypass sync" not in src and "auto token transition barrier" not in src, base
            start = src.index("\nlabel_LoopBeginL:")
            end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
            loop = src[start:end]
            kinds = {kind for fence in re.findall(r"GIR fence \((\S+)\)", loop)
                     for kind in fence.split(",")}
            assert {"RAW", "WAR"} <= kinds, base
            arms = re.findall(r"s_cbranch_\w+ +(label_Dcp(?:Early|Late)Fill\w+End)\b(.*?)\n\1:",
                              loop, re.S)
            assert bool(arms) == ("B" in setMembers(kernel, "A")), base
            for label, arm in arms:
                assert "tensor_load_to_lds" in arm and "s_barrier" not in arm, (base, label)
    assert owned == 4


def test_owning_the_kernels_without_tdm_orders_their_local_writes():
    # A trip fills each buffer with several stores. Each wave writes its own part of it, so a fence
    # stands ahead of the fill and ahead of its first read, and none between two of its stores.
    owned = 0
    for entry in corpus.LOCAL_WRITE + corpus.ONE_BUFFER:
        before = {base: src for base, src, err, _kernel in _emitEntry(entry, _OWN_PAP) if not err}
        for base, src, err, kernel in _emitEntry(entry):
            assert err == 0 and base in before
            changed = corpus.canonicalAsm(src) != corpus.canonicalAsm(before[base])
            assert changed == Mode.ownable(kernel), base
            if not changed:
                continue
            owned += 1
            assert "bypass sync" not in src and "auto token transition barrier" not in src, base
            if not _severalWaves(kernel):
                continue
            start = src.index("\nlabel_LoopBeginL:")
            end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
            fences = re.findall(r"GIR fence \((\S+)\)", src[start:end])
            kinds = {kind for fence in fences for kind in fence.split(",")}
            # With one buffer each fill also overwrites the one before it.
            assert kinds == {"RAW", "WAR"} | ({"WAW"} if kernel["1LDSBuffer"] else set()), base
    assert owned >= 7


def test_owned_sparse_kernels_order_their_metadata(tmp_path):
    # The metadata is a third operand of the ring. StinkyTofu orders each of its buffers, as those of
    # A and B: a read after the fill it needs, and the next fill after the last read.
    owned = 0
    for entry in corpus.SPARSE:
        directory = tmp_path / corpus.entryName(entry)
        for base, src, err, kernel in _emitEntry(entry, {"StinkyTofuGirFrameDumpDir": str(directory)}):
            assert err == 0 and Mode.ownsLegacyLds(kernel), base
            assert "bypass sync" not in src and "auto token transition barrier" not in src, base
            backs = parse((directory / (base + ".backend.gfd")).read_text(encoding="utf-8"))
            ordered = {(hazard["kind"], hazard["storage"]) for back in backs
                       for hazard in back.of("hazard")}
            for kind in ("RAW", "WAR"):
                assert sum(found == kind for found, _ in ordered) == 3 * kernel["NumLdsBlk"], base
            owned += 1
    assert owned == 17


def test_the_waves_of_a_split_half_plr_loop_meet_at_the_same_barriers():
    # Wave 0 runs its own copy of the loop and alone posts the cluster signal. Each copy once chose
    # its cluster handshakes by itself; the choices differed under GIR's fences, and the kernel hung.
    [(base, src, err, kernel)] = _emitEntry(corpus.HALF_PLR[-1], _OWN_TDM2_PGR2)
    assert err == 0 and Mode.ownable(kernel) and kernel["_HalfPLR"] and kernel["ClusterBarrier"]
    wave0, others = re.search(r"\nlabel_LoopBeginL_CBWave0:(.*?)\nlabel_skipCBPreSignal_\d+:"
                              r"(.*?)\nlabel_LoopEndL:", src, re.S).groups()
    waits = [re.findall(r"^s_barrier_wait (-\d)", copy, re.M) for copy in (wave0, others)]
    assert waits[0] == waits[1], base
    assert "-1" in waits[0] and "-3" in waits[0], base
    assert "s_barrier_signal -3" in wave0 and "s_barrier_signal -3" not in others, base


def test_an_owned_tdm2_pgr2_kernel_keeps_a_fill_in_flight_through_its_main_loop():
    # Each trip reads the tile the trip before loaded, so the loop waits for all but the newest
    # fill. Only the arm that skips the second prefetch drains, before it joins the loop's entry.
    # A HalfPLR loop reads the first half of that fill a trip early: the test below is for those.
    # ReuseAcrossPersistent unrolls its main loop.
    kernels = [(base, src, _severalWaves(kernel)) for entry in _PGR2_ENTRIES
               for base, src, err, kernel in _emitEntry(entry, _OWN_TDM2_PGR2)
               if not err and _ownablePgr2(kernel) and not kernel["_HalfPLR"]
               and not kernel["ReuseAcrossPersistent"]]
    assert {fenced for _base, _src, fenced in kernels} == {True, False}
    for base, src, fenced in kernels:
        assert ("GIR fence" in src) == fenced, base
        assert "bypass sync" not in src and "auto token transition barrier" not in src, base
        start = src.index("\nlabel_LoopBeginL:")
        end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
        waits = re.findall(r"s_wait_tensorcnt (\d+)", src[start:end])
        assert waits and "0" not in waits, base


def test_an_owned_half_plr_kernel_leaves_each_copy_of_its_loop_with_the_fill_in_flight():
    # The loop has three copies, six when it is split by wave. Each fills one buffer, and at PGR2 the
    # next copy is the first to read it, so no copy may drain the fill it has just issued.
    kernels = [(base, src) for entry in corpus.HALF_PLR
               for base, src, err, kernel in _emitEntry(entry, _OWN_TDM2_PGR2)
               if not err and _ownablePgr2(kernel) and kernel["_HalfPLR"]]
    assert len(kernels) == len(corpus.HALF_PLR)
    for base, src in kernels:
        loop = src[src.index("\nlabel_LoopBeginL:"):src.index("\nlabel_LoopEndL:")]
        copies = [copy for copy in re.split(r"s_cbranch_\w+\s+label_(?:Loop|skipCBPreSignal_\d)", loop)
                  if "tensor_load_to_lds" in copy]
        assert len(copies) == (6 if "label_LoopBeginL_CBWave0:" in loop else 3), base
        for copy in copies:
            assert "GIR fence (WAR)" in copy and "GIR fence (RAW)" in copy, base
            assert "s_wait_tensorcnt" in copy, base
            assert "s_wait_tensorcnt 0" not in copy.rsplit("tensor_load_to_lds", 1)[1], base


def _ownedPapKernels():
    return [(base, src, kernel) for entry in corpus.PAP
            for base, src, err, kernel in _emitEntry(entry, _OWN_PAP)
            if not err and kernel["PrefetchAcrossPersistent"] and Mode.ownsLegacyLds(kernel)]


def test_an_owned_pap_kernel_orders_the_first_fill_on_both_paths_into_the_tile():
    # The tile before may have issued the first fill, in which case this one branches past its own.
    # The wait and the fence ahead of the first read must therefore lie behind the join.
    kernels = _ownedPapKernels()
    assert {kernel["PrefetchGlobalRead"] for _, _, kernel in kernels} == {1, 2}
    for base, src, _ in kernels:
        assert "s_cbranch_scc1 label_SK_PrefetchPrimed" in src, base
        joined = src.index("\nlabel_SK_PrefetchPrimedMerge:")
        ahead = src[joined:src.index("\nds_load", joined)]
        assert "GIR fence (RAW)" in ahead, base
        assert "s_wait_tensorcnt" in ahead[:ahead.index("GIR fence (RAW)")], base


def test_an_owned_pap_kernel_fences_each_prefetch_of_the_next_tile():
    """HalfPLR has such a prefetch for each copy of its loop body, and ReuseAcrossPersistent one behind
    each copy of the compute section. Each refills a buffer the waves may still be reading."""
    emitted = [(base, src, kernel) for entry in corpus.PAP + corpus.RAP
               for base, src, err, kernel in _emitEntry(entry, _OWN_PAP)
               if not err and kernel["PrefetchAcrossPersistent"] and Mode.ownsLegacyLds(kernel)
               and (kernel["_HalfPLR"] or kernel["ReuseAcrossPersistent"])]
    assert {bool(kernel["_HalfPLR"]) for _, _, kernel in emitted} == {False, True}
    for base, src, kernel in emitted:
        prefetches = re.split(r"^label_PersistentSkipPrefetch\w*:", src, flags=re.M)[:-1]
        assert len(prefetches) == (4 if kernel["_HalfPLR"] else 2), base
        for ahead in prefetches:
            fill = ahead[ahead.rindex("s_cbranch_scc1 label_PersistentSkipPrefetch"):]
            assert "GIR fence" in fill[:fill.index("tensor_load_to_lds")], base


def test_an_owned_cluster_pap_kernel_drains_its_waves_before_it_signals_the_cluster():
    # The signal lets a peer workgroup write this one's LDS, and wave 0 posts it for all: they must
    # have met after their reads, and the fill they wait for must have landed.
    kernels = [(base, src, kernel) for base, src, kernel in _ownedPapKernels()
               if kernel["ClusterBarrier"]]
    assert {kernel["PrefetchGlobalRead"] for _, _, kernel in kernels} == {1, 2}
    for base, src, _ in kernels:
        end = src.index("\nlabel_PersistentMC_SkipPapSignal")
        handshake = src[src.rindex("s_cbranch_scc1 label_PersistentSkipPrefetch", 0, end):end]
        order = re.findall(r"^s_(?:wait_dscnt 0|barrier_(?:signal|wait) -\d)", handshake, re.M)
        assert order == ["s_wait_dscnt 0", "s_barrier_signal -1", "s_barrier_wait -1",
                         "s_barrier_signal -3"], base


@pytest.mark.parametrize("group", [0, 1], ids=["plr", "half_plr"])
def test_an_owned_a2a_gemm_kernel_orders_the_election_ticket_with_the_first_fill(group):
    # Wave 0 publishes the ticket at the start of LDS buffer 0, every wave reads it, and the first
    # fill writes over it. The whole workgroup skips the election or none of it does, so the fence
    # ahead of the ticket's read stands inside it. The one ahead of the fill lies behind the place
    # where the waves that enqueue join the others.
    kernels = [(base, src) for base, src, err, kernel in emit_kernels_from_config(
                   corpus.FUSED_A2A[0].config, limit=None, arch="gfx1250", canonical=False,
                   size_group_index=group, with_kernels=True)
               if not err and Mode.ownsLegacyLds(kernel)]
    assert kernels
    for base, src in kernels:
        drawn = src.index("\nlabel_a2a_ticket_drawn:")
        read = src.index("\nds_load_b32", drawn)
        joined = src.index("\nlabel_A2ASkipEnqueueWave:", read)
        fill = src.index("\ntensor_load_to_lds", joined)
        assert src[drawn:read].count("GIR fence (RAW)") == 1, base
        assert src[read:joined].count("s_barrier_signal -1") == 0, base
        assert "GIR fence (WAR)" in src[joined:fill], base
        assert "every wave passed its last flag wait" in src[fill:], base
