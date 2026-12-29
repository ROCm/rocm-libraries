# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Observe imports, dumps and checks the GIR frame contract and then drops it, so the kernel must
come out exactly as with the mode off. CPU-only: gfx1250 assembly is emitted, nothing runs on a
GPU."""

import os
import re

import pytest

import legacy_gir_corpus as corpus
from config_harness import emit_kernels_from_config
from tensilelite.Components.GirFrame import Families

pytestmark = pytest.mark.unit

_ULM = "tensilelite/Tests/common/gemm/gfx12/ulm_bf16_tn_wio1_gfx1250.yaml"
_TDM = "tensilelite/Tests/common/gemm/gfx12/tdm_gfx1250.yaml"
_ZGEMM = "tensilelite/Tests/common/gemm/gfx12/zgemm_gfx1250.yaml"
_TDMPLUSLDS = os.path.join(corpus._DESIGNED, "loopmodel_tdmpluslds.yaml")
_OWN_TDM3 = {"StinkyTofuGirFrameMode": "", "StinkyTofuGirFrameOwnFamilies": ["tdm3"]}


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


def test_legacy_kernels_come_out_of_observe_unchanged(tmp_path):
    # Observe records tdm3 alone, so it has nothing to import for a legacy kernel of any other
    # family and must not even change its token stream. A forced mode changes a tdm3 kernel by
    # design: it decides whether the kernel keeps its third LDS buffer.
    entries = tuple(entry for entry in corpus.MANIFEST
                    if all(family != Families.TDM3 for family, _ in entry.expect))
    default = corpus.digestManifest(entries, os.path.join(str(tmp_path), "default"))
    observe = corpus.digestManifest(entries, os.path.join(str(tmp_path), "observe"),
                                    overrides=_mode("observe"))
    assert len(default["kernels"]) == len(entries) > 1
    assert corpus.compareDigests(default, observe) == []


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
    (kernel,) = corpus.digestManifest((entry,), tokens=False, overrides=_mode("observe"))["kernels"]
    assert len(calls) >= skipped
    # The writer turns the refusal into a warning and an error code.
    assert kernel["err"] != 0
    assert "LDS read(s) carry the token of another LDS buffer" in capsys.readouterr().out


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


def test_the_trip_after_an_expand_pointer_swap_loop_reads_the_buffer_it_filled():
    """The even exit of an ExpandPointerSwap loop moves the local-write address on by one buffer and
    the offset back by one. The write token must stay with them: the trip after the loop reads what
    it wrote, so its stores and its last reads name one buffer, and its first reads the other."""
    results = emit_kernels_from_config(_ZGEMM, limit=2, arch="gfx1250", canonical=False,
                                       problem_index=0, with_kernels=True)
    assert results
    for base, src, err, kernel in results:
        assert err == 0 and kernel["ExpandPointerSwap"] and kernel["PrefetchGlobalRead"] == 2, base
        start = src.index("\nlabel_LoopEndL:")
        trip = re.findall(r"^ds_(store|load)_\w+ .*sync LDS(\d)", src[start:src.index(
            "\nlabel_", start + 1)], re.M)
        kinds = [kind for kind, _token in trip]
        assert kinds[0] == kinds[-1] == "load" and "store" in kinds, base
        filled = {token for kind, token in trip if kind == "store"}
        assert filled == {trip[-1][1]} and trip[0][1] not in filled, base


def test_a_recorded_kernel_comes_out_of_observe_unchanged_and_its_frame_dumps_agree(monkeypatch,
                                                                                    tmp_path):
    """Recording tdm2_pgr2 as well takes the recorder, Finalize, the contract StinkyTofu imports and
    both frame dumps through a real kernel of the first tdm2_pgr2 entry, also where no family is
    recorded yet: Observe emits it as the default does, and FrameDiff finds TensileLite's frame
    and StinkyTofu's in agreement."""
    from tensilelite.Components.GirFrame import Recorder
    from tensilelite.Components.GirFrame.FrameDiff import compare_directory
    monkeypatch.setattr(Recorder, "RECORDED_FAMILIES",
                        Recorder.RECORDED_FAMILIES | {Families.TDM2_PGR2})
    entry = next(entry for entry in corpus.MANIFEST
                 if any(family == Families.TDM2_PGR2 for family, _ in entry.expect))
    frames = os.path.join(str(tmp_path), "frames")
    default = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "default"))
    observe = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "observe"),
                                    overrides={**_mode("observe"), "StinkyTofuGirFrameDumpDir": frames})
    assert corpus.compareDigests(default, observe) == []
    reports = compare_directory(frames)
    assert reports and not [str(report) for report in reports if report.errors()]


def test_owning_tdm3_changes_the_tdm3_kernels_alone():
    # The corpus's tdm3 entries emit in Observe; owning tdm3 overrides it. Observe keeps the third
    # buffer of every legacy kernel that asks for one, Own only of a kernel GIR can order
    # (Mode.ownable): a tdm3 kernel of Observe that Own does not take falls back to two buffers,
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


def test_an_owned_tdm3_kernel_drains_on_the_short_arm_alone():
    # The arm that skips the second prefetch holds no instruction of its own. Finalize anchors it, so
    # it stays a path of the frame and pays for its own drain; the join keeps the long arm's last
    # fill in flight. Without the anchor every tile waits for both fills at the join.
    [(_base, src, err, kernel)] = emit_kernels_from_config(
        "tensilelite/Tests/common/gemm/gfx12/tdm_3lds_buffers_gfx1250.yaml", limit=1, arch="gfx1250",
        canonical=False, problem_index=0, global_overrides=_OWN_TDM3, with_kernels=True)
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    arm, join = src.index("\nlabel_skipPGR2_1:"), src.index("\nlabel_skipPGR2_2:")
    assert re.findall(r"s_wait_tensorcnt (\d+)", src[arm:join]) == ["0"]
    assert re.search(r"s_wait_tensorcnt (\d+)", src[join:]).group(1) == "1"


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
