# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Observe imports, dumps and checks the GIR frame contract and then drops it, so the kernel must
come out exactly as with the mode off. CPU-only: gfx1250 assembly is emitted, nothing runs on a
GPU."""

import os

import pytest

import legacy_gir_corpus as corpus
from tensilelite.Components.GirFrame import Families

pytestmark = pytest.mark.unit

_ULM = "tensilelite/Tests/common/gemm/gfx12/ulm_bf16_tn_wio1_gfx1250.yaml"
_TDMPLUSLDS = os.path.join(corpus._DESIGNED, "loopmodel_tdmpluslds.yaml")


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
