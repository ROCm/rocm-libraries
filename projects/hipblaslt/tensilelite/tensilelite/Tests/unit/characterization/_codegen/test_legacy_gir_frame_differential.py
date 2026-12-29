# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame differential on kernels written without the loop model: TensileLite and StinkyTofu
must agree.

In GIR frame mode Observe a recorded kernel carries the frame contract `Finalize` derives from the
swaps the recorder marked, and both GIR frame dumps are written: TensileLite's from that frame,
StinkyTofu's from the contract it imported. `FrameDiff` compares them (structure, action
coverage, frames, and the tokens of each hazard StinkyTofu finds). The mutation tests break
one link of the chain each and expect the comparator to name it. CPU-only: gfx1250 assembly is
emitted, nothing runs on a GPU.
"""

import os
import re
import signal
import subprocess
import sys
import warnings

import pytest

from config_harness import emit_kernels_from_config
from legacy_gir_corpus import (CORPUS_CONFIG, DCP, HALF_PLR, LOCAL_WRITE, MANIFEST, ONE_BUFFER, PAP,
                               RAP, RAP_OFF, SPARSE, entryName)
from tensilelite.Components.GirFrame import Families
from tensilelite.Components.GirFrame.FrameDiff import compare_directory, parse

pytestmark = pytest.mark.unit

_ENTRIES = [entry for entry in MANIFEST
            if entry in HALF_PLR + PAP + RAP_OFF + LOCAL_WRITE + SPARSE + DCP
            or (entry.config, entry.problem) == (CORPUS_CONFIG, 15)
            or any(family in (Families.TDM3, Families.TDM2_EPS) for family, _ in entry.expect)]
_OBSERVE = {"StinkyTofuGirFrameMode": "observe"}


def _emit(config, problem, limit, directory):
    return emit_kernels_from_config(config, limit=limit, arch="gfx1250", problem_index=problem,
                                    global_overrides={**_OBSERVE,
                                                      "StinkyTofuGirFrameDumpDir": directory},
                                    with_kernels=True)


def _analysed(kernel):
    """Whether StinkyTofu runs the GIR frame passes on `kernel`, a kernel of a recorded family: they
    run in its region pipeline, which OptLevel 0 (a ScheduleIterAlg other than 4) leaves off. Observe
    leaves out a kernel whose last PrefetchAcrossPersistent fill lies behind that region."""
    from tensilelite.Components.GirFrame import Recorder
    behindRegion = kernel["PrefetchAcrossPersistent"] and (kernel["HalfPLR"]
                                                           or kernel["ReuseAcrossPersistent"])
    return (Families.classify(kernel) in Recorder.RECORDED_FAMILIES
            and kernel["_StinkyTofuOptLevel"] != 0 and not behindRegion)


@pytest.mark.parametrize("entry", _ENTRIES, ids=[entryName(entry) for entry in _ENTRIES])
def test_tensilelite_and_stinkytofu_agree_on_every_recorded_frame(entry, tmp_path):
    results = _emit(entry.config, entry.problem, entry.limit, str(tmp_path))
    assert results and not [base for base, _src, err, _kernel in results if err]
    analysed = {base for base, _src, _err, kernel in results if _analysed(kernel)}
    if not analysed:
        pytest.skip("StinkyTofu runs no GIR frame pass on the kernels of %s" % entryName(entry))
    reports = compare_directory(str(tmp_path))
    missing = sorted(analysed - {report.kernel for report in reports})
    assert not missing, "no frame dump for %s" % missing
    failures = [str(report) for report in reports if report.errors()]
    assert not failures, "\n".join(failures)
    for report in reports:
        for finding in report.warnings():
            warnings.warn("%s: %s" % (report.kernel, finding))


def test_the_two_copies_of_a_rap_kernel_are_ordered_behind_the_region(tmp_path):
    # The barrier that ends the first copy's accesses closes the tile loop, behind the region, so
    # StinkyTofu finds the reuse copy's two pre-loop fills unfenced against the first copy. That is all
    # it finds, and the barrier is there, ahead of the jump to the reuse copy.
    [entry] = RAP
    results = _emit(entry.config, entry.problem, entry.limit, str(tmp_path))
    assert results and not [base for base, _src, err, _kernel in results if err]
    described = {base: (src, kernel) for base, src, _err, kernel in results if _analysed(kernel)}
    reports = {report.kernel: report for report in compare_directory(str(tmp_path))}
    assert set(reports) == set(described)
    assert {kernel["ReuseAcrossPersistent"] for _src, kernel in described.values()} == {0, 1}
    for base, (src, kernel) in described.items():
        errors = [str(error) for error in reports[base].errors()]
        if not kernel["ReuseAcrossPersistent"]:
            assert not errors, reports[base]
            continue
        assert all("no barrier of the kernel covers" in error for error in errors), reports[base]
        assert len({re.search(r"-> (\d+) on storage", error).group(1) for error in errors}) == 2
        close = src[src.index("\nlabel_PersistentLoopClose:"):]
        assert "s_barrier_wait -1" in close[:close.index("branch to label_RAP_IterN")], base


def test_the_writer_leaves_one_buffer_unfenced_against_its_next_fill(tmp_path):
    # Without GIR such a kernel has one barrier per trip, between the fill and its reads. None keeps a
    # wave from filling the buffer while another still reads it, and Observe reports just that.
    [entry] = ONE_BUFFER
    results = _emit(entry.config, entry.problem, entry.limit, str(tmp_path))
    assert len(results) == 2 and not [base for base, _src, err, _kernel in results if err]
    reports = compare_directory(str(tmp_path))
    assert len(reports) == 2
    for report in reports:
        errors = [str(error) for error in report.errors()]
        assert errors and all("cross-agent WAR" in error and "no barrier of the kernel covers" in error
                              for error in errors), report


@pytest.mark.parametrize("problem, waves", [(10, "4"), (11, "2"), (12, "4"), (13, "2"), (14, "2")])
def test_the_waves_of_local_split_u_get_cross_wave_fences(problem, waves, tmp_path):
    # Problems 11, 13 and 14 have one wave per K slice: were LocalSplitU not counted, StinkyTofu
    # would see a single wave, find no cross-agent hazard and have nothing to report as uncovered.
    results = _emit(CORPUS_CONFIG, problem, 1, str(tmp_path))
    assert results and not [base for base, _src, err, _kernel in results if err]
    [frontend] = tmp_path.glob("*.frontend.gfd")
    [front] = parse(frontend.read_text(encoding="utf-8"))
    assert [kernel["num_waves"] for kernel in front.of("kernel")] == [waves]
    [backend] = tmp_path.glob("*.backend.gfd")
    backs = parse(backend.read_text(encoding="utf-8"))
    assert {back.header["num_waves"] for back in backs if "num_waves" in back.header} == {waves}
    crossing = [h for back in backs for h in back.of("hazard") if h["cross"] == "1"]
    coverage = [c for back in backs for c in back.of("coverage")]
    assert crossing and len(coverage) == len(crossing)
    assert {(c["unfenced"], c["paths"] != "0") for c in coverage} == {("0", True)}


@pytest.mark.parametrize("fault, refusal", [
    ("two buffers on each side", "another LDS buffer"),
    ("swap behind the parity test unmarked", "LDS address"),
])
def test_a_wrong_frame_of_decoupled_pgr_is_refused(fault, refusal, monkeypatch, capsys, tmp_path):
    """The tokens of a kernel with one descriptor set for A and B name no buffer, so the comparator
    has nothing to hold the frame against. The recorder's own checks compare it with the address."""
    from tensilelite.Components.GirFrame import Recorder
    if fault == "two buffers on each side":
        monkeypatch.setattr(Recorder, "decouplePGRBlocks", lambda kernel: (None, 2, 2))
    else:
        monkeypatch.setattr(Recorder.GirFrameRecorder, "paritySwap",
                            lambda self, item, test, tc: item)
    results = _emit(CORPUS_CONFIG, 20, 1, str(tmp_path))
    assert len(results) == 1 and results[0][2] != 0
    assert refusal in capsys.readouterr().out


# --- mutations ------------------------------------------------------------------------------------
#
# StinkyTofu aborts the process on some of these faults after both dumps are written, so each
# mutation emits in a child process and the parent compares the dumps that child left behind. A
# fault the recorder's own checks would refuse first has that check switched off.

# The first entry that records a tdm3 kernel: the probe the mutations below emit.
_PROBE = next(entry for entry in MANIFEST
              if any(family == Families.TDM3 for family, _ in entry.expect))


def _skip_stamp():
    from tensilelite.Components.GirFrame import Finalize, Recorder

    original = Recorder._attachTokens
    skipped = []

    def attach(inst, tokens, data=None):
        if data is not None and data.kind == "Ds" and not skipped:
            skipped.append(data.action)
            data = None
        return original(inst, tokens, data)

    Recorder._attachTokens = attach
    Finalize.checkCoverage = lambda *args, **kwargs: None
    return _PROBE.config, _PROBE.problem


def _extra_branch():
    """A branch from the main loop straight into the no-load loop, which the frame has no edge
    for: it is added after `Finalize` derived the frame, as conversion begins."""
    import rocisa
    from rocisa.code import Label, Module
    from rocisa.instruction import SCBranchSCC1

    original = rocisa.toStinkyTofuModule

    def walk(module):
        for item in module.items():
            yield item
            if isinstance(item, Module):
                yield from walk(item)

    def convert(body, *args, **kwargs):
        target = next(item for item in walk(body)
                      if isinstance(item, Label) and "toPGR1" in item.getLabelName())
        loop = [item for item in body.items()
                if isinstance(item, Module) and str(item.name) == "loopBody"][-1]
        loop.add(SCBranchSCC1(labelName=target.getLabelName(), comment="frame differential"))
        return original(body, *args, **kwargs)

    rocisa.toStinkyTofuModule = convert
    return _PROBE.config, _PROBE.problem


def _unmarked_swap(problem):
    """A's local-read swaps marked as nothing. Its reads then stay in one buffer while the
    tensor loads rotate, so in a later trip a read and a load of the main loop alias although
    their tokens name different buffers. The StreamK kernel's main loop reads the buffer its loads
    do not fill: on two buffers in problem 0, on three in problem 2 (tdm3), where A's swap also
    advances the LDSBufferReadInc every operand's read address is rebuilt from. K5 and K6 would
    each refuse the kernel first, so both are off."""
    from tensilelite.Components.GirFrame import Finalize, Recorder

    original = Recorder.GirFrameRecorder.swap

    def swap(self, item, tc, stream):
        if tc == "A" and stream == Recorder.READ_STREAM:
            return item
        return original(self, item, tc, stream)

    Recorder.GirFrameRecorder.swap = swap
    Finalize.checkAddressWrites = lambda *args, **kwargs: None
    Finalize.checkTokenPhases = lambda *args, **kwargs: None
    return CORPUS_CONFIG, problem


_MUTATIONS = {"skip_stamp": _skip_stamp, "extra_branch": _extra_branch,
              "unmarked_swap_three_buffers": lambda: _unmarked_swap(2)}


def emit_mutated(mutation, directory):
    """The child's half: apply `mutation`, then emit one kernel of its config with both dumps
    on."""
    config, problem = _MUTATIONS[mutation]()
    _emit(config, problem, 1, directory)


def _no_core_dump():
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _mutated_reports(mutation, directory):
    # The child's solution workers outlive an abort, so its output goes to a file rather than a
    # pipe they would hold open, and its whole process group is killed once it exits.
    log = os.path.join(directory, "child.log")
    with open(log, "w", encoding="utf-8") as output:
        child = subprocess.Popen(
            [sys.executable, "-c",
             "import sys, test_legacy_gir_frame_differential as t; "
             "t.emit_mutated(sys.argv[1], sys.argv[2])",
             mutation, directory],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
                 "PYTHONDONTWRITEBYTECODE": "1"},
            stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
            preexec_fn=_no_core_dump)
        try:
            child.wait(timeout=1800)
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    reports = compare_directory(directory)
    if not reports:
        with open(log, encoding="utf-8") as output:
            tail = output.read()[-4000:]
        pytest.fail("the %s child wrote no dump (exit %s):\n%s" % (mutation, child.returncode, tail))
    return reports


@pytest.mark.parametrize("mutation,check,evidence", [
    ("skip_stamp", "A", "carries no GirActionData"),
    ("extra_branch", "S", "is not a GIR edge"),
    ("unmarked_swap_three_buffers", "Z'", "share none"),
])
def test_the_comparator_names_each_injected_fault(mutation, check, evidence, tmp_path):
    reports = _mutated_reports(mutation, str(tmp_path))
    found = [str(f) for report in reports for f in report.errors(check) if evidence in f.message]
    assert found, "\n".join(str(report) for report in reports)
