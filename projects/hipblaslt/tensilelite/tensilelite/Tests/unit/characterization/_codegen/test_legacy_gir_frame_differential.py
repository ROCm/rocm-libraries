# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame differential on kernels written without the loop model: TensileLite and StinkyTofu
must agree.

In GIR frame modes Lower and Own a kernel carries the frame contract `Finalize` derives from the
swaps the recorder marked, and both GIR frame dumps are written: TensileLite's from that frame,
StinkyTofu's from the contract it imported. `FrameDiff` compares them (structure, action
coverage, frames, and the tokens of each hazard StinkyTofu finds). The mutation tests break
one link of the chain each and expect the comparator to name it, or TensileLite or StinkyTofu to
refuse the kernel.
CPU-only: gfx1250 assembly is emitted, nothing runs on a GPU.
"""

import os
import re
import signal
import subprocess
import sys
import warnings

import pytest

from config_harness import emit_kernels_from_config
from legacy_gir_corpus import (CORPUS_CONFIG, MANIFEST, OWNED_DCP, OWNED_HALF_PLR_PAP, OWNED_PAP,
                               OWNED_RAP_PAP, entryName)
from tensilelite.Components.GirFrame import Families
from tensilelite.Components.GirFrame.FrameDiff import compare_directory, parse

pytestmark = pytest.mark.unit

_ENTRIES = [entry for entry in MANIFEST
            if any(family in (Families.TDM2_PGR2, Families.TDM2_PGR1, Families.TDM3)
                   for family, _ in entry.expect)] + list(OWNED_PAP + OWNED_HALF_PLR_PAP + OWNED_DCP)


def _emit(config, problem, limit, directory):
    return emit_kernels_from_config(config, limit=limit, arch="gfx1250", problem_index=problem,
                                    global_overrides={"StinkyTofuGirFrameDumpDir": directory})


@pytest.mark.parametrize("entry", _ENTRIES, ids=[entryName(entry) for entry in _ENTRIES])
def test_tensilelite_and_stinkytofu_agree_on_every_recorded_frame(entry, tmp_path):
    results = _emit(entry.config, entry.problem, entry.limit, str(tmp_path))
    assert results and not [base for base, _src, err in results if err]
    reports = compare_directory(str(tmp_path))
    assert reports, "no kernel of %s was recorded" % entryName(entry)
    failures = [str(report) for report in reports if report.errors()]
    assert not failures, "\n".join(failures)
    for report in reports:
        for finding in report.warnings():
            warnings.warn("%s: %s" % (report.kernel, finding))


def test_the_frames_of_an_owned_rap_kernel_agree(tmp_path):
    # Its entry also holds the lowered ReuseAcrossPersistent kernel, whose reuse copy the writer orders
    # by a barrier behind the region.
    from tensilelite.Components.GirFrame import Mode
    [entry] = OWNED_RAP_PAP
    results = emit_kernels_from_config(entry.config, limit=entry.limit, arch="gfx1250",
                                       problem_index=entry.problem, with_kernels=True,
                                       global_overrides={"StinkyTofuGirFrameDumpDir": str(tmp_path)})
    owned = [base for base, _src, err, kernel in results if not err and Mode.ownsLegacyLds(kernel)]
    reports = {report.kernel: report for report in compare_directory(str(tmp_path))}
    assert owned
    for base in owned:
        assert not reports[base].errors(), reports[base]


@pytest.mark.parametrize("problem, waves", [(9, "4"), (10, "2")])
def test_the_waves_of_local_split_u_get_cross_wave_fences(problem, waves, tmp_path):
    # Problem 10 has one wave per K slice: were LocalSplitU not counted, StinkyTofu would see a
    # single wave and find no cross-agent hazard. Under Own it aborts on one that a path reaches
    # without a fence, so a kernel that emits has them all fenced.
    results = _emit(CORPUS_CONFIG, problem, 1, str(tmp_path))
    assert results and not [base for base, _src, err in results if err]
    [frontend] = tmp_path.glob("*.frontend.gfd")
    [front] = parse(frontend.read_text(encoding="utf-8"))
    assert [kernel["num_waves"] for kernel in front.of("kernel")] == [waves]
    [backend] = tmp_path.glob("*.backend.gfd")
    backs = parse(backend.read_text(encoding="utf-8"))
    assert {back.header["num_waves"] for back in backs if "num_waves" in back.header} == {waves}
    assert [h for back in backs for h in back.of("hazard") if h["cross"] == "1"]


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
    results = _emit(CORPUS_CONFIG, 16, 1, str(tmp_path))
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
    """The first ds access of the kernel described to nobody: its action data goes just before
    `Finalize` names the actions, once the barrier planner has read its buffers from it."""
    from rocisa.instruction import GirActionKind
    from tensilelite.Components.GirFrame import Finalize
    from tensilelite.ir import sched_is_instruction

    original = Finalize.dropNotes

    def dropNotes(body, records):
        original(body, records)
        stamped = [(item, item.getGirActionData()) for item in body.flatitems()
                   if sched_is_instruction(item) and item.getGirActionData() is not None]
        action = next(data["action_id"] for _, data in stamped
                      if data["kind"] == GirActionKind.Ds.value)
        for item, data in stamped:
            if data["action_id"] == action:
                item.clearGirActionData()

    Finalize.dropNotes = dropNotes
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


# The first entry that records a tdm2_pgr2 kernel, which is lowered.
_LOWERED = next(entry for entry in MANIFEST
                if any(family == Families.TDM2_PGR2 for family, _ in entry.expect))


def _changeOne(body, change):
    """`change(instruction, its action data, GirActionKind)` on `body` until it returns true."""
    from rocisa.instruction import GirActionKind

    assert any(item.getGirActionData() is not None and change(item, item.getGirActionData(),
                                                              GirActionKind)
               for item in body.flatitems() if hasattr(item, "getGirActionData"))


def _lowered(change):
    """`change(instruction, its action data, GirActionKind)` alters the action data of a lowered
    kernel after `Finalize`, until it returns true for one instruction."""
    import rocisa

    original = rocisa.toStinkyTofuModule

    def convert(body, *args, **kwargs):
        _changeOne(body, change)
        return original(body, *args, **kwargs)

    rocisa.toStinkyTofuModule = convert
    return _LOWERED.config, _LOWERED.problem


def _missing_fence():
    def change(inst, data, kinds):
        if data["kind"] != kinds.Fence.value or data["anchor_action"] == data["action_id"]:
            return False
        inst.clearGirActionData()
        return True

    return _lowered(change)


def _leftover_token():
    """A memory token on one LDS access of a lowered kernel, put there past the writer's own check."""
    from rocisa.container import MemTokenData

    def change(inst, data, kinds):
        if data["kind"] != kinds.Ds.value:
            return False
        inst.setMemToken(MemTokenData([0]))
        return True

    return _lowered(change)


def _forgotten_back_edge():
    from tensilelite.Lowering.gir import frame_contract

    edgesOf = frame_contract._cfg_edges_of
    frame_contract._cfg_edges_of = lambda prog, plans: [
        edge for edge in edgesOf(prog, plans) if not edge.back]
    return "tensilelite/Tests/common/gemm/gfx12/ulm_bf16_tn_wio1_gfx1250.yaml", 0


_MUTATIONS = {"skip_stamp": _skip_stamp, "extra_branch": _extra_branch,
              "unmarked_swap_three_buffers": lambda: _unmarked_swap(2),
              "missing_fence": _missing_fence, "leftover_token": _leftover_token,
              "forgotten_back_edge": _forgotten_back_edge}


def emit_mutated(mutation, directory):
    """The child's half: apply `mutation`, then emit one kernel of its config, with both dumps
    on when `directory` names where they go."""
    config, problem = _MUTATIONS[mutation]()
    _emit(config, problem, 1, directory)


def _no_core_dump():
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _emit_in_child(mutation, directory, dumps=""):
    """The exit code and the output of a child that emits the kernel of `mutation`, with its frame
    dumps in `dumps`. `directory` holds the child's log."""
    # The child's solution workers outlive an abort, so its output goes to a file rather than a
    # pipe they would hold open, and its whole process group is killed once it exits.
    log = os.path.join(directory, "child.log")
    with open(log, "w", encoding="utf-8") as output:
        child = subprocess.Popen(
            [sys.executable, "-c",
             "import sys, test_legacy_gir_frame_differential as t; "
             "t.emit_mutated(sys.argv[1], sys.argv[2])",
             mutation, dumps],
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
    with open(log, encoding="utf-8") as output:
        return child.returncode, output.read()


def _mutated_reports(mutation, directory):
    code, output = _emit_in_child(mutation, directory, dumps=directory)
    reports = compare_directory(directory)
    if not reports:
        pytest.fail("the %s child wrote no dump (exit %s):\n%s" % (mutation, code, output[-4000:]))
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


@pytest.mark.parametrize("mutation, reason", [
    ("missing_fence", r"a workgroup barrier names no buffer it guards"),
    ("leftover_token", r"producer of a lowered kernel put a memory token on it: .*st\.ds_"),
    # The loop model states its own contract.
    ("forgotten_back_edge", r"does not declare: \d+->\d+"),
])
def test_stinkytofu_refuses_a_kernel_its_contract_does_not_describe(mutation, reason, tmp_path):
    code, output = _emit_in_child(mutation, str(tmp_path))
    assert code != 0 and re.search(reason, output), output[-4000:]


@pytest.mark.parametrize("kind", ["Ds", "Fence"])
def test_a_contract_that_names_another_buffer_than_the_recorder_noted_is_refused(
        kind, monkeypatch, capsys):
    """StinkyTofu takes the tokens of a lowered kernel from the contract alone, so a wrong delta
    would order an access, or place a barrier, by the other buffer without a word."""
    from tensilelite import KernelWriter

    nameActions = KernelWriter.nameActions

    def wrong(inst, data, kinds):
        accesses = data["accesses"]
        if data["kind"] != getattr(kinds, kind).value or not accesses or accesses[0]["gen"] < 0:
            return False
        accesses[0]["gdelta"] += 1
        inst.setGirActionData(data["action_id"], data["anchor_action"], getattr(kinds, kind),
                              accesses)
        return True

    def misname(writer, body):
        frame = nameActions(writer, body)
        _changeOne(body, wrong)
        return frame

    monkeypatch.setattr(KernelWriter, "nameActions", misname)
    [(_base, _src, err)] = emit_kernels_from_config(_LOWERED.config, limit=1, arch="gfx1250",
                                                    problem_index=_LOWERED.problem)
    # The writer turns the refusal into a warning and an error code.
    assert err != 0
    assert re.search(r"1 instruction.*the contract gives tokens \[\d\] but the recorder \[\d\]",
                     capsys.readouterr().out)
