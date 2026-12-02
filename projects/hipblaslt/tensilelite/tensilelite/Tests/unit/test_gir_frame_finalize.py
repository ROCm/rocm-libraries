# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Naming a recorded kernel's actions: the span StinkyTofu analyses, its blocks, and the actions and
anchors in program order."""

import pathlib
import re
import types

import pytest
from rocisa.code import Label, Module
from rocisa.container import DSModifiers, sgpr, vgpr
from rocisa.instruction import DSLoadB64, SBranch, SCBranchSCC1, SNop, SSetPCB64, TensorLoadToLds

from tensilelite.Components.GirFrame import Finalize, Recorder

pytestmark = pytest.mark.unit


def _read(comment=""):
    return DSLoadB64(dst=vgpr(0, 2), src=vgpr(2), ds=DSModifiers(offset=0), comment=comment)


def _load():
    return TensorLoadToLds(sgpr(0, 4), sgpr(4, 8), None, None, comment="")


def _module(name, *items):
    module = Module(name)
    for item in items:
        module.add(item)
    return module


def _stamp(inst, provisional):
    return Recorder.stamp(inst, Recorder.Stamp(provisional, "Ds", ()))


def _writer(records):
    return types.SimpleNamespace(states=types.SimpleNamespace(kernelName="k", girActions=records))


def test_the_span_runs_from_the_first_load_through_the_last_no_load_loop_body():
    setup, loop, nll, tail = _read("setup"), _read("loop"), _read("nll"), _read("tail")
    body = _module("body",
                   _module("prologue", SNop(0, "")),
                   _module("setupNewTile", _load(), setup),
                   _module("loopBody", loop),
                   _module("noLoadLoop", _module("noLoadLoopBody", nll), Label("toPGR1end", "")),
                   _module("tailLoop", tail))
    span = Finalize.analysedSpan(body)
    assert [item.comment for item in span if isinstance(item, DSLoadB64)] == ["setup", "loop", "nll"]
    assert not any(isinstance(item, Label) for item in span)
    assert Finalize.analysedSpan(_module("body", _module("loopBody", loop))) == []


def test_a_block_starts_at_every_label_and_after_every_branch():
    far = SSetPCB64(sgpr(0, 2))
    far.longBranchLabel = "label_Far"
    span = [Label("A", ""), _read(), SCBranchSCC1(labelName="label_B", comment=""), _read(),
            Label("B", ""), Label("C", ""), far, _read(), SBranch(labelName="label_A", comment="")]
    blocks = Finalize.splitBlocks(span)
    assert [(block.label, len(block.instructions)) for block in blocks] \
        == [("label_A", 2), ("", 1), ("label_B", 0), ("label_C", 1), ("", 2)]
    assert [Finalize.branchTarget(inst) for inst in (span[2], far)] == ["label_B", "label_Far"]


def test_actions_are_numbered_in_program_order_and_anchored_at_their_block():
    first, second, copy = _read(), _read(), _read()
    for inst, provisional in ((first, 7), (second, 3), (copy, 7)):
        _stamp(inst, provisional)
    body = _module("body", _module("setupNewTile", _load(), first, second),
                   _module("loopBody", Label("LoopBeginL", ""), copy))
    records = {3: Recorder.ActionRecord(Recorder.ACCESS, "read", True),
               7: Recorder.ActionRecord(Recorder.ACCESS, "read", True)}
    frame = Finalize.nameActions(_writer(records), body)
    named = [(inst.getGirActionData()["action_id"], inst.getGirActionData()["anchor_action"])
             for inst in (first, second, copy)]
    assert named == [(0, 0), (1, 0), (2, 2)]
    assert [frame.actions[action][0] for action in (0, 2)] == [records[7], records[7]]
    assert [block.anchor for block in frame.blocks] == [0, 2]


def test_an_action_outside_the_analysed_span_is_refused():
    stray = _stamp(_read(), 0)
    body = _module("body", _module("setupNewTile", _load()), _module("loopBody", _read()),
                   _module("epilogue", stray))
    with pytest.raises(Recorder.GirFrameCheckError, match="outside the region"):
        Finalize.nameActions(_writer({0: Recorder.ActionRecord(Recorder.ACCESS)}), body)


def test_only_the_finalizer_and_the_loop_model_install_a_frame_contract():
    package = pathlib.Path(Finalize.__file__).resolve().parents[2]
    callers = sorted(str(path.relative_to(package)) for path in package.rglob("*.py")
                     if "Tests" not in path.relative_to(package).parts
                     and re.search(r"\.setGirFrameContract\(", path.read_text(encoding="utf-8")))
    assert callers == ["Components/GirFrame/Finalize.py", "Lowering/gir/frame_contract.py"]
