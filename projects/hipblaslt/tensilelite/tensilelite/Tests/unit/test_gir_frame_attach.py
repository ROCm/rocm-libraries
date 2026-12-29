# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Handing a kernel's GIR frame contract to StinkyTofu, and writing what shows the frame: which
kernel gets which contract, and where the halves of the frame differential go."""

import os
import types

import pytest

from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Components.GirFrame import Attach, Families, Finalize, LegacyDump
from tensilelite.Components.GirFrame import Mode as GirFrameMode
from tensilelite.Components.LoopModel import Program
from tensilelite.SolutionStructs import Naming

pytestmark = pytest.mark.unit

_REGION_PIPELINE = {"OptLevel": 3, "EnableWaitCntInsertion": False}


def _kernel(**overrides):
    """A tdm2_pgr2 kernel written without the loop model."""
    kernel = {"enableTDMA": True, "enableTDMB": True, "PrefetchGlobalRead": 2, "NumLdsBlk": 2,
              "ProblemType": {}, "NumThreads": 128, "WavefrontSize": 32, "ISA": (12, 5, 0),
              "_ScheduleIterAlg": 0, "_StinkyTofuOptLevel": 3}
    kernel.update(overrides)
    return kernel


@pytest.fixture
def recorded(monkeypatch):
    """Lower the tdm2_pgr2 kernels, which records them."""
    monkeypatch.setattr(GirFrameMode, "LOWERED_FAMILIES", frozenset({Families.TDM2_PGR2}))
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "")


@pytest.fixture
def dumpDir(tmp_path, monkeypatch):
    directory = tmp_path / "gfd"
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameDumpDir", str(directory))
    monkeypatch.setattr(Naming, "getKernelFileBase", lambda splitGSU, kernel: "kernel_k")
    return directory


class _Module:
    """A StinkyTofu module that keeps the contracts it is handed."""

    def __init__(self):
        self.contracts = []

    def setGirFrameContract(self, contract):
        self.contracts.append(contract)


def test_a_recorded_kernel_dumps_both_halves_over_any_earlier_dump(recorded, dumpDir):
    options = dict(_REGION_PIPELINE)
    front, back = Attach.frameDumpPaths(_kernel(), False, options)
    assert (front, back) == (str(dumpDir / "kernel_k.frontend.gfd"),
                             str(dumpDir / "kernel_k.backend.gfd"))
    assert options["GirFrameDumpPath"] == back
    for path in (front, back):
        with open(path, "w", encoding="utf-8") as stale:
            stale.write("gir-frame-dump side=backend function=earlier\n")
    assert Attach.frameDumpPaths(_kernel(), False, dict(_REGION_PIPELINE)) == (front, back)
    assert not os.path.exists(front) and not os.path.exists(back)


@pytest.mark.parametrize("why", ["not recorded", "no directory", "no region pipeline"])
def test_no_dump_without_a_recorded_kernel_a_directory_and_the_region_pipeline(
        recorded, dumpDir, monkeypatch, why):
    options = dict(_REGION_PIPELINE)
    kernel = _kernel()
    if why == "not recorded":
        kernel = _kernel(UseLoopModel=True)
    elif why == "no directory":
        monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameDumpDir", "")
    else:
        options["OptLevel"] = 0
    assert Attach.frameDumpPaths(kernel, False, options) is None
    assert "GirFrameDumpPath" not in options and not dumpDir.exists()


def test_a_kernel_gets_the_contract_of_whoever_authors_it_and_one_at_most(monkeypatch):
    loopModel = []
    monkeypatch.setattr(Program, "attachFrameContract",
                        lambda writer, stModule, kernel: loopModel.append(kernel))
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="k"))
    frame = Finalize.LegacyFrame("k", [], {})

    module = _Module()
    Attach.attachGirFrame(writer, _kernel(UseLoopModel=True), module,
                          {"GirFrameMode": GirFrameMode.OWN}, None, None)
    assert len(loopModel) == 1 and module.contracts == []
    Attach.attachGirFrame(writer, _kernel(UseLoopModel=True), module,
                          {"GirFrameMode": GirFrameMode.OFF}, None, None)
    assert len(loopModel) == 1

    Attach.attachGirFrame(writer, _kernel(), module, {"GirFrameMode": GirFrameMode.LOWER},
                          None, frame)
    assert len(module.contracts) == 1 and len(loopModel) == 1

    plain = _Module()
    Attach.attachGirFrame(writer, _kernel(), plain, {"GirFrameMode": GirFrameMode.OFF}, None, None)
    assert plain.contracts == [] and len(loopModel) == 1


def test_a_recorded_kernel_writes_the_frontend_half_of_the_differential(tmp_path):
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="kernel_k"))
    front = str(tmp_path / "kernel_k.frontend.gfd")
    Attach.attachGirFrame(writer, _kernel(), _Module(), {"GirFrameMode": GirFrameMode.LOWER},
                          (front, str(tmp_path / "kernel_k.backend.gfd")),
                          Finalize.LegacyFrame("kernel_k", [], {}))
    with open(front, encoding="utf-8") as dump:
        lines = dump.read().splitlines()
    assert lines[:2] == ["gir-frame-dump side=frontend mode=legacy",
                         "kernel name=kernel_k num_waves=4 loop_copies=1 steady=-"]


def test_a_recorded_kernel_keeps_its_gir_view_for_the_kernel_being_written(monkeypatch):
    monkeypatch.setattr(LegacyDump, "girText", lambda frame: "gir of %s\n" % frame.kernelName)
    monkeypatch.setitem(globalParameters, "OutputLoopIR", True)
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="kernel_k"))
    Attach.attachGirFrame(writer, _kernel(), _Module(), {"GirFrameMode": GirFrameMode.LOWER},
                          None, Finalize.LegacyFrame("kernel_k", [], {}))
    assert Attach.recordedGirTextCached(writer) == "gir of kernel_k\n"
    writer.states.kernelName = "the_next_kernel"
    assert Attach.recordedGirTextCached(writer) is None
