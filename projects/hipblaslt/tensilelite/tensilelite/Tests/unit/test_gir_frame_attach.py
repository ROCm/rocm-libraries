# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Handing a kernel's GIR frame contract to StinkyTofu: which kernel gets which contract."""

import types

import pytest

from tensilelite.Components.GirFrame import Attach, Finalize
from tensilelite.Components.GirFrame import Mode as GirFrameMode
from tensilelite.Components.LoopModel import Program

pytestmark = pytest.mark.unit


def _kernel(**overrides):
    """A tdm2_pgr1 kernel written without the loop model: it is lowered, so it is recorded."""
    kernel = {"enableTDMA": True, "enableTDMB": True, "PrefetchGlobalRead": 1, "NumLdsBlk": 2,
              "ProblemType": {}, "NumThreads": 128, "WavefrontSize": 32, "ISA": (12, 5, 0),
              "_ScheduleIterAlg": 0, "_StinkyTofuOptLevel": 3}
    kernel.update(overrides)
    return kernel


class _Module:
    """A StinkyTofu module that keeps the contracts it is handed."""

    def __init__(self):
        self.contracts = []

    def setGirFrameContract(self, contract):
        self.contracts.append(contract)


def test_a_kernel_gets_the_contract_of_whoever_authors_it_and_one_at_most(monkeypatch):
    loopModel = []
    monkeypatch.setattr(Program, "attachFrameContract",
                        lambda writer, stModule, kernel: loopModel.append(kernel))
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="k"))
    frame = Finalize.LegacyFrame("k", [], {})

    module = _Module()
    Attach.attachGirFrame(writer, _kernel(UseLoopModel=True), module,
                          {"GirFrameMode": GirFrameMode.OWN}, None)
    assert len(loopModel) == 1 and module.contracts == []
    Attach.attachGirFrame(writer, _kernel(UseLoopModel=True), module,
                          {"GirFrameMode": GirFrameMode.OFF}, None)
    assert len(loopModel) == 1

    Attach.attachGirFrame(writer, _kernel(), module, {"GirFrameMode": GirFrameMode.LOWER}, frame)
    assert len(module.contracts) == 1 and len(loopModel) == 1

    plain = _Module()
    Attach.attachGirFrame(writer, _kernel(), plain, {"GirFrameMode": GirFrameMode.OFF}, None)
    assert plain.contracts == [] and len(loopModel) == 1
