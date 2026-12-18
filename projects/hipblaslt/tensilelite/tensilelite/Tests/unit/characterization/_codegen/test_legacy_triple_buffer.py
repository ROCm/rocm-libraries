# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A solution written without the loop model keeps TDMPlusLdsBuf's third LDS buffer only when GIR
owns its LDS ordering, or observes it for analysis, or where develop's GIR frame contract orders it
(GirContract.girFrameSupports): the memory tokens cannot follow a three-buffer rotation, so such a
kernel waits on no tensor fill in its main loop. CPU-only: the solutions are derived, nothing is
emitted."""

import pytest

from config_harness import derive_states
from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Components.GirFrame import Families, Mode
from tensilelite.GirContract import girFrameSupports

pytestmark = pytest.mark.unit

_CONFIG = "tensilelite/Tests/common/gemm/gfx12/tdmpluslds_tdm_gfx1250.yaml"


def _tripleBuffered(monkeypatch, mode, families):
    """The derived solutions of `_CONFIG` written without the loop model that hold three LDS
    buffers. The config forks UseLoopModel, whose kernels keep the third buffer on their own."""
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", mode)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameOwnFamilies", families)
    states = derive_states(_CONFIG, arch="gfx1250", limit_solutions=None)
    assert states
    return [state for state in states
            if not state.get("UseLoopModel") and state["NumLdsBlk"] >= 3]


def test_a_legacy_kernel_gir_does_not_own_falls_back_to_two_buffers(monkeypatch):
    assert _tripleBuffered(monkeypatch, "off", ["tdm3"]) == []


def test_only_a_kernel_the_gir_contract_orders_keeps_the_third_buffer_by_default(monkeypatch):
    states = _tripleBuffered(monkeypatch, "", [])
    assert states
    assert all(girFrameSupports(state, decoupled=False) for state in states)


def test_an_owned_tdm3_kernel_keeps_the_third_buffer(monkeypatch):
    states = _tripleBuffered(monkeypatch, "", ["tdm3"])
    assert states
    assert all(Families.classify(state) == Families.TDM3 for state in states)
    assert all(Mode.girFrameMode(state) == Mode.OWN for state in states)


def test_observe_keeps_the_third_buffer_for_analysis(monkeypatch):
    assert _tripleBuffered(monkeypatch, "observe", [])
