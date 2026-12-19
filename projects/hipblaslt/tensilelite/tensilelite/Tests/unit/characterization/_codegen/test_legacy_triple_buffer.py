# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A solution written without the loop model keeps TDMPlusLdsBuf's third LDS buffer only where
develop's GIR frame contract orders it (GirContract.girFrameSupports), and under a forced Observe,
for analysis: the memory tokens cannot follow a three-buffer rotation, so such a kernel waits on no
tensor fill in its main loop. CPU-only: the solutions are derived, nothing is emitted."""

import pytest

from config_harness import derive_states
from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.GirContract import girFrameSupports

pytestmark = pytest.mark.unit

_CONFIG = "tensilelite/Tests/common/gemm/gfx12/tdmpluslds_tdm_gfx1250.yaml"


def _tripleBuffered(monkeypatch, mode):
    """The derived solutions of `_CONFIG` written without the loop model that hold three LDS
    buffers. The config forks UseLoopModel, whose kernels keep the third buffer on their own."""
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", mode)
    states = derive_states(_CONFIG, arch="gfx1250", limit_solutions=None)
    assert states
    return [state for state in states
            if not state.get("UseLoopModel") and state["NumLdsBlk"] >= 3]


def test_a_legacy_kernel_falls_back_to_two_buffers_when_the_mode_is_off(monkeypatch):
    assert _tripleBuffered(monkeypatch, "off") == []


def test_only_a_kernel_the_gir_contract_orders_keeps_the_third_buffer_by_default(monkeypatch):
    states = _tripleBuffered(monkeypatch, "")
    assert states
    assert all(girFrameSupports(state, decoupled=False) for state in states)


def test_observe_keeps_the_third_buffer_for_analysis(monkeypatch):
    assert _tripleBuffered(monkeypatch, "observe")
