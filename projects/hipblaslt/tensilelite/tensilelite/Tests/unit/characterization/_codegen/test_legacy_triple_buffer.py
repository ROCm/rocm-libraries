# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A solution written without the loop model keeps TDMPlusLdsBuf's third LDS buffer only when GIR
owns its LDS ordering, or observes it for analysis: the memory tokens cannot follow a three-buffer
rotation, so such a kernel waits on no tensor fill in its main loop. CPU-only: the solutions are
derived, nothing is emitted."""

import pytest

from config_harness import derive_states
from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Components.GirFrame import Families, Mode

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


@pytest.mark.parametrize("mode, families", [("", []), ("off", ["tdm3"])])
def test_a_legacy_kernel_gir_does_not_own_falls_back_to_two_buffers(monkeypatch, mode, families):
    assert _tripleBuffered(monkeypatch, mode, families) == []


@pytest.mark.parametrize("archName, kept", [("", True), ("gfx1250-strict", False)])
def test_tdm3_keeps_the_third_buffer_by_default_except_for_gfx1250_strict(monkeypatch, archName,
                                                                          kept):
    monkeypatch.setitem(globalParameters, "StinkyTofuArchName", archName)
    assert bool(_tripleBuffered(monkeypatch, "", None)) == kept


def test_an_owned_tdm3_kernel_keeps_the_third_buffer(monkeypatch):
    states = _tripleBuffered(monkeypatch, "", ["tdm3"])
    assert states
    assert all(Families.classify(state) == Families.TDM3 for state in states)
    assert all(Mode.girFrameMode(state) == Mode.OWN for state in states)


def test_observe_keeps_the_third_buffer_for_analysis(monkeypatch):
    assert _tripleBuffered(monkeypatch, "observe", [])
