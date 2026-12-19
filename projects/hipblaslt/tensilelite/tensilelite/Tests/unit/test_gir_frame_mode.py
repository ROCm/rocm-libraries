# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode each kernel is converted with."""

import pytest

from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Components.GirFrame import Mode

pytestmark = pytest.mark.unit

LOOP_MODEL = {"UseLoopModel": True}
LEGACY = {"UseLoopModel": False}


def test_gir_owns_loop_model_kernels_and_nothing_else_by_default(monkeypatch):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "")
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN
    assert Mode.girFrameMode(LEGACY) == Mode.OFF
    assert Mode.girFrameMode({}) == Mode.OFF


@pytest.mark.parametrize("value, mode", [("off", Mode.OFF), ("observe", Mode.OBSERVE),
                                         (" Observe ", Mode.OBSERVE)])
def test_the_global_forces_one_mode_on_every_kernel(monkeypatch, value, mode):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)
    assert Mode.girFrameMode(LOOP_MODEL) == mode
    assert Mode.girFrameMode(LEGACY) == mode


@pytest.mark.parametrize("value", ["own", "on", "2"])
def test_any_other_value_is_refused(monkeypatch, value):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)
    with pytest.raises(ValueError, match="StinkyTofuGirFrameMode"):
        Mode.girFrameMode(LOOP_MODEL)
    with pytest.raises(ValueError, match="StinkyTofuGirFrameMode"):
        Mode.forced()
    with pytest.raises(ValueError, match="StinkyTofuGirFrameMode"):
        Mode.keepsLegacyTripleBuffer(LEGACY)


def test_the_modes_are_stinkytofus_option_values():
    assert (Mode.OFF, Mode.OBSERVE, Mode.OWN) == (0, 1, 2)


@pytest.mark.parametrize("value, keeps", [("", False), ("off", False), ("observe", True)])
def test_a_legacy_kernel_keeps_the_third_buffer_only_under_a_forced_observe(monkeypatch, value,
                                                                            keeps):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)
    assert Mode.keepsLegacyTripleBuffer(dict(LEGACY, NumLdsBlk=3)) == keeps


@pytest.mark.parametrize("value", ["off", "observe"])
def test_a_loop_model_kernel_written_under_a_forced_mode_warns_once(monkeypatch, capsys, value):
    monkeypatch.setattr(Mode, "_warnedForcedLoopModel", False)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "")
    Mode.warnForcedLoopModel(LOOP_MODEL)
    assert capsys.readouterr().out == ""
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)
    Mode.warnForcedLoopModel(LEGACY)
    assert capsys.readouterr().out == ""
    Mode.warnForcedLoopModel(LOOP_MODEL)
    assert "StinkyTofuGirFrameMode=%s" % value in capsys.readouterr().out
    Mode.warnForcedLoopModel(LOOP_MODEL)
    assert capsys.readouterr().out == ""
