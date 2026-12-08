# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode each kernel is converted with."""

import pytest

from tensilelite.Common.GlobalParameters import defaultGlobalParameters, globalParameters
from tensilelite.Components.GirFrame import Mode, Recorder

pytestmark = pytest.mark.unit

LOOP_MODEL = {"UseLoopModel": True}
LEGACY = {"UseLoopModel": False}
TDM3 = {"UseLoopModel": False, "enableTDMA": True, "enableTDMB": True, "PrefetchGlobalRead": 2,
        "NumLdsBlk": 3}
TDM2_PGR2 = dict(TDM3, NumLdsBlk=2)


@pytest.fixture
def auto(monkeypatch):
    """StinkyTofuGirFrameMode left empty; returns a setter for StinkyTofuGirFrameOwnFamilies."""
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "")
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameOwnFamilies", [])
    return lambda families: monkeypatch.setitem(globalParameters,
                                                "StinkyTofuGirFrameOwnFamilies", families)


def test_gir_owns_loop_model_kernels_and_nothing_else_by_default(auto):
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN
    assert Mode.girFrameMode(LEGACY) == Mode.OFF
    assert Mode.girFrameMode(TDM3) == Mode.OFF
    assert Mode.girFrameMode({}) == Mode.OFF


@pytest.mark.parametrize("archName, mode", [("", Mode.OWN), ("gfx1250-strict", Mode.OFF)])
def test_gir_owns_tdm3_by_default_except_in_a_gfx1250_strict_build(monkeypatch, archName, mode):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "")
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameOwnFamilies",
                        defaultGlobalParameters["StinkyTofuGirFrameOwnFamilies"])
    monkeypatch.setitem(globalParameters, "StinkyTofuArchName", archName)
    assert Mode.girFrameMode(TDM3) == mode
    assert Mode.keepsLegacyTripleBuffer(TDM3) == (mode == Mode.OWN)
    assert Mode.girFrameMode(TDM2_PGR2) == Mode.OFF
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN


def test_a_listed_family_is_owned_in_a_gfx1250_strict_build_too(auto, monkeypatch):
    monkeypatch.setitem(globalParameters, "StinkyTofuArchName", "gfx1250-strict")
    auto(["tdm3"])
    assert Mode.girFrameMode(TDM3) == Mode.OWN
    assert Mode.keepsLegacyTripleBuffer(TDM3)


@pytest.mark.parametrize("families", [["tdm3"], ["TDM3 "], "tdm3", "tdm3,"])
def test_gir_owns_the_legacy_families_listed(auto, families):
    auto(families)
    assert Mode.girFrameMode(TDM3) == Mode.OWN
    assert Mode.girFrameMode(TDM2_PGR2) == Mode.OFF
    assert Mode.girFrameMode(LEGACY) == Mode.OFF
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN


@pytest.mark.parametrize("families", [["tdm2_pgr1"], ["tdm3", "no_such_family"], "tdm3,tdm2_pgr2"])
def test_only_an_ownable_family_may_be_listed(auto, families):
    auto(families)
    with pytest.raises(ValueError, match="StinkyTofuGirFrameOwnFamilies"):
        Mode.girFrameMode(TDM3)


@pytest.mark.parametrize("value, mode", [("off", Mode.OFF), ("observe", Mode.OBSERVE),
                                         (" Observe ", Mode.OBSERVE)])
def test_the_global_forces_one_mode_on_every_kernel(monkeypatch, value, mode):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameOwnFamilies", ["tdm3"])
    assert Mode.girFrameMode(LOOP_MODEL) == mode
    assert Mode.girFrameMode(LEGACY) == mode
    assert Mode.girFrameMode(TDM3) == mode


@pytest.mark.parametrize("value", ["own", "on", "2"])
def test_any_other_value_is_refused(monkeypatch, value):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)
    with pytest.raises(ValueError, match="StinkyTofuGirFrameMode"):
        Mode.girFrameMode(LOOP_MODEL)


def test_gir_owns_the_lds_of_a_legacy_kernel_only_in_mode_own(auto, monkeypatch):
    assert not Mode.ownsLegacyLds(TDM3)
    auto(["tdm3"])
    assert Mode.ownsLegacyLds(TDM3)
    assert not Mode.ownsLegacyLds(TDM2_PGR2)
    assert not Mode.ownsLegacyLds(LOOP_MODEL)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    assert not Mode.ownsLegacyLds(TDM3)


def test_a_legacy_kernel_keeps_the_third_buffer_only_if_gir_owns_or_observes_it(auto, monkeypatch):
    assert not Mode.keepsLegacyTripleBuffer(TDM3)
    auto(["tdm3"])
    assert Mode.keepsLegacyTripleBuffer(TDM3)
    # Solution asks before it settles NumLdsBlk.
    assert Mode.keepsLegacyTripleBuffer(dict(TDM3, NumLdsBlk=2))
    for outOfFamily in (dict(TDM3, PrefetchGlobalReadA=1), dict(TDM3, **{"1LDSBuffer": 1}),
                        dict(TDM3, ProblemType={"Sparse": 1})):
        assert not Mode.keepsLegacyTripleBuffer(outOfFamily)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    assert Mode.keepsLegacyTripleBuffer(dict(TDM3, **{"1LDSBuffer": 1}))
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "off")
    assert not Mode.keepsLegacyTripleBuffer(TDM3)


def test_a_tdm3_kernel_written_under_a_forced_observe_warns_once(auto, monkeypatch, capsys):
    monkeypatch.setattr(Mode, "_warnedObservedTripleBuffer", False)
    auto(["tdm3"])
    Mode.warnObservedTripleBuffer(TDM3)
    assert capsys.readouterr().out == ""
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    for kernel in (TDM2_PGR2, LOOP_MODEL):
        Mode.warnObservedTripleBuffer(kernel)
    assert capsys.readouterr().out == ""
    Mode.warnObservedTripleBuffer(TDM3)
    assert "races on hardware" in capsys.readouterr().out
    Mode.warnObservedTripleBuffer(TDM3)
    assert capsys.readouterr().out == ""


def test_the_recorder_describes_an_owned_kernel_as_it_does_an_observed_one(auto, monkeypatch):
    assert not Recorder.recordsKernel(TDM3)
    auto(["tdm3"])
    assert Recorder.recordsKernel(TDM3)
    assert not Recorder.recordsKernel(LOOP_MODEL)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    assert Recorder.recordsKernel(TDM3)
    assert Recorder.recordsKernel(TDM2_PGR2)


def test_the_modes_are_stinkytofus_option_values():
    assert (Mode.OFF, Mode.OBSERVE, Mode.OWN) == (0, 1, 2)
