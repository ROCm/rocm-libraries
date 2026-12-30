# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode each kernel is converted with."""

import pytest

from tensilelite.Common.GlobalParameters import defaultGlobalParameters, globalParameters
from tensilelite.Components.GirFrame import Families, Mode

pytestmark = pytest.mark.unit

LOOP_MODEL = {"UseLoopModel": True}
LEGACY = {"UseLoopModel": False}
#: A tdm3 kernel GIR can order: StinkyTofu O3 at PGR2 on gfx1250, on four waves.
TDM3 = {"UseLoopModel": False, "ISA": (12, 5, 0), "_ScheduleIterAlg": 0, "_StinkyTofuOptLevel": 3,
        "enableTDMA": True, "enableTDMB": True, "PrefetchGlobalRead": 2, "NumLdsBlk": 3,
        "NumThreads": 128, "WavefrontSize": 32, "LocalSplitU": 1, "TDMSplit": False,
        "PrefetchAcrossPersistent": False, "1LDSBuffer": 0, "HalfPLR": False,
        "ExpandPointerSwap": False, "UnrollLoopSwapGlobalReadOrder": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0}}
TDM2_PGR2 = dict(TDM3, NumLdsBlk=2)
TDM2_PGR1 = dict(TDM2_PGR2, PrefetchGlobalRead=1)


#: What a kernel of a recorded family does that the recorder does not describe yet.
NOT_YET_RECORDED = [
    {"ISA": (9, 5, 0)},
    # The reuse copy of the compute section moves the resident operand's LDS address differently.
    {"ReuseAcrossPersistent": 1},
    # The recorder names the stores of the staged D tile as slot 0 of A and B.
    {"TDMStoreInst": True},
    # The fused all-to-all election passes its ticket through LDS without the recorder.
    {"ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0, "FusedA2A": "A2AGemm"}},
]


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode",
                        defaultGlobalParameters["StinkyTofuGirFrameMode"])


def _force(monkeypatch, value):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)


def test_the_modes_are_stinkytofus_option_values():
    assert (Mode.OFF, Mode.LOWER, Mode.OWN) == (0, 1, 2)


@pytest.mark.parametrize("archName", ["", "gfx1250-strict"])
def test_gir_owns_loop_model_kernels_and_three_buffers_in_every_build(monkeypatch, archName):
    monkeypatch.setitem(globalParameters, "StinkyTofuArchName", archName)
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN
    assert Mode.girFrameMode(TDM3) == Mode.OWN
    assert Mode.keepsLegacyTripleBuffer(TDM3)
    for pgr in (0, 1):
        assert Mode.girFrameMode(dict(TDM2_PGR1, PrefetchGlobalRead=pgr)) == Mode.LOWER
    for kernel in (LEGACY, {}):
        assert Mode.girFrameMode(kernel) == Mode.OFF


def test_a_family_the_recorder_does_not_describe_yet_keeps_its_writer_s_tokens():
    for kernel in (TDM2_PGR2, dict(TDM2_PGR1, PrefetchAcrossPersistent=True)):
        assert Mode.girFrameMode(kernel) == Mode.OFF


@pytest.mark.parametrize("overrides", NOT_YET_RECORDED + [
    # Nothing reads a token or a contract below StinkyTofu's O3.
    {"_ScheduleIterAlg": 3}, {"_StinkyTofuOptLevel": 0}])
def test_a_kernel_no_contract_describes_yet_keeps_its_writer_s_tokens(overrides):
    assert Mode.girFrameMode(dict(TDM2_PGR1, **overrides)) == Mode.OFF


@pytest.mark.parametrize("plr, loopIters, mode", [
    (1, 4, Mode.LOWER), (2, 4, Mode.OFF), (3, 4, Mode.OFF),
    # The writer reads PrefetchLocalRead modulo LoopIters ahead.
    (2, 2, Mode.LOWER), (3, 2, Mode.LOWER), (2, 1, Mode.LOWER),
])
def test_a_kernel_whose_read_token_moves_twice_a_trip_keeps_it(plr, loopIters, mode):
    kernel = dict(TDM2_PGR1, PrefetchLocalRead=plr, LoopIters=loopIters)
    assert Mode.girFrameMode(kernel) == mode
    if mode == Mode.OFF:
        assert "PrefetchLocalRead" in Mode.whyNot(kernel, Mode.LOWER)


@pytest.mark.parametrize("kernel, mode", [
    (TDM2_PGR1, Mode.OFF), (TDM2_PGR1, Mode.LOWER), (TDM2_PGR2, Mode.OFF), (TDM3, Mode.OWN),
    (LOOP_MODEL, Mode.OWN), (LEGACY, Mode.OFF),
])
def test_a_solution_gets_the_mode_it_asks_for(kernel, mode):
    kernel = dict(kernel, GirFrameMode=mode)
    assert Mode.whyNot(kernel, mode) is None
    assert Mode.selectMode(kernel) == Mode.girFrameMode(kernel) == mode


@pytest.mark.parametrize("kernel, mode, reason", [
    (LOOP_MODEL, Mode.OFF, "loop-model writer"), (LOOP_MODEL, Mode.LOWER, "loop-model writer"),
    (TDM3, Mode.OFF, "three LDS buffers"), (TDM3, Mode.LOWER, "three LDS buffers"),
    (TDM2_PGR1, Mode.OWN, "tdm2_pgr1"), (TDM2_PGR2, Mode.LOWER, "tdm2_pgr2"),
    (dict(TDM2_PGR1, _ScheduleIterAlg=3), Mode.LOWER, "O3"),
    (dict(TDM2_PGR1, _StinkyTofuOptLevel=0), Mode.OWN, "O3"),
    (dict(TDM2_PGR1, ISA=(9, 5, 0)), Mode.LOWER, "ISA"),
    (dict(TDM2_PGR1, TDMStoreInst=True), Mode.LOWER, "TDMStoreInst"),
])
def test_a_mode_a_kernel_cannot_have_comes_with_its_reason(kernel, mode, reason):
    assert reason in Mode.whyNot(kernel, mode)


def test_auto_picks_a_mode_the_kernel_can_have():
    for kernel in (LOOP_MODEL, TDM3, TDM2_PGR1, TDM2_PGR2, LEGACY, dict(TDM2_PGR1, ISA=(9, 5, 0))):
        assert Mode.whyNot(kernel, Mode.selectMode(kernel)) is None
        assert Mode.selectMode(dict(kernel, GirFrameMode=-1)) == Mode.selectMode(kernel)


def test_the_mode_solution_settled_is_the_one_read():
    assert Mode.girFrameMode(dict(TDM2_PGR1, _GirFrameMode=Mode.OFF)) == Mode.OFF


@pytest.mark.parametrize("mode", [Mode.OFF, Mode.LOWER])
def test_a_solution_that_asks_for_tokens_gets_no_third_buffer(mode):
    assert not Mode.keepsLegacyTripleBuffer(dict(TDM3, GirFrameMode=mode))
    assert Mode.keepsLegacyTripleBuffer(dict(TDM3, GirFrameMode=Mode.OWN))


@pytest.mark.parametrize("overrides", [
    {}, {"1LDSBuffer": -1}, {"ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "Sparse": 0}},
    {"LocalSplitU": 2},
    # Solution asks before it settles NumLdsBlk.
    {"NumLdsBlk": 2},
])
def test_a_kernel_gir_can_order_keeps_the_third_buffer(overrides):
    assert Mode.keepsLegacyTripleBuffer(dict(TDM3, **overrides))


@pytest.mark.parametrize("overrides", NOT_YET_RECORDED + [
    {"_ScheduleIterAlg": 3},
    {"_StinkyTofuOptLevel": 0},
    {"PrefetchGlobalRead": 1},
    {"NumThreads": 32},
    {"WaveSplitK": True},
    {"TDMSplit": True},
    {"PrefetchAcrossPersistent": True},
    # More than one loop body per trip.
    {"HalfPLR": True},
    {"ExpandPointerSwap": True},
    {"UnrollLoopSwapGlobalReadOrder": 1},
    {"DirectToVgprA": True},
    # Decoupled PGR, even at equal depths.
    {"PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 2},
    {"PrefetchGlobalReadA": 1},
    # Out of the family.
    {"enableTDMB": False}, {"1LDSBuffer": 1}, {"ProblemType": {"Sparse": 1}},
])
def test_a_kernel_gir_cannot_order_falls_back_to_two_buffers(overrides):
    assert not Mode.keepsLegacyTripleBuffer(dict(TDM3, **overrides))


def test_a_forced_off_turns_every_kernel_off(monkeypatch):
    _force(monkeypatch, "off")
    for kernel in (LOOP_MODEL, LEGACY, TDM2_PGR1):
        assert Mode.girFrameMode(kernel) == Mode.OFF
    assert not Mode.keepsLegacyTripleBuffer(TDM3)


@pytest.mark.parametrize("value", ["lower", " Lower "])
def test_a_forced_lower_leaves_what_it_cannot_lower(monkeypatch, value):
    _force(monkeypatch, value)
    assert Mode.girFrameMode(TDM2_PGR1) == Mode.LOWER
    assert Mode.girFrameMode(LEGACY) == Mode.OFF
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN
    assert not Mode.keepsLegacyTripleBuffer(TDM3)


@pytest.mark.parametrize("value", ["own", "on", "2", "observe"])
def test_any_other_value_is_refused(monkeypatch, value):
    _force(monkeypatch, value)
    with pytest.raises(ValueError, match="StinkyTofuGirFrameMode"):
        Mode.girFrameMode(LOOP_MODEL)
    with pytest.raises(ValueError, match="StinkyTofuGirFrameMode"):
        Mode.keepsLegacyTripleBuffer(LEGACY)


def test_gir_owns_the_lds_of_a_legacy_kernel_only_in_mode_own():
    assert Mode.ownsLegacyLds(TDM3)
    assert not Mode.ownsLegacyLds(TDM2_PGR1)
    assert not Mode.ownsLegacyLds(LOOP_MODEL)


def test_a_loop_model_kernel_written_under_a_forced_off_warns_once(monkeypatch, capsys):
    monkeypatch.setattr(Mode, "_warnedForcedLoopModel", False)
    for value in ("", "lower"):
        _force(monkeypatch, value)
        Mode.warnForcedLoopModel(LOOP_MODEL)
        assert capsys.readouterr().out == ""
    _force(monkeypatch, "off")
    Mode.warnForcedLoopModel(LEGACY)
    assert capsys.readouterr().out == ""
    Mode.warnForcedLoopModel(LOOP_MODEL)
    assert "StinkyTofuGirFrameMode=off" in capsys.readouterr().out
    Mode.warnForcedLoopModel(LOOP_MODEL)
    assert capsys.readouterr().out == ""
