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
FUSED_A2A = dict(TDM3["ProblemType"], FusedA2A="A2AGemm")


#: What a kernel of a recorded family does that the recorder does not describe yet.
NOT_YET_RECORDED = [
    {"ISA": (9, 5, 0)},
]


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key in ("StinkyTofuGirFrameMode", "StinkyTofuGirFrameOwnFamilies"):
        monkeypatch.setitem(globalParameters, key, defaultGlobalParameters[key])


def _force(monkeypatch, value):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", value)


def _own(monkeypatch, families):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameOwnFamilies", families)


def test_the_modes_are_stinkytofus_option_values():
    assert (Mode.OFF, Mode.LOWER, Mode.OWN) == (0, 1, 2)


@pytest.mark.parametrize("archName", ["", "gfx1250-strict"])
def test_gir_owns_loop_model_kernels_and_three_buffers_in_every_build(monkeypatch, archName):
    monkeypatch.setitem(globalParameters, "StinkyTofuArchName", archName)
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN
    assert Mode.girFrameMode(TDM3) == Mode.OWN
    assert Mode.keepsLegacyTripleBuffer(TDM3)
    for pgr in (0, 1, 2):
        assert Mode.girFrameMode(dict(TDM2_PGR2, PrefetchGlobalRead=pgr)) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, ExpandPointerSwap=True)) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, TDMStoreInst=True)) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, ProblemType=FUSED_A2A)) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, ReuseAcrossPersistent=1)) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, enableTDMA=False, enableTDMB=False)) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, enableTDMA=False, enableTDMB=False,
                                  **{"1LDSBuffer": 1})) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, ProblemType={"Sparse": 1})) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, ISA=(12, 5, 1))) == Mode.LOWER
    assert Mode.girFrameMode(dict(TDM2_PGR2, enableTDMB=False)) == Mode.OFF
    for kernel in (LEGACY, {}):
        assert Mode.girFrameMode(kernel) == Mode.OFF


@pytest.mark.parametrize("overrides, mode", [
    ({}, Mode.LOWER),
    # The fill of the next tile carries the token of a buffer it does not write.
    ({"HalfPLR": True}, Mode.OFF),
    ({"ClusterDim": [2, 1]}, Mode.OFF),
    # It lies behind the region StinkyTofu analyses.
    ({"ReuseAcrossPersistent": 1}, Mode.OFF),
])
def test_a_prefetch_across_persistent_whose_token_names_its_buffer_is_lowered(overrides, mode):
    kernel = dict(TDM2_PGR2, PrefetchAcrossPersistent=True, TileProcessingStrategy="DataParallel",
                  WorkAssignment="StaticGrid", ClusterDim=[1, 1])
    assert Mode.girFrameMode(dict(kernel, **overrides)) == mode


@pytest.mark.parametrize("overrides", NOT_YET_RECORDED + [
    # Nothing reads a token or a contract below StinkyTofu's O3.
    {"_ScheduleIterAlg": 3}, {"_StinkyTofuOptLevel": 0}])
def test_a_kernel_no_contract_describes_yet_keeps_its_writer_s_tokens(overrides):
    assert Mode.girFrameMode(dict(TDM2_PGR2, **overrides)) == Mode.OFF


@pytest.mark.parametrize("families", [["tdm2_pgr2"], ["TDM2_PGR2 "], "tdm2_pgr2", "tdm2_pgr2,"])
def test_a_listed_family_is_owned_instead_of_lowered(monkeypatch, families):
    monkeypatch.setattr(Mode, "OWNABLE_FAMILIES", frozenset({Families.TDM2_PGR2}))
    _own(monkeypatch, families)
    assert Mode.girFrameMode(TDM2_PGR2) == Mode.OWN
    assert Mode.girFrameMode(dict(TDM2_PGR2, ISA=(9, 5, 0))) == Mode.OFF
    # Own waits for hardware to check it on.
    assert Mode.girFrameMode(dict(TDM2_PGR2, ISA=(12, 5, 1))) == Mode.LOWER
    _force(monkeypatch, "lower")
    assert Mode.girFrameMode(TDM2_PGR2) == Mode.LOWER


@pytest.mark.parametrize("families", [["tdm3"], ["no_such_family"], "tdm2_pgr2"])
def test_only_a_family_gir_can_take_over_may_be_listed(monkeypatch, families):
    _own(monkeypatch, families)
    with pytest.raises(ValueError, match="StinkyTofuGirFrameOwnFamilies"):
        Mode.girFrameMode(TDM2_PGR2)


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
    # Own waits for hardware to check it on.
    {"ISA": (12, 5, 1)},
    # The accesses of the staged D tile name one of the buffers it can lie over.
    {"TDMStoreInst": True},
    # The two copies of the compute section are not one rotation.
    {"ReuseAcrossPersistent": 1},
    # The accesses of the election ticket name no buffer.
    {"ProblemType": FUSED_A2A},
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
    for kernel in (LOOP_MODEL, LEGACY, TDM2_PGR2):
        assert Mode.girFrameMode(kernel) == Mode.OFF
    assert not Mode.keepsLegacyTripleBuffer(TDM3)


@pytest.mark.parametrize("value", ["lower", " Lower "])
def test_a_forced_lower_leaves_what_it_cannot_lower(monkeypatch, value):
    _force(monkeypatch, value)
    assert Mode.girFrameMode(TDM2_PGR2) == Mode.LOWER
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
    assert not Mode.ownsLegacyLds(TDM2_PGR2)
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


def test_a_kernel_carries_tokens_only_where_something_reads_them(monkeypatch):
    """The barrier planner and StinkyTofu do at O3, and below it for the DCP token gate and where
    StinkyTofu inserts the waits. A loop-model writer takes its tokens from GIR."""
    belowO3 = dict(TDM2_PGR2, _StinkyTofuOptLevel=0)
    assert Mode.writesTokens(TDM3) and Mode.girFrameMode(TDM3) == Mode.OWN
    # The contract of a lowered kernel gives StinkyTofu its tokens; the planner still reads which
    # buffers it names. One that cannot be lowered keeps them.
    assert Mode.readsTokens(TDM2_PGR2) and not Mode.writesTokens(TDM2_PGR2)
    for keeps in NOT_YET_RECORDED + [{"PrefetchAcrossPersistent": True, "HalfPLR": True}]:
        assert Mode.writesTokens(dict(TDM2_PGR2, **keeps))
    with monkeypatch.context() as off:
        _force(off, "off")
        assert Mode.writesTokens(TDM2_PGR2)
    assert not Mode.readsTokens(belowO3) and not Mode.writesTokens(belowO3)
    assert not Mode.writesTokens(dict(TDM2_PGR2, _ScheduleIterAlg=3))
    assert Mode.writesTokens(dict(belowO3, UseLoopModel=True))
    with monkeypatch.context() as gate:
        gate.setattr(Mode, "dcpThickGateFromTokenPasses", lambda kernel: True)
        assert Mode.writesTokens(belowO3)
    monkeypatch.setitem(globalParameters, "DisableSTWaitCnt", False)
    assert Mode.writesTokens(belowO3) and Mode.writesTokens(dict(belowO3, _ScheduleIterAlg=3))
