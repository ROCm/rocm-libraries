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
#: PrefetchAcrossPersistent, and the same in a spatial cluster, where the fill of the next tile
#: carries the token of a buffer it does not write.
PAP = dict(TDM2_PGR2, PrefetchAcrossPersistent=True, TileProcessingStrategy="DataParallel",
           WorkAssignment="StaticGrid", ClusterDim=[1, 1])
CLUSTER_PAP = dict(PAP, ClusterDim=[2, 1])
#: Decoupled PGR: two LDS buffers for A, one for B.
DCP = dict(TDM2_PGR2, PrefetchGlobalReadA=2, PrefetchGlobalReadB=1)


#: Why a kernel of a recorded family keeps its writer's tokens: the recorder was not tried on it.
NOT_YET_RECORDED = [
    {"ISA": (9, 5, 0)},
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
    ({}, Mode.OWN),
    ({"PrefetchGlobalReadA": 1, "PrefetchGlobalReadB": 2}, Mode.OWN),
    ({"HalfPLR": True}, Mode.OWN), ({"ExpandPointerSwap": True}, Mode.OWN),
    # One buffer on both sides.
    ({"PrefetchGlobalReadA": 1, "PrefetchGlobalReadB": 0}, Mode.OFF),
    ({"PrefetchAcrossPersistent": True}, Mode.OFF),
    ({"WaveSplitK": True}, Mode.OFF),
    # Own waits for hardware to check it on.
    ({"ISA": (12, 5, 1)}, Mode.OFF),
    ({"_ScheduleIterAlg": 3}, Mode.OFF),
])
def test_gir_orders_decoupled_pgr_with_two_buffers_on_one_side_and_one_on_the_other(overrides, mode):
    kernel = dict(DCP, **overrides)
    assert Mode.girFrameMode(kernel) == mode
    assert (Mode.whyNot(kernel, Mode.OWN) is None) == (mode == Mode.OWN)


@pytest.mark.parametrize("overrides, mode", [
    ({}, Mode.LOWER),
    # The fill of the next tile carries the token of a buffer it does not write.
    ({"ClusterDim": [2, 1]}, Mode.OWN),
    ({"HalfPLR": True}, Mode.OFF),
    # It lies behind the region StinkyTofu analyses.
    ({"ReuseAcrossPersistent": 1}, Mode.OFF),
])
def test_a_prefetch_across_persistent_whose_token_names_its_buffer_is_lowered(overrides, mode):
    assert Mode.girFrameMode(dict(PAP, **overrides)) == mode


@pytest.mark.parametrize("overrides, mode", [
    ({"PrefetchGlobalRead": 1}, Mode.OWN),
    ({"PrefetchGlobalRead": 1, "ExpandPointerSwap": True}, Mode.OWN),
    ({"ExpandPointerSwap": True}, Mode.OFF),
    ({"HalfPLR": True}, Mode.OFF),
    ({"ReuseAcrossPersistent": 1}, Mode.OFF),
    ({"WaveSplitK": True}, Mode.OFF),
    ({"ProblemType": FUSED_A2A}, Mode.OFF),
    # Own waits for hardware to check it on.
    ({"ISA": (12, 5, 1)}, Mode.OFF),
    ({"_ScheduleIterAlg": 3}, Mode.OFF),
])
def test_gir_orders_the_cluster_prefetch_it_can(overrides, mode):
    kernel = dict(CLUSTER_PAP, **overrides)
    assert Mode.girFrameMode(kernel) == mode
    assert Mode.ownsLegacyLds(kernel) == (mode == Mode.OWN)
    assert (Mode.whyNot(kernel, Mode.OWN) is None) == (mode == Mode.OWN)


@pytest.mark.parametrize("overrides", NOT_YET_RECORDED + [
    # Nothing reads a token or a contract below StinkyTofu's O3.
    {"_ScheduleIterAlg": 3}, {"_StinkyTofuOptLevel": 0}])
def test_a_kernel_no_contract_describes_yet_keeps_its_writer_s_tokens(overrides):
    assert Mode.girFrameMode(dict(TDM2_PGR2, **overrides)) == Mode.OFF


@pytest.mark.parametrize("kernel, mode", [
    (TDM2_PGR2, Mode.OFF), (TDM2_PGR2, Mode.LOWER), (TDM3, Mode.OWN), (LOOP_MODEL, Mode.OWN),
    (PAP, Mode.OWN), (CLUSTER_PAP, Mode.OFF), (DCP, Mode.OFF),
    (LEGACY, Mode.OFF),
])
def test_a_solution_gets_the_mode_it_asks_for(kernel, mode):
    kernel = dict(kernel, GirFrameMode=mode)
    assert Mode.whyNot(kernel, mode) is None
    assert Mode.selectMode(kernel) == Mode.girFrameMode(kernel) == mode


@pytest.mark.parametrize("kernel, mode, reason", [
    (LOOP_MODEL, Mode.OFF, "loop-model writer"), (LOOP_MODEL, Mode.LOWER, "loop-model writer"),
    (TDM3, Mode.OFF, "three LDS buffers"), (TDM3, Mode.LOWER, "three LDS buffers"),
    (TDM2_PGR2, Mode.OWN, "tdm2_pgr2"),
    (dict(TDM2_PGR2, ExpandPointerSwap=True), Mode.OWN, "tdm2_eps"),
    (CLUSTER_PAP, Mode.LOWER, "token"), (dict(CLUSTER_PAP, ISA=(12, 5, 1)), Mode.OWN, "ISA"),
    (dict(CLUSTER_PAP, HalfPLR=True), Mode.OWN, "HalfPLR"),
    (dict(CLUSTER_PAP, ReuseAcrossPersistent=1), Mode.OWN, "ReuseAcrossPersistent"),
    (DCP, Mode.LOWER, "dcp"), (dict(DCP, PrefetchGlobalReadA=1, PrefetchGlobalReadB=0), Mode.OWN, "decoupled PGR"),
    (dict(TDM2_PGR2, PrefetchAcrossPersistent=True, HalfPLR=True), Mode.LOWER, "token"),
    (dict(TDM2_PGR2, _ScheduleIterAlg=3), Mode.LOWER, "O3"),
    (dict(TDM2_PGR2, _StinkyTofuOptLevel=0), Mode.OWN, "O3"),
    (dict(TDM2_PGR2, ISA=(9, 5, 0)), Mode.LOWER, "ISA"),
])
def test_a_mode_a_kernel_cannot_have_comes_with_its_reason(kernel, mode, reason):
    assert reason in Mode.whyNot(kernel, mode)


def test_auto_picks_a_mode_the_kernel_can_have():
    for kernel in (LOOP_MODEL, TDM3, TDM2_PGR2, LEGACY, dict(TDM2_PGR2, ISA=(9, 5, 0))):
        assert Mode.whyNot(kernel, Mode.selectMode(kernel)) is None
        assert Mode.selectMode(dict(kernel, GirFrameMode=-1)) == Mode.selectMode(kernel)


def test_the_mode_solution_settled_is_the_one_read():
    assert Mode.girFrameMode(dict(TDM2_PGR2, _GirFrameMode=Mode.OFF)) == Mode.OFF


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
    # Tokens can order it, but they cannot order a kernel the loop-model writer wrote.
    assert Mode.girFrameMode(CLUSTER_PAP) == Mode.girFrameMode(DCP) == Mode.OFF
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
    for keeps in NOT_YET_RECORDED + [{"PrefetchAcrossPersistent": True, "HalfPLR": True},
                                     {"GirFrameMode": Mode.OFF}]:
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
