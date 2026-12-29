# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame mode each kernel is converted with."""

import pytest

from tensilelite.Common.GlobalParameters import defaultGlobalParameters, globalParameters
from tensilelite.Components.GirFrame import Families, Mode, Recorder

import swizzled_tdm_helpers as solutions
import test_halfplr_streamk_rejects as halfplr

pytestmark = pytest.mark.unit
_gp_gfx1250 = halfplr._gp_gfx1250

LOOP_MODEL = {"UseLoopModel": True}
LEGACY = {"UseLoopModel": False}
#: A tdm3 kernel GIR can own (`Mode.ownable`): StinkyTofu O3 at PGR2 on gfx1250, on four waves.
TDM3 = {"UseLoopModel": False, "ISA": (12, 5, 0), "_ScheduleIterAlg": 0, "_StinkyTofuOptLevel": 3,
        "enableTDMA": True, "enableTDMB": True, "PrefetchGlobalRead": 2, "NumLdsBlk": 3,
        "NumThreads": 128, "WavefrontSize": 32, "LocalSplitU": 1,
        "PrefetchAcrossPersistent": False, "1LDSBuffer": 0, "HalfPLR": False,
        "ExpandPointerSwap": False, "UnrollLoopSwapGlobalReadOrder": 0,
        "ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0}}
#: A tdm2_pgr2 kernel GIR can own: the tdm3 kernel above on two LDS buffers.
TDM2_PGR2 = dict(TDM3, NumLdsBlk=2)
#: A tdm2_pgr1 kernel GIR can own: the tdm3 kernel above at PGR1, on two LDS buffers.
TDM2_PGR1 = dict(TDM2_PGR2, PrefetchGlobalRead=1)
#: A tdm2_eps kernel GIR can own: the tdm2_pgr1 kernel above with two copies of its loop.
TDM2_EPS = dict(TDM2_PGR1, ExpandPointerSwap=True)
#: A tdm2_pap kernel GIR can own: the tdm2_pgr2 kernel above, prefetching the next tile.
TDM2_PAP = dict(TDM2_PGR2, PrefetchAcrossPersistent=True)
#: A local_write kernel GIR can own: the tdm2_pgr2 kernel above without TDM.
LOCAL_WRITE = dict(TDM2_PGR2, enableTDMA=False, enableTDMB=False)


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


@pytest.mark.parametrize("archName", ["", "gfx1250-strict"])
def test_gir_owns_every_ownable_family_by_default_in_every_build(monkeypatch, archName):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "")
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameOwnFamilies",
                        defaultGlobalParameters["StinkyTofuGirFrameOwnFamilies"])
    monkeypatch.setitem(globalParameters, "StinkyTofuArchName", archName)
    assert Mode.girFrameMode(TDM3) == Mode.OWN
    assert Mode.keepsLegacyTripleBuffer(TDM3)
    assert Mode.girFrameMode(TDM2_PGR1) == Mode.OWN
    assert Mode.girFrameMode(dict(TDM2_PGR1, PrefetchGlobalRead=0)) == Mode.OWN
    assert Mode.girFrameMode(TDM2_PGR2) == Mode.OWN
    assert Mode.girFrameMode(TDM2_EPS) == Mode.OWN
    assert Mode.girFrameMode(TDM2_PAP) == Mode.OWN
    assert Mode.girFrameMode(LOCAL_WRITE) == Mode.OWN
    assert Mode.ownedFamilies() == Mode.OWNABLE_FAMILIES


@pytest.mark.parametrize("overrides", [
    {}, {"1LDSBuffer": -1}, {"ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "Sparse": 0}},
    {"LocalSplitU": 2}, {"NumThreads": 32},
    {"HalfPLR": True}, {"ReuseAcrossPersistent": 1}, {"ReuseAcrossPersistent": 2},
    {"ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0, "FusedA2A": "A2AGemm"}},
])
def test_gir_owns_a_tdm3_kernel_it_can_order(auto, overrides):
    auto(["tdm3"])
    state = dict(TDM3, **overrides)
    assert Mode.ownable(state)
    assert Mode.keepsLegacyTripleBuffer(state)
    assert Mode.girFrameMode(state) == Mode.OWN


@pytest.mark.parametrize("overrides", [
    {"ISA": (9, 5, 0)},
    {"_ScheduleIterAlg": 3},
    {"_StinkyTofuOptLevel": 0},
    {"PrefetchGlobalRead": 1},
    # Decoupled PGR, even at equal depths.
    {"PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 2},
])
def test_gir_does_not_own_a_tdm3_kernel_it_cannot_order(auto, overrides):
    auto(["tdm3"])
    state = dict(TDM3, **overrides)
    assert not Mode.ownable(state)
    assert not Mode.keepsLegacyTripleBuffer(state)
    assert Mode.girFrameMode(state) == Mode.OFF


@pytest.mark.parametrize("overrides, family", [
    ({"ExpandPointerSwap": True}, Families.TDM2_EPS),
    ({"UnrollLoopSwapGlobalReadOrder": 1}, Families.TDM2_PGR2),
])
def test_a_kernel_with_two_loop_bodies_a_trip_is_owned_on_two_buffers(auto, monkeypatch, overrides,
                                                                      family):
    # Two swaps a trip do not bring three buffers back to where they began.
    auto(["tdm3", family])
    state = dict(TDM3, **overrides)
    assert not Mode.keepsLegacyTripleBuffer(state)
    fallback = dict(state, NumLdsBlk=2)
    assert Families.classify(fallback) == family and Mode.girFrameMode(fallback) == Mode.OWN
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    assert Mode.keepsLegacyTripleBuffer(state)


@pytest.mark.parametrize("overrides", [
    {}, {"PrefetchGlobalRead": 0}, {"LocalSplitU": 2},
    {"ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "Sparse": 0}},
    {"NumThreads": 32},
    {"HalfPLR": True}, {"ReuseAcrossPersistent": 1}, {"ReuseAcrossPersistent": 2},
    {"ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0, "FusedA2A": "A2AGemm"}},
])
def test_gir_owns_a_tdm2_pgr1_kernel_it_can_order(auto, overrides):
    auto(["tdm2_pgr1"])
    state = dict(TDM2_PGR1, **overrides)
    assert Mode.ownable(state)
    assert Mode.girFrameMode(state) == Mode.OWN
    assert Mode.ownsLegacyLds(state)
    assert not Mode.keepsLegacyTripleBuffer(state)


@pytest.mark.parametrize("overrides", [
    {"ISA": (9, 5, 0)},
    {"_ScheduleIterAlg": 3},
    {"PrefetchGlobalReadA": 1, "PrefetchGlobalReadB": 1},
])
def test_gir_does_not_own_a_tdm2_pgr1_kernel_it_cannot_order(auto, overrides):
    auto(["tdm2_pgr1"])
    state = dict(TDM2_PGR1, **overrides)
    assert not Mode.ownable(state)
    assert Mode.girFrameMode(state) == Mode.OFF


@pytest.mark.parametrize("pair", [(2, 1), (1, 2)])
def test_gir_owns_decoupled_pgr_with_two_buffers_on_one_side_and_one_on_the_other(auto, pair):
    auto(["dcp"])
    state = dict(TDM2_PGR1, PrefetchGlobalReadA=pair[0], PrefetchGlobalReadB=pair[1])
    assert Families.classify(state) == Families.DCP
    assert Mode.girFrameMode(state) == Mode.OWN and Mode.ownsLegacyLds(state)
    assert Mode.girFrameMode(dict(state, _ScheduleIterAlg=3)) == Mode.OFF
    auto(["tdm3", "tdm2_pgr1"])
    assert Mode.girFrameMode(state) == Mode.OFF


def test_owning_tdm2_pgr1_keeps_a_pgr1_kernel_at_two_lds_buffers(auto):
    # GIR orders tdm3 at PGR2 only: a PGR1 kernel that asks for TDMPlusLdsBuf's third buffer falls
    # back to two, and GIR owns it as the tdm2_pgr1 kernel it then is.
    auto(["tdm3", "tdm2_pgr1"])
    assert not Mode.keepsLegacyTripleBuffer(TDM2_PGR1)
    assert not Mode.ownable(TDM2_PGR1, Families.TDM3)
    assert Mode.girFrameMode(dict(TDM2_PGR1, NumLdsBlk=3)) == Mode.OFF
    assert Mode.girFrameMode(TDM2_PGR1) == Mode.OWN


@pytest.mark.parametrize("overrides", [
    {}, {"ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "Sparse": 0}}, {"LocalSplitU": 2},
    {"NumThreads": 32},
    {"HalfPLR": True}, {"UnrollLoopSwapGlobalReadOrder": 1}, {"TDMStoreInst": True},
    {"ReuseAcrossPersistent": 1}, {"ReuseAcrossPersistent": 2},
    {"ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0, "FusedA2A": "A2AGemm"}},
])
def test_gir_owns_a_tdm2_pgr2_kernel_it_can_order(auto, overrides):
    auto(["tdm2_pgr2"])
    state = dict(TDM2_PGR2, **overrides)
    assert Mode.ownable(state)
    assert Mode.girFrameMode(state) == Mode.OWN
    assert Mode.ownsLegacyLds(state)
    # Only an owned tdm3 lets a solution keep the third buffer.
    assert not Mode.keepsLegacyTripleBuffer(state)
    assert Mode.girFrameMode(TDM3) == Mode.OFF


@pytest.mark.parametrize("overrides", [
    {"ISA": (9, 5, 0)},
    {"_ScheduleIterAlg": 3},
    {"PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 2},
])
def test_gir_does_not_own_a_tdm2_pgr2_kernel_it_cannot_order(auto, overrides):
    auto(["tdm2_pgr2"])
    state = dict(TDM2_PGR2, **overrides)
    assert not Mode.ownable(state)
    assert Mode.girFrameMode(state) == Mode.OFF


@pytest.mark.parametrize("overrides", [
    {}, {"PrefetchGlobalRead": 2}, {"LocalSplitU": 2}, {"PrefetchAcrossPersistent": True},
    {"NumThreads": 32},
    {"ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "Sparse": 0}},
    {"ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0, "FusedA2A": "A2AGemm"}},
])
def test_gir_owns_a_tdm2_eps_kernel_it_can_order(auto, overrides):
    auto(["tdm2_eps"])
    state = dict(TDM2_EPS, **overrides)
    assert Mode.ownable(state)
    assert Mode.girFrameMode(state) == Mode.OWN
    assert Mode.ownsLegacyLds(state)
    # Two loop copies cannot turn three buffers, so the kernel keeps two.
    assert not Mode.keepsLegacyTripleBuffer(state)


@pytest.mark.parametrize("overrides", [
    {"PrefetchGlobalRead": 0},
    {"ISA": (9, 5, 0)},
    {"_ScheduleIterAlg": 3},
])
def test_gir_does_not_own_a_tdm2_eps_kernel_it_cannot_order(auto, overrides):
    auto(["tdm2_eps"])
    state = dict(TDM2_EPS, **overrides)
    assert not Mode.ownable(state)
    assert Mode.girFrameMode(state) == Mode.OFF


@pytest.mark.parametrize("overrides", [
    {}, {"PrefetchGlobalRead": 1}, {"UnrollLoopSwapGlobalReadOrder": 1}, {"NumThreads": 32},
    {"HalfPLR": True}, {"ReuseAcrossPersistent": 1}, {"ReuseAcrossPersistent": 2},
    {"ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "Sparse": 0}},
])
def test_gir_owns_a_tdm2_pap_kernel_it_can_order(auto, overrides):
    auto(["tdm2_pap"])
    state = dict(TDM2_PAP, **overrides)
    assert Mode.ownable(state)
    assert Mode.ownsLegacyLds(state)
    assert Mode.girFrameMode(dict(state, PrefetchAcrossPersistent=False)) == Mode.OFF


@pytest.mark.parametrize("overrides", [
    {"_ScheduleIterAlg": 3}, {"_StinkyTofuOptLevel": 0}, {"PrefetchGlobalRead": 0},
])
def test_gir_does_not_own_a_tdm2_pap_kernel_it_cannot_order(auto, overrides):
    auto(["tdm2_pap"])
    state = dict(TDM2_PAP, **overrides)
    assert not Mode.ownable(state)
    assert Mode.girFrameMode(state) == Mode.OFF


@pytest.mark.parametrize("overrides", [
    {"enableTDMB": False}, {"1LDSBuffer": 1},
])
def test_a_kernel_out_of_the_family_keeps_two_buffers(auto, overrides):
    auto(["tdm3"])
    assert not Mode.keepsLegacyTripleBuffer(dict(TDM3, **overrides))


@pytest.mark.parametrize("overrides, owned", [
    ({}, True), ({"PrefetchGlobalRead": 1}, True), ({"PrefetchGlobalRead": 0}, True),
    ({"ExpandPointerSwap": True}, True), ({"PrefetchAcrossPersistent": True}, True),
    ({"enableTDMA": True}, False), ({"1LDSBuffer": 1}, True), ({"_StinkyTofuOptLevel": 0}, False),
    ({"ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 1}}, True), ({"ISA": (9, 4, 2)}, False),
])
def test_gir_owns_the_kernels_whose_local_writes_fill_both_operands(auto, overrides, owned):
    auto(["local_write"])
    assert (Mode.girFrameMode(dict(LOCAL_WRITE, **overrides)) == Mode.OWN) == owned


@pytest.mark.parametrize("families", [["tdm3"], ["TDM3 "], "tdm3", "tdm3,"])
def test_gir_owns_the_legacy_families_listed(auto, families):
    auto(families)
    assert Mode.girFrameMode(TDM3) == Mode.OWN
    assert Mode.girFrameMode(TDM2_PGR2) == Mode.OFF
    assert Mode.girFrameMode(LEGACY) == Mode.OFF
    assert Mode.girFrameMode(LOOP_MODEL) == Mode.OWN


@pytest.mark.parametrize("families", [["tdm0"], ["tdm3", "no_such_family"], "tdm3,tdm0"])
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
    with pytest.raises(ValueError, match="StinkyTofuGirFrameMode"):
        Mode.keepsLegacyTripleBuffer(LEGACY)


def test_gir_owns_the_lds_of_a_legacy_kernel_only_in_mode_own(auto, monkeypatch):
    assert not Mode.ownsLegacyLds(TDM3)
    auto(["tdm3"])
    assert Mode.ownsLegacyLds(TDM3)
    assert not Mode.ownsLegacyLds(TDM2_PGR2)
    assert not Mode.ownsLegacyLds(TDM2_PGR1)
    assert not Mode.ownsLegacyLds(LOOP_MODEL)
    auto(["tdm3", "tdm2_pgr1"])
    assert Mode.ownsLegacyLds(TDM2_PGR1)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    assert not Mode.ownsLegacyLds(TDM3)
    assert not Mode.ownsLegacyLds(TDM2_PGR1)


def test_a_legacy_kernel_keeps_the_third_buffer_only_if_gir_owns_or_observes_it(auto, monkeypatch):
    assert not Mode.keepsLegacyTripleBuffer(TDM3)
    auto(["tdm3"])
    assert Mode.keepsLegacyTripleBuffer(TDM3)
    # Solution asks before it settles NumLdsBlk.
    assert Mode.keepsLegacyTripleBuffer(dict(TDM3, NumLdsBlk=2))
    sparse = dict(TDM3, ProblemType={"Sparse": 1})
    for outOfFamily in (dict(TDM3, PrefetchGlobalReadA=1), dict(TDM3, **{"1LDSBuffer": 1}), sparse):
        assert not Mode.keepsLegacyTripleBuffer(outOfFamily)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    assert Mode.keepsLegacyTripleBuffer(dict(TDM3, **{"1LDSBuffer": 1}))
    assert not Mode.keepsLegacyTripleBuffer(sparse)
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
    assert not Recorder.recordsKernel(TDM2_PGR1)
    assert not Recorder.recordsKernel(LOOP_MODEL)
    auto(["tdm2_pgr1"])
    assert Recorder.recordsKernel(TDM2_PGR1)
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameMode", "observe")
    assert Recorder.recordsKernel(TDM3)
    assert Recorder.recordsKernel(TDM2_PGR2)


def test_the_modes_are_stinkytofus_option_values():
    assert (Mode.OFF, Mode.OBSERVE, Mode.OWN) == (0, 1, 2)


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


@pytest.mark.parametrize("overrides,reason", [
    # gfx1250 has no dot2 instruction, the only kernels WaveSplitK supports. Solution prints no
    # reason for this one.
    ({"WaveSplitK": True}, "reject: "),
    # A tensor TDM loads has no coalesced loads to put into registers. Without TDM the kernel would
    # still need ScheduleIterAlg 3, which is not O3.
    ({"DirectToVgprA": True}, "A: No NumLoadsCoalesced=1 found"),
    ({"DirectToVgprB": True}, "B: No NumLoadsCoalesced=1 found"),
    ({"TDMSplit": True}, "TDMSplit is currently disabled"),
    ({"TDMInst": 1}, "TDMA and TDMB must be enabled simultaneously"),
    ({"TDMInst": 2}, "TDMA and TDMB must be enabled simultaneously"),
    ({"1LDSBuffer": 1, "ScheduleLocalWrite": 0}, "1LDSBuffer must be 0 for TDM"),
])
def test_solution_rejects_what_ownership_does_not_ask_about(_gp_gfx1250, gfx1250_iim, assembler,
                                                            capsys, overrides, reason):
    # GIR cannot order these. `Mode.ownershipBlockers` relies on no such kernel being generated: one
    # that Solution starts to accept needs GIR support, or a blocker, first.
    def derive(**fork):
        params = solutions.swizzled_params(gfx1250_iim, side="", **fork)
        capsys.readouterr()
        return solutions.derive(params, assembler, gfx1250_iim), capsys.readouterr().out

    accepted, out = derive()
    assert accepted["Valid"] and Mode.ownable(accepted), out
    rejected, out = derive(**overrides)
    assert not rejected["Valid"]
    assert reason in out
