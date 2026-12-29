# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The main-loop families in which the token-to-contract migration hands kernels over."""

import pytest

from tensilelite.Components.GirFrame import Families


def kernel(**overrides):
    """A gfx1250 kernel without a tile loop: TDM on A and B, two LDS buffers, PGR2, four waves."""
    base = {
        "enableTDMA": True, "enableTDMB": True, "PrefetchGlobalRead": 2,
        "PrefetchGlobalReadA": -1, "PrefetchGlobalReadB": -1, "NumLdsBlk": 2,
        "ExpandPointerSwap": False, "PrefetchAcrossPersistent": 0,
        "TileProcessingStrategy": "None", "WorkAssignment": "StaticGrid",
        "1LDSBuffer": 0, "UseLoopModel": False,
        "NumThreads": 128, "WavefrontSize": 32, "ScheduleIterAlg": 4, "TDMFuse": 1,
        "ProblemType": {"Sparse": 0, "MXBlockA": 0, "MXBlockB": 0},
    }
    base.update(overrides)
    return base


STREAM_K = {"TileProcessingStrategy": "StreamK"}


_FEATURES = [
    ({}, Families.TDM2_PGR2),
    ({"PrefetchAcrossPersistent": 1, **STREAM_K}, Families.TDM2_PAP),
    ({"PrefetchGlobalRead": 1}, Families.TDM2_PGR1),
    ({"PrefetchGlobalRead": 1, "ExpandPointerSwap": True}, Families.TDM2_EPS),
    ({"NumLdsBlk": 3}, Families.TDM3),
    ({"PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 1}, Families.DCP),
    ({"enableTDMA": False, "enableTDMB": False}, Families.LOCAL_WRITE),
    ({"enableTDMB": False}, Families.OUT_OF_SCOPE),
    ({"1LDSBuffer": 1}, Families.OUT_OF_SCOPE),
    ({"ProblemType": {"Sparse": 1}}, Families.TDM2_PGR2),
    ({"UseLoopModel": True}, Families.LOOP_MODEL),
]


@pytest.mark.parametrize("overrides, family", _FEATURES)
def test_each_feature_selects_its_family(overrides, family):
    assert Families.classify(kernel(**overrides)) == family


def test_every_family_has_a_feature_that_selects_it():
    assert set(Families.FAMILIES) == {family for _, family in _FEATURES} \
        - {Families.OUT_OF_SCOPE, Families.LOOP_MODEL}


@pytest.mark.parametrize("overrides, family", [
    # The feature that changes the rotation most wins.
    ({"NumLdsBlk": 3, "ExpandPointerSwap": True}, Families.TDM3),
    ({"PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 1, "NumLdsBlk": 3}, Families.DCP),
    ({"PrefetchGlobalRead": 1, "PrefetchAcrossPersistent": 1, **STREAM_K}, Families.TDM2_PAP),
    ({"ExpandPointerSwap": True, "PrefetchAcrossPersistent": 1, **STREAM_K}, Families.TDM2_EPS),
    ({"UseLoopModel": True, "enableTDMB": False}, Families.LOOP_MODEL),
    ({"enableTDMA": False, "enableTDMB": False, "ExpandPointerSwap": True}, Families.LOCAL_WRITE),
    ({"enableTDMA": False, "enableTDMB": False, "1LDSBuffer": 1}, Families.LOCAL_WRITE),
    ({"enableTDMA": False, "enableTDMB": False, "ProblemType": {"Sparse": 1}}, Families.LOCAL_WRITE),
])
def test_one_family_per_kernel_by_precedence(overrides, family):
    assert Families.classify(kernel(**overrides)) == family


def test_equal_per_tensor_depths_are_not_decoupled():
    assert Families.classify(kernel(PrefetchGlobalReadA=2, PrefetchGlobalReadB=2)) == \
        Families.TDM2_PGR2


@pytest.mark.parametrize("overrides, persistence", [
    ({}, Families.NOT_PERSISTENT),
    (STREAM_K, Families.STREAM_K),
    ({"TileProcessingStrategy": "DataParallel"}, Families.DATA_PARALLEL),
    # Production gfx1250-strict logic still spells the policy with the legacy selectors.
    ({"TileProcessingStrategy": None, "WorkAssignment": None, "StreamK": 3}, Families.STREAM_K),
    ({"TileProcessingStrategy": None, "WorkAssignment": None, "StreamK": 3,
      "StreamKForceDPOnly": 1}, Families.DATA_PARALLEL),
    ({"TileProcessingStrategy": None, "WorkAssignment": None, "StreamK": 0}, Families.NOT_PERSISTENT),
])
def test_the_tile_loop_is_an_attribute_not_a_family(overrides, persistence):
    state = {k: v for k, v in kernel(**overrides).items() if v is not None}
    assert Families.persistence(state) == persistence
    assert Families.classify(state) == Families.TDM2_PGR2


def test_mx_the_wave_count_the_schedule_and_tdm_fusion_do_not_change_the_family():
    mx = kernel(ProblemType={"Sparse": 0, "MXBlockA": 32, "MXBlockB": 32}, NumThreads=32,
                ScheduleIterAlg=3, TDMFuse=0)
    assert Families.classify(mx) == Families.TDM2_PGR2
