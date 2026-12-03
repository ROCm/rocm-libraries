# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`DeviceProfile` (`rocke.tiling.device`): a validated value with no default fields."""

from __future__ import annotations

import dataclasses

import pytest

from rocke.tiling.device import DeviceProfile


def test_a_valid_profile_reports_its_cus_per_die():
    p = DeviceProfile(cu_count=304, xcd_count=8)

    assert p.cus_per_xcd == 38


def test_the_fields_have_no_default_value():
    with pytest.raises(TypeError):
        DeviceProfile()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        DeviceProfile(cu_count=304)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "cus, xcds", [(0, 1), (-8, 8), (304, 0), (3.0, 1), (304, True), (True, 1)]
)
def test_a_field_must_be_a_positive_integer(cus, xcds):
    with pytest.raises(ValueError, match="positive integer"):
        DeviceProfile(cu_count=cus, xcd_count=xcds)


def test_cus_must_divide_evenly_over_the_dies():
    with pytest.raises(ValueError, match="multiple"):
        DeviceProfile(cu_count=300, xcd_count=8)


def test_the_profile_is_frozen_and_hashable():
    p = DeviceProfile(cu_count=256, xcd_count=8)

    with pytest.raises(dataclasses.FrozenInstanceError):
        p.cu_count = 1  # type: ignore[misc]
    assert {p: 1}[DeviceProfile(256, 8)] == 1
