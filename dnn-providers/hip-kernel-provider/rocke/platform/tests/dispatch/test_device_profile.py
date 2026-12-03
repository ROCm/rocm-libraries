# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dispatcher makes the `DeviceProfile` that tiling builders receive."""

from __future__ import annotations

import pytest

from rocke.dispatch import device_profile as dp
from rocke.tiling.device import DeviceProfile


@pytest.fixture
def cus(monkeypatch):
    def set_cus(value):
        monkeypatch.setattr(dp, "get_device_num_cus", lambda device=0: value)

    return set_cus


@pytest.mark.parametrize(
    "arch, cu_count, xcd_count",
    [
        ("gfx942", 304, 8),  # eight dies of 38 CUs
        ("gfx942", 228, 6),  # a part with six dies
        ("gfx942", 38, 1),  # one die: a partitioned device
        ("gfx950", 256, 8),
        ("gfx950", 32, 1),
        ("gfx1201", 32, 1),  # an architecture with one die
    ],
)
def test_the_die_count_follows_from_the_cu_count(cus, arch, cu_count, xcd_count):
    cus(cu_count)

    assert dp.device_profile(arch) == DeviceProfile(
        cu_count=cu_count, xcd_count=xcd_count
    )


def test_a_cu_count_that_does_not_fill_whole_dies_is_refused(cus):
    cus(300)

    with pytest.raises(ValueError, match="38 CUs per die"):
        dp.device_profile("gfx942")


def test_a_device_that_cannot_be_queried_is_an_error_not_a_guess(cus):
    cus(None)

    with pytest.raises(RuntimeError, match="pass cu_count"):
        dp.device_profile("gfx950")


def test_explicit_values_skip_the_query(cus):
    cus(None)

    assert dp.device_profile("gfx942", cu_count=300, xcd_count=4) == DeviceProfile(
        300, 4
    )


def test_the_device_index_reaches_the_runtime(monkeypatch):
    seen = []
    monkeypatch.setattr(
        dp, "get_device_num_cus", lambda device=0: seen.append(device) or 256
    )

    dp.device_profile("gfx950", device=3)

    assert seen == [3]


def test_the_real_device_matches_its_documented_shape():
    hip = pytest.importorskip("rocke.runtime.hip_module")
    try:
        arch = hip.get_device_arch(0)
    except Exception as exc:  # noqa: BLE001 - no usable GPU
        pytest.skip(f"no GPU available: {exc}")
    if arch not in dp.CUS_PER_XCD:
        pytest.skip(f"no per-die CU count recorded for {arch}")

    p = dp.device_profile(arch)

    assert p.cus_per_xcd == dp.CUS_PER_XCD[arch] or p.xcd_count == 1
    assert p.cu_count >= p.xcd_count >= 1
