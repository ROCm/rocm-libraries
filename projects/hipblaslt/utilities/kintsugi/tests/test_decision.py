# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math

import pytest

from ..decision import decide
from ..schema import SchemaError


def pairs(edited, count=5):
    return [dict(baseline=100, edited=edited) for _ in range(count)]


@pytest.mark.parametrize(
    "edited, bitwise_ok, expected",
    [
        (98, None, "win"),
        (99, True, "unresolved"),
        (101, None, "unresolved"),
        (102, True, "loss"),
        (50, False, "loss"),
        (100, False, "loss"),
    ],
)
def test_decision_requires_a_strict_margin(edited, bitwise_ok, expected):
    result = decide(pairs(edited), 1, bitwise_ok)
    assert result["decision"] == expected
    assert result["ln_ratio"] == math.log(edited / 100)
    assert result["baseline_median_us"] == 100
    assert result["edited_median_us"] == edited
    assert result["dispersion_log"] == 0


@pytest.mark.parametrize("noisy", ["baseline", "edited"])
@pytest.mark.parametrize("edited", [97, 103])
def test_dispersion_can_mask_either_direction(noisy, edited):
    samples = pairs(edited)
    samples[0][noisy] = 900
    result = decide(samples, 1)
    assert result["dispersion_log"] > abs(result["ln_ratio"])
    assert result["decision"] == "unresolved"


@pytest.mark.parametrize("reverse", [True, False])
def test_bimodal_timings_cannot_decide_even_above_the_dispersion_margin(reverse):
    baseline = (88.4, 40.4, 85.0, 41.5, 88.3)
    edited = (41.6, 42.0, 43.5, 43.4, 43.2)
    if reverse:
        baseline, edited = edited, baseline
    samples = [dict(baseline=before, edited=after) for before, after in zip(baseline, edited)]
    fields = decide(samples, 1)
    assert abs(fields["ln_ratio"]) > fields["dispersion_log"]
    assert fields["decision"] == "unresolved"
    assert "baseline spread" in fields["detail"] and "edited" in fields["detail"]
    assert "limit 5%" in fields["detail"]
    assert decide(samples, 1, max_spread_pct=50)["decision"] == ("loss" if reverse else "win")


def test_spread_limit_is_inclusive_and_preserves_a_stable_gain():
    samples = [dict(baseline=time, edited=0.975 * time) for time in (99, 101, 100, 99, 101)]
    fields = decide(samples, 1)
    assert fields["decision"] == "win" and fields["detail"] is None
    spread = 100 * max(fields["sd_log"].values())
    assert spread == pytest.approx(1, abs=0.001)
    assert decide(samples, 1, max_spread_pct=spread)["decision"] == "win"
    below = math.nextafter(spread, 0)
    assert decide(samples, 1, max_spread_pct=below)["decision"] == "unresolved"


def test_stable_timings_still_need_a_gain_above_dispersion():
    samples = pairs(98)
    samples[0]["edited"] = 106
    fields = decide(samples, 1)
    assert abs(fields["ln_ratio"]) < fields["dispersion_log"] < 0.05
    assert fields["decision"] == "unresolved" and fields["detail"] is None


@pytest.mark.parametrize("limit", [True, 0, -1, math.inf, None])
def test_invalid_spread_limit(limit):
    with pytest.raises(SchemaError, match="spread"):
        decide(pairs(90), 1, max_spread_pct=limit)


def test_sample_dispersion_is_reproducible():
    baseline = (10, 10.1, 10.2, 10.1, 10)
    edited = (8, 8.1, 8.2, 8.4, 8.6)
    samples = [dict(baseline=before, edited=after) for before, after in zip(baseline, edited)]
    result = decide(samples, 1.0)
    assert result["sd_log"]["baseline"].hex() == "0x1.0fa50076cf88ap-7"
    assert result["sd_log"]["edited"].hex() == "0x1.db65e5f518542p-6"
    assert result["dispersion_log"].hex() == "0x1.ee6b7b1bf7658p-6"
    assert result["decision"] == "win"


def test_even_repeats_use_medians():
    assert (
        decide([dict(baseline=100, edited=time) for time in (94, 96)], 1)["edited_median_us"] == 95
    )


@pytest.mark.parametrize(
    "samples, floor, bitwise_ok",
    [
        (pairs(90, 1), 1, None),
        (None, 1, None),
        ([{}, {}], 1, None),
        (pairs(True), 1, None),
        (pairs(0), 1, None),
        (pairs(math.inf), 1, True),
        (pairs(90), 0, None),
        (pairs(90), math.inf, None),
        (pairs(90), True, None),
        (pairs(90), 1, 1),
    ],
)
def test_malformed_measurement_is_not_a_decision(samples, floor, bitwise_ok):
    with pytest.raises(SchemaError):
        decide(samples, floor, bitwise_ok)
