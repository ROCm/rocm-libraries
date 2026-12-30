# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Selection rule and write-back (geko.optim.retime.decision)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

import geko.library as library
from geko.optim.retime.decision import (
    RETIME_BIAS_MAX_LOSS,
    RETIME_MIN_GAIN,
    apply_choice,
    choose_direct_store,
    choose_variant,
    drop_default_valued,
)
from geko.optim.retime.timing import Measurement
from geko.optim.retime.variants import RETIME_VARIANTS, Variant, make_variants
from tests.optim_retime.helpers import DEFAULT_PAIR, load_fixture, read_key


def _measurements(
    us: dict[tuple, float | None], baseline_status: str = "timed"
) -> list[Measurement]:
    """One measurement per RETIME_VARIANTS entry; None means the variant has no usable timing."""
    out = []
    for pair in RETIME_VARIANTS:
        variant = Variant(*pair, state={}, baseline=pair == DEFAULT_PAIR)
        value = us.get(pair)
        status = "no_solution" if value is None else "timed"
        if variant.baseline and baseline_status != "timed":
            status = baseline_status
        out.append(Measurement(variant, status, us=value))
    return out


def _pick(us: dict[tuple, float | None], **kwargs) -> tuple[tuple, str]:
    chosen, decision = choose_variant(_measurements(us, **kwargs), RETIME_MIN_GAIN)
    return (chosen.variant.strategy, chosen.variant.xcc), decision


def test_the_gain_threshold_is_inclusive() -> None:
    assert _pick({DEFAULT_PAIR: 102.0, ("DataParallel", 4): 100.0}) == (
        ("DataParallel", 4),
        "switched",
    )
    assert _pick({DEFAULT_PAIR: 101.9, ("DataParallel", 4): 100.0}) == (DEFAULT_PAIR, "kept")


def test_the_fastest_qualifying_variant_wins() -> None:
    us = {
        DEFAULT_PAIR: 100.0,
        ("DataParallel", 2): 96.0,
        ("StreamK", 4): 90.0,
        ("DataParallel", 8): 99.9,
    }
    assert _pick(us) == (("StreamK", 4), "switched")


def test_ties_go_to_the_baseline_then_to_the_earlier_entry() -> None:
    assert _pick({DEFAULT_PAIR: 100.0, ("DataParallel", 4): 100.0}) == (DEFAULT_PAIR, "kept")
    chosen = choose_variant(_measurements({DEFAULT_PAIR: 100.0, ("DataParallel", 4): 100.0}), 1.0)[
        0
    ]
    assert chosen.variant.baseline
    assert _pick({DEFAULT_PAIR: 100.0, ("StreamK", 2): 90.0, ("DataParallel", 8): 90.0}) == (
        ("StreamK", 2),
        "switched",
    )


@pytest.mark.parametrize("status", ["failed_validation", "crashed", "no_solution"])
def test_an_unusable_baseline_gives_the_fastest_valid_variant(status: str) -> None:
    us = {DEFAULT_PAIR: 100.0, ("StreamK", 1): 120.0, ("DataParallel", 2): 110.0}
    assert _pick(us, baseline_status=status) == (("DataParallel", 2), "switched_baseline_unusable")


def test_nothing_usable_keeps_the_ga_winner() -> None:
    assert _pick({}, baseline_status="crashed") == (DEFAULT_PAIR, "kept_nothing_usable")


def test_variants_that_did_not_time_and_validate_are_never_chosen() -> None:
    measurements = _measurements(
        {DEFAULT_PAIR: 100.0, ("StreamK", 1): 50.0, ("DataParallel", 2): 60.0}
    )
    by_pair = {(m.variant.strategy, m.variant.xcc): m for m in measurements}
    by_pair[("StreamK", 1)].status = "failed_validation"
    by_pair[("DataParallel", 2)].status = "crashed"
    assert choose_variant(measurements, RETIME_MIN_GAIN)[1] == "kept"


def test_the_sibling_is_never_chosen_by_the_selection_rule() -> None:
    measurements = _measurements({DEFAULT_PAIR: 100.0})
    measurements.append(
        Measurement(Variant(*DEFAULT_PAIR, state={}, sibling=True), "timed", us=50.0)
    )
    chosen, decision = choose_variant(measurements, RETIME_MIN_GAIN)
    assert chosen.variant.baseline and decision == "kept"


def _direct_store_pair(
    us: float | None, us_bias: float | None, sibling_us: float | None, sibling_us_bias: float | None
) -> list[Measurement]:
    """The direct-store choice and its sibling; a None plain time means the measurement is unusable."""
    choice = Measurement(
        Variant(*DEFAULT_PAIR, state={}, baseline=True), "timed", us=us, us_bias=us_bias
    )
    sibling = Measurement(
        Variant(*DEFAULT_PAIR, state={}, sibling=True),
        "timed",
        us=sibling_us,
        us_bias=sibling_us_bias,
    )
    for measurement in (choice, sibling):
        if measurement.us is None:
            measurement.status = "crashed"
    return [choice, sibling]


@pytest.mark.parametrize(
    "times, bias, expected",
    [
        ((100.0, 100.0, 102.0, 100.0), True, ("choice", "kept")),
        ((100.0, 101.0, 102.0, 100.0), True, ("choice", "kept")),
        ((100.0, 101.1, 102.0, 100.0), True, ("sibling", "bias_slower")),
        ((100.0, None, 102.0, 100.0), True, ("sibling", "bias_slower")),
        ((100.0, 100.0, 102.0, None), True, ("sibling", "bias_slower")),
        ((100.0, None, 102.0, None), False, ("choice", "kept")),
        ((100.0, 90.0, 101.9, 100.0), True, ("sibling", "plain_gain_below_min")),
        ((100.0, 90.0, None, 100.0), True, ("choice", "sibling_unusable")),
        ((None, 90.0, 102.0, 100.0), True, ("sibling", "direct_store_unusable")),
    ],
)
def test_choose_direct_store(times: tuple, bias: bool, expected: tuple) -> None:
    measurements = _direct_store_pair(*times)
    final, reason = choose_direct_store(
        measurements, measurements[0], RETIME_MIN_GAIN, RETIME_BIAS_MAX_LOSS, bias
    )
    assert ("sibling" if final.variant.sibling else "choice", reason) == expected


def test_choose_direct_store_without_a_sibling_keeps_the_choice() -> None:
    measurements = _measurements({DEFAULT_PAIR: 100.0})
    final, reason = choose_direct_store(
        measurements, measurements[0], RETIME_MIN_GAIN, RETIME_BIAS_MAX_LOSS, True
    )
    assert final is measurements[0] and reason == ""


def _variant_measurement(pair: tuple, lib: library.Library | None = None) -> Measurement:
    lib = lib or load_fixture()
    variants = make_variants(lib.solutions[0], lib.default_solution)
    variant = next(v for v in variants if (v.strategy, v.xcc) == pair)
    return Measurement(
        variant,
        "timed",
        us=90.0,
        gflops=123456.0,
        solution_name=f"SOL_{pair[0]}_{pair[1]}",
        kernel_name="KERN",
    )


def test_apply_choice_appends_the_chosen_solution(fake_policy, tmp_path: Path) -> None:
    lib = load_fixture()
    chosen = _variant_measurement(("DataParallel", 4), lib)
    assert apply_choice(lib, 0, chosen, 0)

    assert len(lib.solutions) == 2
    index = lib.sizes[0][1][0]
    sol = lib.solutions[index]
    assert index == sol["SolutionIndex"] == 1
    assert sol["WorkGroupMappingXCC"] == 4 and sol["TileProcessingStrategy"] == "DataParallel"
    assert lib.sizes[0][1][1] == 123456.0
    assert (sol["SolutionNameMin"], sol["KernelNameMin"]) == ("SOL_DataParallel_4", "KERN")
    assert "CustomKernel" not in sol and "SolutionUID" not in sol
    assert sol["AssignedDerivedParameters"] is False
    assert sol["AssignedProblemIndependentDerivedParameters"] is False
    assert lib.sizes[0][0] == [1152, 64, 1, 5120, 1152, 1152, 5120, 5120]

    lib.dump(tmp_path, name="x.yaml")
    reloaded = library.load_library(tmp_path / "x.yaml")
    sol = reloaded.solutions[reloaded.sizes[0][1][0]]
    assert (
        read_key(sol, reloaded, "TileProcessingStrategy"),
        read_key(sol, reloaded, "WorkGroupMappingXCC"),
    ) == (
        "DataParallel",
        4,
    )


def test_a_switched_direct_store_winner_keeps_the_parameter(fake_policy) -> None:
    lib = load_fixture()
    lib.solutions[0]["DirectStoreEpilogue"] = True
    assert apply_choice(lib, 0, _variant_measurement(("DataParallel", 2), lib), 0)
    written = lib.solutions[lib.sizes[0][1][0]]
    assert written["DirectStoreEpilogue"] is True
    assert (written["TileProcessingStrategy"], written["WorkGroupMappingXCC"]) == (
        "DataParallel",
        2,
    )
    assert lib.solutions[0]["DirectStoreEpilogue"] is True


def test_apply_choice_omits_the_default_xcc(fake_policy) -> None:
    lib = load_fixture()
    chosen = _variant_measurement(("StreamK", 1), lib)
    apply_choice(lib, 0, chosen, 0)
    sol = lib.solutions[lib.sizes[0][1][0]]
    assert "WorkGroupMappingXCC" not in sol
    assert read_key(sol, lib, "WorkGroupMappingXCC") == 1
    assert sol["TileProcessingStrategy"] == "StreamK"


def test_apply_choice_keeps_an_auto_xcc(fake_policy) -> None:
    lib = load_fixture()
    apply_choice(lib, 0, _variant_measurement(("StreamK", -1), lib), 0)
    sol = lib.solutions[lib.sizes[0][1][0]]
    assert (sol["TileProcessingStrategy"], sol["WorkGroupMappingXCC"]) == ("StreamK", -1)


def test_default_valued_keys_the_winner_omitted_are_dropped() -> None:
    default = {"TileProcessingStrategy": "None", "WorkGroupMappingXCC": 1, "X": 5, "Y": 6}
    state = {"TileProcessingStrategy": "None", "WorkGroupMappingXCC": 1, "X": 5, "Y": 7, "Z": 1}
    assert drop_default_valued(state, {"X": 4}, default) == {"X": 5, "Y": 7, "Z": 1}


def test_a_kept_baseline_leaves_the_library_unchanged(fake_policy) -> None:
    lib = load_fixture()
    before = copy.deepcopy(lib.data)
    assert not apply_choice(lib, 0, _variant_measurement(DEFAULT_PAIR, lib), 0)
    assert lib.data == before


def test_sizes_sharing_a_winner_and_a_choice_share_one_solution(fake_policy) -> None:
    lib = load_fixture()
    lib.sizes.append([[2304, 64, 1, 5120], [0, 1.0]])
    chosen = _variant_measurement(("DataParallel", 4), lib)
    appended: dict = {}
    assert apply_choice(lib, 0, chosen, 0, appended)
    assert apply_choice(lib, 1, chosen, 0, appended)
    assert len(lib.solutions) == 2
    assert lib.sizes[0][1][0] == lib.sizes[1][1][0] == 1
