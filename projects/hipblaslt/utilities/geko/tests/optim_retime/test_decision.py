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
    Decisions,
    apply_choice,
    choose_direct_store,
    choose_plain_launch,
    choose_seed_beta,
    choose_variant,
    decide,
    drop_default_valued,
)
from geko.optim.retime.timing import Measurement
from geko.optim.retime.variants import RETIME_VARIANTS, Variant, make_variants
from tests.optim_retime.helpers import (
    DEFAULT_PAIR,
    SEED,
    beta_competition,
    candidate,
    competition,
    load_fixture,
    read_key,
)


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


@pytest.mark.parametrize("kind", ["sibling", "plain_launch_sibling"])
def test_a_sibling_is_never_chosen_by_the_selection_rule(kind: str) -> None:
    measurements = _measurements({DEFAULT_PAIR: 100.0})
    measurements.append(
        Measurement(Variant(*DEFAULT_PAIR, state={}, **{kind: True}), "timed", us=50.0)
    )
    chosen, decision = choose_variant(measurements, RETIME_MIN_GAIN)
    assert chosen.variant.baseline and decision == "kept"


def _direct_store_pair(
    us: float | None,
    us_gate: float | None,
    sibling_us: float | None,
    sibling_us_gate: float | None,
    gate: str = "bias",
) -> list[Measurement]:
    """The direct-store choice and its sibling; a None plain time means the measurement is unusable."""
    field = f"us_{gate}"
    choice = Measurement(
        Variant(*DEFAULT_PAIR, state={}, baseline=True), "timed", us=us, **{field: us_gate}
    )
    sibling = Measurement(
        Variant(*DEFAULT_PAIR, state={}, sibling=True),
        "timed",
        us=sibling_us,
        **{field: sibling_us_gate},
    )
    for measurement in (choice, sibling):
        if measurement.us is None:
            measurement.status = "crashed"
    return [choice, sibling]


@pytest.mark.parametrize(
    "times, gate, expected",
    [
        ((100.0, 100.0, 102.0, 100.0), "bias", ("choice", "kept")),
        ((100.0, 101.0, 102.0, 100.0), "bias", ("choice", "kept")),
        ((100.0, 101.1, 102.0, 100.0), "bias", ("sibling", "bias_slower")),
        ((100.0, None, 102.0, 100.0), "bias", ("sibling", "bias_slower")),
        ((100.0, 100.0, 102.0, None), "bias", ("sibling", "bias_slower")),
        ((100.0, 100.0, 102.0, 100.0), "beta", ("choice", "kept")),
        ((100.0, 101.0, 102.0, 100.0), "beta", ("choice", "kept")),
        ((100.0, 101.1, 102.0, 100.0), "beta", ("sibling", "beta_slower")),
        ((100.0, None, 102.0, 100.0), "beta", ("sibling", "beta_slower")),
        ((100.0, 100.0, 102.0, None), "beta", ("sibling", "beta_slower")),
        ((100.0, None, 102.0, None), None, ("choice", "kept")),
        ((100.0, 90.0, 101.9, 100.0), "bias", ("sibling", "plain_gain_below_min")),
        ((100.0, 90.0, None, 100.0), "bias", ("choice", "sibling_unusable")),
        ((None, 90.0, 102.0, 100.0), "bias", ("sibling", "direct_store_unusable")),
    ],
)
def test_choose_direct_store(times: tuple, gate: str | None, expected: tuple) -> None:
    measurements = _direct_store_pair(*times, gate=gate or "bias")
    final, reason = choose_direct_store(
        measurements, measurements[0], RETIME_MIN_GAIN, RETIME_BIAS_MAX_LOSS, gate
    )
    assert ("sibling" if final.variant.sibling else "choice", reason) == expected


def test_choose_direct_store_without_a_sibling_keeps_the_choice() -> None:
    measurements = _measurements({DEFAULT_PAIR: 100.0})
    final, reason = choose_direct_store(
        measurements, measurements[0], RETIME_MIN_GAIN, RETIME_BIAS_MAX_LOSS, "bias"
    )
    assert final is measurements[0] and reason == ""


def _plain_launch_pair(
    us: float | None, us_beta: float | None, sibling_us: float | None, sibling_us_beta: float | None
) -> list[Measurement]:
    """A PlainLaunch choice and its PlainLaunch-off sibling; a None plain time means the measurement is unusable."""
    choice = Measurement(
        Variant(*DEFAULT_PAIR, state={"PlainLaunch": True}, baseline=True),
        "timed",
        us=us,
        us_beta=us_beta,
    )
    sibling = Measurement(
        Variant(*DEFAULT_PAIR, state={"PlainLaunch": False}, plain_launch_sibling=True),
        "timed",
        us=sibling_us,
        us_beta=sibling_us_beta,
    )
    for measurement in (choice, sibling):
        if measurement.us is None:
            measurement.status = "crashed"
    return [choice, sibling]


@pytest.mark.parametrize(
    "times, expected",
    [
        ((100.0, 100.0, 100.0, 100.0), ("choice", "kept")),
        ((90.0, 101.0, 100.0, 100.0), ("choice", "kept")),
        ((100.0, 101.0, 100.0, 100.0), ("choice", "kept")),
        ((100.1, 100.0, 100.0, 100.0), ("sibling", "plain_launch_slower")),
        ((90.0, 101.1, 100.0, 100.0), ("sibling", "beta_slower")),
        ((90.0, None, 100.0, 100.0), ("sibling", "beta_slower")),
        ((90.0, 100.0, 100.0, None), ("sibling", "beta_slower")),
        ((90.0, None, None, None), ("choice", "sibling_unusable")),
        ((None, 100.0, 100.0, 100.0), ("sibling", "plain_launch_unusable")),
    ],
)
def test_choose_plain_launch(times: tuple, expected: tuple) -> None:
    measurements = _plain_launch_pair(*times)
    final, reason = choose_plain_launch(measurements, measurements[0], RETIME_BIAS_MAX_LOSS)
    assert ("sibling" if final.variant.plain_launch_sibling else "choice", reason) == expected


def test_choose_plain_launch_without_a_sibling_or_plain_launch_keeps_the_choice() -> None:
    measurements = _measurements({DEFAULT_PAIR: 100.0})
    final, reason = choose_plain_launch(measurements, measurements[0], RETIME_BIAS_MAX_LOSS)
    assert final is measurements[0] and reason == ""
    measurements = _plain_launch_pair(100.0, 100.0, 90.0, 90.0)
    measurements[0].variant.state = {"PlainLaunch": False}
    final, reason = choose_plain_launch(measurements, measurements[0], RETIME_BIAS_MAX_LOSS)
    assert final is measurements[0] and reason == ""


def test_seed_variants_compete_with_the_ga_variants_and_the_fastest_wins() -> None:
    chosen, decision = choose_variant(competition(), RETIME_MIN_GAIN)
    assert decision == "switched" and chosen.variant.seed
    assert (chosen.variant.xcc, chosen.us) == (4, 90.0)


def test_a_seed_needs_the_gain_over_the_ga_baseline() -> None:
    measurements = competition(seed_us=99.5, other_seed_us=99.5)
    chosen, decision = choose_variant(measurements, RETIME_MIN_GAIN)
    assert decision == "kept" and chosen.variant.baseline


def test_a_tie_between_a_ga_variant_and_a_seed_goes_to_the_earlier_entry() -> None:
    measurements = competition()
    measurements[1].us = 90.0
    chosen, _ = choose_variant(measurements, RETIME_MIN_GAIN)
    assert not chosen.variant.seed and chosen.variant.xcc == 2


def test_the_siblings_of_the_chosen_group_decide() -> None:
    chosen, decisions = decide(competition(), RETIME_MIN_GAIN, "beta")
    # The GA group's sibling is faster than the choice, so it would win if it were looked at.
    assert chosen.variant.seed and chosen.variant.xcc == 4 and not chosen.variant.is_sibling
    assert decisions == Decisions("switched", beta="kept", plain_launch="kept")


def test_a_direct_store_sibling_that_wins_skips_the_plain_launch_decision() -> None:
    chosen, decisions = decide(competition(dse_off_us=89.0), RETIME_MIN_GAIN, "beta")
    assert chosen.variant.sibling and chosen.variant.group == SEED
    assert decisions == Decisions("switched_direct_store_off", beta="plain_gain_below_min")


def test_a_direct_store_sibling_slower_on_the_beta_launch_wins() -> None:
    measurements = competition()
    measurements[3].us_beta = 102.0
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen.variant.sibling
    assert (decisions.main, decisions.beta) == ("switched_direct_store_off", "beta_slower")
    assert decisions.plain_launch == ""


def test_a_plain_launch_sibling_that_is_faster_wins_the_plain_launch_decision() -> None:
    chosen, decisions = decide(competition(plain_off_us=85.0), RETIME_MIN_GAIN, "beta")
    assert chosen.variant.plain_launch_sibling and chosen.variant.group == SEED
    assert decisions == Decisions(
        "switched_plain_launch_off", beta="kept", plain_launch="plain_launch_slower"
    )


def test_a_plain_launch_sibling_faster_on_the_beta_launch_wins() -> None:
    chosen, decisions = decide(competition(plain_off_beta=98.0), RETIME_MIN_GAIN, "beta")
    assert chosen.variant.plain_launch_sibling
    assert (decisions.main, decisions.plain_launch) == ("switched_plain_launch_off", "beta_slower")


def test_a_bias_gate_fills_the_bias_decision() -> None:
    measurements = competition()
    for m in measurements:
        m.us_bias = m.us_beta
    _, decisions = decide(measurements, RETIME_MIN_GAIN, "bias")
    assert (decisions.bias, decisions.beta) == ("kept", "")


def test_decide_without_a_gate_decides_on_the_plain_launch() -> None:
    measurements = [m for m in competition() if not m.variant.plain_launch_sibling]
    for m in measurements:
        m.us_beta = 500.0 if m.variant.seed and not m.variant.is_sibling else 100.0
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, None)
    assert chosen.variant.seed and chosen.variant.xcc == 4
    assert decisions.bias == "kept" and decisions.beta == ""


@pytest.mark.parametrize(
    ("final_beta", "seed_beta", "expected"),
    [
        (150.0, 100.0, "kept"),  # Exactly at the limit.
        (150.1, 100.0, "seed_beta_faster"),
        (None, 100.0, "seed_beta_faster"),
        (90.0, None, "seed_unusable"),
        (None, None, "seed_unusable"),
    ],
)
def test_choose_seed_beta(final_beta: float | None, seed_beta: float | None, expected: str) -> None:
    final = candidate(("DataParallel", 2), 90.0)
    final.us_beta = final_beta
    seed = candidate(("DataParallel", 4), 95.0, group=SEED, seed=True)
    seed.us_beta = seed_beta
    chosen, outcome = choose_seed_beta(final, seed, 1.5)
    assert outcome == expected
    assert chosen is (seed if expected == "seed_beta_faster" else final)


def test_choose_seed_beta_has_nothing_to_guard_without_a_seed_or_for_a_seed() -> None:
    final = candidate(("DataParallel", 2), 90.0)
    assert choose_seed_beta(final, None, 1.01) == (final, "")
    seed = candidate(("DataParallel", 4), 95.0, group=SEED, seed=True)
    slower_seed = candidate(("DataParallel", 8), 94.0, us_beta=1.0, group=SEED, seed=True)
    assert choose_seed_beta(seed, slower_seed, 1.01) == (seed, "")


def test_a_ga_winner_slower_at_beta_one_than_the_best_seed_gives_the_seed() -> None:
    measurements = beta_competition(ga_beta=106.0)
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[2]
    assert decisions == Decisions("switched_seed_beta", seed_beta="seed_beta_faster")


def test_a_ga_winner_within_the_margin_at_beta_one_is_kept() -> None:
    measurements = beta_competition(ga_beta=101.9)
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[1]
    assert decisions == Decisions("switched", seed_beta="kept")


def test_a_best_seed_without_a_beta_timing_keeps_the_ga_winner() -> None:
    measurements = beta_competition(ga_beta=200.0, seed_beta=None)
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[1]
    assert decisions == Decisions("switched", seed_beta="seed_unusable")


def test_the_siblings_of_the_best_seed_decide_on_the_seed_path() -> None:
    measurements = beta_competition(ga_beta=106.0, seed_beta=108.0)
    # The sibling is not 2% faster on the plain launch, so it wins the seed's direct-store decision.
    measurements.append(candidate(DEFAULT_PAIR, 94.0, 100.0, group=SEED, kind="sibling", seed=True))
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[-1]
    assert (decisions.main, decisions.seed_beta) == ("switched_seed_beta", "seed_beta_faster")


def _sibling_only_competition(
    ga_beta: float, sibling_beta: float | None = 100.0
) -> list[Measurement]:
    """The only timed seed measurement is the seed's DirectStoreEpilogue-off sibling; its seed variants dropped."""
    measurements = beta_competition(ga_beta=ga_beta, with_seed=False)
    dropped = candidate(("DataParallel", 4), 0.0, group=SEED, seed=True)
    dropped.status, dropped.us = "dropped", None
    measurements.append(dropped)
    measurements.append(candidate(DEFAULT_PAIR, 99.0, group=SEED, kind="sibling", seed=True))
    measurements[-1].us_beta = sibling_beta
    return measurements


@pytest.mark.parametrize(
    ("ga_beta", "chosen_index", "decisions"),
    [
        (106.0, -1, Decisions("switched_seed_beta", seed_beta="seed_beta_faster")),
        (101.9, 1, Decisions("switched", seed_beta="kept")),
    ],
)
def test_a_seed_sibling_stands_in_when_no_non_sibling_seed_timed(
    ga_beta: float, chosen_index: int, decisions: Decisions
) -> None:
    measurements = _sibling_only_competition(ga_beta=ga_beta)
    chosen, outcome = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[chosen_index]
    assert outcome == decisions


def test_the_fastest_usable_seed_sibling_stands_in() -> None:
    measurements = _sibling_only_competition(ga_beta=106.0)
    measurements.append(
        candidate(DEFAULT_PAIR, 98.0, group=SEED, kind="plain_launch_sibling", seed=True)
    )
    chosen, _ = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[-1]
    measurements[-1].status = "crashed"
    chosen, _ = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[-2]


def test_without_any_usable_seed_measurement_there_is_no_seed_beta_decision() -> None:
    measurements = _sibling_only_competition(ga_beta=500.0)
    measurements[-1].status = "crashed"
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[1] and decisions == Decisions("switched")


def test_a_chosen_seed_is_not_guarded() -> None:
    _, decisions = decide(competition(), RETIME_MIN_GAIN, "beta")
    assert decisions.seed_beta == ""


def test_without_a_timed_seed_nothing_changes() -> None:
    measurements = beta_competition(ga_beta=500.0, with_seed=False)
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[1] and decisions == Decisions("switched")
    measurements = beta_competition(ga_beta=500.0)
    measurements[2].status = "crashed"
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    assert chosen is measurements[1] and decisions == Decisions("switched")


@pytest.mark.parametrize("gate", ["bias", None])
def test_a_problem_without_the_beta_gate_has_no_seed_beta_guard(gate: str | None) -> None:
    measurements = beta_competition(ga_beta=106.0)
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, gate)
    assert chosen is measurements[1] and decisions == Decisions("switched")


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


def _group_measurement(lib: library.Library, **kwargs) -> Measurement:
    """A chosen measurement at DataParallel / XCC 4 whose state is the winner plus ``changes``."""
    changes = kwargs.pop("changes", {})
    variant = next(
        v
        for v in make_variants(lib.solutions[0], lib.default_solution)
        if (v.strategy, v.xcc) == ("DataParallel", 4)
    )
    variant.state = {**variant.state, **changes}
    for key, value in kwargs.items():
        setattr(variant, key, value)
    return Measurement(
        variant, "timed", us=90.0, gflops=1.0, solution_name="SOL", kernel_name="KERN"
    )


def test_a_seed_and_a_ga_variant_at_the_same_pair_do_not_collide(fake_policy) -> None:
    lib = load_fixture()
    lib.sizes += [[[2304, 64, 1, 5120], [0, 1.0]], [[3456, 64, 1, 5120], [0, 1.0]]]
    ga = _group_measurement(lib)
    seed = _group_measurement(lib, changes={"PlainLaunch": True}, seed=True, group=SEED)
    appended: dict = {}
    for position, chosen in enumerate((ga, seed, seed)):
        assert apply_choice(lib, position, chosen, 0, appended)
    assert len(lib.solutions) == 3
    assert [size[1][0] for size in lib.sizes] == [1, 2, 2]
    assert "PlainLaunch" not in lib.solutions[1] and lib.solutions[2]["PlainLaunch"] is True


def test_the_two_sibling_kinds_at_one_pair_do_not_collide(fake_policy) -> None:
    lib = load_fixture()
    lib.sizes.append([[2304, 64, 1, 5120], [0, 1.0]])
    direct_store_off = _group_measurement(lib, changes={"DirectStoreEpilogue": False}, sibling=True)
    plain_launch_off = _group_measurement(
        lib, changes={"PlainLaunch": False}, plain_launch_sibling=True
    )
    appended: dict = {}
    apply_choice(lib, 0, direct_store_off, 0, appended)
    apply_choice(lib, 1, plain_launch_off, 0, appended)
    assert len(lib.solutions) == 3 and [size[1][0] for size in lib.sizes] == [1, 2]
