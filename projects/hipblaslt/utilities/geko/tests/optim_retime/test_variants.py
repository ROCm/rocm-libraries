# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Variants of a winner (geko.optim.retime.variants)."""

from __future__ import annotations

import copy

import pytest

from geko.optim.retime.variants import (
    RETIME_VARIANTS,
    Variant,
    is_retimable,
    make_seed_variants,
    make_variants,
)
from tests.optim_retime.helpers import (
    DEFAULT_PAIR,
    SEED_GROUP,
    load_fixture,
    seed_library,
    seed_state_of,
)

DIRECT_STORE_REASON = (
    "rejected by TensileLite: DirectStoreEpilogue needs TileProcessingStrategy None or DataParallel"
)

PLAIN_LAUNCH_REASON = (
    "rejected by TensileLite: PlainLaunch needs TileProcessingStrategy DataParallel"
)

# Keys the execution policy or the naming legitimately changes between variants.
POLICY_KEYS = {
    "AssignedDerivedParameters",
    "AssignedProblemIndependentDerivedParameters",
    "InternalSupportParams",
    "WorkAssignment",
    "PersistentXCCMapping",
    "_PersistentLoop",
    "DebugStreamK",
    "TileProcessingStrategy",
    "WorkGroupMappingXCC",
    "CustomKernel",
    "SolutionNameMin",
    "KernelNameMin",
    "SolutionUID",
}


def _pairs(variants: list[Variant]) -> list[tuple]:
    return [(v.strategy, v.xcc) for v in variants]


def _check_variants(solution: dict, variants: list[Variant]) -> None:
    assert _pairs(variants) == list(RETIME_VARIANTS)
    assert [v.baseline for v in variants] == [pair == DEFAULT_PAIR for pair in RETIME_VARIANTS]
    for variant in variants:
        if variant.baseline:
            assert variant.state == solution
            assert "CustomKernel" in variant.state
            continue
        if variant.state is None:
            continue
        state = variant.state
        for key in ("CustomKernel", "SolutionNameMin", "KernelNameMin", "SolutionUID"):
            assert key not in state
        assert state["TileProcessingStrategy"] == variant.strategy
        assert state["WorkGroupMappingXCC"] == variant.xcc
        differing = {
            k
            for k in set(state) | set(solution)
            if state.get(k, "<absent>") != solution.get(k, "<absent>")
        }
        unexpected = {k for k in differing - POLICY_KEYS if not k.startswith("StreamK")}
        assert not unexpected


@pytest.fixture(params=["fake", "real"])
def policy(request: pytest.FixtureRequest) -> None:
    """Run the test with the fake execution policy and, when TensileLite is importable, the real one."""
    request.getfixturevalue("fake_policy" if request.param == "fake" else "tensilelite_sys_path")


def test_variants_change_only_the_selector_pair(policy) -> None:
    lib = load_fixture()
    solution = copy.deepcopy(lib.solutions[0])
    variants = make_variants(solution, lib.default_solution)
    assert solution == lib.solutions[0]
    _check_variants(solution, variants)
    assert all(v.state is not None for v in variants)
    assert not any(v.sibling for v in variants)


def test_streamk_variants_of_a_direct_store_winner_are_dropped(policy) -> None:
    lib = load_fixture()
    solution = copy.deepcopy(lib.solutions[0])
    solution["DirectStoreEpilogue"] = True
    before = copy.deepcopy(solution)
    *variants, sibling = make_variants(solution, lib.default_solution)
    assert solution == before
    assert _pairs(variants) == list(RETIME_VARIANTS)
    assert (
        sibling.sibling and not sibling.baseline and (sibling.strategy, sibling.xcc) == DEFAULT_PAIR
    )
    assert sibling.state["DirectStoreEpilogue"] is False
    assert not any(v.sibling for v in variants)
    for variant in variants:
        if variant.strategy == "StreamK":
            assert variant.state is None and not variant.baseline
            assert variant.reason == DIRECT_STORE_REASON
            continue
        assert variant.state is not None and variant.reason == ""
        assert variant.state["DirectStoreEpilogue"] is True
    baseline = next(v for v in variants if v.baseline)
    assert (baseline.strategy, baseline.xcc) == DEFAULT_PAIR
    assert baseline.state == solution


def test_the_direct_store_sibling_only_turns_the_parameter_off(fake_policy) -> None:
    lib = load_fixture()
    solution = {**lib.solutions[0], "DirectStoreEpilogue": True}
    state = make_variants(solution, lib.default_solution)[-1].state
    for key in ("CustomKernel", "SolutionNameMin", "KernelNameMin", "SolutionUID"):
        assert key not in state
    assert state["AssignedDerivedParameters"] is False
    assert state["AssignedProblemIndependentDerivedParameters"] is False
    differing = {
        k
        for k in set(state) | set(solution)
        if state.get(k, "<absent>") != solution.get(k, "<absent>")
    }
    assert differing - POLICY_KEYS == {"DirectStoreEpilogue"}


def test_illegal_pairs_are_dropped_with_a_reason(fake_policy) -> None:
    lib = load_fixture()
    solution = copy.deepcopy(lib.solutions[0])
    solution["WorkAssignment"] = "Hybrid"
    variants = make_variants(solution, lib.default_solution)
    dropped = {(v.strategy, v.xcc) for v in variants if v.state is None}
    assert dropped == {("DataParallel", x) for x in (-1, 2, 4, 8)}
    assert all(
        "StaticGrid" in v.reason and v.reason.startswith("rejected by TensileLite")
        for v in variants
        if v.state is None
    )
    assert [v for v in variants if v.baseline][0].state is not None


def test_illegal_pairs_are_dropped_by_the_real_policy(tensilelite_sys_path) -> None:
    lib = load_fixture()
    streamk = next(
        v
        for v in make_variants(lib.solutions[0], lib.default_solution)
        if v.strategy == "StreamK" and v.xcc == 1
    )
    winner = copy.deepcopy(streamk.state)
    winner["WorkAssignment"] = "Hybrid"
    variants = make_variants(winner, lib.default_solution)
    assert [v.baseline for v in variants] == [pair == ("StreamK", 1) for pair in RETIME_VARIANTS]
    dropped = [v for v in variants if v.state is None]
    assert {v.strategy for v in dropped} == {"DataParallel"}
    assert dropped and all("StaticGrid" in v.reason for v in dropped)


def test_a_baseline_outside_the_table_is_appended(fake_policy) -> None:
    lib = load_fixture()
    solution = copy.deepcopy(lib.solutions[0])
    solution["WorkGroupMappingXCC"] = 16
    variants = make_variants(solution, lib.default_solution)
    assert len(variants) == len(RETIME_VARIANTS) + 1
    assert _pairs(variants)[-1] == ("DataParallel", 16)
    assert [v.baseline for v in variants] == [False] * len(RETIME_VARIANTS) + [True]
    assert variants[-1].state == solution


def test_a_direct_store_winner_is_still_retimable() -> None:
    assert is_retimable({**load_fixture().solutions[0], "DirectStoreEpilogue": True})


def test_is_retimable() -> None:
    solution = load_fixture().solutions[0]
    assert is_retimable(solution)
    handwritten = {**solution, "CustomKernel": {"name": "k"}}
    assert not is_retimable(handwritten)
    assert not is_retimable({**solution, "CustomKernelName": "k"})
    assert not is_retimable({**solution, "UseSubtileImpl": False})


def _plain_launch_solution(lib) -> dict:
    return {**lib.solutions[0], "DirectStoreEpilogue": True, "PlainLaunch": True}


def _differing_keys(state: dict, solution: dict) -> set:
    return {
        k
        for k in set(state) | set(solution)
        if state.get(k, "<absent>") != solution.get(k, "<absent>")
    }


def test_a_plain_launch_winner_gets_both_siblings(fake_policy) -> None:
    lib = load_fixture()
    solution = _plain_launch_solution(lib)
    *variants, direct_store_off, plain_launch_off = make_variants(solution, lib.default_solution)
    assert _pairs(variants) == list(RETIME_VARIANTS)

    assert direct_store_off.sibling and not direct_store_off.plain_launch_sibling
    assert (direct_store_off.strategy, direct_store_off.xcc) == DEFAULT_PAIR
    assert direct_store_off.state["DirectStoreEpilogue"] is False
    assert direct_store_off.state["PlainLaunch"] is False

    assert plain_launch_off.plain_launch_sibling and not plain_launch_off.sibling
    assert (plain_launch_off.strategy, plain_launch_off.xcc) == DEFAULT_PAIR
    assert plain_launch_off.state["DirectStoreEpilogue"] is True
    assert plain_launch_off.state["PlainLaunch"] is False

    for sibling, changed in (
        (direct_store_off, {"DirectStoreEpilogue", "PlainLaunch"}),
        (plain_launch_off, {"PlainLaunch"}),
    ):
        assert not sibling.baseline
        assert _differing_keys(sibling.state, solution) - POLICY_KEYS == changed
    assert solution["PlainLaunch"] is True and solution["DirectStoreEpilogue"] is True


def test_the_other_variants_of_a_plain_launch_winner_keep_plain_launch(fake_policy) -> None:
    lib = load_fixture()
    solution = _plain_launch_solution(lib)
    variants = make_variants(solution, lib.default_solution)[: len(RETIME_VARIANTS)]
    for variant in variants:
        if variant.strategy == "StreamK":
            assert variant.state is None and variant.reason == DIRECT_STORE_REASON
            continue
        assert variant.state["PlainLaunch"] is True and variant.state["DirectStoreEpilogue"] is True
    assert next(v for v in variants if v.baseline).state == solution


def test_a_direct_store_winner_without_plain_launch_has_no_plain_launch_sibling(
    fake_policy,
) -> None:
    lib = load_fixture()
    variants = make_variants(
        {**lib.solutions[0], "DirectStoreEpilogue": True}, lib.default_solution
    )
    assert [v.sibling for v in variants].count(True) == 1
    assert not any(v.plain_launch_sibling for v in variants)


def test_plain_launch_with_streamk_is_dropped_up_front(fake_policy) -> None:
    lib = load_fixture()
    variants = make_variants({**lib.solutions[0], "PlainLaunch": True}, lib.default_solution)
    streamk = [v for v in variants if v.strategy == "StreamK"]
    assert streamk and all(v.state is None and v.reason == PLAIN_LAUNCH_REASON for v in streamk)


def _check_seed_variants(variants: list[Variant]) -> None:
    assert all(v.seed and v.group == SEED_GROUP and not v.baseline for v in variants)
    assert all(
        v.state["PlainLaunch"] is True for v in variants if not v.is_sibling and v.state is not None
    )


def test_the_variants_of_a_data_parallel_seed(fake_policy) -> None:
    lib = seed_library()
    variants = make_seed_variants(seed_state_of(lib), SEED_GROUP, lib.default_solution)
    *pair_variants, direct_store_off, plain_launch_off = variants
    assert _pairs(pair_variants) == list(RETIME_VARIANTS)
    _check_seed_variants(variants)
    own = next(v for v in pair_variants if (v.strategy, v.xcc) == DEFAULT_PAIR)
    assert own.state is not None
    for variant in pair_variants:
        assert (variant.state is None) == (variant.strategy == "StreamK")
        assert variant.state is not None or variant.reason == DIRECT_STORE_REASON
    assert direct_store_off.sibling and direct_store_off.state["DirectStoreEpilogue"] is False
    assert direct_store_off.state["PlainLaunch"] is False
    assert plain_launch_off.plain_launch_sibling
    assert plain_launch_off.state["DirectStoreEpilogue"] is True
    assert plain_launch_off.state["PlainLaunch"] is False
    assert [(v.strategy, v.xcc) for v in (direct_store_off, plain_launch_off)] == [DEFAULT_PAIR] * 2


def test_the_variants_of_a_streamk_seed_survive_at_the_data_parallel_pairs(fake_policy) -> None:
    lib = seed_library(TileProcessingStrategy="StreamK")
    variants = make_seed_variants(seed_state_of(lib), SEED_GROUP, lib.default_solution)
    *pair_variants, direct_store_off, plain_launch_off = variants
    assert _pairs(pair_variants) == list(RETIME_VARIANTS)
    for variant in pair_variants:
        if variant.strategy == "StreamK":
            assert variant.state is None and variant.reason == DIRECT_STORE_REASON
            continue
        assert variant.state["TileProcessingStrategy"] == "DataParallel"
        assert variant.state["PlainLaunch"] is True
    assert (direct_store_off.strategy, direct_store_off.xcc) == ("StreamK", 1)
    assert direct_store_off.state["DirectStoreEpilogue"] is False
    assert direct_store_off.state["PlainLaunch"] is False
    assert plain_launch_off.state is None and plain_launch_off.reason == DIRECT_STORE_REASON


def test_a_seed_pair_outside_the_table_is_appended_without_a_baseline(fake_policy) -> None:
    lib = seed_library(WorkGroupMappingXCC=16)
    variants = make_seed_variants(seed_state_of(lib), SEED_GROUP, lib.default_solution)
    assert _pairs(variants)[: len(RETIME_VARIANTS) + 1] == list(RETIME_VARIANTS) + [
        ("DataParallel", 16)
    ]
    assert variants[len(RETIME_VARIANTS)].state is not None
    assert not any(v.baseline for v in variants)


def test_the_variants_of_a_seed_with_the_real_policy(tensilelite_sys_path) -> None:
    lib = seed_library()
    variants = make_seed_variants(seed_state_of(lib), SEED_GROUP, lib.default_solution)
    usable = [v for v in variants if v.state is not None]
    assert {v.strategy for v in usable if not v.is_sibling} == {"DataParallel"}
    assert len(usable) == 5 + 2
    assert all(v.state["DirectStoreEpilogue"] is True for v in usable if not v.sibling)
