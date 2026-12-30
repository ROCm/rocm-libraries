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
    make_variants,
)
from tests.optim_retime.helpers import DEFAULT_PAIR, load_fixture

DIRECT_STORE_REASON = (
    "rejected by TensileLite: DirectStoreEpilogue needs TileProcessingStrategy None or DataParallel"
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
