# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Seed candidates from shipped logic (geko.optim.retime.seeds)."""

from __future__ import annotations

import copy

import pytest

from geko.optim.retime.seeds import seed_groups
from tests.optim_retime.helpers import (
    BIAS_PROBLEM,
    SEED_GROUP,
    load_fixture,
    seed_library,
    seed_state_of,
)


def test_a_shipped_solution_is_converted_to_a_seed_state() -> None:
    lib = seed_library(
        SolutionNameMin="old", KernelNameMin="old", SolutionUID=7, AssignedDerivedParameters=True
    )
    lib.default_solution["OmittedKey"] = 5
    lib.default_solution["DirectStoreEpilogue"] = False
    lib.solutions[0].pop("DirectStoreEpilogue", None)
    before = copy.deepcopy(lib.solutions[0])
    state = seed_state_of(lib)
    assert lib.solutions[0] == before
    assert state["OmittedKey"] == 5
    assert state["DirectStoreEpilogue"] is True and state["PlainLaunch"] is True
    assert state["AssignedDerivedParameters"] is False
    assert state["AssignedProblemIndependentDerivedParameters"] is False
    for key in ("SolutionNameMin", "KernelNameMin", "SolutionUID", "CustomKernel"):
        assert key not in state
    assert state["MatrixInstruction"] == before["MatrixInstruction"]


def test_seed_groups_match_the_same_size_of_the_plain_twin(fake_policy) -> None:
    other_size = seed_library("other_size.yaml")
    other_size.sizes[0][0][0] = 2304
    other_problem = seed_library("other_problem.yaml")
    other_problem.problem["MXBlockA"] = 16
    groups, by_position = seed_groups(
        load_fixture(), [0], [seed_library(), other_size, other_problem]
    )
    assert list(groups) == [SEED_GROUP] and by_position == {0: [SEED_GROUP]}
    assert all(v.seed and v.group == SEED_GROUP and not v.baseline for v in groups[SEED_GROUP])


def test_a_size_without_a_shipped_solution_gets_no_seed(
    fake_policy, caplog: pytest.LogCaptureFixture
) -> None:
    lib = seed_library()
    lib.sizes[0][0][3] = 4096
    with caplog.at_level("INFO", logger="GEKO"):
        assert seed_groups(load_fixture(), [0], [lib]) == ({}, {})
    assert "no seed for 1152x64x1x5120" in caplog.text
    assert "seed logic was given but no size got a seed" in caplog.text


def test_a_shipped_solution_that_is_not_a_subtile_solution_is_no_seed(fake_policy) -> None:
    assert seed_groups(load_fixture(), [0], [seed_library(UseSubtileImpl=False)]) == ({}, {})


def test_seeds_are_shared_by_the_sizes_that_use_the_same_solution(fake_policy) -> None:
    lib = load_fixture()
    lib.sizes.append([[2304, 64, 1, 5120], [0, 1.0]])
    seed_lib = seed_library()
    seed_lib.sizes.append([[2304, 64, 1, 5120], [0, 1.0]])
    groups, by_position = seed_groups(lib, [0, 1], [seed_lib])
    assert list(groups) == [SEED_GROUP] and by_position == {0: [SEED_GROUP], 1: [SEED_GROUP]}


def test_without_seed_libraries_there_are_no_seed_groups() -> None:
    assert seed_groups(load_fixture(), [0], []) == ({}, {})


def test_seeds_with_a_bias_problem_are_rejected() -> None:
    lib = load_fixture()
    lib.problem.update(BIAS_PROBLEM)
    with pytest.raises(ValueError, match="only applies to plain problems"):
        seed_groups(lib, [0], [seed_library()])


def test_seed_libraries_without_a_matching_problem_warn_with_the_differing_keys(
    fake_policy, caplog: pytest.LogCaptureFixture
) -> None:
    other = seed_library("other_problem.yaml")
    other.problem["MXBlockA"] = 16
    with caplog.at_level("WARNING", logger="GEKO"):
        assert seed_groups(load_fixture(), [0], [other]) == ({}, {})
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(
        "no seed library matches" in w and "MXBlockA" in w and "other_problem.yaml" in w
        for w in warnings
    )
    assert any("no size got a seed" in w for w in warnings)
