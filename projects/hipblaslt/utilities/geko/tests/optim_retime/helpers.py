# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared fixture data and helpers for the re-timing tests."""

from __future__ import annotations

from pathlib import Path

import geko.library as library
from geko.optim.retime.timing import Measurement
from geko.optim.retime.variants import Variant, seed_state

FIXTURE = Path(__file__).parents[1] / "test_data" / "retime_subtile_winner_1001.yaml"
DEFAULT_PAIR = ("DataParallel", 1)
BIAS_PROBLEM = {"UseBias": 1, "UseScaleAlphaVec": 1}
# The problem keys that tell the shipped bias library from its plain twin.
SEED_EPILOGUE = {
    "UseBias": 1,
    "UseScaleAlphaVec": 1,
    "UseScaleAB": "Scalar",
    "Activation": True,
    "ActivationType": "all",
    "BiasDataTypeList": [7],
}
# Seed groups are keyed by library name and SolutionIndex.
SEED_GROUP = "seed_lib.yaml:0"
# Group of the seed variants in the candidate-competition fixtures.
SEED = "seed:0"


def load_fixture() -> library.Library:
    """The real GA output the tests start from: one generated subtile winner for one size."""
    return library.load_library(FIXTURE)


def read_key(solution: dict, lib: library.Library, key: str):
    """A solution value, falling back to the library default the way TensileLite writes logic."""
    return solution.get(key, lib.default_solution[key])


def seed_library(name: str = "seed_lib.yaml", **solution_changes) -> library.Library:
    """The shipped bias twin of the fixture library."""
    lib = load_fixture()
    lib.name = name
    lib.problem.update(SEED_EPILOGUE)
    lib.solutions[0].update(solution_changes)
    return lib


def seed_state_of(lib: library.Library) -> dict:
    """The first solution of the library converted to a seed."""
    return seed_state(lib.solutions[0], lib.default_solution)


def candidate(
    pair: tuple,
    us: float,
    us_beta: float = 100.0,
    group: str = "",
    kind: str = "",
    seed: bool = False,
) -> Measurement:
    """A measurement of a variant; ``kind`` is "baseline", "sibling" or "plain_launch_sibling"."""
    variant = Variant(
        *pair,
        state={"PlainLaunch": kind not in ("sibling", "plain_launch_sibling")},
        baseline=kind == "baseline",
        sibling=kind == "sibling",
        plain_launch_sibling=kind == "plain_launch_sibling",
        seed=seed,
        group=group,
    )
    return Measurement(variant, "timed", us=us, us_beta=us_beta)


def competition(
    seed_us: float = 90.0,
    dse_off_us: float = 100.0,
    plain_off_us: float = 95.0,
    plain_off_beta: float = 100.0,
    other_seed_us: float = 98.0,
) -> list[Measurement]:
    """A GA group with a very fast direct-store sibling, and a seed group, where the seed DP/4 is the fastest."""
    return [
        candidate(DEFAULT_PAIR, 100.0, kind="baseline"),
        candidate(("DataParallel", 2), 99.0),
        candidate(("DataParallel", 8), 50.0, kind="sibling"),
        candidate(("DataParallel", 4), seed_us, group=SEED, seed=True),
        candidate(("DataParallel", 2), other_seed_us, group=SEED, seed=True),
        candidate(DEFAULT_PAIR, dse_off_us, group=SEED, kind="sibling", seed=True),
        candidate(
            DEFAULT_PAIR,
            plain_off_us,
            plain_off_beta,
            group=SEED,
            kind="plain_launch_sibling",
            seed=True,
        ),
    ]


def beta_competition(
    ga_beta: float, seed_beta: float | None = 100.0, with_seed: bool = True
) -> list[Measurement]:
    """The GA variant DP/2 wins the plain launch over the baseline and the seed DP/4 by more than the gain."""
    measurements = [
        candidate(DEFAULT_PAIR, 100.0, kind="baseline"),
        candidate(("DataParallel", 2), 90.0, us_beta=ga_beta),
    ]
    if with_seed:
        measurements.append(
            candidate(("DataParallel", 4), 95.0, us_beta=seed_beta, group=SEED, seed=True)
        )
        measurements[-1].us_beta = seed_beta
    return measurements
