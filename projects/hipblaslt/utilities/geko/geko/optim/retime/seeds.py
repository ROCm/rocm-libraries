# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Seed candidates: the shipped solutions of the sizes of a plain problem, converted to PlainLaunch."""

from __future__ import annotations

import logging
from typing import Sequence

from geko.library import Library
from geko.optim.retime.variants import (
    Variant,
    is_retimable,
    make_seed_variants,
    seed_state,
    winner_index,
)

logger = logging.getLogger("GEKO")

# What differs between a shipped bias library and its plain twin; a seed library matches the tuned problem otherwise.
EPILOGUE_PROBLEM_KEYS = frozenset(
    {
        "Activation",
        "ActivationType",
        "BiasDataTypeList",
        "UseBias",
        "UseScaleAB",
        "UseScaleAlphaVec",
    }
)

_ABSENT = object()


def _plain_twin(problem: dict) -> dict:
    return {key: value for key, value in problem.items() if key not in EPILOGUE_PROBLEM_KEYS}


def _shipped_seeds(seed_lib: Library) -> dict[tuple[int, ...], dict]:
    """The converted retimable solution of every size of a seed library, by the (M, N, batch, K) dims."""
    by_index = {int(s["SolutionIndex"]): s for s in seed_lib.solutions}
    seeds = {}
    for size in seed_lib.sizes:
        solution = by_index.get(winner_index(size))
        if solution is None:
            continue
        state = seed_state(solution, seed_lib.default_solution or {})
        if is_retimable(state):
            seeds[tuple(size[0][:4])] = state
    return seeds


def seed_groups(
    lib: Library, positions: Sequence[int], seed_libs: Sequence[Library]
) -> tuple[dict[str, list[Variant]], dict[int, list[str]]]:
    """Variant groups of the shipped solutions of the sizes at ``positions``, and the groups of each position.

    A group is keyed by seed library name and SolutionIndex and shared by the sizes that use that solution.

    Raises:
        ValueError: If the tuned problem has a bias, as seeds are plain-launch candidates.
    """
    if not seed_libs:
        return {}, {}
    if lib.problem.get("UseBias"):
        raise ValueError(f"seed logic only applies to plain problems, but '{lib.name}' has a bias")
    twins = [s for s in seed_libs if _plain_twin(s.problem) == _plain_twin(lib.problem)]
    if not twins:
        theirs, ours = _plain_twin(seed_libs[0].problem), _plain_twin(lib.problem)
        differing = sorted(
            k for k in theirs.keys() | ours.keys() if theirs.get(k, _ABSENT) != ours.get(k, _ABSENT)
        )
        logger.warning(
            f"retime '{lib.name}': no seed library matches the tuned problem; "
            f"keys differing from '{seed_libs[0].name}': {', '.join(differing)}"
        )
    shipped = [(seed_lib, _shipped_seeds(seed_lib)) for seed_lib in twins]
    groups: dict[str, list[Variant]] = {}
    by_position: dict[int, list[str]] = {}
    for position in positions:
        dims = tuple(lib.sizes[position][0][:4])
        for seed_lib, seeds in shipped:
            if dims not in seeds:
                continue
            group = f"{seed_lib.name}:{seeds[dims]['SolutionIndex']}"
            if group not in groups:
                groups[group] = make_seed_variants(
                    seeds[dims], group, seed_lib.default_solution or {}
                )
            by_position.setdefault(position, []).append(group)
        if position not in by_position:
            logger.info(f"retime '{lib.name}': no seed for {'x'.join(str(d) for d in dims)}")
    if not by_position:
        logger.warning(f"retime '{lib.name}': seed logic was given but no size got a seed")
    return groups, by_position
