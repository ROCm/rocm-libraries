# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Selection rule and write-back of the chosen variant.

Selection rule, per (logic file, size): the GA winner is the baseline, measured
from its original solution. A variant replaces it only if
``baseline_us / variant_us >= RETIME_MIN_GAIN``, where each ``us`` is the median
over the interleaved timing rounds. Among qualifying variants the fastest wins;
exact ties go to the baseline, then to the earlier entry of ``RETIME_VARIANTS``.
Only variants that timed and validated are candidates. If the baseline itself is
unusable (no timing, crashed or failed validation) the fastest valid variant
wins without the gain test; if nothing is usable the GA winner is kept.

The margin is 2% because adaptive timing targets a 0.5% relative standard error,
the interleaved medians reduce run-to-run drift, and the maximum over up to nine
competitors inflates the apparent gain by roughly one noise sigma. It sits below
the 3% ``up_thr`` that ``analyze`` applies later against the shipped library. The
shipped kernel is never re-timed here: the pass only raises the tuned side of
that comparison.
"""

from __future__ import annotations

import copy
from typing import Sequence

from geko.library import Library
from geko.optim.retime.timing import TIMED, Measurement

# Adaptive timing targets 0.5% relative error and the max over up to 9 competitors inflates
# the apparent gain by about one sigma, so the margin sits below geko's 3% up_thr.
RETIME_MIN_GAIN = 1.02


def baseline(measurements: Sequence[Measurement]) -> Measurement:
    """The measurement of the GA winner."""
    return next(m for m in measurements if m.variant.baseline)


def choose_variant(measurements: Sequence[Measurement], min_gain: float) -> tuple[Measurement, str]:
    """Apply the selection rule described in the module docstring.

    Returns:
        The chosen measurement and one of "kept", "switched", "switched_baseline_unusable",
        "kept_nothing_usable".
    """
    base = baseline(measurements)
    usable = [
        (m.us, position, m) for position, m in enumerate(measurements) if m.status == TIMED and m.us
    ]
    if base.status != TIMED or not base.us:
        if not usable:
            return base, "kept_nothing_usable"
        return min(usable, key=lambda item: item[:2])[2], "switched_baseline_unusable"

    qualifying = [
        item
        for item in usable
        if not item[2].variant.baseline and item[0] < base.us and base.us / item[0] >= min_gain
    ]
    if not qualifying:
        return base, "kept"
    return min(qualifying, key=lambda item: item[:2])[2], "switched"


def drop_default_valued(state: dict, original: dict, default_solution: dict) -> dict:
    """Drop keys the winner omitted whose value equals the library default, the way TensileLite writes logic."""
    return {
        key: value
        for key, value in state.items()
        if key in original or key not in default_solution or default_solution[key] != value
    }


def _written_solution(chosen: Measurement, original: dict, default_solution: dict) -> dict:
    state = drop_default_valued(copy.deepcopy(chosen.variant.state), original, default_solution)
    # The bench prints TensileLite's authoritative names; never keep the old strategy's.
    if chosen.solution_name:
        state["SolutionNameMin"] = chosen.solution_name
    if chosen.kernel_name:
        state["KernelNameMin"] = chosen.kernel_name
    return state


def apply_choice(
    lib: Library,
    size_position: int,
    chosen: Measurement,
    baseline_solution_index: int,
    appended: dict[tuple, int] | None = None,
) -> bool:
    """Point a size at the chosen variant, appending its solution once per winner and pair.

    Args:
        lib: Library to edit in place.
        size_position: Position of the size in ``lib.sizes``.
        chosen: The chosen measurement.
        baseline_solution_index: SolutionIndex of the GA winner.
        appended: Variants already appended, keyed by (winner index, strategy, xcc); share it across
            the sizes of one library.

    Returns:
        Whether the library changed.
    """
    if chosen.variant.baseline:
        return False
    appended = {} if appended is None else appended
    key = (baseline_solution_index, chosen.variant.strategy, chosen.variant.xcc)
    if key not in appended:
        original = next(s for s in lib.solutions if s["SolutionIndex"] == baseline_solution_index)
        state = _written_solution(chosen, original, lib.default_solution or {})
        state["SolutionIndex"] = len(lib.solutions)
        lib.solutions.append(state)
        appended[key] = state["SolutionIndex"]
    size = lib.sizes[size_position]
    size[1][0] = appended[key]
    size[1][1] = chosen.gflops
    return True
