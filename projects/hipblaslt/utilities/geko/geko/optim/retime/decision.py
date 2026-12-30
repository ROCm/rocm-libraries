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

A DirectStoreEpilogue winner also has a sibling variant at its own pair with the
parameter off, which the rule above never picks. If the problem has a bias, every
variant of such a winner is also timed on the bias launch the GA tuned for. The
direct-store choice is kept only if it is ``RETIME_MIN_GAIN`` faster than the sibling
on the plain launch and at most ``RETIME_BIAS_MAX_LOSS`` slower on the bias launch (a
missing bias timing counts as slower); otherwise the sibling wins. An unusable sibling
keeps the direct-store choice, and an unusable choice gives the sibling.

A winner with DirectToVgprA keeps it in every variant: the variants are copies of the winner that only
change the strategy and XCC, and TensileLite decides whether each is accepted.
"""

from __future__ import annotations

import copy
from typing import Sequence

from geko.library import Library
from geko.optim.retime.timing import TIMED, Measurement

# Adaptive timing targets 0.5% relative error and the max over up to 9 competitors inflates
# the apparent gain by about one sigma, so the margin sits below geko's 3% up_thr.
RETIME_MIN_GAIN = 1.02
# About twice the 0.5% adaptive-timing error, so noise alone does not drop a direct-store winner.
RETIME_BIAS_MAX_LOSS = 1.01


def baseline(measurements: Sequence[Measurement]) -> Measurement:
    """The measurement of the GA winner."""
    return next(m for m in measurements if m.variant.baseline)


def is_usable(measurement: Measurement) -> bool:
    """Whether the variant timed and validated."""
    return measurement.status == TIMED and bool(measurement.us)


def choose_variant(measurements: Sequence[Measurement], min_gain: float) -> tuple[Measurement, str]:
    """Apply the selection rule of the module docstring; the direct-store sibling is never chosen.

    Returns:
        The chosen measurement and one of "kept", "switched", "switched_baseline_unusable",
        "kept_nothing_usable".
    """
    measurements = [m for m in measurements if not m.variant.sibling]
    base = baseline(measurements)
    usable = [(m.us, position, m) for position, m in enumerate(measurements) if is_usable(m)]
    if not is_usable(base):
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


def _bias_within_loss(chosen: Measurement, sibling: Measurement, max_loss: float) -> bool:
    if chosen.us_bias is None or sibling.us_bias is None:
        return False
    return chosen.us_bias <= sibling.us_bias * max_loss


def choose_direct_store(
    measurements: Sequence[Measurement],
    chosen: Measurement,
    min_gain: float,
    max_loss: float,
    bias: bool,
) -> tuple[Measurement, str]:
    """Decide between the direct-store choice and its sibling, as described in the module docstring.

    Args:
        measurements: All measurements of the size, sibling included.
        chosen: The choice of ``choose_variant``.
        min_gain: Plain-launch gain the choice needs over the sibling.
        max_loss: Bias-launch slowdown the choice may have over the sibling.
        bias: Whether the bias launch was timed.

    Returns:
        The final measurement and one of "" (no sibling), "kept", "sibling_unusable",
        "direct_store_unusable", "plain_gain_below_min", "bias_slower".
    """
    sibling = next((m for m in measurements if m.variant.sibling), None)
    if sibling is None:
        return chosen, ""
    if not is_usable(sibling):
        return chosen, "sibling_unusable"
    if not is_usable(chosen):
        return sibling, "direct_store_unusable"
    if sibling.us / chosen.us < min_gain:
        return sibling, "plain_gain_below_min"
    if bias and not _bias_within_loss(chosen, sibling, max_loss):
        return sibling, "bias_slower"
    return chosen, "kept"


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
        appended: Variants already appended, keyed by (winner index, strategy, xcc, sibling); share
            it across the sizes of one library.

    Returns:
        Whether the library changed.
    """
    if chosen.variant.baseline:
        return False
    appended = {} if appended is None else appended
    key = (
        baseline_solution_index,
        chosen.variant.strategy,
        chosen.variant.xcc,
        chosen.variant.sibling,
    )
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
