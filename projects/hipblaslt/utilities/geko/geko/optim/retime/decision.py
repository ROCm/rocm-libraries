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
parameter (and PlainLaunch, which needs it) off, which the rule above never picks. Every
variant of such a winner is also timed on a gate launch: the bias launch the GA tuned for
if the problem has a bias, a beta 1 launch for a plain problem (no bias, scale vector,
scale A/B or activation), and none otherwise (the plain launch alone decides). The
direct-store choice is kept only if it is ``RETIME_MIN_GAIN`` faster than the sibling
on the plain launch and at most ``RETIME_BIAS_MAX_LOSS`` slower on the gate launch (a
missing gate timing counts as slower); otherwise the sibling wins. An unusable sibling
keeps the direct-store choice, and an unusable choice gives the sibling.

A winner with PlainLaunch also gets a sibling at its own pair with PlainLaunch off
(DirectStoreEpilogue on), and its other variants keep PlainLaunch. After the direct-store
decision, a final choice with PlainLaunch keeps it only if it is not slower than that
sibling on the plain launch and at most ``RETIME_BIAS_MAX_LOSS`` slower on the beta 1
launch; otherwise the sibling wins. An unusable sibling keeps the choice and an unusable
choice gives the sibling.

With seeds (see ``seeds``) every size of a plain problem also gets seed candidates: the
shipped solution of the same size, converted to DirectStoreEpilogue and PlainLaunch, in its
own variant group. Seeds compete with the GA winner's variants under the rule above, the GA
winner stays the baseline, and the sibling decisions use the siblings of the chosen
candidate's own group.

For a plain problem with timed seeds, the final choice must not exceed the final choice of
the best seed's group (the fastest usable non-sibling seed on the plain launch, after the
same sibling decisions, else the fastest usable seed sibling as is) by more than
``RETIME_SEED_BETA_MAX_LOSS`` on the beta 1 launch, else the seed's is written. The
hipBLASLt heuristic does not know beta, so a beta 1 launch runs the plain kernel too. A
seed without a beta 1 timing leaves the choice unchanged and a choice without one counts as
slower. Seeds themselves are not guarded.

A winner with DirectToVgprA keeps it in every variant: the variants are copies of the winner that only
change the strategy and XCC, and TensileLite decides whether each is accepted.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

from geko.library import Library
from geko.optim.retime.timing import GATE_BETA, GATE_FIELDS, TIMED, Measurement

# Adaptive timing targets 0.5% relative error and the max over up to 9 competitors inflates
# the apparent gain by about one sigma, so the margin sits below geko's 3% up_thr.
RETIME_MIN_GAIN = 1.02
# About twice the 0.5% adaptive-timing error, so noise alone does not drop a direct-store winner.
# It is the margin for every gate launch, bias and beta.
RETIME_BIAS_MAX_LOSS = 1.01
# The seed is itself faster than the shipped kernel at beta 1, so 2% (as RETIME_MIN_GAIN) still keeps a winner
# that beats the shipped kernel; analyze checks the shipped kernel itself at 1%.
RETIME_SEED_BETA_MAX_LOSS = 1.02


def baseline(measurements: Sequence[Measurement]) -> Measurement:
    """The measurement of the GA winner."""
    return next(m for m in measurements if m.variant.baseline)


def is_usable(measurement: Measurement) -> bool:
    """Whether the variant timed and validated."""
    return measurement.status == TIMED and bool(measurement.us)


def choose_variant(measurements: Sequence[Measurement], min_gain: float) -> tuple[Measurement, str]:
    """Apply the selection rule of the module docstring; the siblings are never chosen.

    Returns:
        The chosen measurement and one of "kept", "switched", "switched_baseline_unusable",
        "kept_nothing_usable".
    """
    measurements = [m for m in measurements if not m.variant.is_sibling]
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


def _gate_within_loss(
    chosen: Measurement, sibling: Measurement, max_loss: float, gate: str
) -> bool:
    chosen_us, sibling_us = (getattr(m, GATE_FIELDS[gate]) for m in (chosen, sibling))
    if chosen_us is None or sibling_us is None:
        return False
    return chosen_us <= sibling_us * max_loss


def _group_sibling(
    measurements: Sequence[Measurement], chosen: Measurement, plain_launch: bool
) -> Measurement | None:
    """The sibling of the requested kind in the group of the chosen variant."""
    return next(
        (
            m
            for m in measurements
            if m.variant.group == chosen.variant.group
            and (m.variant.plain_launch_sibling if plain_launch else m.variant.sibling)
        ),
        None,
    )


def choose_direct_store(
    measurements: Sequence[Measurement],
    chosen: Measurement,
    min_gain: float,
    max_loss: float,
    gate: str | None,
) -> tuple[Measurement, str]:
    """Decide between the direct-store choice and the sibling of its group, as described in the module docstring.

    Args:
        measurements: All measurements of the size, siblings included.
        chosen: The choice of ``choose_variant``.
        min_gain: Plain-launch gain the choice needs over the sibling.
        max_loss: Gate-launch slowdown the choice may have over the sibling.
        gate: The launch that gates the choice besides the plain one, "bias" or "beta"; None if
            only the plain launch decides.

    Returns:
        The final measurement and one of "" (no sibling), "kept", "sibling_unusable",
        "direct_store_unusable", "plain_gain_below_min", "bias_slower" or "beta_slower".
    """
    sibling = _group_sibling(measurements, chosen, plain_launch=False)
    if sibling is None:
        return chosen, ""
    if not is_usable(sibling):
        return chosen, "sibling_unusable"
    if not is_usable(chosen):
        return sibling, "direct_store_unusable"
    if sibling.us / chosen.us < min_gain:
        return sibling, "plain_gain_below_min"
    if gate is not None and not _gate_within_loss(chosen, sibling, max_loss, gate):
        return sibling, f"{gate}_slower"
    return chosen, "kept"


def choose_plain_launch(
    measurements: Sequence[Measurement], chosen: Measurement, max_loss: float
) -> tuple[Measurement, str]:
    """Decide between a PlainLaunch choice and the PlainLaunch-off sibling of its group.

    PlainLaunch is kept if it is not slower than the sibling on the plain launch and at most
    ``max_loss`` slower on the beta 1 launch.

    Returns:
        The final measurement and one of "" (no sibling), "kept", "sibling_unusable",
        "plain_launch_unusable", "plain_launch_slower" or "beta_slower".
    """
    sibling = _group_sibling(measurements, chosen, plain_launch=True)
    if sibling is None or not (chosen.variant.state or {}).get("PlainLaunch"):
        return chosen, ""
    if not is_usable(sibling):
        return chosen, "sibling_unusable"
    if not is_usable(chosen):
        return sibling, "plain_launch_unusable"
    if chosen.us > sibling.us:
        return sibling, "plain_launch_slower"
    if not _gate_within_loss(chosen, sibling, max_loss, GATE_BETA):
        return sibling, "beta_slower"
    return chosen, "kept"


def choose_seed_beta(
    final: Measurement, seed: Measurement | None, max_loss: float
) -> tuple[Measurement, str]:
    """Decide between the final choice and the final choice of the best seed's group on the beta 1 launch.

    Returns:
        The final measurement and one of "" (nothing to guard: no seed, or the choice is a seed),
        "seed_unusable" (the seed has no beta 1 timing), "kept" or "seed_beta_faster".
    """
    if seed is None or final.variant.seed:
        return final, ""
    if seed.us_beta is None:
        return final, "seed_unusable"
    if final.us_beta is not None and final.us_beta <= seed.us_beta * max_loss:
        return final, "kept"
    return seed, "seed_beta_faster"


@dataclass
class Decisions:
    """The outcomes of the decisions of one size; empty strings mean the decision did not apply."""

    main: str
    bias: str = ""
    beta: str = ""
    plain_launch: str = ""
    seed_beta: str = ""


def _apply_siblings(
    measurements: Sequence[Measurement], chosen: Measurement, min_gain: float, gate: str | None
) -> tuple[Measurement, str, str]:
    """The direct-store decision, then, if it kept the choice, the PlainLaunch decision.

    Returns:
        The final measurement, the direct-store outcome and the PlainLaunch outcome ("" if it was
        not reached).
    """
    final, gate_decision = choose_direct_store(
        measurements, chosen, min_gain, RETIME_BIAS_MAX_LOSS, gate
    )
    if final is not chosen:
        return final, gate_decision, ""
    final, plain_launch_decision = choose_plain_launch(measurements, chosen, RETIME_BIAS_MAX_LOSS)
    return final, gate_decision, plain_launch_decision


def _best_seed(measurements: Sequence[Measurement], siblings: bool = False) -> Measurement | None:
    """The fastest usable seed measurement, the earlier one on ties; only the siblings if ``siblings`` is set."""
    seeds = [
        (m.us, position, m)
        for position, m in enumerate(measurements)
        if m.variant.seed and m.variant.is_sibling == siblings and is_usable(m)
    ]
    return min(seeds, key=lambda item: item[:2])[2] if seeds else None


def _final_seed(
    measurements: Sequence[Measurement], min_gain: float, gate: str | None
) -> Measurement | None:
    """The final choice of the best seed's group after its own sibling decisions, None if no seed timed.

    Without a usable non-sibling seed (TensileLite can reject DirectStoreEpilogue on the shipped
    kernel) the fastest usable seed sibling stands in as is, as the sibling decisions would compare
    it with itself.
    """
    seed = _best_seed(measurements)
    if seed is None:
        return _best_seed(measurements, siblings=True)
    return _apply_siblings(measurements, seed, min_gain, gate)[0]


def decide(
    measurements: Sequence[Measurement], min_gain: float, gate: str | None
) -> tuple[Measurement, Decisions]:
    """Choose the variant, then the direct-store, PlainLaunch and, for a plain problem, seed beta decisions."""
    chosen, main = choose_variant(measurements, min_gain)
    final, gate_decision, plain_launch_decision = _apply_siblings(
        measurements, chosen, min_gain, gate
    )
    decisions = Decisions(main, plain_launch=plain_launch_decision)
    # Without a gate the outcome keeps its historical column.
    if gate == GATE_BETA:
        decisions.beta = gate_decision
    else:
        decisions.bias = gate_decision
    if final is not chosen:
        decisions.main = (
            "switched_plain_launch_off" if plain_launch_decision else "switched_direct_store_off"
        )
    if gate != GATE_BETA:
        return final, decisions
    guarded, decisions.seed_beta = choose_seed_beta(
        final, _final_seed(measurements, min_gain, gate), RETIME_SEED_BETA_MAX_LOSS
    )
    if guarded is not final:
        decisions.main = "switched_seed_beta"
    return guarded, decisions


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
    """Point a size at the chosen variant, appending its solution once per winner, group and pair.

    Args:
        lib: Library to edit in place.
        size_position: Position of the size in ``lib.sizes``.
        chosen: The chosen measurement.
        baseline_solution_index: SolutionIndex of the GA winner.
        appended: Variants already appended, keyed by (winner index, group, strategy, xcc, sibling
            kinds); share it across the sizes of one library.

    Returns:
        Whether the library changed.
    """
    if chosen.variant.baseline:
        return False
    appended = {} if appended is None else appended
    variant = chosen.variant
    key = (
        baseline_solution_index,
        variant.group,
        variant.strategy,
        variant.xcc,
        variant.sibling,
        variant.plain_launch_sibling,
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
