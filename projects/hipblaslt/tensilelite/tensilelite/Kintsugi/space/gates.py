# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Measure which state reads to report and which rules explain refusals.

The first measurement asks whether reads can be told apart per state copy (``apply_g4``).
If tagging identifies the returned copy and traced and plain derivations agree on every
kernel, the space may mark the values the returned copy read as ``consumed``. If the
returned copy's reads differ from the union of all copies on more than 1% of kernels, a
read hint must use the returned copy's reads. If tagging cannot identify the copy, the
generator needs explicit hooks.

The second asks whether the rule inventory explains refusals (``apply_g5``).
``measure_refusals`` checks the final refusal site (a ``reject()`` call or a ``raise``)
and the final message independently. Either match counts toward the coverage used by
``apply_g5``. If messages alone map under 95% of sampled refusals, or a launch coupling
is missed, the trace must record call sites; if call sites and messages together map
under 95%, events must be traced as they commit. Each ``apply_*`` turns a measurement
into the decision the design states.
"""

from __future__ import annotations

import ast
import contextlib
import io
from collections import Counter
from collections.abc import Iterable, Mapping
from copy import copy
from functools import cache
from pathlib import Path

from ..derivation_trace import trace_derivation
from .copies import derive_per_copy, plain_state
from .evidence import rules_for_message
from .rules import GENERATOR, rule_inventory

# The share of kernels above which a read hint must come from the returned copy.
G4_DIFFERS = 0.01
# The share of sampled refusals the inventory must explain.
G5_MAPPED = 0.95
G5_SAMPLE = 200
# The kernel quantities the launch couplings of the runtime graph start from. A missed
# one is a coupling no influence edge recovers.
KERNEL_QUANTITIES = ("MacroTile0", "MacroTile1", "DepthU")
# The ones a logic file stores, which a request can ask directly. MacroTile0/1 are derived.
STORED_QUANTITIES = ("DepthU",)
# A one-sided automatic prefetch pair that the generator retries after an LDS refusal,
# asked of the second kernel of the shipped gfx1250 BBS Equality file.
AUTO_PREFETCH_RETRY = {
    "MIWaveTile": [8, 4],
    "MIWaveGroup": [2, 2],
    "PrefetchGlobalRead": 2,
    "PrefetchGlobalReadA": -1,
    "PrefetchGlobalReadB": -1,
    "ClusterDim": [1, 1],
}


# Per-copy reads ----------------------------------------------------------------------


def measure_reads(kernels: Iterable[tuple[str, object, Mapping | None]]) -> dict:
    """Per-copy reads of each ``(label, solution, edit)``.

    The totals say how many were identified, equal and differing.
    """
    records = []
    for label, solution, edit in kernels:
        found = derive_per_copy(solution, edit)
        records.append(
            {
                "kernel": label,
                "valid": found.valid,
                "identified": found.identified,
                "equal": found.state == plain_state(solution, edit),
                "copies": found.copies,
                "returned": len(found.returned),
                "union": len(found.union),
                "only_discarded": sorted(found.union - found.returned),
                "differs": found.differs,
            }
        )
    differing = sum(record["differs"] for record in records)
    return {
        "kernels": len(records),
        "identified": sum(record["identified"] for record in records),
        "equal": sum(record["equal"] for record in records),
        "differing": differing,
        "differing_share": differing / len(records) if records else 0.0,
        "records": records,
    }


def apply_g4(measured: Mapping) -> dict:
    """Use ``measure_reads`` totals to choose the read policy for the sample."""
    identified = measured["identified"] == measured["kernels"]
    equal = measured["equal"] == measured["kernels"]
    return {
        "consumed_facet": identified and equal,
        "read_hint": "returned-copy" if measured["differing_share"] > G4_DIFFERS else "union",
        "generator_hooks": not identified,
    }


# Refusal explanations ----------------------------------------------------------------


def message_rules(reason: str, rules: list[dict]) -> list[str]:
    """Inventory entries whose message template matches a refusal's text."""
    return rules_for_message(reason, rules)


@cache
def _calls(module: str) -> tuple[tuple[int, int, int], ...]:
    """The start, end and column of every ``reject(...)`` call of one generator module."""
    from .rules import _is_reject

    path = GENERATOR / module
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return ()
    return tuple(
        (node.lineno, node.end_lineno or node.lineno, node.col_offset)
        for node in ast.walk(tree)
        if _is_reject(node)
    )


def site_rules(site: tuple[str, int], rules: list[dict]) -> list[str]:
    """The inventory entry of one refusal site ``(filename, line)``.

    For a ``reject()`` call the site is the line a frame of the call reported, which for
    a call spanning several lines can be any of them. The call is the innermost
    ``reject(...)`` whose source extent holds that line; its entry is the inventory's
    rule starting there. A line no reject call covers names the inventory's ``raise``
    starting at that line, the site of a refusal raised on purpose, or no rule.
    """
    filename, line = site
    if not filename or type(line) is not int:
        return []
    try:
        module = Path(filename).resolve().relative_to(GENERATOR).as_posix()
    except ValueError:
        return []
    holding = [call for call in _calls(module) if call[0] <= line <= call[1]]
    if not holding:
        # A refusal raised on purpose is recorded at the line of its ``raise``.
        return [
            rule["id"]
            for rule in rules
            if rule["kind"] == "raise" and rule["module"] == module and rule["line"] == line
        ]
    start, _, column = max(holding, key=lambda call: (call[0], -call[1]))
    return [
        rule["id"]
        for rule in rules
        if rule["kind"] == "reject"
        and rule["module"] == module
        and rule["line"] == start
        and rule.get("column", column) == column
    ]


def site_rule_ids(sites, rules: list[dict]) -> list[list[str]]:
    """The rules behind each reason of a refusal, as ``site_rules`` of each site in order."""
    return [site_rules(site, rules) for site in sites]


def _sites(incumbent, edits: Mapping) -> tuple[list[str], list[tuple]]:
    """Derive one request under a trace, as the oracle explains a refusal, with call sites.

    A request that a ``raise`` of the rule inventory refuses before the derivation starts
    is explained as the oracle explains it, by ``Type: message`` at the site of that raise.
    """
    from ...SolutionStructs.Solution import Solution
    from ..structure import constructed, state_changes
    from .rules import raised_by_rule

    probe = copy(incumbent.base)
    probe._name = None
    try:
        changes = state_changes(incumbent.base, edits)
        entry = {**incumbent.entry, **changes}
        probe._state = constructed(entry, incumbent.defaults, incumbent.base)
    except Exception as error:
        site = raised_by_rule(error)
        return ([f"{type(error).__name__}: {error}"], [site]) if site else ([], [])
    probe._state.pop("SolutionIndex", None)
    probe["AssignedProblemIndependentDerivedParameters"] = False
    probe["AssignedDerivedParameters"] = False
    trace = None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(Exception, SystemExit):
        # A derivation that stops with an error still recorded the rejections before it,
        # which is how the oracle explains such a refusal too.
        with trace_derivation(probe.getAttributes(), reads=False) as (state, trace):
            Solution.assignDerivedParameters(
                state, probe.splitGSU, False, False, probe.isaInfoMap, probe.assembler.rocm_version
            )
    if trace is None:
        return [], []
    return trace.terminal_reject_reasons, trace.terminal_reject_sites


def refusals(kernels: Iterable[tuple[str, dict, object]]) -> list[dict]:
    """Every refused default probe of each ``(label, catalog, incumbent)``, in probe order."""
    from .probe import default_probes, evaluate

    found = []
    for label, catalog, incumbent in kernels:
        for name, value in default_probes(catalog, incumbent):
            state, verdict, _ = evaluate(incumbent, {name: value})
            if state == "refused":
                found.append(
                    {
                        "kernel": label,
                        "incumbent": incumbent,
                        "request": {name: value},
                        "reasons": list(verdict["reject_reasons"]),
                    }
                )
    return found


def sample(items: list, size: int = G5_SAMPLE) -> list:
    """An evenly spaced, deterministic sample that keeps the order of ``items``."""
    if len(items) <= size:
        return list(items)
    return [items[index * len(items) // size] for index in range(size)]


def measure_refusals(found: list[dict], size: int = G5_SAMPLE) -> dict:
    """Map a sample of refusals to the rule inventory, by call site and by message."""
    rules = rule_inventory()
    records = []
    for refusal in sample(found, size):
        reasons, sites = _sites(refusal["incumbent"], refusal["request"])
        terminal = refusal["reasons"][-1]
        by_site = site_rules(sites[-1], rules) if sites else []
        by_message = message_rules(terminal, rules)
        records.append(
            {
                "kernel": refusal["kernel"],
                "request": refusal["request"],
                "reason": terminal,
                "reproduced": reasons == refusal["reasons"],
                "site": by_site,
                "message": by_message,
            }
        )
    count = len(records)
    by_site = sum(bool(record["site"]) for record in records)
    by_message = sum(bool(record["message"]) for record in records)
    either = sum(bool(record["site"] or record["message"]) for record in records)
    unexplained = Counter(
        record["reason"] for record in records if not (record["site"] or record["message"])
    )
    return {
        "refusals": len(found),
        "sampled": count,
        "reproduced": sum(record["reproduced"] for record in records),
        "by_site": by_site,
        "by_message": by_message,
        "mapped": either,
        "message_share": by_message / count if count else 0.0,
        "mapped_share": either / count if count else 0.0,
        "unexplained": unexplained.most_common(),
        "records": records,
    }


def coupling_probes(incumbent) -> list[tuple[str, object]]:
    """Requests that halve and double each stored kernel quantity of a launch coupling.

    The default star asks a quantity's neighbours (``DepthU`` 63 and 65, its automatic
    value, the largest), which the generator refuses or normalizes on every fixture. A
    coupling starts from the quantity changing by a power of two, so that is asked too.
    Derived quantities (``MacroTile0/1``) are not stored and are reached by edges only.
    """
    state = incumbent.base.getAttributes()
    found = []
    for name in STORED_QUANTITIES:
        if type(state.get(name)) is not int or state[name] < 2:
            continue
        found += [(name, state[name] // 2), (name, state[name] * 2)]
    return found


def influence(
    kernels: Iterable[tuple[str, dict, object]], *, couplings: bool = False
) -> tuple[set, set]:
    """Influence edges of the default stars, and the fields with an accepted move.

    Only a request the generator accepted is a move, with every other input held or
    with its companions released (the closure it re-derived is part of that move). A
    normalized request is not. The generator replaced the requested value, and its
    verdict certifies no change of the kernel, so it adds neither an edge nor a move.

    An edge ``(probed field, changed key)`` comes from one accepted probe's state
    differences. Those are a key the patch rewrites, a named quantity of the kernel that
    moves, or a companion the generator re-derived. ``couplings`` also asks
    ``coupling_probes``.
    """
    from .probe import default_probes, evaluate

    edges, accepted = set(), set()
    for _, catalog, incumbent in kernels:
        asked = default_probes(catalog, incumbent)
        if couplings:
            asked = [*asked, *coupling_probes(incumbent)]
        for name, value in asked:
            state, verdict, _ = evaluate(incumbent, {name: value})
            if state != "accepted" or not verdict.get("legal"):
                continue
            changed = (*verdict["changes"], *verdict["quantities"], *verdict["closure"])
            if not changed and not verdict.get("kernel_changed"):
                continue  # accepted, yet nothing of the kernel moved
            accepted.add(name)
            for key in changed:
                if key != name:
                    edges.add((name, key))
    return edges, accepted


def recovered(couplings: Iterable[str], edges: set, accepted: set) -> dict:
    """Whether influence edges reach each kernel quantity a coupling starts from.

    A quantity is reached by a certified edge into it from another field, or by being a
    field with an accepted move of its own. Nothing else counts.
    """
    targets = {key for _, key in edges}
    return {name: name in targets or name in accepted for name in couplings}


def apply_g5(measured: Mapping, couplings: Mapping[str, bool]) -> dict:
    """Decide what a trace must record, from the refusal mapping and the coupling check."""
    missed = sorted(name for name, found in couplings.items() if not found)
    template_only = measured["message_share"] >= G5_MAPPED
    return {
        "message_inventory_suffices": template_only and not missed,
        "reject_call_site": not template_only or bool(missed),
        "committed_event_tracing": measured["mapped_share"] < G5_MAPPED,
        "missed_couplings": missed,
    }


__all__ = [
    "AUTO_PREFETCH_RETRY",
    "KERNEL_QUANTITIES",
    "STORED_QUANTITIES",
    "apply_g4",
    "apply_g5",
    "coupling_probes",
    "influence",
    "measure_reads",
    "measure_refusals",
    "message_rules",
    "recovered",
    "refusals",
    "sample",
    "site_rule_ids",
    "site_rules",
]
