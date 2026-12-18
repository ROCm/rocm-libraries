# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What a ``tests/conv_check.py`` run proved: outcomes per test from the run
records, skips grouped by lane and reason, the run summary and the
attestation block a pull request carries.

A skip is information. Each one is classed by the lane its reason declares
(``rocke.tests.lanes``): ``runner-hardware`` (another arch, more GPUs),
``build-variant`` (a build or a tool this machine lacks) and ``ticket``
(scheduled work) are expected on a developer machine; a reason that declares
no lane is expected only when it names another arch than the local ones, or
matches one of the scope's ``expected_skips``. Every other skip is
unexpected, and fails the run unless the caller relaxes that.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from rocke.core.arch.target import known_arches
from rocke.tests.lanes import lanes_waited_for
from rocke.tests.run_records import FAILED_OUTCOMES, RunRecord

__all__ = [
    "FAILED_STATES",
    "Outcome",
    "SkipClass",
    "attestation",
    "classify_skip",
    "entry_counts",
    "file_flags",
    "outcomes",
    "skip_groups",
]

# States of a selected test that fail the run: its body failed, its setup or
# teardown raised, its process ended before it did, or it got no result.
FAILED_STATES = frozenset({*FAILED_OUTCOMES, "unfinished", "no result"})
_ARCH = re.compile(r"\bgfx[0-9a-f]+\b")
# Most of a reason that varies per case (shapes, values); grouping drops it.
_VARYING = re.compile(r"\d+")


@dataclass(frozen=True)
class Outcome:
    """How one selected test ended in this run."""

    state: (
        str  # passed, failed, error, xfailed, xpassed, skipped, unfinished, no result
    )
    reason: str = ""


def outcomes(
    records: Iterable[RunRecord], to_node_id, selected: Iterable[str]
) -> dict[str, Outcome]:
    """Each selected node id's outcome, from the run records. ``to_node_id``
    maps a record's ``(file, node)`` to the node id the selection uses. A
    failure or error in any phase wins over a pass; a selected test with no
    record has ``no result``; a file that failed to collect gives each of its
    selected tests an ``error``."""
    found: dict[str, Outcome] = {}
    broken_files: set[str] = set()
    for record in records:
        if record.event == "collect_error":
            broken_files.add(to_node_id(record.file, ""))
            continue
        if record.event not in ("ran", "skipped", "unfinished"):
            continue
        node_id = to_node_id(record.file, record.node)
        if record.event == "ran":
            state = record.reason
        elif record.event == "skipped":
            state = "skipped"
        else:
            state = "unfinished"
        previous = found.get(node_id)
        if previous is None or _rank(state) > _rank(previous.state):
            found[node_id] = Outcome(state, record.reason if state == "skipped" else "")
    result = {}
    for node_id in selected:
        outcome = found.get(node_id)
        if outcome is None:
            file = node_id.split("::", 1)[0]
            outcome = (
                Outcome("error", "its file failed to collect")
                if file in broken_files
                else Outcome("no result", "no record of the test in its process")
            )
        result[node_id] = outcome
    return result


def _rank(state: str) -> int:
    order = ("passed", "xfailed", "xpassed", "skipped", "unfinished", "failed", "error")
    return order.index(state) if state in order else len(order)


@dataclass(frozen=True)
class SkipClass:
    """How a skip reason is classed: its group (the lanes it declares, else
    ``another arch``, a scope pattern's name or ``no lane``) and whether it is
    expected on this machine."""

    group: str
    expected: bool


def classify_skip(
    reason: str,
    local_arches: Iterable[str],
    expected_patterns: Sequence[tuple[re.Pattern[str], str]] = (),
) -> SkipClass:
    """Class one skip reason (see the module docstring)."""
    try:
        lanes = lanes_waited_for(reason)
    except ValueError:
        lanes = ()
    if lanes:
        return SkipClass(", ".join(lane.name for lane in lanes), True)
    for pattern, why in expected_patterns:
        if pattern.search(reason):
            return SkipClass(why, True)
    named = set(_ARCH.findall(reason)) & set(known_arches())
    if named - set(local_arches):
        return SkipClass("another arch", True)
    return SkipClass("no lane", False)


def skip_groups(
    results: Mapping[str, Outcome],
    local_arches: Iterable[str],
    expected_patterns: Sequence[tuple[re.Pattern[str], str]] = (),
) -> list[dict]:
    """The skips of a run grouped by class and reason (numbers folded), most
    frequent first: ``group``, ``expected``, ``reason`` (one example),
    ``count`` and up to three example node ids."""
    local_arches = tuple(local_arches)
    groups: dict[tuple, dict] = {}
    for node_id, outcome in sorted(results.items()):
        if outcome.state != "skipped":
            continue
        kind = classify_skip(outcome.reason, local_arches, expected_patterns)
        key = (kind.group, kind.expected, _VARYING.sub("N", outcome.reason))
        group = groups.setdefault(
            key,
            {
                "group": kind.group,
                "expected": kind.expected,
                "reason": outcome.reason,
                "count": 0,
                "examples": [],
            },
        )
        group["count"] += 1
        if len(group["examples"]) < 3:
            group["examples"].append(node_id)
    return sorted(groups.values(), key=lambda g: (g["expected"], -g["count"]))


def entry_counts(
    results: Mapping[str, Outcome], entry_of: Mapping[str, str]
) -> dict[str, Counter]:
    """Per entry name, how many of its tests ended in each state."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for node_id, outcome in results.items():
        counts[entry_of.get(node_id, "?")][outcome.state] += 1
    return dict(counts)


def file_flags(
    results: Mapping[str, Outcome],
    files: Iterable[str],
    local_arches: Iterable[str] = (),
    expected_patterns: Sequence[tuple[re.Pattern[str], str]] = (),
) -> dict[str, list[str]]:
    """The files of the selection that proved nothing: ``no tests`` (none of
    its tests is selected), ``all skipped`` (every selected test of it
    skipped) and ``needs another arch`` (every one skipped for the GPU it
    needs: runner hardware or another arch, which another machine proves)."""
    local_arches = tuple(local_arches)
    by_file: dict[str, list[Outcome]] = defaultdict(list)
    for node_id, outcome in results.items():
        by_file[node_id.split("::", 1)[0]].append(outcome)
    flags: dict[str, list[str]] = {
        "no tests": [],
        "all skipped": [],
        "needs another arch": [],
    }
    for file in sorted(set(files)):
        found = by_file.get(file, [])
        if not found:
            flags["no tests"].append(file)
        elif all(outcome.state == "skipped" for outcome in found):
            groups = {
                classify_skip(o.reason, local_arches, expected_patterns).group
                for o in found
            }
            hardware = groups <= {"runner-hardware", "another arch"}
            flags["needs another arch" if hardware else "all skipped"].append(file)
    return flags


def _count_line(totals: Mapping[str, int]) -> str:
    parts = [
        f"{totals.get(name, 0)} {name}"
        for name in ("passed", "failed", "error", "skipped", "deselected")
        if totals.get(name, 0) or name in ("passed", "failed", "skipped")
    ]
    extra = sum(
        count
        for name, count in totals.items()
        if name not in ("passed", "failed", "error", "skipped", "deselected")
    )
    if extra:
        parts.append(
            f"{extra} other ({', '.join(sorted(k for k in totals if k not in ('passed', 'failed', 'error', 'skipped', 'deselected')))})"
        )
    return ", ".join(parts)


def attestation(summary: Mapping) -> str:
    """The markdown block a pull request carries for one run (no kernel
    timings: test counts, failures and what the machine did not prove)."""
    platform = summary["platform"]
    devices = ", ".join(
        f"{arch} x{count}" for arch, count in sorted(platform["gpus"].items())
    )
    lines = [
        f"#### conv_check `{summary['size']}`: {summary['verdict']}",
        "",
        f"- commit: `{summary['commit']}`"
        + (" (uncommitted changes)" if summary["dirty"] else "")
        + f" on `{summary['branch']}`",
        f"- platform: {devices or 'no GPU'}; host {platform['host']}",
        f"- selection: {summary['selection']}",
        f"- tests: {_count_line(summary['totals'])}"
        + f"; wall {summary['durations']['wall_s']:.0f} s",
    ]
    failures = summary["failures"]
    if failures:
        lines.append(f"- failures ({len(failures)}):")
        lines += [
            f"  - `{failure['node_id']}` ({failure['state']})"
            for failure in failures[:20]
        ]
        if len(failures) > 20:
            lines.append(f"  - ... {len(failures) - 20} more in summary.json")
    unexpected = [g for g in summary["skip_groups"] if not g["expected"]]
    if unexpected:
        lines.append(f"- unexpected skips ({sum(g['count'] for g in unexpected)}):")
        lines += [f"  - {g['count']} x {g['reason'][:120]}" for g in unexpected[:10]]
    if summary.get("forecast"):
        lines.append(f"- CI forecast: {summary['forecast']}")
    lines.append("- not proven on this machine:")
    lines += [f"  - {item}" for item in summary["not_proven"]] or ["  - nothing"]
    return "\n".join(lines)
