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
matches one of the scope's ``expected_skips``. A test the quarantine registry
holds out (``rocke.tests.pending_lanes.QUARANTINE_SKIP_PREFIX``) is classed
``quarantined``: a record with an issue and an expiry already tracks it, so it
is listed, not failed. Every other skip is unexpected, and fails the run
unless the caller relaxes that.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from rocke.core.arch.target import known_arches
from rocke.tests.lanes import lanes_waited_for
from rocke.tests.pending_lanes import QUARANTINE_SKIP_PREFIX
from rocke.tests.run_records import FAILED_OUTCOMES, RunRecord

__all__ = [
    "FAILED_STATES",
    "Outcome",
    "SkipClass",
    "attestation",
    "classify_skip",
    "compiler_note",
    "entry_counts",
    "file_flags",
    "health_findings",
    "outcomes",
    "skip_groups",
]

# States of a selected test that fail the run: its body failed, its setup or
# teardown raised, its process ended before it did, or it got no result.
FAILED_STATES = frozenset({*FAILED_OUTCOMES, "unfinished", "no result"})
_ARCH = re.compile(r"\bgfx[0-9a-f]+\b")
# The per-instance budget check (L1): its budgets hold for one compiler.
_BUDGET_CHECK = "library/tests/test_conv_instance_health.py::"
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
    if reason.startswith(QUARANTINE_SKIP_PREFIX):
        return SkipClass("quarantined", True)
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


def compiler_note(compiler: Mapping | None) -> str:
    """The loaded compiler and whether the health budgets are blessed for it,
    as the attestation's platform line says it."""
    if not compiler or not compiler.get("llvm_version"):
        return "compiler unknown (no COMGR loads)"
    name = f"LLVM {compiler['llvm_version']} ({compiler.get('commit') or 'unknown'})"
    if compiler.get("blessed"):
        return f"{name}, the build the health budgets are blessed for"
    return f"{name}, NOT the build the health budgets are blessed for"


#: Reporting order of the classes of a health finding.
_HEALTH_CLASSES = ("regression", "change", "context")


def health_findings(doc: Mapping) -> list[dict]:
    """The named findings of a ``conv_health diff --json`` document, counted:
    ``name``, ``class`` and ``count`` (instances), regressions first, then
    changes, then context, the most frequent first within a class."""
    counts: Counter = Counter()
    classes: dict[str, str] = {}
    for finding in doc.get("findings", ()):
        counts[finding["finding"]] += 1
        classes[finding["finding"]] = finding.get("severity", "context")
    rank = {name: i for i, name in enumerate(_HEALTH_CLASSES)}
    return [
        {"name": name, "class": classes[name], "count": count}
        for name, count in sorted(
            counts.items(),
            key=lambda kv: (rank.get(classes[kv[0]], len(rank)), -kv[1], kv[0]),
        )
    ]


def _health_lines(health: Mapping, itself: str = "") -> list[str]:
    """The health diff's lines; ``itself``: ``clean`` or ``dirty`` when the
    base is HEAD itself, which only uncommitted edits can differ from."""
    if not health.get("ran"):
        return [f"- kernel health diff: {health.get('note', 'not run')}"]
    if itself == "clean":
        return [
            "- kernel health diff: nothing compared: the base is HEAD itself and "
            "the tree has no uncommitted edit (name the base with `--base`)"
        ]
    touched = health["touched"]
    against = f"`{health['base'][:12]}`" + (
        ", HEAD itself: uncommitted edits only" if itself else ""
    )
    head = f"- kernel health diff (static, against {against}): " + (
        f"the change touched the IR of {touched} catalog instance(s)"
        if touched
        else "the change touched the IR of no catalog instance"
    )
    by_class: dict[str, list[str]] = defaultdict(list)
    for finding in health["findings"]:
        by_class[finding["class"]].append(f"{finding['name']} {finding['count']}")
    lines = [head]
    for cls in _HEALTH_CLASSES:
        if by_class.get(cls):
            names = ", ".join(by_class[cls])
            lines.append(
                f"  - **{cls}: {names}**"
                if cls == "regression"
                else f"  - {cls}: {names}"
            )
    return lines


def _forecast_lines(forecast: Mapping) -> list[str]:
    if not forecast.get("ran"):
        return [f"- CI forecast: {forecast.get('note', 'not run')}"]
    line = (
        f"- CI forecast ({forecast.get('base_comparison') or 'base'}): "
        f"{forecast['introduced']} finding(s) introduced, "
        f"{forecast['already_on_base']} already on the base; exit status "
        f"{forecast['exit_status']}"
    )
    return [line] + [f"  - introduced: {text}" for text in forecast.get("shown", ())]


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


#: What an unexpected skip means and the two ways out, under the skips.
UNEXPECTED_SKIPS = (
    "RED for skips: a skip whose reason names no lane (`rocke.tests.lanes`) "
    "may hide a test that no longer runs anywhere. Either make the test name "
    "its lane (`skip_needing_arch`, `skip_until`), or, when the skip is known "
    "and owned elsewhere, run with `--allow-unexpected-skips` and say why in "
    "the pull request"
)
#: A conv test file no registered entry selects, and the fix.
UNREGISTERED = (
    "selected by no entry: add it to an entry in `library/tests/ctest_lists.cmake`"
)
#: How many failed files and example failures the attestation lists.
_FAILED_FILES_SHOWN = 15
_FAILURES_SHOWN = 10


def _failure_lines(failures: Sequence[Mapping]) -> list[str]:
    """The failures grouped by test file, the most first, with their states
    counted; then the first failures as examples (those that ended their
    process come first in ``failures``)."""
    by_file: dict[str, Counter] = defaultdict(Counter)
    for failure in failures:
        by_file[failure["node_id"].split("::", 1)[0]][failure["state"]] += 1
    ordered = sorted(by_file.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))
    lines = [f"- failures ({len(failures)}) in {len(by_file)} test file(s):"]
    for file, states in ordered[:_FAILED_FILES_SHOWN]:
        detail = ", ".join(f"{state} {n}" for state, n in states.most_common())
        lines.append(f"  - {sum(states.values())} x `{file}` ({detail})")
    if len(ordered) > _FAILED_FILES_SHOWN:
        rest = sum(sum(c.values()) for _, c in ordered[_FAILED_FILES_SHOWN:])
        lines.append(
            f"  - ... {rest} more in {len(ordered) - _FAILED_FILES_SHOWN} other "
            "file(s), in summary.json"
        )
    lines.append("- example failures:")
    lines += [
        f"  - `{failure['node_id']}` ({failure['state']})"
        for failure in failures[:_FAILURES_SHOWN]
    ]
    return lines


def attestation(summary: Mapping) -> str:
    """The markdown block a pull request carries for one run (no kernel
    timings: test counts, failures and what the machine did not prove)."""
    platform = summary["platform"]
    devices = ", ".join(
        f"{arch} x{count}" for arch, count in sorted(platform["gpus"].items())
    )
    static = summary.get("static_checks_not_run")
    heading = f"#### conv_check `{summary['size']}`: {summary['verdict']}"
    if static:
        heading += (
            ": the per-instance static checks did NOT run"
            if static["per_instance"]
            else ": the static checks did NOT run"
        ) + f" ({', '.join(static['missing'])} missing)"
    lines = [
        heading,
        "",
        f"- commit: `{summary['commit']}`"
        + (" (uncommitted changes)" if summary["dirty"] else "")
        + f" on `{summary['branch']}`",
        f"- platform: {devices or 'no GPU'}; host {platform['host']}"
        + (
            f"; compiler {compiler_note(platform['compiler'])}"
            if "compiler" in platform
            else ""
        ),
        f"- selection: {summary['selection']}",
    ]
    if summary.get("base"):
        lines.append(
            f"- base: `{summary['base']['commit'][:12]}`, {summary['base']['how']}"
        )
    lines += [
        f"- tests: {_count_line(summary['totals'])}"
        + f"; wall {summary['durations']['wall_s']:.0f} s",
    ]
    if static:
        lines.append(f"- **{static['text']}**; fix: {static['fix']}")
    failures = summary["failures"]
    if failures:
        lines += _failure_lines(failures)
        budget = sum(
            failure["node_id"].startswith(_BUDGET_CHECK) for failure in failures
        )
        compiler = platform.get("compiler")
        if budget and compiler and not compiler.get("blessed"):
            lines.append(
                f"  - **{budget} of them are per-instance budget checks (L1) under a "
                "compiler the budgets are not blessed for**: their verdicts are "
                "this compiler's (strict rule, its code), not CI's; rerun them "
                "under the CI-matched compiler before reading a kernel regression"
            )
    unexpected = [g for g in summary["skip_groups"] if not g["expected"]]
    if unexpected:
        lines.append(f"- unexpected skips ({sum(g['count'] for g in unexpected)}):")
        lines += [
            f"  - {g['count']} x {g['reason'][:120]}"
            + (f", e.g. `{g['examples'][0]}`" if g.get("examples") else "")
            for g in unexpected[:10]
        ]
        lines.append(f"  - {UNEXPECTED_SKIPS}")
    unregistered = summary.get("unregistered_files") or []
    if unregistered:
        lines.append(f"- conv test files {UNREGISTERED} ({len(unregistered)}):")
        lines += [f"  - `{file}`" for file in unregistered]
    launched = summary.get("instances_launched")
    if summary.get("instances_launched_note"):
        lines.append(
            f"- catalog instances launched individually: "
            f"{summary['instances_launched_note']}"
        )
    elif launched:
        lines.append(
            "- catalog instances launched individually by a passing test: "
            + "; ".join(
                f"{arch} "
                + ", ".join(
                    f"{d} {n}/{total}" for d, (n, total) in sorted(dirs.items())
                )
                for arch, dirs in sorted(launched.items())
            )
        )
    if summary.get("health_diff"):
        base = summary.get("base") or {}
        itself = ""
        if base.get("commit") and base["commit"] == summary["commit"]:
            itself = "dirty" if summary["dirty"] else "clean"
        lines += _health_lines(summary["health_diff"], itself)
    cache = summary.get("cache")
    if cache:
        lines.append(
            f"- compile cache: {cache['hits']} hits, {cache['misses']} misses "
            f"of {cache['requests']} requests"
        )
    if summary.get("forecast"):
        lines += _forecast_lines(summary["forecast"])
    absent = summary.get("absent_tools")
    if absent:
        lines.append(
            "- tools not in this tree (not run): "
            + "; ".join(f"{name} (`{path}`)" for name, path in sorted(absent.items()))
        )
    lines.append("- not proven on this machine:")
    lines += [f"  - {item}" for item in summary["not_proven"]] or ["  - nothing"]
    return "\n".join(lines)
