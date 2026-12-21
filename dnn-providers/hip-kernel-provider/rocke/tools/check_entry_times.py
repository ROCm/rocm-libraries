#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Would rocKE's CTest entries fit their CI shards? A per-shard time check.

CI runs each test tier as a fixed number of shards inside a 30-minute step, and
rocKE shares that step with the rest of the provider, so each tier gives rocKE a
time budget per shard (``CI_TIERS``). Every shard starts every entry of its tier:
an entry whose command takes its shard from the gtest variables
(``rocke.tests.ci_shard.ACTIVATION_FLAG``: the ``rocke.tests.ctest_shard``
pytest plugin's entries and the golden runners) runs only its share, any other
entry runs whole on every shard.

The check combines three inputs:

- The time each ``rocke_*`` entry costs when run whole, per operating system,
  from ``entry_times.json`` beside this file, recorded from CI logs of that
  system's pull-request runners (Linux gfx942, Windows gfx110X), so a time is
  what the entry costs on those targets and no other target is modelled; and
  the time of each slow test of a split pytest entry (``test_seconds``),
  recorded from logs of runs with pytest's ``--durations`` report.
- The live CTest registration: which tiers an entry is in, and whether it
  splits across shards. Relabelling an entry is judged without re-measuring it.
- Each split entry of a sharded tier, listed with its own command, working
  directory and environment but no shard: which shard key each case has (a
  pytest entry's tests, through this file's ``list-keys``; any other split
  runner's cases, through its ``rocke.tests.ci_shard.LIST_KEYS_FLAG``), each
  key's ``rocke_shard_cost`` mark, and which tests run alone. The keys are
  placed by CI's own rule, ``rocke.tests.ci_shard.place_keys``.

Each shard is projected on its own. A split entry's whole time ``W`` (the sum
of its shards) is divided over the shards in proportion to how long each
shard's share takes:

1. A shard key weighs its cases' recorded seconds. A key without them weighs
   its declared cost, scaled by the median ratio of recorded seconds to
   declared cost over the entry's keys that have both (as seconds when none
   has both). The keys with neither share what is left of ``W`` times the
   entry's ``--rocke-workers`` count (the time its processes spend together)
   in proportion to their number of cases.
2. On each shard, the keys of the cases that do not run alone are spread over
   the workers by ``rocke.tests.ctest_workers.worker_keys``. The shard takes as
   long as its busiest worker, plus its cases that run alone, one after another.

An entry whose listing exits with its ``SKIP_RETURN_CODE`` on this host (a GPU
suite of another target) has no cases to place: it divides ``W`` evenly, and
``check`` names it. The projection is an estimate: case times vary between
runs, a declared cost is a rough figure, cases without a time count alike, and
the shared remainder assumes every worker is busy for the whole run.

A tier fails when an entry alone is over the tier's budget on a shard, or when
a shard's sum is over the tier's limit: its budget, or the ceiling
``entry_times.json`` records for that tier and operating system. A ceiling
holds a tier that is already over budget where it is today, so it cannot grow
further while the fix lands; one not above its budget holds nothing and fails
the check. Ceilings only go down: lower one with
``lower-ceiling`` as the tier gets cheaper (it refuses to raise one, and drops
it once the tier's slowest shard fits its budget); ``record`` keeps them as
they are. Each run prints every shard's projection, the margin of the slowest
shard to the limit and its gap to the budget.

A tier may also limit what one item of an entry takes (``item_budget_seconds``,
quick's Q2): an entry whose recorded time is over it passes only when it is a
pytest entry whose tests were all measured (``tests_measured``) and whose
recorded test times (``test_seconds``) are all within it. A
tier that runs no GPU entries (quick) fails on an entry registered as GPU work
(the GPU resource lock or the GPU label), unless ``GPU_ENTRY_ALLOWLIST`` names
it with its reason. Every tier fails on an entry whose CTest ``TIMEOUT`` is over
``TIMEOUT_CAP_FACTOR`` times its budget, so a hang ends that entry, under its
own name, well inside the CI step.

A projection divides an entry's recorded time over its shards, so tests added
to an entry do not move it. So ``check`` also fails a collected split entry
(``check`` lists the cases of split entries only; an unsplit entry's growth is
not judged) that selects more cases than its recorded time covers: ``record``
keeps, with each entry's time, the number of cases the run it measured ran
(``test_counts``: for a pytest entry every process's summary line, over every
shard of a whole run; for a split runner that is not pytest, the cases its
split line says the run splits), and the grown entry fails until its time is
re-recorded from a run of its current cases. An entry without a count (a column
recorded before counts existed, an unsplit runner that is not pytest, logs
without a whole run of a pytest entry) cannot be judged; ``check`` names it and fails nothing for it. Neither can a
build that makes the C++ engine's Python modules (``--build-makes-engine-modules``,
which its CTest entry passes when the build has ``ROCKE_BUILD_PYBIND`` on): CI's
build does not make them, so there entries select tests that CI does not run,
and ``check`` says growth is not judged instead of comparing their counts.

``check`` also prints the projection of each tier in ``SCHEDULED_TIERS``
(comprehensive), which has no budget yet, and fails on nothing there. Its
entries without a time are named and left out, and a split entry that only
such a tier runs divides evenly, as its cases are not listed.

``check`` judges one operating system: the one it runs on, or ``--column``.
The registration it lists is that system's, so another system's column cannot
be judged from it. ``check`` also fails when an entry a CI tier runs has no
time in that column, so neither a new entry nor one whose time was removed can
count as 0 s.

The installed test tree carries this file and ``entry_times.json`` in
``tests/tools``, and the check needs that tree: the registration CTest lists
there, with the provider's tier labels, and the installed tests it collects.
Run from the installed tree's CTest directory, this is the command its CTest
entry runs::

    python check_entry_times.py check --ctest-dir .

Refresh one operating system's times from ``ctest -V`` logs of CI test jobs
(any tier, any shard; entries the logs do not show passing keep their previous
time). A time that falls below ``RECORD_DROP_FRACTION`` of the entry's previous
one is refused unless ``--accept-drops`` is given: a run that skipped most of
an entry's tests still passes. Each recorded entry moves under its ``--source``
text in the column's ``sources``, so every time keeps the description of the
run that measured it, and each pytest entry's ``test_counts`` comes from the
same logs (an entry re-recorded without a whole run in them loses its count).
A split entry's whole time is the sum over its shards of each shard's median;
when the logs lack a shard, it is the shard count times the median shard. Test
seconds come from the logs that carry pytest's ``--durations`` report, for the
tests of at least ``TEST_SECONDS_FLOOR``, and ``tests_measured`` names the
entries whose reports the logs hold for every shard of a run, so that list is
complete for them (run the logged jobs with ``--durations=0
--durations-min=0``)::

    python check_entry_times.py record --column linux --source "<what these are>" LOG...

``--entry NAME`` (repeatable) records only the named entries from the logs, so
an entry that outgrew its time can be re-recorded from a run of its current
tests without re-sourcing the rest of the column.

Drop one column's times for entries the registration no longer holds (a
listing of that operating system's registration), so renamed or removed
entries do not linger::

    python check_entry_times.py prune --column linux --ctest-dir .

Lower a ceiling to the current projection, rounded up to 10 s::

    python check_entry_times.py lower-ceiling --column linux --tier standard --ctest-dir .
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import pytest

# A source checkout keeps the rocke package beside this tool's tree; the
# installed tests find it through PYTHONPATH.
_SOURCE_PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "platform" / "python"
if _SOURCE_PACKAGE_ROOT.is_dir() and str(_SOURCE_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_PACKAGE_ROOT))

from rocke.tests.ci_shard import (
    ACTIVATION_FLAG,
    GTEST_INDEX_ENV,
    GTEST_TOTAL_ENV,
    LIST_KEYS_FLAG,
    SHARD_ENV,
    WORKER_ENV,
    ShardKeyListing,
    add_shard_argument,
    header_line,
    list_keys_path,
    place_keys,
    shard_from_arguments,
)
from rocke.tests.ctest_listing import GPU_LABEL, GPU_RESOURCE_LOCK, list_ctest_entries
from rocke.tests.ctest_shard import shard_costs, shard_key
from rocke.tests.ctest_workers import RUN_ALONE_MARKER, WORKERS_OPTION, worker_keys
from rocke.tests.host_cpus import available_cpus
from rocke.tests.run_records import fixture_session_environment

__all__ = [
    "CI_TIERS",
    "ENTRY_TIMES_PATH",
    "GPU_ENTRY_ALLOWLIST",
    "RECORD_DROP_FLOOR_SECONDS",
    "RECORD_DROP_FRACTION",
    "SCHEDULED_TIERS",
    "STEP_LIMIT_SECONDS",
    "TEST_SECONDS_FLOOR",
    "TIMEOUT_CAP_FACTOR",
    "RegisteredEntry",
    "TierLayout",
    "TierVerdict",
    "ceiling_breaches",
    "collect_entry_keys",
    "entry_seconds_from_ctest_logs",
    "entry_test_counts_from_ctest_logs",
    "evaluate_tiers",
    "gpu_allowlist_breaches",
    "gpu_entry_breaches",
    "ARCH_DEPENDENT_COUNT_ENTRIES",
    "grown_entry_breaches",
    "host_column",
    "item_budget_breaches",
    "large_drops",
    "load_entry_times",
    "lowered_ceiling",
    "measured_entries_from_ctest_logs",
    "pruned_column",
    "recorded_sources",
    "recorded_test_counts",
    "recorded_test_seconds",
    "registered_entries",
    "scheduled_tier_report",
    "slow_test_seconds_from_ctest_logs",
    "source_breaches",
    "split_entry_shard_seconds",
    "tier_breaches",
    "timeout_cap_breaches",
    "uncounted_entries",
    "untimed_entries",
]

ENTRY_TIMES_PATH = Path(__file__).with_name("entry_times.json")

# Only rocKE's entries count against rocKE's share of a shard.
ROCKE_ENTRY_PREFIX = "rocke_"
# CI selects a tier with `-L '^<tier>$' -LE ex_gpu`.
EXCLUDED_LABEL = "ex_gpu"
STEP_LIMIT_SECONDS = 1800.0
# The most CTest TIMEOUT an entry of a CI tier may have is this many times the
# tier's budget: a hang then ends the entry, named in the CI log, well inside
# the step, and the shard's other entries still run. The limits of
# platform/tests/cmake/TestTimeouts.cmake keep to it.
TIMEOUT_CAP_FACTOR = 2.0
# A lowered ceiling is the projection rounded up to this many seconds.
CEILING_STEP_SECONDS = 10
# `record` keeps the test seconds of the tests at least this slow; the time of
# the faster ones stays in what the keys without a weight share.
TEST_SECONDS_FLOOR = 1.0
# `record` refuses, unless told to accept it, a time that falls below this
# share of the entry's previous time by at least RECORD_DROP_FLOOR_SECONDS: a
# log of a run that skipped most of an entry's tests (another target's GPU
# tests, a missing prerequisite) still passes, and its time would hide the
# entry's real cost. The floor keeps run-to-run noise of fast entries out.
RECORD_DROP_FRACTION = 0.5
RECORD_DROP_FLOOR_SECONDS = 1.0
# Collecting one entry takes seconds; a collection still running after this
# long is stuck.
_COLLECTION_TIMEOUT_SECONDS = 600.0
# The variables that would make a collection take a CI shard's or a worker's
# share instead of the whole selection.
_SHARE_VARIABLES = (SHARD_ENV, WORKER_ENV, GTEST_INDEX_ENV, GTEST_TOTAL_ENV)
_PYTEST_MODULE = ("-m", "pytest")
# `check` is the one case of its own CTest entry, so a sharded CI tier runs it
# on the shard place_keys gives this key, not on every shard. A lone key lands
# on its hash shard whatever its cost; the unit cost makes it a declared key,
# placed by the cost rule like a `rocke_shard_cost` mark. The key's name only
# picks that hash shard: this one lands on shard 4 of 4, the lightest of the
# standard tier's shards in the CI runs measured (the entry's own name,
# `rocke_entry_time_check`, hashed to shard 3, the heaviest).
_CHECK_KEY = "rocke_entry_time_check_case"
# Entries whose collected test count depends on the GPU architecture of the
# host (their cases are selected by the device's arch: gfx942's CI collects
# 4905 of `rocke_library_gpu_pytest`, gfx950's 5479), so one recorded count is
# wrong on one of the architectures CI runs a standard tier on. Their growth is
# not judged against it; their recorded time still enters the projection.
ARCH_DEPENDENT_COUNT_ENTRIES = frozenset(
    {"rocke_library_gpu_pytest", "rocke_library_attention_bwd_gpu_pytest"}
)
_CHECK_COSTS = {_CHECK_KEY: 1.0}


@dataclasses.dataclass(frozen=True)
class TierLayout:
    """How CI runs one tier and what the tier admits: its shard count, rocKE's
    time budget per shard, the most one item of an entry may take
    (``item_budget_seconds``; ``None``: no item budget) and whether its entries
    may use the GPU (``runs_gpu_entries``)."""

    label: str
    shards: int
    budget_seconds: float
    item_budget_seconds: float | None = None
    runs_gpu_entries: bool = True

    @property
    def timeout_cap_seconds(self) -> float:
        """The most CTest ``TIMEOUT`` an entry of the tier may have:
        ``TIMEOUT_CAP_FACTOR`` times its budget. Judged for ``CI_TIERS`` only;
        the budget of a ``SCHEDULED_TIERS`` layout stands in for the step."""
        return TIMEOUT_CAP_FACTOR * self.budget_seconds

    def __post_init__(self) -> None:
        if self.shards < 1 or self.budget_seconds <= 0:
            raise ValueError(
                f"TierLayout failed - {self.label} shards={self.shards}, "
                f"budget_seconds={self.budget_seconds:g}, expected at least one "
                "shard and a positive budget"
            )
        item = self.item_budget_seconds
        if item is not None and not 0 < item <= self.budget_seconds:
            raise ValueError(
                f"TierLayout failed - {self.label} item_budget_seconds={item:g}, "
                f"expected a positive budget within budget_seconds="
                f"{self.budget_seconds:g}"
            )


# Shard counts and the 30-minute step are TheRock's test configuration for the
# provider (fetch_test_configurations.py and test_component.yml). The budgets
# are TESTING.md's Q1, Q2 and S4 (section 5.0.3 says what each tier is for and
# why). Fix a breach at its source (a cheaper test, a smaller shard key, a
# different tier), not by raising a budget. A budget changes only together with
# its TESTING.md row and the reason given there, as S4 did from 420 s to 540 s
# to stay under a third of the step.
CI_TIERS = (
    TierLayout(
        "quick",
        shards=1,
        budget_seconds=30.0,
        item_budget_seconds=2.0,
        runs_gpu_entries=False,
    ),
    TierLayout("standard", shards=4, budget_seconds=540.0),
)

# The tiers CI runs that have no rocKE budget yet (TESTING.md section 5.0.3):
# `check` prints each shard's projection and names the entries it cannot count,
# but fails on nothing. The nightly runs comprehensive as 4 shards in the same
# 30-minute step, and the tier labels cascade, so a comprehensive shard runs
# every quick, standard and comprehensive entry. Until rocKE gives the tier a
# budget, the step limit is the one bound its shards have, so it stands in the
# layout's budget field; the report calls it the step, not a budget.
SCHEDULED_TIERS = (
    TierLayout("comprehensive", shards=4, budget_seconds=STEP_LIMIT_SECONDS),
)

# The entries registered as GPU work that still run in a tier that runs no GPU
# entries, each with why. Only the quick tier's one end-to-end enablement check
# may be here, and only if it launches a kernel.
GPU_ENTRY_ALLOWLIST: Mapping[str, str] = MappingProxyType({})


def host_column() -> str:
    """The ``entry_times.json`` column of the operating system this runs on."""
    return "windows" if sys.platform == "win32" else "linux"


@dataclasses.dataclass(frozen=True)
class RegisteredEntry:
    """One CTest entry as CI selects, shards and runs it."""

    name: str
    labels: frozenset[str]
    command: tuple[str, ...]
    environment: tuple[str, ...] = ()
    working_directory: str | None = None
    skip_return_code: int | None = None
    resource_locks: frozenset[str] = frozenset()
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError(
                f"RegisteredEntry failed - {self.name} {WORKERS_OPTION}="
                f"{self.workers}, expected at least 1"
            )

    def runs_in(self, tier: TierLayout) -> bool:
        return tier.label in self.labels and EXCLUDED_LABEL not in self.labels

    @property
    def splits_across_shards(self) -> bool:
        return ACTIVATION_FLAG in self.command

    @property
    def uses_gpu(self) -> bool:
        """Whether the entry is registered as GPU work: it takes the GPU
        resource lock, which every entry selecting a ``gpu``-marked test must
        take, or carries the GPU label."""
        return GPU_RESOURCE_LOCK in self.resource_locks or GPU_LABEL in self.labels

    @property
    def pytest_arguments(self) -> tuple[str, ...] | None:
        """The arguments after ``-m pytest``, or ``None`` for an entry whose
        command is not a pytest run."""
        index = self._pytest_module_index()
        return None if index is None else self.command[index + 2 :]

    @property
    def interpreter(self) -> tuple[str, ...]:
        """The command before ``-m pytest``: the interpreter and its options;
        the whole command for an entry that is not a pytest run."""
        index = self._pytest_module_index()
        return self.command if index is None else self.command[:index]

    @property
    def workers(self) -> int:
        """The worker processes the command asks ``rocke.tests.ctest_workers``
        for; 1 without the option."""
        for index, argument in enumerate(self.command):
            if argument == WORKERS_OPTION and index + 1 < len(self.command):
                value = self.command[index + 1]
            elif argument.startswith(f"{WORKERS_OPTION}="):
                value = argument.partition("=")[2]
            else:
                continue
            if not (value.isascii() and value.isdigit()):
                raise ValueError(
                    f"RegisteredEntry failed - {self.name} {WORKERS_OPTION}="
                    f"{value!r}, expected a whole number"
                )
            return int(value)
        return 1

    def _pytest_module_index(self) -> int | None:
        for index in range(1, len(self.command) - 1):
            if self.command[index : index + 2] == _PYTEST_MODULE:
                return index
        return None


@dataclasses.dataclass(frozen=True)
class TierVerdict:
    """One tier on one operating system: what each shard is projected to cost.

    ``shards`` holds, per shard in CI's order, the seconds of each entry there.
    """

    column: str
    tier: TierLayout
    shards: tuple[Mapping[str, float], ...]
    ceiling_seconds: float | None = None

    @property
    def shard_seconds(self) -> tuple[float, ...]:
        return tuple(sum(shard.values()) for shard in self.shards)

    @property
    def slowest_seconds(self) -> float:
        return max(self.shard_seconds, default=0.0)

    @property
    def limit_seconds(self) -> float:
        """What one shard may cost: the ceiling while there is one, else the budget."""
        if self.ceiling_seconds is None:
            return self.tier.budget_seconds
        return self.ceiling_seconds

    def summary(self) -> str:
        """One line: each shard's cost, the slowest one's margin to the limit and
        its gap to the budget."""
        per_shard = " / ".join(f"{seconds:.0f}" for seconds in self.shard_seconds)
        line = (
            f"{self.column} {self.tier.label} ({self.tier.shards} shard(s)): "
            f"{per_shard} s per shard, slowest {self.slowest_seconds:.0f} s"
        )
        if self.ceiling_seconds is not None:
            line += (
                f", ceiling {self.ceiling_seconds:.0f} s (margin "
                f"{self.limit_seconds - self.slowest_seconds:.0f} s)"
            )
        gap = self.slowest_seconds - self.tier.budget_seconds
        state = f"{gap:.0f} s over" if gap > 0 else f"{-gap:.0f} s under"
        return f"{line}, {state} the {self.tier.budget_seconds:.0f} s budget"

    def breaches(self) -> list[str]:
        """Each way a shard of this tier would cross its limits, worst entry
        first. Shards are numbered from 1, as CI's job names number them."""
        found = []
        limit = (
            f"{self.tier.budget_seconds:.0f} s budget"
            if self.ceiling_seconds is None
            else f"{self.ceiling_seconds:.0f} s ceiling"
        )
        for number, shard in enumerate(self.shards, start=1):
            where = (
                f"{self.column} {self.tier.label} shard {number} of {self.tier.shards}"
            )
            by_cost = sorted(shard.items(), key=lambda item: -item[1])
            found += [
                f"{where}: {name} alone takes {seconds:.0f} s, over the "
                f"{self.tier.budget_seconds:.0f} s budget"
                for name, seconds in by_cost
                if seconds > self.tier.budget_seconds
            ]
            total = sum(shard.values())
            if total > self.limit_seconds:
                over_step = (
                    f" and over the {STEP_LIMIT_SECONDS:.0f} s step limit"
                    if total > STEP_LIMIT_SECONDS
                    else ""
                )
                top = ", ".join(f"{name} {s:.0f} s" for name, s in by_cost[:5])
                found.append(
                    f"{where} takes {total:.0f} s, over the {limit}{over_step}; "
                    f"largest: {top}"
                )
        return found


def registered_entries(tests: Iterable[Mapping]) -> list[RegisteredEntry]:
    """The ``rocke_*`` entries among ``ctest --show-only=json-v1`` tests."""
    entries = []
    for test in tests:
        name = test["name"]
        if not name.startswith(ROCKE_ENTRY_PREFIX):
            continue
        if "command" not in test:
            raise ValueError(
                f"registered_entries failed - {name} has no command in the listing, "
                "expected one; CTest omits it when it cannot find the program, so "
                "list a built tree with the test interpreter on PATH"
            )
        properties = {p["name"]: p["value"] for p in test.get("properties", [])}
        if "ENVIRONMENT_MODIFICATION" in properties:
            raise ValueError(
                f"registered_entries failed - {name} has ENVIRONMENT_MODIFICATION, "
                "expected ENVIRONMENT only; the check collects an entry in the "
                "environment ENVIRONMENT gives it"
            )
        entries.append(
            RegisteredEntry(
                name=name,
                labels=frozenset(properties.get("LABELS", ())),
                command=tuple(test["command"]),
                environment=tuple(properties.get("ENVIRONMENT", ())),
                working_directory=properties.get("WORKING_DIRECTORY"),
                skip_return_code=properties.get("SKIP_RETURN_CODE"),
                resource_locks=frozenset(properties.get("RESOURCE_LOCK", ())),
                timeout_seconds=properties.get("TIMEOUT"),
            )
        )
    return entries


def load_entry_times(path: Path = ENTRY_TIMES_PATH) -> dict[str, dict]:
    """``{column: {"sources": {source: [entry]}, "seconds": {entry: whole
    seconds}, "test_seconds": {entry: {test node id: seconds}},
    "tests_measured": [entry], "ceilings": {tier label: seconds}}}``;
    ``sources`` says, per ``record --source`` text, the entries whose time it
    recorded (:func:`source_breaches` holds it to one source per timed entry);
    ``tests_measured`` names the entries whose every test of at least
    ``TEST_SECONDS_FLOOR`` is in ``test_seconds``. All but ``sources`` and
    ``seconds`` are optional."""
    return json.loads(path.read_text(encoding="utf-8"))


def recorded_sources(
    sources: Mapping[str, Sequence[str]], source: str, recorded: Iterable[str]
) -> dict[str, list[str]]:
    """``sources`` after a ``record`` from ``source`` of the ``recorded``
    entries: they move to ``source`` from wherever they were, a source left
    with no entry is dropped, and each source's entries are sorted."""
    moved = set(recorded)
    updated = {
        text: sorted(set(entries) - moved)
        for text, entries in sources.items()
        if text != source
    }
    updated[source] = sorted(moved | set(sources.get(source, ())))
    return {text: entries for text, entries in updated.items() if entries}


def source_breaches(column_name: str, column: Mapping[str, Any]) -> list[str]:
    """One failure per way ``column``'s ``sources`` misdescribe its times: a
    source with no text or no entry, an entry under two sources, an entry with
    a time but no source, and a source naming an entry without a time."""
    found = []
    where = f"{column_name} sources"
    sources = column.get("sources", {})
    timed = set(column.get("seconds", {}))
    seen: dict[str, str] = {}
    for text, entries in sources.items():
        if not text.strip() or not entries:
            found.append(
                f"{where}: {text!r} lists {len(entries)} entries, expected a "
                "description and at least one entry"
            )
        for name in entries:
            if name in seen:
                found.append(f"{where}: {name} is under two sources, expected one")
            seen[name] = text
    found += [
        f"{where}: {name} has a time but no source; record it again"
        for name in sorted(timed - set(seen))
    ]
    found += [
        f"{where}: {name} has a source but no time; prune it"
        for name in sorted(set(seen) - timed)
    ]
    return found


def _cost_scale(measured: Mapping[str, float], declared: Mapping[str, float]) -> float:
    """Seconds per unit of declared cost: the median ratio over the keys with
    both a recorded time and a declared cost; 1 when no key has both."""
    ratios = [measured[key] / declared[key] for key in measured if key in declared]
    return statistics.median(ratios) if ratios else 1.0


def split_entry_shard_seconds(
    whole_seconds: float,
    shards: int,
    workers: int = 1,
    keys: ShardKeyListing | None = None,
    test_seconds: Mapping[str, float] | None = None,
) -> tuple[float, ...]:
    """A split entry's seconds on each of ``shards``, by the rule in the module
    docstring: ``keys`` places its tests (``None``: an even split), a key
    weighs its tests' ``test_seconds`` else its scaled declared cost, and a
    shard takes as long as its busiest of ``workers`` plus its tests that run
    alone."""
    for name, value in (("shards", shards), ("workers", workers)):
        if value < 1:
            raise ValueError(
                f"split_entry_shard_seconds failed - {name}={value}, expected at "
                "least 1"
            )
    if keys is None or not keys.key_of_case:
        return (whole_seconds / shards,) * shards
    recorded = {} if test_seconds is None else test_seconds
    ordered_keys = list(dict.fromkeys(keys.key_of_case.values()))
    tests_of: dict[str, list[str]] = {key: [] for key in ordered_keys}
    for test, key in keys.key_of_case.items():
        tests_of[key].append(test)
    # Each key's seconds on a worker and alone, after the workers.
    on_worker: dict[str, float] = {}
    alone: dict[str, float] = {}
    measured = {}
    for key, tests in tests_of.items():
        timed = [test for test in tests if test in recorded]
        if timed:
            on_worker[key] = sum(
                recorded[test] for test in timed if test not in keys.run_alone_cases
            )
            alone[key] = sum(
                recorded[test] for test in timed if test in keys.run_alone_cases
            )
            measured[key] = on_worker[key] + alone[key]
    scale = _cost_scale(measured, keys.costs)
    for key, cost in keys.costs.items():
        if key not in measured:
            on_worker[key] = keys.worker_costs.get(key, 0.0) * scale
            alone[key] = cost * scale - on_worker[key]
    unweighed = [key for key in ordered_keys if key not in on_worker]
    if unweighed:
        spent = sum(on_worker.values()) + sum(alone.values())
        unweighed_cases = sum(len(tests_of[key]) for key in unweighed)
        per_case = max(whole_seconds * workers - spent, 0.0) / unweighed_cases
        for key in unweighed:
            share = per_case * len(tests_of[key])
            runs_alone = all(test in keys.run_alone_cases for test in tests_of[key])
            on_worker[key], alone[key] = (0.0, share) if runs_alone else (share, 0.0)
    placement = place_keys(ordered_keys, shards, keys.costs)
    busy = []
    for shard in range(shards):
        on_shard = [key for key in ordered_keys if placement[key] == shard]
        worked = [
            key
            for key in on_shard
            if any(test not in keys.run_alone_cases for test in tests_of[key])
        ]
        # One key per test the workers split, as each worker passes them.
        worked_tests = [
            key
            for key in worked
            for test in tests_of[key]
            if test not in keys.run_alone_cases
        ]
        worker_of = worker_keys(worked_tests, dict(keys.worker_costs), workers)
        load = [0.0] * workers
        for key in worked:
            load[worker_of[key]] += on_worker[key]
        busy.append(max(load) + sum(alone[key] for key in on_shard))
    total = sum(busy)
    if total == 0:
        return (whole_seconds / shards,) * shards
    return tuple(whole_seconds * seconds / total for seconds in busy)


def evaluate_tiers(
    entries: Iterable[RegisteredEntry],
    entry_times: Mapping[str, Mapping],
    entry_keys: Mapping[str, ShardKeyListing | None] | None = None,
    tiers: Sequence[TierLayout] = CI_TIERS,
) -> list[TierVerdict]:
    """Project every shard of every tier on every operating system column of
    ``entry_times``.

    ``entry_keys`` holds the collected selection of split pytest entries; a
    split entry with none, or with ``None``, divides evenly. An entry without a
    time in a column is left out of that column's projection:
    :func:`untimed_entries` names it."""
    entries = list(entries)
    keys_by_entry = {} if entry_keys is None else entry_keys
    verdicts = []
    for column, recorded in entry_times.items():
        whole_seconds = recorded["seconds"]
        test_seconds = recorded.get("test_seconds", {})
        ceilings = recorded.get("ceilings", {})
        for tier in tiers:
            shards: list[dict[str, float]] = [{} for _ in range(tier.shards)]
            for entry in entries:
                if not entry.runs_in(tier) or entry.name not in whole_seconds:
                    continue
                whole = whole_seconds[entry.name]
                if entry.splits_across_shards:
                    per_shard = split_entry_shard_seconds(
                        whole,
                        tier.shards,
                        entry.workers,
                        keys_by_entry.get(entry.name),
                        test_seconds.get(entry.name),
                    )
                else:
                    per_shard = (whole,) * tier.shards
                for shard, seconds in zip(shards, per_shard):
                    shard[entry.name] = seconds
            verdicts.append(
                TierVerdict(
                    column=column,
                    tier=tier,
                    shards=tuple(shards),
                    ceiling_seconds=ceilings.get(tier.label),
                )
            )
    return verdicts


def _untimed_names(
    entries: Iterable[RegisteredEntry],
    whole_seconds: Mapping[str, float],
    tiers: Sequence[TierLayout],
) -> list[str]:
    """The entries one of ``tiers`` runs that ``whole_seconds`` has no time
    for, sorted."""
    return sorted(
        {
            entry.name
            for entry in entries
            if any(entry.runs_in(tier) for tier in tiers)
            and entry.name not in whole_seconds
        }
    )


def untimed_entries(
    entries: Iterable[RegisteredEntry],
    entry_times: Mapping[str, Mapping],
    tiers: Sequence[TierLayout] = CI_TIERS,
) -> list[str]:
    """One failure per column and entry that a CI tier runs and the column has
    no time for: such an entry would otherwise count as 0 s."""
    entries = list(entries)
    return [
        f"{column}: {name} has no time in the data, so no shard counts it; run "
        f"it in a CI job and record its time from the job's `ctest -V` log: "
        f"check_entry_times.py record --column {column} --source "
        f'"<which jobs and dates>" LOG...'
        for column, recorded in entry_times.items()
        for name in _untimed_names(entries, recorded["seconds"], tiers)
    ]


def scheduled_tier_report(
    verdict: TierVerdict,
    entries: Iterable[RegisteredEntry],
    whole_seconds: Mapping[str, float],
) -> str:
    """One line for a tier of ``SCHEDULED_TIERS``: each shard's projection
    (``verdict``, from ``whole_seconds``) against the step limit, and the
    ``entries`` it runs that have no time, which the projection leaves out."""
    per_shard = " / ".join(f"{seconds:.0f}" for seconds in verdict.shard_seconds)
    untimed = _untimed_names(entries, whole_seconds, [verdict.tier])
    line = (
        f"{verdict.column} {verdict.tier.label} ({verdict.tier.shards} shard(s)), "
        f"not checked (no budget yet): {per_shard} s per shard, slowest "
        f"{verdict.slowest_seconds:.0f} s of the {STEP_LIMIT_SECONDS:.0f} s step"
    )
    if untimed:
        line += f"; not counted, without a time: {', '.join(untimed)}"
    return line


def item_budget_breaches(
    entries: Iterable[RegisteredEntry],
    entry_times: Mapping[str, Mapping],
    tiers: Sequence[TierLayout] = CI_TIERS,
) -> list[str]:
    """One failure per column, tier with an item budget, and item of an entry
    that tier runs that may take longer than the budget. An entry whose whole
    time fits the budget passes; otherwise only a pytest entry that
    ``tests_measured`` names, whose recorded test times are all within it,
    passes. An entry with no time is left to
    :func:`untimed_entries`."""
    entries = list(entries)
    found = []
    for column, recorded in entry_times.items():
        whole_seconds = recorded["seconds"]
        test_seconds = recorded.get("test_seconds", {})
        measured = set(recorded.get("tests_measured", ()))
        for tier in tiers:
            budget = tier.item_budget_seconds
            if budget is None:
                continue
            where = f"{column} {tier.label}"
            limit = f"the {budget:.0f} s item budget of {tier.label}"
            for entry in entries:
                whole = whole_seconds.get(entry.name)
                if not entry.runs_in(tier) or whole is None or whole <= budget:
                    continue
                if entry.pytest_arguments is None:
                    found.append(
                        f"{where}: {entry.name} takes {whole:.1f} s, and it is not a "
                        f"pytest entry, so it is one item, over {limit}; make it "
                        "cheaper or move it to standard"
                    )
                elif entry.name not in measured:
                    found.append(
                        f"{where}: {entry.name} takes {whole:.1f} s and its tests "
                        f"were not all measured, so no item is known to be within "
                        f"{limit}; record them from the logs of every shard of a "
                        "CI run with pytest's --durations report "
                        "(check_entry_times.py record), or move it to standard"
                    )
                else:
                    found += [
                        f"{where}: {entry.name} test {test} takes {seconds:.1f} s, "
                        f"over {limit}; make it cheaper or move it to standard"
                        for test, seconds in sorted(
                            test_seconds.get(entry.name, {}).items()
                        )
                        if seconds > budget
                    ]
    return found


def ceiling_breaches(
    entry_times: Mapping[str, Mapping], tiers: Sequence[TierLayout] = CI_TIERS
) -> list[str]:
    """One failure per column and tier whose recorded ceiling is not above the
    tier's budget. A ceiling only holds a tier that is over its budget, so one
    at or below the budget constrains nothing the budget does not (or holds
    the tier tighter than its own rule) and is removed instead."""
    found = []
    for column, recorded in entry_times.items():
        ceilings = recorded.get("ceilings", {})
        found += [
            f"{column} {tier.label}: ceiling {ceilings[tier.label]:.0f} s is not "
            f"above the {tier.budget_seconds:.0f} s budget, so it holds nothing; "
            "remove it from entry_times.json"
            for tier in tiers
            if tier.label in ceilings and ceilings[tier.label] <= tier.budget_seconds
        ]
    return found


def gpu_allowlist_breaches(
    allowlist: Mapping[str, str] = GPU_ENTRY_ALLOWLIST,
) -> list[str]:
    """One failure when ``allowlist`` names more than one entry, as only the
    quick tier's one end-to-end enablement check may use the GPU there, and
    one per entry without a reason."""
    found = []
    if len(allowlist) > 1:
        found.append(
            f"GPU_ENTRY_ALLOWLIST check failed - names={sorted(allowlist)}, expected "
            "at most one: the quick tier's one end-to-end enablement check"
        )
    found += [
        f"GPU_ENTRY_ALLOWLIST check failed - {name}: reason={reason!r}, expected "
        "why the entry must use the GPU"
        for name, reason in allowlist.items()
        if not reason.strip()
    ]
    return found


def gpu_entry_breaches(
    entries: Iterable[RegisteredEntry],
    tiers: Sequence[TierLayout] = CI_TIERS,
    allowlist: Mapping[str, str] = GPU_ENTRY_ALLOWLIST,
) -> list[str]:
    """One failure per tier that runs no GPU entries and entry of it that is
    registered as GPU work, unless ``allowlist`` names the entry."""
    entries = list(entries)
    found = []
    for tier in tiers:
        if tier.runs_gpu_entries:
            continue
        found += [
            f"{tier.label}: {entry.name} uses the GPU, and {tier.label} runs no GPU "
            "entry; move it to standard (a GPU numeric or reference check belongs "
            "there), or, if it is the tier's one end-to-end enablement check, "
            "name it in GPU_ENTRY_ALLOWLIST with its reason"
            for entry in entries
            if entry.runs_in(tier) and entry.uses_gpu and entry.name not in allowlist
        ]
    return found


def timeout_cap_breaches(
    entries: Iterable[RegisteredEntry], tiers: Sequence[TierLayout] = CI_TIERS
) -> list[str]:
    """One failure per tier and entry it runs whose CTest ``TIMEOUT`` is over
    the tier's ``timeout_cap_seconds``. An entry without a ``TIMEOUT`` is not
    judged here: the configure stops on an installed one (platform/CMakeLists.txt)."""
    entries = list(entries)
    found = []
    for tier in tiers:
        cap = tier.timeout_cap_seconds
        found += [
            f"{tier.label}: {entry.name} has CTest TIMEOUT "
            f"{entry.timeout_seconds:g} s, over the tier's cap of {cap:g} s "
            f"({TIMEOUT_CAP_FACTOR:g} x its {tier.budget_seconds:g} s budget); give "
            "it the limit of its class in platform/tests/cmake/TestTimeouts.cmake"
            for entry in entries
            if entry.runs_in(tier)
            and entry.timeout_seconds is not None
            and entry.timeout_seconds > cap
        ]
    return found


def tier_breaches(
    entries: Iterable[RegisteredEntry],
    entry_times: Mapping[str, Mapping],
    verdicts: Iterable[TierVerdict],
    tiers: Sequence[TierLayout] = CI_TIERS,
) -> list[str]:
    """Every failure of the tiers' rules, as ``check`` reports them: an entry a
    tier runs with no time (:func:`untimed_entries`), an item over its tier's
    item budget (:func:`item_budget_breaches`), a CTest ``TIMEOUT`` over the
    tier's cap (:func:`timeout_cap_breaches`), a GPU entry in a tier that runs
    none (:func:`gpu_entry_breaches`), an allowlist that is not one entry with
    a reason (:func:`gpu_allowlist_breaches`), a ceiling that holds nothing
    (:func:`ceiling_breaches`) and each shard over its limits
    (:meth:`TierVerdict.breaches` of ``verdicts``, the :func:`evaluate_tiers`
    of the same entries, data and tiers)."""
    entries = list(entries)
    return [
        *untimed_entries(entries, entry_times, tiers),
        *ceiling_breaches(entry_times, tiers),
        *item_budget_breaches(entries, entry_times, tiers),
        *timeout_cap_breaches(entries, tiers),
        *gpu_entry_breaches(entries, tiers),
        *gpu_allowlist_breaches(),
        *(breach for verdict in verdicts for breach in verdict.breaches()),
    ]


def pruned_column(
    column: Mapping[str, Any], entries: Iterable[RegisteredEntry]
) -> tuple[dict[str, Any], list[str]]:
    """``column`` (one operating system's data) without the entry times,
    slow-test times, test counts, measured marks and sources of entries that
    ``entries`` does not register, and the names it dropped from any of them,
    sorted. A source left with no entry is dropped; the ceilings are kept as
    they are.
    """
    registered = {entry.name for entry in entries}
    timed = (
        set(column.get("seconds", {}))
        | set(column.get("test_seconds", {}))
        | set(column.get("test_counts", {}))
        | set(column.get("tests_measured", ()))
        | {name for names in column.get("sources", {}).values() for name in names}
    )
    dropped = sorted(timed - registered)
    kept = dict(column)
    kept["seconds"] = {
        name: seconds
        for name, seconds in column.get("seconds", {}).items()
        if name in registered
    }
    if "test_seconds" in column:
        kept["test_seconds"] = {
            name: tests
            for name, tests in column["test_seconds"].items()
            if name in registered
        }
    if "test_counts" in column:
        kept["test_counts"] = {
            name: count
            for name, count in column["test_counts"].items()
            if name in registered
        }
    if "tests_measured" in column:
        kept["tests_measured"] = [
            name for name in column["tests_measured"] if name in registered
        ]
    if "sources" in column:
        kept_sources = {
            text: [name for name in names if name in registered]
            for text, names in column["sources"].items()
        }
        kept["sources"] = {text: names for text, names in kept_sources.items() if names}
    return kept, dropped


def lowered_ceiling(verdict: TierVerdict) -> float | None:
    """The ceiling ``verdict``'s tier may move down to: its slowest shard
    rounded up to ``CEILING_STEP_SECONDS``, or ``None`` once that shard fits
    its budget.

    Refuses anything that is not a decrease, because a ceiling only goes down.
    """
    where = f"{verdict.column} {verdict.tier.label}"
    if verdict.ceiling_seconds is None:
        raise ValueError(
            f"lowered_ceiling failed - {where} has ceiling=None, expected a "
            f"ceiling to lower; a tier without one is held to its "
            f"{verdict.tier.budget_seconds:.0f} s budget"
        )
    slowest = verdict.slowest_seconds
    if slowest <= verdict.tier.budget_seconds:
        return None
    rounded = CEILING_STEP_SECONDS * math.ceil(slowest / CEILING_STEP_SECONDS)
    if rounded >= verdict.ceiling_seconds:
        raise ValueError(
            f"lowered_ceiling failed - {where} projects {slowest:.0f} s on its "
            f"slowest shard, ceiling={verdict.ceiling_seconds:.0f} s, expected the "
            f"projection rounded up ({rounded} s) below the ceiling; ceilings only "
            "go down"
        )
    return float(rounded)


def _collection_environment(entry: RegisteredEntry) -> dict[str, str]:
    """The environment ``entry`` runs in (this process's, with the entry's
    ``ENVIRONMENT`` over it), less what would take a share of the selection
    and the run-records directory, as a collection is not a run."""
    environment = dict(fixture_session_environment())
    for assignment in entry.environment:
        name, _, value = assignment.partition("=")
        environment[name] = value
    for name in _SHARE_VARIABLES:
        environment.pop(name, None)
    return environment


# Runs this file in the child, with `-c` keeping the working directory first on
# sys.path as `python -m pytest` does, so the entry's imports resolve as in its
# own run. (In a source checkout, this file then puts the source package first.)
_RUN_THIS_FILE = (
    "import runpy, sys; sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)


def _listing_command(entry: RegisteredEntry, listing: Path) -> list[str]:
    """The command that makes ``entry`` write its :class:`ShardKeyListing` to
    ``listing``: a pytest entry through this file's ``list-keys``, any other
    split entry (a golden runner, the emitter-pair check) with
    ``LIST_KEYS_FLAG``."""
    pytest_arguments = entry.pytest_arguments
    if pytest_arguments is None:
        return [*entry.command, LIST_KEYS_FLAG, str(listing)]
    return [
        *entry.interpreter,
        "-c",
        _RUN_THIS_FILE,
        str(Path(__file__).resolve()),
        "list-keys",
        "--output",
        str(listing),
        "--",
        *pytest_arguments,
    ]


def collect_entry_keys(
    entry: RegisteredEntry, timeout_seconds: float = _COLLECTION_TIMEOUT_SECONDS
) -> ShardKeyListing | None:
    """List the cases of ``entry``, a split entry, as CI's shards would before
    taking their share: its own command, working directory and environment,
    with no shard. ``None`` when the listing exits with the entry's
    ``SKIP_RETURN_CODE``: the entry skips on this host (a GPU suite of another
    target), so there is no selection to place."""
    if not entry.splits_across_shards:
        raise ValueError(
            f"collect_entry_keys failed - {entry.name} command="
            f"{' '.join(entry.command)!r}, expected a split entry ({ACTIVATION_FLAG})"
        )
    with tempfile.TemporaryDirectory() as scratch:
        listing = Path(scratch) / "keys.json"
        try:
            result = subprocess.run(
                _listing_command(entry, listing),
                check=False,
                cwd=entry.working_directory,
                env=_collection_environment(entry),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as expired:
            raise RuntimeError(
                f"collect_entry_keys failed - {entry.name} timeout_seconds="
                f"{timeout_seconds:g}, expected its listing to finish within it"
            ) from expired
        if (
            entry.skip_return_code is not None
            and result.returncode == entry.skip_return_code
        ):
            return None
        if result.returncode != 0 or not listing.is_file():
            output = (result.stdout + result.stderr).strip().splitlines()[-20:]
            written = "written" if listing.is_file() else "not written"
            raise RuntimeError(
                f"collect_entry_keys failed - {entry.name} returncode="
                f"{result.returncode} with the key listing {written}, expected 0 "
                "with the listing written; its last lines:\n" + "\n".join(output)
            )
        return ShardKeyListing.read(listing)


def _entries_to_collect(
    entries: Iterable[RegisteredEntry], tiers: Sequence[TierLayout] = CI_TIERS
) -> list[RegisteredEntry]:
    """The split entries of the tiers that run as more than one shard."""
    return [
        entry
        for entry in entries
        if entry.splits_across_shards
        and any(tier.shards > 1 and entry.runs_in(tier) for tier in tiers)
    ]


def _collect_all(
    entries: Sequence[RegisteredEntry],
) -> dict[str, ShardKeyListing | None]:
    """:func:`collect_entry_keys` of every entry :func:`_entries_to_collect`
    names, in parallel."""
    to_collect = _entries_to_collect(entries)
    if not to_collect:
        return {}
    with ThreadPoolExecutor(max_workers=available_cpus()) as pool:
        collected = list(pool.map(collect_entry_keys, to_collect))
    return {entry.name: keys for entry, keys in zip(to_collect, collected)}


# `ctest -V` lines, as ctest prints them or after the timestamp a CI log
# prefixes to each line. A result line carries the entry's status: `Passed`, or
# after `***` one such as `Failed`, `Skipped`, `Not Run` or `Timeout`.
_RESULT = re.compile(
    r"\d+/\d+ Test +#(\d+): (\S+) \.+\s*\**(\w+(?: Run)?)\b.*?\s([\d.]+) sec"
)
# The one status whose seconds measure what an entry costs: a skipped entry
# (its SKIP_RETURN_CODE, such as a GPU entry of another target), one CTest did
# not start, and one that failed or timed out (at collection, say, or at its
# limit) did not run its tests through.
_MEASURED_STATUS = "Passed"
_COMMAND = re.compile(r"(?:^|\s)(\d+): Test command: (.*)$")
_SHARD = re.compile(r"(?:^|\s)(\d+): rocke-ctest-shard: (\d+)/(\d+)\b")
# The summary line pytest prints at the end of each run, as an entry prints it
# (a worker's line carries its `[w<index>]` prefix, the run of the tests that run
# alone `[alone]`): the comma-separated counts before ` in <seconds>s`.
_SUMMARY = re.compile(r"(?:^|\s)(\d+): (?:\[\w+\] )?=+ (.+?) in [\d.]+s\b.*=+\s*$")
# The split line a split entry prints on each shard (rocke.tests.ci_shard,
# Shard.split_line): the cases the whole run splits, the same on every shard.
_SPLIT = re.compile(
    r"(?:^|\s)(\d+): (?:\[\w+\] )?rocke-ctest-shard [\d,]+/\d+: split \S+ of (\d+);"
)
# The outcomes of a test that ran. `deselected` (another shard's or worker's
# tests), warnings and `subtests ...` are not tests of the entry's own.
_RAN_OUTCOMES = frozenset(
    ("passed", "failed", "skipped", "xfailed", "xpassed", "error", "errors")
)
# One line of pytest's `--durations` report, as an entry prints it (a worker's
# lines carry its `[w<index>]` prefix).
_DURATION = re.compile(
    r"(?:^|\s)(\d+): (?:\[\w+\] )?([\d.]+)s (?:setup|call|teardown) +(\S.*?)\s*$"
)


@dataclasses.dataclass(frozen=True)
class _ShardRun:
    """One entry's run in one CI shard's log: which shard of how many, and
    how long it took. An entry that does not split ran whole: shard 0 of 1."""

    index: int
    count: int
    seconds: float


def _shard_runs_in_log(text: str) -> dict[str, _ShardRun]:
    """Each ``rocke_*`` entry's passed run as one shard's log shows it: a run
    with any other status (:data:`_MEASURED_STATUS`) is left out."""
    split, shard_of_number, runs = set(), {}, {}
    for line in text.splitlines():
        if match := _COMMAND.search(line):
            if ACTIVATION_FLAG in match.group(2):
                split.add(match.group(1))
        elif match := _SHARD.search(line):
            number, index, count = match.groups()
            shard_of_number[number] = (int(index), int(count))
        elif match := _RESULT.search(line):
            number, name, status, elapsed = match.groups()
            if name.startswith(ROCKE_ENTRY_PREFIX) and status == _MEASURED_STATUS:
                # The plugin reports no shard line when the run is unsharded.
                index, count = (
                    shard_of_number.get(number, (0, 1)) if number in split else (0, 1)
                )
                runs[name] = _ShardRun(index, count, float(elapsed))
    return runs


def _test_seconds_in_log(text: str) -> dict[str, dict[str, float]]:
    """Each ``rocke_*`` entry's tests with their setup, call and teardown
    seconds summed, from the ``--durations`` reports in one shard's log."""
    by_number: dict[str, dict[str, float]] = {}
    names = {}
    for line in text.splitlines():
        if match := _DURATION.search(line):
            number, seconds, test = match.groups()
            tests = by_number.setdefault(number, {})
            tests[test] = tests.get(test, 0.0) + float(seconds)
        elif match := _RESULT.search(line):
            names[match.group(1)] = match.group(2)
    return {
        names[number]: tests
        for number, tests in by_number.items()
        if names.get(number, "").startswith(ROCKE_ENTRY_PREFIX)
    }


def _tests_run_in_log(text: str) -> dict[str, int]:
    """Each ``rocke_*`` entry's number of tests that ran, as one shard's log
    shows it: the tests each of its pytest processes (its workers and the run
    of the tests that run alone) reports in its summary line, added up."""
    by_number: dict[str, int] = {}
    names = {}
    for line in text.splitlines():
        if match := _SUMMARY.search(line):
            number, counts = match.groups()
            ran = 0
            for part in counts.split(", "):
                count, _, outcome = part.partition(" ")
                if count.isdigit() and outcome in _RAN_OUTCOMES:
                    ran += int(count)
            by_number[number] = by_number.get(number, 0) + ran
        elif match := _RESULT.search(line):
            names[match.group(1)] = match.group(2)
    return {
        names[number]: ran
        for number, ran in by_number.items()
        if names.get(number, "").startswith(ROCKE_ENTRY_PREFIX)
    }


def _cases_split_in_log(text: str) -> dict[str, int]:
    """Each ``rocke_*`` split entry's case count, as its split line in one
    shard's log gives it."""
    by_number: dict[str, int] = {}
    names = {}
    for line in text.splitlines():
        if match := _SPLIT.search(line):
            by_number[match.group(1)] = int(match.group(2))
        elif match := _RESULT.search(line):
            names[match.group(1)] = match.group(2)
    return {
        names[number]: cases
        for number, cases in by_number.items()
        if names.get(number, "").startswith(ROCKE_ENTRY_PREFIX)
    }


def _read_log(log: Path) -> str:
    opener = gzip.open if log.suffix == ".gz" else open
    with opener(log, "rt", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _whole_seconds(shard_seconds: Mapping[int, Mapping[int, list[float]]]) -> float:
    """An entry's whole time from its shard runs, grouped by shard count and
    shard: per shard count, the sum of each shard's median when every shard
    is there, else the count times the median shard; the median over counts."""
    wholes = []
    for count, by_index in shard_seconds.items():
        if set(by_index) == set(range(count)):
            wholes.append(sum(statistics.median(by_index[i]) for i in range(count)))
        else:
            every = [seconds for runs in by_index.values() for seconds in runs]
            wholes.append(count * statistics.median(every))
    return statistics.median(wholes)


def entry_seconds_from_ctest_logs(logs: Iterable[Path]) -> dict[str, float]:
    """Whole-entry seconds per ``rocke_*`` entry over ``ctest -V`` logs of CI
    shards (:func:`_whole_seconds`)."""
    samples: dict[str, dict[int, dict[int, list[float]]]] = {}
    for log in logs:
        for name, run in _shard_runs_in_log(_read_log(log)).items():
            by_index = samples.setdefault(name, {}).setdefault(run.count, {})
            by_index.setdefault(run.index, []).append(run.seconds)
    return {
        name: round(_whole_seconds(by_count), 2)
        for name, by_count in sorted(samples.items())
    }


def _reported_shards(logs: Iterable[Path]) -> dict[str, dict[int, set[int]]]:
    """Per ``rocke_*`` entry and shard count, the shards whose ``--durations``
    report the logs hold."""
    reported: dict[str, dict[int, set[int]]] = {}
    for log in logs:
        text = _read_log(log)
        runs = _shard_runs_in_log(text)
        for name in _test_seconds_in_log(text):
            if name in runs:
                run = runs[name]
                reported.setdefault(name, {}).setdefault(run.count, set()).add(
                    run.index
                )
    return reported


def slow_test_seconds_from_ctest_logs(
    logs: Iterable[Path],
) -> dict[str, dict[str, float]]:
    """Per ``rocke_*`` entry, the median seconds of each test that takes at
    least ``TEST_SECONDS_FLOOR``, over the logs whose ``--durations`` report
    shows it. A test runs in one shard of a run, so each log of one run adds
    its own tests."""
    samples: dict[str, dict[str, list[float]]] = {}
    for log in logs:
        for name, tests in _test_seconds_in_log(_read_log(log)).items():
            for test, seconds in tests.items():
                samples.setdefault(name, {}).setdefault(test, []).append(seconds)
    recorded = {}
    for name, tests in sorted(samples.items()):
        medians = {test: statistics.median(values) for test, values in tests.items()}
        slow = {
            test: round(seconds, 2)
            for test, seconds in sorted(medians.items())
            if seconds >= TEST_SECONDS_FLOOR
        }
        if slow:
            recorded[name] = slow
    return recorded


def measured_entries_from_ctest_logs(logs: Iterable[Path]) -> list[str]:
    """The ``rocke_*`` entries whose ``--durations`` reports the logs hold for
    every shard of a run of them, sorted: every test of theirs that takes at
    least ``TEST_SECONDS_FLOOR`` is then in :func:`slow_test_seconds_from_ctest_logs`.
    An entry reported on some shards only is not one, as a slow test on a
    missing shard would go unseen. The logged runs need
    ``--durations=0 --durations-min=0``: pytest leaves the faster tests out of
    its report otherwise, and an entry whose report is empty is not seen."""
    return sorted(
        name
        for name, counts in _reported_shards(logs).items()
        if any(indices == set(range(count)) for count, indices in counts.items())
    )


def entry_test_counts_from_ctest_logs(logs: Iterable[Path]) -> dict[str, int]:
    """Per ``rocke_*`` entry, the number of tests one whole run of it ran, the
    count its recorded time covers. A pytest entry's: over the logs of every
    shard of a run, the tests each passed shard run reports
    (:func:`_tests_run_in_log`), added up; the median over the runs the logs
    hold whole (a test runs in one shard and one process of a run). An entry
    the logs show on some shards only has none. A split runner that is not
    pytest prints no summary: its count is the cases its split line says the
    run splits (:func:`_cases_split_in_log`), the median over its passed shard
    runs. Any other entry has none."""
    samples: dict[str, dict[int, dict[int, list[int]]]] = {}
    split_cases: dict[str, list[int]] = {}
    for log in logs:
        text = _read_log(log)
        runs = _shard_runs_in_log(text)
        for name, ran in _tests_run_in_log(text).items():
            if name in runs:
                run = runs[name]
                by_index = samples.setdefault(name, {}).setdefault(run.count, {})
                by_index.setdefault(run.index, []).append(ran)
        for name, cases in _cases_split_in_log(text).items():
            if name in runs:
                split_cases.setdefault(name, []).append(cases)
    counts = {}
    for name, by_count in sorted(samples.items()):
        wholes = [
            sum(statistics.median(by_index[index]) for index in range(count))
            for count, by_index in by_count.items()
            if set(by_index) == set(range(count))
        ]
        if wholes:
            counts[name] = round(statistics.median(wholes))
    for name, cases in sorted(split_cases.items()):
        if name not in samples:
            counts[name] = round(statistics.median(cases))
    return dict(sorted(counts.items()))


def recorded_test_counts(
    column: Mapping[str, Any], seconds: Mapping[str, float], counts: Mapping[str, int]
) -> dict[str, int]:
    """``column``'s test counts after a ``record`` of logs that give ``seconds``
    and ``counts``: an entry whose time the logs re-record gets their count, or
    none when they hold no whole run of it (its old count described the old
    time); every other entry keeps what it had."""
    kept = {
        name: count
        for name, count in column.get("test_counts", {}).items()
        if name not in seconds
    }
    return dict(sorted({**kept, **counts}.items()))


def grown_entry_breaches(
    entry_keys: Mapping[str, ShardKeyListing | None],
    entry_times: Mapping[str, Mapping],
) -> list[str]:
    """One line per collected split entry that now selects more tests than its
    recorded time covers (the column's ``test_counts``), per column, sorted.

    The projection divides an entry's recorded time over its shards, so adding
    tests to an entry does not move it: only a time recorded from a run of the
    grown selection shows what the new tests cost. An entry without a recorded
    count, or that skips on this host (``None``), cannot be judged and is not
    a breach (:func:`uncounted_entries` names it), nor is one of
    ``ARCH_DEPENDENT_COUNT_ENTRIES``."""
    breaches = []
    for column, recorded in entry_times.items():
        counts = recorded.get("test_counts", {})
        for name, keys in sorted(entry_keys.items()):
            if (
                keys is None
                or name not in counts
                or name in ARCH_DEPENDENT_COUNT_ENTRIES
            ):
                continue
            collected = len(keys.key_of_case)
            if collected > counts[name]:
                breaches.append(
                    f"{column}: {name} selects {collected} tests, its recorded time "
                    f"covers {counts[name]}; record its time from a run of the "
                    "current tests"
                )
    return breaches


def uncounted_entries(
    entry_keys: Mapping[str, ShardKeyListing | None],
    entry_times: Mapping[str, Mapping],
) -> list[str]:
    """The collected split entries that have no recorded test count in a
    column, as ``column: name``, sorted: their growth goes unjudged until a
    ``record`` of a whole run of them gives one."""
    return [
        f"{column}: {name}"
        for column, recorded in entry_times.items()
        for name, keys in sorted(entry_keys.items())
        if keys is not None and name not in recorded.get("test_counts", {})
    ]


def large_drops(
    previous: Mapping[str, float], recorded: Mapping[str, float]
) -> list[str]:
    """One line per entry whose ``recorded`` time is below
    ``RECORD_DROP_FRACTION`` of its ``previous`` time by at least
    ``RECORD_DROP_FLOOR_SECONDS``, sorted by name. An entry without a previous
    time is new, not a drop."""
    return [
        f"{name}: {previous[name]:.2f} s -> {seconds:.2f} s"
        for name, seconds in sorted(recorded.items())
        if name in previous
        and seconds < RECORD_DROP_FRACTION * previous[name]
        and previous[name] - seconds >= RECORD_DROP_FLOOR_SECONDS
    ]


def recorded_test_seconds(
    column: Mapping[str, Any],
    test_seconds: Mapping[str, Mapping[str, float]],
    measured: Iterable[str],
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """``column``'s test seconds and measured entries after a ``record`` of
    logs that give ``test_seconds`` and fully measure ``measured``: an entry
    the logs measured gets exactly their slow tests (none if they have none),
    an entry the logs show only in part keeps its new slow tests but is no
    longer measured, and every other entry keeps what it had."""
    measured = set(measured)
    tests = {**column.get("test_seconds", {}), **test_seconds}
    for name in measured:
        tests[name] = dict(test_seconds.get(name, {}))
    shown_in_part = set(test_seconds) - measured
    still_measured = set(column.get("tests_measured", ())) - shown_in_part
    return (
        {name: dict(times) for name, times in sorted(tests.items()) if times},
        sorted(still_measured | measured),
    )


def _registration(arguments: argparse.Namespace) -> list[RegisteredEntry]:
    if arguments.listing:
        listing = json.loads(arguments.listing.read_text(encoding="utf-8"))
        return registered_entries(listing["tests"])
    return registered_entries(list_ctest_entries(arguments.ctest_dir))


def _write_entry_times(entry_times: Mapping, path: Path) -> None:
    path.write_text(json.dumps(entry_times, indent=2) + "\n", encoding="utf-8")


def _column_of(entry_times: Mapping[str, Mapping], column: str, command: str) -> dict:
    """``{column: its data}``, or a refusal naming the columns there are."""
    if column not in entry_times:
        raise KeyError(
            f"{command} failed - column={column!r}, expected one of "
            f"{sorted(entry_times)}"
        )
    return {column: entry_times[column]}


def _list_check_case(path: Path) -> int:
    """Write the check's one case to ``path`` (``LIST_KEYS_FLAG``)."""
    ShardKeyListing({_CHECK_KEY: _CHECK_KEY}, costs=_CHECK_COSTS).write(path)
    return 0


def _check_runs_here(arguments: argparse.Namespace) -> bool:
    """Whether this run of ``check`` checks: always without the shard flag;
    with it, only on the shard that keeps the check's key. With the flag it
    prints the shard lines the other split runs print."""
    if not arguments.shard_from_gtest_env:
        return True
    print(header_line(arguments.shard))
    if arguments.shard is None:
        return True
    print(arguments.shard.split_line([_CHECK_KEY], _CHECK_COSTS))
    return _CHECK_KEY in arguments.shard.keeps([_CHECK_KEY], _CHECK_COSTS)


def _check(arguments: argparse.Namespace) -> int:
    listing = list_keys_path(arguments)
    if listing is not None:
        return _list_check_case(listing)
    if not _check_runs_here(arguments):
        return 0
    entries = _registration(arguments)
    entry_times = load_entry_times(arguments.entry_times)
    column = _column_of(entry_times, arguments.column, "check")
    entry_keys = _collect_all(entries)
    not_placed = sorted(name for name, keys in entry_keys.items() if keys is None)
    if not_placed:
        print(
            "not projected per shard, as their listing skips on this host "
            "(divided evenly): " + ", ".join(not_placed)
        )
    verdicts = evaluate_tiers(entries, column, entry_keys)
    for verdict in verdicts:
        print(verdict.summary())
    seconds = column[arguments.column]["seconds"]
    for verdict in evaluate_tiers(entries, column, entry_keys, SCHEDULED_TIERS):
        print(scheduled_tier_report(verdict, entries, seconds))
    uncounted = uncounted_entries(entry_keys, column)
    if uncounted and not arguments.build_makes_engine_modules:
        print(
            "growth not judged, as no test count is recorded for them: "
            + ", ".join(uncounted)
        )
    breaches = tier_breaches(entries, column, verdicts)
    if arguments.build_makes_engine_modules:
        print(
            "growth not judged: this build makes the C++ engine's Python modules, "
            "which CI's build does not, so its entries select tests CI does not run"
        )
    else:
        breaches += grown_entry_breaches(entry_keys, column)
    for breach in breaches:
        print(f"FAIL {breach}")
    return 1 if breaches else 0


class _LoggedEntries(NamedTuple):
    """What ``record`` takes from ``ctest -V`` logs, per ``rocke_*`` entry."""

    seconds: dict[str, float]
    test_counts: dict[str, int]
    test_seconds: dict[str, dict[str, float]]
    measured: list[str]


def _recorded_from_logs(
    logs: Sequence[Path], entries: Sequence[str] | None
) -> _LoggedEntries:
    """The :class:`_LoggedEntries` of every entry ``logs`` show, or of
    ``entries`` alone (each must be in the logs)."""
    logged = _LoggedEntries(
        entry_seconds_from_ctest_logs(logs),
        entry_test_counts_from_ctest_logs(logs),
        slow_test_seconds_from_ctest_logs(logs),
        measured_entries_from_ctest_logs(logs),
    )
    if entries is None:
        return logged
    missing = sorted(set(entries) - set(logged.seconds))
    if missing:
        raise ValueError(
            f"record failed - --entry={missing}, expected entries the logs show "
            "passing"
        )
    wanted = set(entries)
    return _LoggedEntries(
        {name: value for name, value in logged.seconds.items() if name in wanted},
        {name: value for name, value in logged.test_counts.items() if name in wanted},
        {name: value for name, value in logged.test_seconds.items() if name in wanted},
        [name for name in logged.measured if name in wanted],
    )


def _record(arguments: argparse.Namespace) -> int:
    entry_times = load_entry_times(arguments.entry_times)
    seconds, counts, test_seconds, measured = _recorded_from_logs(
        arguments.logs, arguments.entries
    )
    if not seconds:
        raise ValueError(
            "record failed - logs contain no rocke_* entry times, expected "
            "`ctest -V` output of a test job"
        )
    column = entry_times.setdefault(arguments.column, {})
    drops = large_drops(column.get("seconds", {}), seconds)
    if drops and not arguments.accept_drops:
        raise ValueError(
            f"record failed - {arguments.column} drops={len(drops)}, expected no "
            f"time below {RECORD_DROP_FRACTION:g} of its previous value: "
            + "; ".join(drops)
            + "; record these entries from a log of a run that ran their tests "
            "(a run on their own target), or pass --accept-drops if they "
            "really got cheaper"
        )
    column["sources"] = recorded_sources(
        column.get("sources", {}), arguments.source, seconds
    )
    test_counts = recorded_test_counts(column, seconds, counts)
    if test_counts:
        column["test_counts"] = test_counts
    else:
        column.pop("test_counts", None)
    column["seconds"] = dict(sorted({**column.get("seconds", {}), **seconds}.items()))
    tests, tests_measured = recorded_test_seconds(column, test_seconds, measured)
    for key, value in (("test_seconds", tests), ("tests_measured", tests_measured)):
        if value:
            column[key] = value
        else:
            column.pop(key, None)
    _write_entry_times(entry_times, arguments.entry_times)
    print(
        f"recorded {len(seconds)} entries, the slow tests of {len(test_seconds)} "
        f"and every test of {len(measured)} into {arguments.column}"
    )
    return 0


def _prune(arguments: argparse.Namespace) -> int:
    entry_times = load_entry_times(arguments.entry_times)
    column = _column_of(entry_times, arguments.column, "prune")
    entries = _registration(arguments)
    if not entries:
        raise ValueError(
            "prune failed - the registration has no rocke_* entries, expected "
            "the listing of a configured rocKE test tree"
        )
    kept, dropped = pruned_column(column[arguments.column], entries)
    entry_times[arguments.column] = kept
    _write_entry_times(entry_times, arguments.entry_times)
    print(
        f"dropped {len(dropped)} unregistered entries from {arguments.column}"
        + "".join(f"\n  {name}" for name in dropped)
    )
    return 0


def _lower_ceiling(arguments: argparse.Namespace) -> int:
    entry_times = load_entry_times(arguments.entry_times)
    column = _column_of(entry_times, arguments.column, "lower-ceiling")
    [tier] = [t for t in CI_TIERS if t.label == arguments.tier]
    entries = _registration(arguments)
    untimed = untimed_entries(entries, column, tiers=[tier])
    if untimed:
        raise ValueError(
            f"lower-ceiling failed - {tier.label} untimed entries={len(untimed)}, "
            "expected 0 before a ceiling moves; " + "; ".join(untimed)
        )
    [verdict] = evaluate_tiers(entries, column, _collect_all(entries), tiers=[tier])
    lowered = lowered_ceiling(verdict)
    ceilings = entry_times[arguments.column]["ceilings"]
    if lowered is None:
        del ceilings[tier.label]
        print(f"{arguments.column} {tier.label} fits its budget; ceiling removed")
    else:
        ceilings[tier.label] = lowered
        print(f"{arguments.column} {tier.label} ceiling lowered to {lowered:.0f} s")
    if not ceilings:
        del entry_times[arguments.column]["ceilings"]
    _write_entry_times(entry_times, arguments.entry_times)
    return 0


class _KeyListing:
    """A pytest plugin that writes the selection's :class:`ShardKeyListing` to
    ``output`` once every filter has run."""

    def __init__(self, output: Path) -> None:
        self.output = output

    def pytest_collection_finish(self, session) -> None:
        items = session.items
        alone = {
            item.nodeid for item in items if item.get_closest_marker(RUN_ALONE_MARKER)
        }
        ShardKeyListing(
            key_of_case={item.nodeid: shard_key(item) for item in items},
            costs=shard_costs(items),
            worker_costs=shard_costs(
                [item for item in items if item.nodeid not in alone]
            ),
            run_alone_cases=frozenset(alone),
        ).write(self.output)


def _list_keys(arguments: argparse.Namespace) -> int:
    """Collect the pytest run ``arguments.pytest_arguments`` names into
    ``arguments.output`` (:class:`_KeyListing`). Runs in the entry's own
    working directory and environment (:func:`collect_entry_keys`)."""
    pytest_arguments = list(arguments.pytest_arguments)
    if pytest_arguments[:1] == ["--"]:
        pytest_arguments = pytest_arguments[1:]
    status = pytest.main(
        [*pytest_arguments, "--collect-only", "-q", "-p", "no:cacheprovider"],
        plugins=[_KeyListing(arguments.output)],
    )
    # An empty selection is a listing with no keys, not a failure.
    collected = status in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED)
    return 0 if collected else int(status)


def _add_registration_source(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ctest-dir", type=Path, help="list the registration here")
    source.add_argument("--listing", type=Path, help="a saved json-v1 listing")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--entry-times", type=Path, default=ENTRY_TIMES_PATH)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="fail if a shard would exceed its limit")
    check.add_argument(
        "--column",
        default=host_column(),
        help="the operating system whose registration is listed (default: this one)",
    )
    _add_registration_source(check)
    check.add_argument(
        "--build-makes-engine-modules",
        action="store_true",
        help=(
            "the build makes the C++ engine's Python modules, which CI's build "
            "does not: do not judge entries' growth against CI's test counts"
        ),
    )
    add_shard_argument(
        check,
        help="check only on the CI shard that keeps this check's one case",
        list_help="write this check's one case to this path instead of checking",
    )
    check.set_defaults(run=_check)

    record = commands.add_parser(
        "record", help="update one column's times from CI logs"
    )
    record.add_argument("--column", required=True, help="operating system, e.g. linux")
    record.add_argument("--source", required=True, help="which jobs and dates")
    record.add_argument(
        "--accept-drops",
        action="store_true",
        help=(
            f"record times below {RECORD_DROP_FRACTION:g} of their previous "
            "value too"
        ),
    )
    record.add_argument(
        "--entry",
        dest="entries",
        action="append",
        metavar="NAME",
        help="record only this entry from the logs (repeat for more)",
    )
    record.add_argument("logs", type=Path, nargs="+", help="ctest -V logs (.gz ok)")
    record.set_defaults(run=_record)

    prune = commands.add_parser(
        "prune", help="drop one column's times for entries no longer registered"
    )
    prune.add_argument("--column", required=True, help="operating system, e.g. linux")
    _add_registration_source(prune)
    prune.set_defaults(run=_prune)

    lower = commands.add_parser(
        "lower-ceiling", help="move one ceiling down to the current projection"
    )
    lower.add_argument("--column", required=True, help="operating system, e.g. linux")
    lower.add_argument(
        "--tier", required=True, choices=[tier.label for tier in CI_TIERS]
    )
    _add_registration_source(lower)
    lower.set_defaults(run=_lower_ceiling)

    list_keys = commands.add_parser(
        "list-keys",
        help="(used by check) write a pytest run's shard keys and declared costs",
    )
    list_keys.add_argument("--output", type=Path, required=True)
    list_keys.add_argument("pytest_arguments", nargs=argparse.REMAINDER)
    list_keys.set_defaults(run=_list_keys)

    arguments = parser.parse_args(argv)
    if arguments.run is _check:
        arguments.shard = shard_from_arguments(check, arguments)
    return arguments.run(arguments)


if __name__ == "__main__":
    sys.exit(main())
