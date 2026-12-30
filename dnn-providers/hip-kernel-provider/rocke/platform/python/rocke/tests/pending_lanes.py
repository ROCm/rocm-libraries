# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Every test that does not run normally, with its recorded reason: test files
that wait for a lane, measured allowances that wait for a decision, and
quarantined tests that are known to fail.

A test is out of limbo only when a CI lane runs it, or when it has an explicit,
recorded reason not to yet. This module is that record: one entry per test file,
or test, that pull-request or push CI (the quick and standard tiers) does not
run, with the lane it waits for (``rocke.tests.lanes``), why, the GitHub team
that owns it, the issue that tracks it, and the date by which it is re-decided.
``platform/tests/tools/test_pending_lanes.py`` holds the tree to it: every test
file is assigned to a CI entry or listed here, and no entry here is
stale.

Every record names a team of ``TEAMS`` (a CODEOWNERS team of its path) and an
issue (a Jira id or ``ROCm/<repo>#<number>``); "none filed yet" is refused. Its
expiry is at most ``PENDING_MAX_DAYS`` days away (``QUARANTINE_MAX_DAYS`` for a
quarantine) when it is written, so no record is set and forgotten.

Stale and expired are treated differently. A stale entry (its file is gone, or
a whole-file entry's file is in CI, or a case entry's file has left CI) always
fails the check. An expired entry of any kind fails a change that touches it
(its lines here, or its test file); other expired entries are reported as
warnings, so one record reaching its date does not turn an unrelated pull
request, or develop, red. ``--strict-expiry`` fails on every expired entry,
but no CI job passes it yet: a scheduled report of expired entries in this
repository, which never fails a build, is tracked by AICK-3631, and until it
lands expired entries are re-decided at each expiry wave (TESTING.md). An
expired quarantine keeps its test held out, and its skip reason says it has
expired, until someone re-decides it.

A pending entry waits on a lane ticket (:class:`LaneTicket`, listed in
``LANE_TICKETS``): the issue that tracks one lane's entries and the one date,
when the lane's capability is expected, by which all of them are re-decided.
The entry takes its lane, issue and expiry from the ticket:

    _GFX1250_RUNNERS = LaneTicket("AICK-1234", RUNNER_HARDWARE, "2027-02-12")

    _GFX1250_RUNNERS.waiting(
        "library/tests/test_example.py",  # relative to the rocke directory
        "its device cases need gfx1250, which no pull-request runner has",
        _LIBRARY,
    )

An entry for a file assigned to no CI entry (``whole_file=True``) covers every case
of the file, and is the file's only entry. Any other entry covers only the
cases that declare its lane where they skip (``rocke.tests.lanes.skip_until``):
a case that skips for any other reason is not covered, whatever its reason
says. A file whose cases wait for several lanes has one entry per lane.

An entry may name one test of its file instead (``node``, as a quarantine
does): it covers that test's cases whatever their skip reason, for a test that
CI does not select, or whose skip cannot name its lane:

    _SCHEDULED_TIERS.waiting(
        "library/tests/test_example.py",
        "its sweep runs only in a comprehensive-tier entry",
        _LIBRARY,
        node="test_sweep",
    )

The file-level check cannot see single cases. ``tools/limbo_audit.py`` checks
them: from the run records (``rocke.tests.run_records``) of CI lanes, it fails
on each case no lane ran that :func:`waiting_entry` finds no record for.

Measured budgets and quarantines apply to some compiler builds only; both name
them the same way (:class:`Compilers`): by LLVM major, by the llvm-project
commits of the builds, or by both.

A measured budget is the other kind of record: a test's resource check allows
one kernel the bytes the named compilers are measured to spill, while the
kernel owners decide its retune. With any other compiler the test's strict rule
holds. It carries the same reason, team, issue and expiry, and the same check
reports it stale or expired.

    MeasuredBudget(
        path="library/tests/test_example.py",  # the test file that applies it
        kernel_name="rocke_example_kernel",
        scratch_bytes=40,
        compilers=Compilers(llvm_major=24),
        reason="spills 40 B at its VGPR cap on LLVM 24; LLVM 20 spills none",
        team=_LIBRARY,
        issue="AICK-1234",
        expires="2026-12-31",
    )

A quarantined test is known to fail (a flake, or a defect that turns develop
red) and is held out of every run until it is fixed. It names one pytest item,
or every parameter of one test function, and the issue that tracks the fix. A
test that fails only on some GPU arches names them, and is held out on those
arches only; one that fails only when built by some compilers (a defect of one
compiler build) names them, and is held out only while the loaded COMGR's
compiler is one of them. The pytest roots of ``QUARANTINE_TREES`` skip it with
the reason ``quarantined: <issue>`` (``rocke.tests.quarantine``), so it stays
visible in every report; ``ROCKE_QUARANTINE=ignore`` runs it anyway. Rules
stricter than a pending entry's hold it: its expiry is at most
``QUARANTINE_MAX_DAYS`` away, and the registry may hold out at most
``QUARANTINE_CAP`` tests at once (:func:`held_out_test_count`).

    QuarantinedTest(
        test_id="platform/tests/test_example.py::test_case[gfx942]",
        issue="AICK-1234",  # a Jira id or ROCm/<repo>#<number>
        reason="fails on every run since the recorder change",
        team=_PLATFORM,
        expires="2026-12-18",
        arches=("gfx950",),  # optional: the GPU arches it fails on
        runs_files=(),  # optional: test files it runs in a child process
        compilers=Compilers(llvm_commits=("424729dba653",)),  # optional
    )

Paths, teams and issues are plain text: no links.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core.arch.target import known_arches
from .comgr import CompilerBuild
from .lanes import (
    BUILD_VARIANT,
    LANES,
    RUNNER_HARDWARE,
    SOURCE_TREE,
    TICKET,
    Lane,
    lanes_waited_for,
)
from .source_tree import source_files

__all__ = [
    "ISSUE_PATTERN",
    "LANE_TICKETS",
    "MEASURED_BUDGETS",
    "PENDING",
    "PENDING_MAX_DAYS",
    "QUARANTINED",
    "QUARANTINE_CAP",
    "QUARANTINE_MAX_DAYS",
    "QUARANTINE_SKIP_PREFIX",
    "QUARANTINE_TREES",
    "TEAMS",
    "TEST_FILE_ROOTS",
    "Compilers",
    "LaneTicket",
    "MeasuredBudget",
    "PendingTest",
    "QuarantinedTest",
    "held_out_test_count",
    "measured_budget_kernels",
    "measured_budget",
    "measured_scratch_allowance",
    "python_files_under_test_roots",
    "quarantine_entries",
    "quarantined_test",
    "tree_test_files",
    "utc_today",
    "waiting_entry",
]

# The GitHub teams a record may name: the CODEOWNERS teams of rocKE's trees.
_LIBRARY = "ROCm/rocke-lib"
_PLATFORM = "ROCm/rocke-platform"
TEAMS: tuple[str, ...] = (_LIBRARY, _PLATFORM)
# A pending entry or measured budget expires at most this many days after it is
# written; a quarantine, at most QUARANTINE_MAX_DAYS.
PENDING_MAX_DAYS = 90
QUARANTINE_MAX_DAYS = 30
# A Jira id (AICK-1234) or a GitHub issue (ROCm/rocm-libraries#123).
ISSUE_PATTERN = re.compile(r"[A-Z][A-Z0-9]+-[0-9]+|ROCm/[A-Za-z0-9._-]+#[0-9]+")


# The reasons the attention backward test files wait.
_BACKWARD_COMPREHENSIVE = (
    "exhaustive or tuning checks: registered only in the comprehensive-tier "
    "attention backward entries (rocke_library_attention_bwd_comprehensive_pytest "
    "and rocke_library_attention_bwd_gpu_exhaustive_pytest); no scheduled job "
    "runs that tier yet"
)
_BACKWARD_EXHAUSTIVE_CASES = (
    "its exhaustive cases (levers, twins and tuning values the shipped dispatch "
    "does not reach) are deselected in the pull-request entries "
    "(-m 'not exhaustive'); the comprehensive-tier attention backward entries "
    "run them"
)
_CONV_COMPREHENSIVE = (
    "registered only in comprehensive-tier conv entries "
    "(rocke_library_conv_ir_pytest, rocke_library_conv_tf32_pytest, "
    "rocke_library_conv_tf32_lowering_pytest and the forward AOT-packaging "
    "entries), which left the standard tier when the conv engines' tests took the "
    "standard shards past rocKE's 540 s share (TESTING.md S4)"
)
_HOST_COMPREHENSIVE = (
    "registered only in {}, a comprehensive-tier entry since its re-timed tests "
    "took the standard shards past rocKE's 540 s share again (TESTING.md S4)"
)
_BACKWARD_EXHAUSTIVE = (
    "in the exhaustive cohort (library/tests/_affordable_lane.py): too slow for a "
    "pull-request tier; rocke_library_attention_bwd_comprehensive_pytest runs a "
    "covering sample of it"
)
_BACKWARD_DEVICE_TWINS = (
    "per-lever device twins of the backward kernel, left out of the attention "
    "backward GPU entry; they need a GPU run on gfx942 and gfx950 first"
)


def _require_test_path(kind: str, path: str) -> None:
    if not path.endswith(".py") or path.startswith("/"):
        raise ValueError(
            f"{kind} failed - path={path!r}, expected a test file path relative "
            "to the rocke directory"
        )


def utc_today() -> datetime.date:
    """Today's date in UTC, against which records expire."""
    return datetime.datetime.now(datetime.timezone.utc).date()


def _require_reason_and_team(kind: str, subject: str, reason: str, team: str) -> None:
    """Fail unless the reason is plain text and the team one of ``TEAMS``."""
    if not reason.strip():
        raise ValueError(
            f"{kind} failed - {subject}, reason is empty, expected the recorded text"
        )
    if "://" in reason:
        raise ValueError(
            f"{kind} failed - {subject}, the reason holds a link, expected plain text"
        )
    if team not in TEAMS:
        raise ValueError(
            f"{kind} failed - {subject}, team={team!r}, expected one of {TEAMS}, "
            "the GitHub team that owns the test"
        )


def _require_recorded(
    kind: str,
    subject: str,
    reason: str,
    team: str,
    issue: str,
    expires: str,
    max_days: int,
) -> None:
    """Fail unless the reason is plain text, the team one of ``TEAMS``, the
    issue a tracked one, and expires an ISO date at most ``max_days`` away."""
    _require_reason_and_team(kind, subject, reason, team)
    _require_issue(kind, subject, issue)
    _require_expiry(kind, subject, expires, max_days)


def _require_issue(kind: str, subject: str, issue: str) -> None:
    """Fail unless ``issue`` is a tracked one: a Jira id or a GitHub issue."""
    if not ISSUE_PATTERN.fullmatch(issue):
        raise ValueError(
            f"{kind} failed - {subject}, issue={issue!r}, expected the issue that "
            "tracks it: a Jira id (AICK-1234) or ROCm/<repo>#<number>; file one "
            "first"
        )


def _require_expiry(kind: str, subject: str, expires: str, max_days: int) -> None:
    """Fail unless ``expires`` is an ISO date at most ``max_days`` away."""
    try:
        expiry = datetime.date.fromisoformat(expires)
    except ValueError:
        raise ValueError(
            f"{kind} failed - {subject}, expires={expires!r}, expected an ISO "
            "date (YYYY-MM-DD)"
        ) from None
    latest = utc_today() + datetime.timedelta(days=max_days)
    if expiry > latest:
        raise ValueError(
            f"{kind} failed - {subject}, expires={expires!r}, expected at most "
            f"{max_days} days from today ({latest.isoformat()}): re-decide it by then"
        )


@dataclass(frozen=True)
class LaneTicket:
    """The issue that tracks the pending entries waiting for one lane, and the
    one date by which they are all re-decided: when the lane's capability is
    expected, at most ``PENDING_MAX_DAYS`` away.

    Each pending entry holds its lane ticket and takes its lane, issue and
    expiry from it (:meth:`waiting`), so the lane has one date, not one per
    entry. ``LANE_TICKETS`` lists every lane ticket, and the registry check
    refuses an entry whose ticket it does not list.
    """

    issue: str
    lane: Lane
    expires: str

    def __post_init__(self) -> None:
        subject = f"issue={self.issue!r}"
        _require_issue("LaneTicket", subject, self.issue)
        if self.lane not in LANES:
            raise ValueError(
                f"LaneTicket failed - {subject}, lane={self.lane.name!r}, expected "
                "one of rocke.tests.lanes.LANES"
            )
        _require_expiry("LaneTicket", subject, self.expires, PENDING_MAX_DAYS)

    def waiting(
        self,
        path: str,
        reason: str,
        team: str,
        *,
        node: str = "",
        whole_file: bool = False,
    ) -> PendingTest:
        """The entry of ``path`` (or its test ``node``) waiting on this
        ticket."""
        return PendingTest(path, self, reason, team, node=node, whole_file=whole_file)


@dataclass(frozen=True)
class PendingTest:
    """One test file, or one test of it, waiting on a lane ticket, with its
    recorded reason; its lane, issue and expiry are its ticket's.

    ``whole_file`` says the file is assigned to no CI entry: the entry covers
    each of its cases, and is the file's only entry. Otherwise the file is
    assigned to a CI entry, and the entry covers its cases that declare its
    lane where they skip (:meth:`covers`). ``node`` names tests below the file (one case
    ``test_x[case]``, each case of ``test_x``, each test of a class ``TestX``;
    any of them below a class), as a quarantine does: the entry covers those
    cases where no CI entry selects them (not collected, or deselected), or
    where they declare its lane. No entry covers a case that skipped without
    declaring its lane.
    """

    path: str
    ticket: LaneTicket
    reason: str
    team: str
    node: str = ""
    whole_file: bool = False

    def __post_init__(self) -> None:
        _require_test_path("PendingTest", self.path)
        if not isinstance(self.ticket, LaneTicket):
            raise TypeError(
                f"PendingTest failed - path={self.path!r}, ticket={self.ticket!r}, "
                "expected a LaneTicket"
            )
        if self.node and self.whole_file:
            raise ValueError(
                f"PendingTest failed - path={self.path!r}, node={self.node!r}, "
                "whole_file=True, expected one test or the whole file"
            )
        _require_reason_and_team(
            "PendingTest", f"path={self.path!r}", self.reason, self.team
        )

    @property
    def lane(self) -> Lane:
        return self.ticket.lane

    @property
    def issue(self) -> str:
        return self.ticket.issue

    @property
    def expires(self) -> str:
        return self.ticket.expires

    def covers(
        self,
        path: str,
        node_name: str,
        reason: str | None,
        *,
        deselected: bool = False,
    ) -> bool:
        """Whether this entry records why no CI lane ran the case ``node_name``
        of ``path``, given ``reason`` and whether a CI lane ``deselected`` it
        (see :func:`waiting_entry`): for a whole file, any case of it; else a
        case whose reason declares its lane
        (``rocke.tests.lanes.lanes_waited_for``), of its file or of the test it
        names, or a case of that test no CI entry selects."""
        if path != self.path:
            return False
        if self.whole_file:
            return True
        declared = reason is not None and self.lane in lanes_waited_for(reason)
        if not self.node:
            return declared
        return _names_case(self.node, node_name) and (
            declared or reason is None or deselected
        )

    @property
    def expiry_date(self) -> datetime.date:
        return datetime.date.fromisoformat(self.expires)


# An llvm-project commit: at least 12 of its lowercase hex digits.
_LLVM_COMMIT = re.compile(r"[0-9a-f]{12,40}")


@dataclass(frozen=True)
class Compilers:
    """The compiler builds a measured budget or a quarantine applies to: those
    of LLVM major ``llvm_major``, those built from one of the llvm-project
    commits ``llvm_commits`` (each at least 12 hex digits), or, when both are
    given, those that are both. Two builds of one LLVM major can differ (one
    spills where the other does not), so a record measured on one build names
    its commit."""

    llvm_major: int | None = None
    llvm_commits: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.llvm_major is None and not self.llvm_commits:
            raise ValueError(
                "Compilers failed - llvm_major=None, llvm_commits=(), expected an "
                "LLVM major, llvm-project commits or both"
            )
        if self.llvm_major is not None and (
            isinstance(self.llvm_major, bool)
            or not isinstance(self.llvm_major, int)
            or self.llvm_major <= 0
        ):
            raise ValueError(
                f"Compilers failed - llvm_major={self.llvm_major!r}, expected a "
                "positive integer"
            )
        if not isinstance(self.llvm_commits, tuple) or not all(
            isinstance(commit, str) and _LLVM_COMMIT.fullmatch(commit)
            for commit in self.llvm_commits
        ):
            raise ValueError(
                f"Compilers failed - llvm_commits={self.llvm_commits!r}, expected a "
                "tuple of llvm-project commits, each 12 to 40 lowercase hex digits"
            )

    def include(self, build: CompilerBuild) -> bool:
        """Whether ``build`` (``rocke.tests.comgr.loaded_compiler_build()``) is
        one of these compilers; a build whose major or commit is unknown is
        none of those that name it."""
        if self.llvm_major is not None and build.llvm_major != self.llvm_major:
            return False
        return not self.llvm_commits or (
            build.llvm_commit is not None
            and build.llvm_commit.startswith(self.llvm_commits)
        )


@dataclass(frozen=True)
class MeasuredBudget:
    """The scratch bytes, or the spilled SGPRs, one test allows one kernel on
    some compilers, pending a retune. What the bytes bound is the test's own
    check: total spill, or spill above a reference build of the same kernel.
    ``sgpr_spills`` counts SGPRs spilled to VGPR lanes without scratch."""

    path: str
    kernel_name: str
    scratch_bytes: int
    # The compilers the counts were measured on; on any other the allowance is 0.
    compilers: Compilers
    reason: str
    team: str
    issue: str
    expires: str
    sgpr_spills: int = 0

    def __post_init__(self) -> None:
        _require_test_path("MeasuredBudget", self.path)
        if not self.kernel_name.strip():
            raise ValueError(
                f"MeasuredBudget failed - path={self.path!r}, kernel_name is empty, "
                "expected the exact kernel name"
            )
        for name in ("scratch_bytes", "sgpr_spills"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"MeasuredBudget failed - kernel_name={self.kernel_name!r}, "
                    f"{name}={value!r}, expected a non-negative integer"
                )
        if not self.scratch_bytes and not self.sgpr_spills:
            raise ValueError(
                f"MeasuredBudget failed - kernel_name={self.kernel_name!r}, "
                "scratch_bytes=0, sgpr_spills=0, expected a positive count"
            )
        if not isinstance(self.compilers, Compilers):
            raise TypeError(
                f"MeasuredBudget failed - kernel_name={self.kernel_name!r}, "
                f"compilers={self.compilers!r}, expected a Compilers"
            )
        _require_recorded(
            "MeasuredBudget",
            f"kernel_name={self.kernel_name!r}",
            self.reason,
            self.team,
            self.issue,
            self.expires,
            PENDING_MAX_DAYS,
        )

    @property
    def expiry_date(self) -> datetime.date:
        return datetime.date.fromisoformat(self.expires)


# The pytest roots that skip quarantined tests, relative to the rocke directory
# (rocke.tests.pytest_roots).
QUARANTINE_TREES: tuple[str, ...] = (
    "platform/tests",
    "library/tests",
    "platform/python/rocke/tests/helpers/tiling",
)
# At most this many tests are held out by quarantine at once
# (held_out_test_count), so quarantine cannot become the backlog: at the cap, a
# new quarantine needs a held-out test cleared first. An entry that names
# several tests of a class counts each of them.
QUARANTINE_CAP = 10
# A quarantined test's skip reason: this, then its issue.
QUARANTINE_SKIP_PREFIX = "quarantined: "
# Where test files live, relative to the rocke directory.
TEST_FILE_ROOTS: tuple[str, ...] = ("platform", "library")


@dataclass(frozen=True)
class QuarantinedTest:
    """One test known to fail, skipped in every run until its issue is fixed.

    ``test_id`` is the test file relative to the rocke directory, ``::`` and the
    pytest node name of a test function: ``...::test_x[gfx942]`` names one
    parameter of ``test_x``, ``...::test_x`` (or ``...::TestX::test_x``) all of
    them. A class alone is refused: one entry would hold out every test in it,
    which ``QUARANTINE_CAP`` could not count. ``tests`` names test functions of a
    class ``test_id`` names: ``("test_a", "test_b")`` on ``...::TestX`` holds
    out ``TestX::test_a`` and ``TestX::test_b``, one record for one defect
    across several tests of one class. One entry holds out each test (see
    :meth:`overlaps`), so it names every arch and compiler the test fails on.
    ``arches`` names the GPU arches it fails on, where it is held out; empty
    (the default) holds it out everywhere. ``runs_files`` names the test
    files the quarantined test runs in a child process, which it holds out
    with it. ``compilers`` names the compiler builds it fails with, and holds
    it out only while the loaded COMGR's compiler is one of them
    (``rocke.tests.comgr.loaded_compiler_build``); None (the default) holds it
    out whatever the compiler. ``params`` narrows a parametrized test to the
    cases whose parameter ids include every one of them: ``("bf16",)`` on
    ``...::test_x`` holds out ``test_x[case_a-bf16-mha]`` and
    ``test_x[case_b-bf16-gqa]``, one record for one defect across several
    cases. Each id is matched whole, between the ``-`` separators of the case's
    brackets; empty (the default) holds out every case ``test_id`` names.
    """

    test_id: str
    issue: str
    reason: str
    team: str
    expires: str
    arches: tuple[str, ...] = ()
    runs_files: tuple[str, ...] = ()
    compilers: Compilers | None = None
    params: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        path, separator, node_name = self.test_id.partition("::")
        if not separator or not node_name:
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, expected "
                "<test file>::<pytest node name>"
            )
        _require_test_path("QuarantinedTest", path)
        names_a_test = node_name.rpartition("::")[2].startswith("test_")
        if not isinstance(self.tests, tuple) or any(
            not isinstance(test, str)
            or not test.startswith("test_")
            or not test.isidentifier()
            for test in self.tests
        ):
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, "
                f"tests={self.tests!r}, expected a tuple of test function names"
            )
        if self.tests and (names_a_test or "[" in node_name):
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, "
                f"tests={self.tests!r}, expected a class whose tests they name"
            )
        if not self.tests and not names_a_test:
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, expected a "
                "test function or one of its cases, or a class with the tests it "
                "holds out; a class alone would hold out every test in it, which "
                "QUARANTINE_CAP cannot count"
            )
        if len(set(self.tests)) != len(self.tests):
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, "
                f"tests={self.tests!r}, expected each test named once"
            )
        if not path.startswith(tuple(f"{tree}/" for tree in QUARANTINE_TREES)):
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, expected a "
                f"test under one of {QUARANTINE_TREES}, whose pytest roots skip "
                "quarantined tests"
            )
        _require_recorded(
            "QuarantinedTest",
            f"test_id={self.test_id!r}",
            self.reason,
            self.team,
            self.issue,
            self.expires,
            QUARANTINE_MAX_DAYS,
        )
        if not isinstance(self.arches, tuple) or not set(self.arches) <= set(
            known_arches()
        ):
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, "
                f"arches={self.arches!r}, expected a tuple of known gfx arches"
            )
        if not isinstance(self.runs_files, tuple):
            raise TypeError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, runs_files="
                f"{self.runs_files!r}, expected a tuple of test file paths"
            )
        for child in self.runs_files:
            _require_test_path("QuarantinedTest", child)
        if self.compilers is not None and not isinstance(self.compilers, Compilers):
            raise TypeError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, "
                f"compilers={self.compilers!r}, expected a Compilers or None"
            )
        if not isinstance(self.params, tuple) or any(
            not isinstance(param, str) or not param or "-" in param or "[" in param
            for param in self.params
        ):
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, "
                f"params={self.params!r}, expected a tuple of whole parameter ids"
            )
        if self.params and "[" in node_name:
            raise ValueError(
                f"QuarantinedTest failed - test_id={self.test_id!r}, "
                f"params={self.params!r}, expected a test without parameters to "
                "narrow"
            )

    @property
    def path(self) -> str:
        """The test file, relative to the rocke directory."""
        return self.test_id.partition("::")[0]

    @property
    def node_name(self) -> str:
        """The pytest node name after the file: ``[Class::]test[params]``, or
        the class ``tests`` names tests of."""
        return self.test_id.partition("::")[2]

    @property
    def test_nodes(self) -> tuple[str, ...]:
        """The pytest node names of the tests or cases this entry names:
        ``node_name``, or each of ``tests`` below it."""
        if not self.tests:
            return (self.node_name,)
        return tuple(f"{self.node_name}::{test}" for test in self.tests)

    @property
    def expiry_date(self) -> datetime.date:
        return datetime.date.fromisoformat(self.expires)

    def holds_out_on(self, arch: str | None) -> bool:
        """Whether this entry holds its test out on a GPU of ``arch`` (None: no
        GPU): always when it names no arches, else only on one it names."""
        return not self.arches or arch in self.arches

    def holds_out_with(self, build: CompilerBuild) -> bool:
        """Whether this entry holds its test out when the loaded compiler is
        ``build``: always when it names no compilers, else only for one of
        them (:meth:`Compilers.include`)."""
        return self.compilers is None or self.compilers.include(build)

    def overlaps(self, other: QuarantinedTest) -> bool:
        """Whether this entry and ``other`` may hold out the same item: same
        file, and one names the other's test or case, whatever their
        ``params``, ``arches`` and ``compilers``. Each item is held out by at
        most one entry, so the one that covers it decides where and with which
        compilers: a test that fails on two arches names both in one entry."""
        return self.path == other.path and any(
            _names_case(mine, theirs) or _names_case(theirs, mine)
            for mine in self.test_nodes
            for theirs in other.test_nodes
        )

    def covers(self, path: str, node_name: str) -> bool:
        """Whether this entry quarantines the item ``node_name`` of ``path``."""
        if path != self.path or not any(
            _names_case(test, node_name) for test in self.test_nodes
        ):
            return False
        if not self.params:
            return True
        _, bracket, ids = node_name.partition("[")
        return bool(bracket) and set(self.params) <= set(ids[:-1].split("-"))


def _names_case(test: str, node_name: str) -> bool:
    """Whether the test node name ``test`` names the pytest item ``node_name``:
    ``test_x[case]`` that case, ``test_x`` each of its cases, a class each test
    below it (any of them below a class)."""
    return (
        node_name == test
        or node_name.startswith(f"{test}::")
        or ("[" not in test and node_name.startswith(f"{test}["))
    )


def quarantined_test(
    path: str,
    node_name: str,
    *,
    quarantined: Sequence[QuarantinedTest] | None = None,
) -> QuarantinedTest | None:
    """The entry of ``quarantined`` (None: ``QUARANTINED``) for the pytest
    item ``node_name`` of the test file ``path`` (relative to the rocke
    directory), or None. No two entries overlap
    (:meth:`QuarantinedTest.overlaps`; the registry check refuses them), so at
    most one covers the item."""
    return next(
        (
            entry
            for entry in quarantine_entries(quarantined)
            if entry.covers(path, node_name)
        ),
        None,
    )


def quarantine_entries(
    quarantined: Sequence[QuarantinedTest] | None = None,
) -> Sequence[QuarantinedTest]:
    """``quarantined``, or the registry's ``QUARANTINED`` when it is None: the
    entries a quarantine lookup searches."""
    return QUARANTINED if quarantined is None else quarantined


def held_out_test_count(entries: Iterable[QuarantinedTest]) -> int:
    """How many tests ``entries`` hold out, the number ``QUARANTINE_CAP``
    limits: each test function or case an entry names
    (:attr:`QuarantinedTest.test_nodes`), so an entry that names several
    tests of a class counts each of them."""
    return sum(len(entry.test_nodes) for entry in entries)


def _waiting(
    ticket: LaneTicket,
    reason: str,
    team: str,
    *paths: str,
    whole_file: bool = False,
) -> tuple[PendingTest, ...]:
    """One entry per path, all waiting on ``ticket`` for the same reason."""
    return tuple(
        ticket.waiting(path, reason, team, whole_file=whole_file) for path in paths
    )


def _waiting_tests(
    ticket: LaneTicket, reason: str, team: str, path: str, *nodes: str
) -> tuple[PendingTest, ...]:
    """One entry per test of the file ``path``, all waiting on ``ticket`` for
    the same reason."""
    return tuple(ticket.waiting(path, reason, team, node=node) for node in nodes)


# The attention backward device twins left out of the library GPU entries.
_ATTENTION_BWD_ENTRIES = LaneTicket("AICK-3662", TICKET, "2027-02-26")
# The cases that take torch tensors or capture a graph, until they run without
# torch.
_TORCH_CASES = LaneTicket("AICK-3408", TICKET, "2027-01-08")
# The runtime's torch interop cases.
_RUNTIME_TORCH_INTEROP = LaneTicket("AICK-3409", TICKET, "2027-01-08")
# The device cases that need a gfx950 GPU.
_GFX950_RUNNERS = LaneTicket("AICK-3411", RUNNER_HARDWARE, "2027-02-09")
# The device cases that need another GPU no pull-request runner has: gfx1250,
# gfx1151, gfx1200, gfx1201, gfx90a, or a second GPU; also the files whose cases
# need gfx950 and one of those, re-decided when the last of their GPUs lands.
_OTHER_RUNNERS = LaneTicket("AICK-3469", RUNNER_HARDWARE, "2027-02-16")
# The cases that need what CI's build or test step lacks: the C++ engine's
# Python modules or shared library, the LLVM tools, optional packages.
_BUILD_VARIANT_TOOLS = LaneTicket("AICK-3468", BUILD_VARIANT, "2027-01-29")
# The cases that run only in a source checkout (run_all.py).
_SOURCE_CHECKOUT = LaneTicket("AICK-3470", SOURCE_TREE, "2027-01-22")
# The cases that run only in a comprehensive-tier entry or the exhaustive
# cohort, and the cases kept on purpose until what they check exists.
_SCHEDULED_TIERS = LaneTicket("AICK-3471", TICKET, "2027-01-15")
LANE_TICKETS: tuple[LaneTicket, ...] = (
    _ATTENTION_BWD_ENTRIES,
    _TORCH_CASES,
    _RUNTIME_TORCH_INTEROP,
    _GFX950_RUNNERS,
    _OTHER_RUNNERS,
    _BUILD_VARIANT_TOOLS,
    _SOURCE_CHECKOUT,
    _SCHEDULED_TIERS,
)


PENDING: tuple[PendingTest, ...] = (
    *_waiting(
        _SCHEDULED_TIERS,
        _BACKWARD_COMPREHENSIVE,
        _LIBRARY,
        "library/tests/test_attention_bwd_access.py",
        "library/tests/test_attention_bwd_dq_levers.py",
        "library/tests/test_attention_bwd_exhaustive_sample.py",
        "library/tests/test_attention_bwd_hsaco_cache.py",
        "library/tests/test_attention_bwd_perf_gate.py",
        "library/tests/test_attention_bwd_rocke_arm.py",
        "library/tests/test_attention_bwd_stage_sample.py",
        "library/tests/test_attention_bwd_sweep.py",
        "library/tests/test_attention_bwd_xt.py",
        whole_file=True,
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        _BACKWARD_EXHAUSTIVE_CASES,
        _LIBRARY,
        "library/tests/test_attention_bwd_numeric.py",
        "library/tests/test_attention_dense_bwd_numeric.py",
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        _BACKWARD_EXHAUSTIVE,
        _LIBRARY,
        "library/tests/test_attention_bwd_agpr_probe.py",
        "library/tests/test_attention_bwd_epilogue.py",
        "library/tests/test_attention_bwd_ir_golden.py",
        "library/tests/test_attention_bwd_ring.py",
        "library/tests/test_attention_bwd_transpose_probe.py",
        "library/tests/test_attention_bwd_valu.py",
        "library/tests/test_attention_bwd_xt_probe.py",
        "library/tests/test_barrier_fence_parity_emit.py",
        "library/tests/test_attention_bwd_barrier_fence.py",
        "library/tests/test_attention_bwd_dq.py",
        "library/tests/test_attention_bwd_dq_sched.py",
        "library/tests/test_attention_bwd_ir.py",
        "library/tests/test_attention_bwd_ring_sched.py",
        "library/tests/test_attention_bwd_sched_body.py",
        "library/tests/test_attention_bwd_split.py",
        "library/tests/test_attention_bwd_split_sched.py",
        "library/tests/test_attention_bwd_unified.py",
        whole_file=True,
    ),
    *_waiting(
        _ATTENTION_BWD_ENTRIES,
        _BACKWARD_DEVICE_TWINS,
        _LIBRARY,
        "library/tests/test_attention_bwd_aux_numeric.py",
        "library/tests/test_attention_bwd_gemm_numeric.py",
        "library/tests/test_attention_bwd_ring_numeric.py",
        "library/tests/test_attention_bwd_sched_numeric.py",
        "library/tests/test_attention_bwd_split_numeric.py",
        "library/tests/test_attention_bwd_valu_numeric.py",
        "library/tests/test_attention_bwd_tiles_numeric.py",
        whole_file=True,
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        "registered only in comprehensive-tier entries (runner contract, worker "
        "integration); triage proposes the standard tier",
        _LIBRARY,
        "library/tests/test_library_test_tiers.py",
        whole_file=True,
    ),
    *_waiting(
        _TORCH_CASES,
        "its torch-caller cases bind torch GPU tensors, as the production callers do, "
        "and skip without torch (the DeviceArray cases run)",
        _LIBRARY,
        "library/tests/sdpa/test_dense_sdpa_numeric.py",
        "library/tests/sdpa/test_unified_sdpa_numeric.py",
    ),
    *_waiting(
        _TORCH_CASES,
        "its graph-replay case captures through torch and skips without it",
        _LIBRARY,
        "library/tests/test_attention_unified_lse_numeric.py",
    ),
    *_waiting(
        _TORCH_CASES,
        "its torch-caller cases (graph replay, the concurrent workspace on torch "
        "streams and in graphs, the prepared decode lifecycle under graph capture) "
        "take torch tensors and skip without torch; their device-array ports run",
        _LIBRARY,
        "library/tests/test_strided_kv_decode_numeric.py",
    ),
    _TORCH_CASES.waiting(
        "library/tests/test_strided_kv_decode.py",
        "its torch-caller case binds torch tensors, as the production callers do, "
        "and skips without torch (the DeviceArray case runs)",
        _LIBRARY,
    ),
    _TORCH_CASES.waiting(
        "library/tests/test_attention_builds.py",
        "its parity-harness timer cases load a builder whose reference imports "
        "torch at module scope, and skip without torch",
        _LIBRARY,
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        "its exhaustive cases are deselected in CI (-m 'not exhaustive'); no job runs "
        "the exhaustive cohort yet",
        _LIBRARY,
        "library/tests/test_kernel_label.py",
        "library/tests/test_selector_cpp_parity.py",
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        _CONV_COMPREHENSIVE,
        _LIBRARY,
        "library/tests/test_benchmark_tf32_plumbing.py",
        "library/tests/test_ceil_div_callers.py",
        "library/tests/test_conv_dgrad_tf32.py",
        "library/tests/test_conv_fwd_tf32.py",
        "library/tests/test_conv_ir_golden.py",
        "library/tests/test_conv_platform_regressions.py",
        "library/tests/test_conv_split_k.py",
        "library/tests/test_conv_split_k_planner.py",
        "library/tests/test_conv_split_k_wgrad.py",
        "library/tests/test_conv_tf32_register_guard.py",
        "library/tests/test_conv_tf32_validate_gate.py",
        "library/tests/test_conv_wgrad_tf32.py",
        "library/tests/test_convolution_forward_aot_packaging.py",
        "library/tests/test_convolution_forward_aot_packaging_gfx942.py",
        "library/tests/test_direct_tf32_plumbing.py",
        "library/tests/test_launch_limits.py",
        "library/tests/test_verify_dsl_docs_conv.py",
        whole_file=True,
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        _HOST_COMPREHENSIVE.format("rocke_library_attention_bwd_cpu_pytest"),
        _LIBRARY,
        "library/tests/dispatch/attention_bwd/test_dense_tuning_registry.py",
        "library/tests/dispatch/attention_bwd/test_gfx950_tuning.py",
        "library/tests/dispatch/attention_bwd/test_known_wrong_knobs.py",
        "library/tests/dispatch/attention_bwd/test_registry.py",
        "library/tests/dispatch/attention_bwd/test_serving_policy.py",
        "library/tests/dispatch/attention_bwd/test_tuned_table_import_check.py",
        "library/tests/dispatch/attention_bwd/test_tuned_tables.py",
        "library/tests/dispatch/attention_bwd/test_tuning_registry.py",
        "library/tests/dispatch/attention_bwd/test_unified_tuning.py",
        "library/tests/test_attention_bwd.py",
        "library/tests/test_attention_bwd_addr.py",
        "library/tests/test_attention_bwd_aux.py",
        "library/tests/test_attention_bwd_band.py",
        "library/tests/test_attention_bwd_barrier_merge.py",
        "library/tests/test_attention_bwd_bench.py",
        "library/tests/test_attention_bwd_caps.py",
        "library/tests/test_attention_bwd_comgr.py",
        "library/tests/test_attention_bwd_compile.py",
        "library/tests/test_attention_bwd_dispatch.py",
        "library/tests/test_attention_bwd_frag.py",
        "library/tests/test_attention_bwd_fwd_chain.py",
        "library/tests/test_attention_bwd_host_checks.py",
        "library/tests/test_attention_bwd_kernel_cases.py",
        "library/tests/test_attention_bwd_lds.py",
        "library/tests/test_attention_bwd_mirror.py",
        "library/tests/test_attention_bwd_noatomic.py",
        "library/tests/test_attention_bwd_paged_guard.py",
        "library/tests/test_attention_bwd_plan.py",
        "library/tests/test_attention_bwd_refusals.py",
        "library/tests/test_attention_bwd_run.py",
        "library/tests/test_attention_bwd_sched.py",
        "library/tests/test_attention_bwd_shared_helpers.py",
        "library/tests/test_attention_bwd_sinks.py",
        "library/tests/test_attention_bwd_tiles.py",
        "library/tests/test_attention_bwd_unified_plan.py",
        "library/tests/test_attention_bwd_unit_ops.py",
        "library/tests/test_attention_bwd_worklist.py",
        "library/tests/test_attention_dense_bwd.py",
        "library/tests/test_attention_dense_bwd_ir.py",
        "library/tests/test_attention_dense_bwd_split.py",
        "library/tests/test_lse_store_ir.py",
        whole_file=True,
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        _HOST_COMPREHENSIVE.format("rocke_library_gdn_pytest"),
        _LIBRARY,
        "library/tests/dispatch/gdn/test_cli_args.py",
        "library/tests/dispatch/gdn/test_gate_rules.py",
        "library/tests/dispatch/gdn/test_gfx950_prefill_wiring.py",
        "library/tests/dispatch/gdn/test_gfx950_registry.py",
        "library/tests/dispatch/gdn/test_gfx950_wiring.py",
        "library/tests/dispatch/gdn/test_tuning_contract.py",
        "library/tests/dispatch/kda/test_gfx942_wiring.py",
        "library/tests/dispatch/kda/test_gfx950_wiring.py",
        "library/tests/test_family_lowering.py",
        "library/tests/test_gdn_decode_defaults_report.py",
        "library/tests/test_gdn_decode_fused.py",
        "library/tests/test_gdn_decode_golden.py",
        "library/tests/test_gdn_decode_i32_span.py",
        "library/tests/test_gdn_decode_knobs.py",
        "library/tests/test_gdn_decode_load_order.py",
        "library/tests/test_gdn_decode_prepare.py",
        "library/tests/test_gdn_decode_spec.py",
        "library/tests/test_gdn_decode_table_sweep.py",
        "library/tests/test_gdn_prefill_decay_guard.py",
        "library/tests/test_kda_chunkwise_gfx942_spec.py",
        "library/tests/test_kda_chunkwise_spec.py",
        "library/tests/test_kda_decode_benchmark.py",
        "library/tests/test_kda_decode_reference.py",
        "library/tests/test_kda_decode_resources.py",
        "library/tests/test_kda_gfx942_golden.py",
        "library/tests/test_kda_gfx950_golden.py",
        "library/tests/test_kda_hostpack.py",
        "library/tests/test_kda_i32_span_gfx942.py",
        "library/tests/test_kda_launch_guards_gfx950.py",
        whole_file=True,
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_conv_dgrad_correctness.py",
        "its full-sample class is exhaustive: the pull-request entries deselect it "
        "(-m 'not exhaustive') and rocke_library_conv_dgrad_sweep_gpu_pytest, a "
        "comprehensive-tier entry, runs it",
        _LIBRARY,
        node="TestConvDgradCorrectnessFullSample",
    ),
    *_waiting_tests(
        _SCHEDULED_TIERS,
        "a slow direct dgrad case left out of the pull-request tier, which runs its "
        "shape in the other dtype: the pull-request entries deselect it "
        "(-m 'not exhaustive') and rocke_library_conv_dgrad_sweep_gpu_pytest, a "
        "comprehensive-tier entry, runs it",
        _LIBRARY,
        "library/tests/test_direct_conv_correctness.py",
        "TestDirectConvDgradCorrectness::test_dgrad[bf16-dg_asym_cpg16_kpg32_g4]",
        "TestDirectConvDgradCorrectness::test_dgrad[fp16-dg_32c_N2H8W8_g8]",
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_conv_direct_nongrouped_tf32.py",
        "the sweep sampler runs only in rocke_library_conv_sweep_gpu_pytest, a "
        "comprehensive-tier entry",
        _LIBRARY,
        node="TestNongroupedF32Gpu::test_sweep_candidates",
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_conv_instance_health.py",
        "it compiles every conv catalog instance for every arch (about 1,500 "
        "compiles): it runs only in rocke_library_conv_instance_health_pytest, a "
        "comprehensive-tier entry",
        _LIBRARY,
        whole_file=True,
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_conv_blocks_tooling.py",
        "the conv block benchmark tooling checks run only in "
        "rocke_library_conv_blocks_tooling_pytest, a comprehensive-tier entry, "
        "until their time is recorded for the standard tier",
        _LIBRARY,
        whole_file=True,
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_conv_instance_allocation.py",
        "it compiles every kernel of every conv catalog instance's launch plan "
        "for every arch (one compile per kernel, each in a child process): it runs "
        "only in rocke_library_conv_instance_allocation_pytest, a "
        "comprehensive-tier entry",
        _LIBRARY,
        whole_file=True,
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_conv_gfx950_wip_cells_numeric.py",
        "it builds about 900 conv kernels and needs gfx950: it runs only in "
        "rocke_library_conv_gfx950_wip_gpu_pytest, a comprehensive-tier entry",
        _LIBRARY,
        whole_file=True,
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_conv_instance_numeric.py",
        "it builds and launches every conv catalog instance: it runs only in "
        "rocke_library_conv_instance_gpu_pytest, a comprehensive-tier entry",
        _LIBRARY,
        whole_file=True,
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_attention_tiled_cache_key.py",
        "the invariant sweep runs only in "
        "rocke_library_attention_cache_key_sweep_pytest, a comprehensive-tier entry",
        _LIBRARY,
        node="test_key_matches_build_identity",
    ),
    _SCHEDULED_TIERS.waiting(
        "library/tests/test_attention_tiled_2d_gfx950_biased_numeric.py",
        "the score-modifier mixes run only in "
        "rocke_library_attention_biased_mixes_gpu_pytest, a comprehensive-tier entry, "
        "and need gfx950",
        _LIBRARY,
        node="test_modifier_mixes",
    ),
    _TORCH_CASES.waiting(
        "library/tests/test_conv_winograd_fwd_gpu.py",
        "its graph mode captures the transform chain into a HIP graph, which needs a "
        "rocKE graph primitive; graph replay is decided with its users",
        _LIBRARY,
        node="test_winograd_fwd_gpu_pipeline_modes[graph_merge_chunks_f2]",
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        "registered only in rocke_tiling_visualization_pytest, a slow, low-importance "
        "comprehensive-tier entry; no scheduled job runs that tier yet",
        _PLATFORM,
        "platform/python/rocke/tests/helpers/tiling/visualization/test_auto_pipeline.py",
        "platform/python/rocke/tests/helpers/tiling/visualization/test_block_diagram.py",
        "platform/python/rocke/tests/helpers/tiling/visualization/test_layout_render.py",
        "platform/python/rocke/tests/helpers/tiling/visualization/test_layout_visualizer.py",
        whole_file=True,
    ),
    *_waiting(
        _SCHEDULED_TIERS,
        "registered only in rocke_heuristics_pytest, a comprehensive-tier entry; no "
        "scheduled job runs that tier yet, and one that does installs the packages of "
        "rocke/heuristics/tests/requirements.txt (without them the cases skip, "
        "waiting for build-variant)",
        _PLATFORM,
        "platform/python/rocke/heuristics/tests/test_data_pipeline.py",
        "platform/python/rocke/heuristics/tests/test_evaluate.py",
        "platform/python/rocke/heuristics/tests/test_feature_engine.py",
        "platform/python/rocke/heuristics/tests/test_feature_engine_grouped_conv.py",
        "platform/python/rocke/heuristics/tests/test_feature_parity.py",
        "platform/python/rocke/heuristics/tests/test_predict.py",
        "platform/python/rocke/heuristics/tests/test_search.py",
        "platform/python/rocke/heuristics/tests/test_train.py",
        whole_file=True,
    ),
    *_waiting(
        _TORCH_CASES,
        "its torch cases exercise a torch API of rocKE (torch tensor inputs, "
        "torch custom ops) and skip without torch",
        _PLATFORM,
        "platform/tests/instances/test_gfx1250_qwen_integration.py",
        "platform/tests/test_rocke.py",
    ),
    _TORCH_CASES.waiting(
        "platform/tests/instances/test_rocke_numeric.py",
        "FusedMoeForward takes torch tensors, so its forward parity case skips "
        "without torch",
        _PLATFORM,
        node="TestNumericVerification::test_moe_e2e_forward",
    ),
    *_waiting(
        _RUNTIME_TORCH_INTEROP,
        "its torch cases exercise the runtime's torch interop and skip without torch",
        _PLATFORM,
        "platform/tests/runtime/test_device_array.py",
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "source-tree only: it reads cpp/, tools/ or dsl_docs/, or needs a native "
        "build, so the install leaves it out or it skips there; run_all.py runs it",
        _LIBRARY,
        "library/tests/test_attention_bwd_counted_sync.py",
        "library/tests/test_attention_bwd_resources.py",
        "library/tests/test_dsl_probe_attention_demos.py",
        whole_file=True,
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "it checks tools/static_analysis/static_analysis_checks.py over the files git "
        "lists, which the installed test tree has neither of; run_all.py runs it",
        _LIBRARY,
        "library/tests/test_static_analysis_checks.py",
        whole_file=True,
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "its source-tree cases (they read platform tools, C++ sources, docs or the "
        "git history, which the installed test tree omits) skip in CI; run_all.py "
        "runs them",
        _LIBRARY,
        "library/tests/test_reference_common.py",
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "its cases that read the hip-kernel-provider source tree or export the rocKE "
        "source tree to a subprocess skip in the installed test tree; run_all.py runs "
        "them",
        _LIBRARY,
        "library/tests/test_attention_dense_decode.py",
        "library/tests/test_attention_dense_strided_ab_dryrun.py",
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "source-tree only: it reads cpp/, tools/ or dsl_docs/, or needs a native "
        "build, so the install leaves it out or it skips there; run_all.py runs it",
        _PLATFORM,
        "platform/python/rocke/benchmark/perf/tests/test_wavescope_pmc.py",
        "platform/tests/instances/differential/test_canonical_text.py",
        "platform/tests/instances/differential/test_check_byte_identity_progress.py",
        "platform/tests/instances/differential/test_check_native_golden.py",
        "platform/tests/instances/differential/test_gate_verdict.py",
        "platform/tests/instances/differential/test_gfx950_scaled_mfma_emit.py",
        "platform/tests/instances/differential/test_golden_store.py",
        "platform/tests/instances/differential/test_native_emitter_stdio.py",
        "platform/tests/test_engine_linkage.py",
        "platform/tests/test_gpu_references.py",
        "platform/tests/tools/test_arch_domain_artifact.py",
        "platform/tests/tools/test_check_mma_catalog.py",
        "platform/tests/tools/test_dsl_probes.py",
        "platform/tests/tools/test_lds_analyzer.py",
        "platform/tests/tools/test_wavescope_sidecar.py",
        whole_file=True,
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "its cases check cmake/make_pyenv.py, which sits beside the platform tree and "
        "is not installed, so they skip in CI; run_all.py runs them",
        _PLATFORM,
        "platform/tests/tools/test_make_pyenv.py",
    ),
    _SOURCE_CHECKOUT.waiting(
        "platform/tests/portable_ir/test_portable_ir.py",
        "it carries the integration marker, which the installed entries deselect "
        "with -m 'not integration'; run_all.py runs it",
        _PLATFORM,
        node="test_parity_matrix",
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "every test carries the integration marker (pytestmark), which the installed "
        "entries deselect with -m 'not integration'; run_all.py runs it",
        _PLATFORM,
        "platform/tests/tools/test_provider_install_contract.py",
        "platform/tests/tools/test_sdpa_asset_cmake_contract.py",
        whole_file=True,
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "its source-tree cases (they read platform tools, C++ sources, docs or the "
        "git history, which the installed test tree omits) skip in CI; run_all.py "
        "runs them",
        _PLATFORM,
        "platform/python/rocke/portable_ir/tests/test_freshness.py",
        "platform/python/rocke/portable_ir/tests/test_recording_builder.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_dtypes.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_issuable_pairs.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_issue.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_k_coupling.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_operand_feed.py",
        "platform/python/rocke/tests/helpers/tiling/tensor_transforms/test_accesses.py",
        "platform/python/rocke/tests/helpers/tiling/traits/test_mma_backend_coverage.py",
        "platform/tests/core/test_arch_domain_lane.py",
        "platform/tests/core/test_integer_wmma_signedness.py",
        "platform/tests/instances/test_gemm_kloop_tdm.py",
        "platform/tests/instances/test_gfx950_attention_tiled_2d_prologue.py",
        "platform/tests/numeric/test_f64_gemm_numeric.py",
        "platform/tests/portable_ir/test_recipe_roller.py",
        "platform/tests/support/test_assets.py",
        "platform/tests/test_library_reach.py",
        "platform/tests/tools/test_cmake_test_registration.py",
        "platform/tests/tools/test_emitter_pair_hook_files.py",
        "platform/tests/tools/test_gen_arch_domain_cpp.py",
        "platform/tests/tools/test_gen_cxx_keywords_cpp.py",
        "platform/tests/tools/test_golden_tool.py",
        "platform/tests/tools/test_precommit_hooks.py",
        "platform/tests/tools/test_run_all.py",
        "platform/tests/tools/test_run_build_tree_ctest.py",
        "platform/tests/tools/test_run_checks.py",
        "platform/tests/tools/test_run_hook_on_deletion.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "C++ engine parity checks that need the rocke_engine module; every case skips "
        "without it, and no CI build makes it (a provider build does not set "
        "ROCKE_BUILD_PYBIND)",
        _LIBRARY,
        "library/tests/test_attention_routing_cpp_parity.py",
        "library/tests/test_attention_selector_cpp_parity.py",
        "library/tests/test_attention_spec_cpp_parity.py",
        "library/tests/test_selector_cpp_parity.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's shared library (librocke) skip "
        "where the build installs none (the Windows provider build)",
        _LIBRARY,
        "library/tests/test_attention_bwd_ir_cpp_parity.py",
        "library/tests/test_attention_bwd_lds_alignment.py",
        "library/tests/test_gdn_decode_ir_cpp_parity.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's Python modules (rocke_engine, "
        "rocke_library_engine) skip in CI, whose build's Python has no pybind11 to "
        "build them; its cases that read the code object need llvm-objdump, which the "
        "CI test step does not put on PATH",
        _LIBRARY,
        "library/tests/test_attention_tiled_3d_kv_cache_policy.py",
        "library/tests/test_conv_direct_nongrouped_tf32.py",
        "library/tests/test_conv_direct_tf32_mfma.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's Python modules (rocke_engine, "
        "rocke_library_engine) skip in CI, whose build's Python has no pybind11 to "
        "build them",
        _LIBRARY,
        "library/tests/test_attention_4warp_gqa_cpp_parity.py",
        "library/tests/test_attention_additive_bias_routes.py",
        "library/tests/test_attention_binding_spec_fields.py",
        "library/tests/test_attention_tiled_3d_kv_lds_swizzle.py",
        "library/tests/test_attention_tiled_3d_running_max.py",
        "library/tests/test_attention_tiled_3d_wave_page_id_load.py",
        "library/tests/test_attention_tiled_cpp_entry_guards.py",
        "library/tests/test_attn_tiled_2d_gfx950_k_lds_read.py",
        "library/tests/test_conv_engine_bridge_sched.py",
        "library/tests/test_conv_fwd_split_k.py",
        "library/tests/test_conv_implicit_gemm_gfx950_variants.py",
        "library/tests/test_conv_implicit_gemm_vector_width.py",
        "library/tests/test_conv_wgrad_prefetch_global_regs.py",
        "library/tests/test_conv_wgrad_streamk.py",
        "library/tests/test_conv_winograd_gemm_wmma.py",
        "library/tests/test_conv_winograd_gen_cpu.py",
        "library/tests/test_direct_dgrad_pp_mfma.py",
        "library/tests/test_direct_fwd_flex_mfma.py",
        "library/tests/test_direct_fwd_flex_knobs.py",
        "library/tests/test_direct_fwd_pp_mfma.py",
        "library/tests/test_direct_fwd_rr_tap1d.py",
        "library/tests/test_strided_kv_decode.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's Python modules (rocke_engine, "
        "rocke_library_engine) skip in CI, whose build's Python has no pybind11 to "
        "build them; its cases that lower through the C++ engine's shared library "
        "(librocke) skip where the build installs none (the Windows provider build)",
        _LIBRARY,
        "library/tests/test_attention_ir_cpp_parity.py",
        "library/tests/test_conv_direct_grouped_backend_parity.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that read code objects need llvm-objdump, which the CI test step "
        "does not put on PATH",
        _LIBRARY,
        "library/tests/test_attention_tiled_3d_reduce_lds.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's Python module (rocke_engine) "
        "skip in CI, whose build's Python has no pybind11 to build it",
        _LIBRARY,
        "library/tests/test_attention_tiled_3d_scalar_reduce.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases whose subject is the hipcc compile route need hipcc, which the CI "
        "test image does not have",
        _LIBRARY,
        "library/tests/test_attention_additive_bias_gfx950_numeric.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's library module "
        "(rocke_library_engine) skip in CI, whose build's Python has no pybind11 to "
        "build it",
        _LIBRARY,
        "library/tests/test_attention_dense_gfx950_binding.py",
        "library/tests/test_dgrad_smallc_mfma.py",
        "library/tests/test_attention_dense_gfx942_binding.py",
        "library/tests/test_attention_dense_paged_launch.py",
        "library/tests/test_dgrad_stem_wmma.py",
        "library/tests/test_direct_dgrad_wmma.py",
        "library/tests/test_direct_dw_fwd_wmma.py",
        "library/tests/test_direct_fwd_gstream_wmma.py",
        "library/tests/test_direct_fwd_tapouter_wmma.py",
        "library/tests/test_direct_fwd_wmma.py",
        "library/tests/test_fwd_small_mfma.py",
        "library/tests/test_fwd_small_wmma.py",
        "library/tests/test_img2col_spec.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "requires rocke_library_engine (non-skipping C++ bridge test); registered "
        "under ROCKE_BUILD_PYBIND=ON, which CI's build Python lacks pybind11 to enable",
        _LIBRARY,
        "library/tests/test_gfx942_kda_chunkwise_cpp_bridge.py",
        "library/tests/test_gfx950_kda_chunkwise_cpp_bridge.py",
        "library/tests/test_gfx950_gdn_decode_cpp_bridge.py",
        whole_file=True,
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's Python modules (rocke_engine, "
        "rocke_library_engine) skip in CI, whose build's Python has no pybind11 to "
        "build them; its cases that lower through the C++ engine's shared library "
        "(librocke) skip where the build installs none (the Windows provider build)",
        _PLATFORM,
        "platform/tests/core/test_arch_domain_lane.py",
        "platform/tests/core/test_gfx950_scaled_mfma.py",
        "platform/tests/core/test_mx_scale_decode.py",
        "platform/tests/core/test_tf32.py",
        "platform/tests/support/test_engine_modules.py",
        "platform/tests/test_rocke.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's Python modules (rocke_engine, "
        "rocke_library_engine) skip in CI, whose build's Python has no pybind11 to "
        "build them",
        _PLATFORM,
        "platform/tests/core/test_f64_mma.py",
        "platform/tests/helpers/test_attention_arch_caps.py",
        "platform/tests/instances/test_block_scale_gemm_scales.py",
        "platform/tests/instances/test_gemm_tdm_padding.py",
        "platform/tests/instances/test_gemm_tdm_traits_cpp_engine.py",
        "platform/tests/instances/test_moe_fused_mega_fp8.py",
        "platform/tests/instances/test_mx_gemm_scale_range.py",
        "platform/tests/test_binding_compiler_selection.py",
        "platform/tests/test_compiler_detection_native.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's shared library (librocke) skip "
        "where the build installs none (the Windows provider build)",
        _PLATFORM,
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_dtypes.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_issuable_pairs.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_issue.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_k_coupling.py",
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_operand_feed.py",
        "platform/python/rocke/tests/helpers/tiling/tensor_transforms/test_emit.py",
        "platform/python/rocke/tests/helpers/tiling/test_fragment_storage.py",
        "platform/python/rocke/tests/helpers/tiling/test_global_load_addressing.py",
        "platform/tests/core/test_barrier_fence.py",
        "platform/tests/core/test_bitcast_width.py",
        "platform/tests/core/test_buffer_access_widths.py",
        "platform/tests/core/test_buffer_load_scalar.py",
        "platform/tests/core/test_buffer_rsrc_operands.py",
        "platform/tests/core/test_cdna_mfma_ops.py",
        "platform/tests/core/test_constant_space_global_ops.py",
        "platform/tests/core/test_ds_read_tr16_b128_gate.py",
        "platform/tests/core/test_dtypes.py",
        "platform/tests/core/test_f8f6f4_16x16x128.py",
        "platform/tests/core/test_float_format.py",
        "platform/tests/core/test_fp8_scale_conversion_gate.py",
        "platform/tests/core/test_gfx11_wmma_ops.py",
        "platform/tests/core/test_gfx1250_f8f6f4_wmma_ops.py",
        "platform/tests/core/test_gfx1250_llvm_bridge.py",
        "platform/tests/core/test_gfx1250_scaled_wmma.py",
        "platform/tests/core/test_gfx1250_scaled_wmma_operand_forms.py",
        "platform/tests/core/test_gfx1250_wmma_ops.py",
        "platform/tests/core/test_gfx12_wmma_ops.py",
        "platform/tests/core/test_gfx950_f8f6f4_mfma_ops.py",
        "platform/tests/core/test_global_access_alignment.py",
        "platform/tests/core/test_global_ptr_offset.py",
        "platform/tests/core/test_hip_lowering_parity.py",
        "platform/tests/core/test_integer_wmma_signedness.py",
        "platform/tests/core/test_ldexp.py",
        "platform/tests/core/test_lds_alias_scopes.py",
        "platform/tests/core/test_loop_carried_descriptor.py",
        "platform/tests/core/test_lowbit_loop_types.py",
        "platform/tests/core/test_lshr.py",
        "platform/tests/core/test_magic_division_sum.py",
        "platform/tests/core/test_matrix_calls.py",
        "platform/tests/core/test_mfma_lowbit_ops_removed.py",
        "platform/tests/core/test_mfma_merged_operand_contract.py",
        "platform/tests/core/test_mfma_operand_contract.py",
        "platform/tests/core/test_mma_io.py",
        "platform/tests/core/test_mma_operand_register_type.py",
        "platform/tests/core/test_mma_result_dtype.py",
        "platform/tests/core/test_native_engine.py",
        "platform/tests/core/test_optimization_barrier.py",
        "platform/tests/core/test_packed_only.py",
        "platform/tests/core/test_param_facts.py",
        "platform/tests/core/test_scf_if_else_results.py",
        "platform/tests/core/test_serialized_ir_name_scopes.py",
        "platform/tests/core/test_smem_access_alignment.py",
        "platform/tests/core/test_target_fact_gates.py",
        "platform/tests/core/test_u8_arith.py",
        "platform/tests/core/test_u8_memory.py",
        "platform/tests/core/test_unrolled_for_nested_regions.py",
        "platform/tests/core/test_unsigned_int_ops.py",
        "platform/tests/core/test_value_names.py",
        "platform/tests/core/test_wmma_operand_contract.py",
        "platform/tests/core/test_workgroup_size.py",
        "platform/tests/core/test_xf32_bf16x3_lowering.py",
        "platform/tests/core/test_zero_vec_and_lds_element_types.py",
        "platform/tests/instances/differential/test_hip_source_identity.py",
        "platform/tests/instances/test_gfx950_grouped_gemm.py",
        "platform/tests/numeric/test_warp_shuffle_xor_dpp_numeric.py",
        "platform/tests/numeric/test_wave_vote_numeric.py",
        "platform/tests/support/test_engines.py",
        "platform/tests/support/test_require_cpp_engine.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's shared library (librocke) skip "
        "where the build installs none (the Windows provider build); its cases need "
        "jsonschema or llc, which the CI test environment lacks",
        _PLATFORM,
        "platform/tests/core/test_debug_info.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that lower through the C++ engine's shared library (librocke) skip "
        "where the build installs none (the Windows provider build); its cases that "
        "read the code object need llvm-objdump, which the CI test step does not put "
        "on PATH",
        _PLATFORM,
        "platform/tests/core/test_nontemporal_lowering.py",
        "platform/tests/core/test_trap.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases that load the shared librocke (the portable-IR C ABI) skip where "
        "the build installs none (the Windows provider build)",
        _PLATFORM,
        "platform/python/rocke/portable_ir/tests/test_abi.py",
        "platform/python/rocke/portable_ir/tests/test_guard.py",
        "platform/python/rocke/portable_ir/tests/test_launch.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases need jsonschema or llc, which the CI test environment lacks",
        _PLATFORM,
        "platform/tests/analysis/test_lds_serialization.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its figure cases need matplotlib, which the CI test environment lacks",
        _PLATFORM,
        "platform/python/rocke/tests/helpers/tiling/test_lds_conflict.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its occupancy cases build code objects with llc and read them with "
        "llvm-readelf, which the CI test step does not put on PATH",
        _PLATFORM,
        "platform/python/rocke/benchmark/perf/tests/test_cli.py",
        "platform/python/rocke/benchmark/perf/tests/test_occupancy.py",
        "platform/tests/benchmark/test_occupancy_targets.py",
    ),
    *_waiting(
        _GFX950_RUNNERS,
        "its device cases need gfx950, which no pull-request runner has",
        _LIBRARY,
        "library/tests/test_attention_additive_bias_gfx950_numeric.py",
        "library/tests/test_attention_dense_bias_gfx950_gpu.py",
        "library/tests/test_attention_dense_gfx950_numeric.py",
        "library/tests/test_attention_dense_strided_numeric.py",
        "library/tests/test_attention_kv_tail_numeric.py",
        "library/tests/test_attention_tiled_2d_gfx950_biased_numeric.py",
        "library/tests/test_attention_tiled_3d_kv_lds_swizzle.py",
        "library/tests/test_attention_tiled_3d_scalar_reduce.py",
        "library/tests/test_attention_tiled_3d_wave_page_id_load.py",
        "library/tests/test_attention_tiled_runtime_shape_numeric.py",
        "library/tests/test_attention_unified_2d_masked_tile_numeric.py",
        "library/tests/test_attention_unified_lse_numeric.py",
        "library/tests/test_attention_unified_mask_gfx950_numeric.py",
        "library/tests/test_attention_unified_swa_sink_gfx950_numeric.py",
        "library/tests/test_attn_tiled_2d_gfx950_fp8_k_lds_numeric.py",
        "library/tests/test_conv_dgrad_4c.py",
        "library/tests/test_convolution_forward_aot_numeric.py",
        "library/tests/test_dgrad_smallc_mfma.py",
        "library/tests/test_direct_dgrad_pp_mfma.py",
        "library/tests/test_direct_fwd_flex_mfma.py",
        "library/tests/test_direct_fwd_flex_knobs.py",
        "library/tests/test_direct_fwd_pp_mfma.py",
        "library/tests/test_direct_fwd_rr_tap1d.py",
        "library/tests/test_direct_grouped_dw_gfx950.py",
        "library/tests/test_direct_wgrad_tiled_gather.py",
        "library/tests/test_dsa_indexer_numeric.py",
        "library/tests/test_dsa_topk_numeric.py",
        "library/tests/test_extended_parity_attention.py",
        "library/tests/test_fwd_small_mfma.py",
        "library/tests/test_gdn_decode_fused_gfx950_numeric.py",
        "library/tests/test_gdn_decode_gfx950_numeric.py",
        "library/tests/test_gdn_decode_knobs_gfx950_numeric.py",
        "library/tests/test_kda_chunkwise_gfx950_numeric.py",
        "library/tests/test_kda_decode_gfx950_numeric.py",
        "library/tests/test_kda_gdn_gfx950_numeric.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its device cases need gfx950, which no pull-request runner has "
        "(AICK-3411); its device cases need gfx1250, which no pull-request "
        "runner has",
        _LIBRARY,
        "library/tests/test_conv_dgrad_correctness.py",
        "library/tests/test_conv_dgrad_depthwise_windowed.py",
        "library/tests/test_conv_fwd_split_k.py",
        "library/tests/test_conv_implicit_gemm_gfx950_variants.py",
        "library/tests/test_conv_wgrad_correctness.py",
        "library/tests/test_direct_conv_correctness.py",
    ),
    *_waiting(
        _GFX950_RUNNERS,
        "its gfx950 reference cases wait for a gfx950 runner: the gfx942 reference "
        "entry deselects them, and the gfx950 one exits on the CI runners",
        _LIBRARY,
        "library/tests/test_conv_pinned_reference.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its gfx950 reference cases wait for a gfx950 runner: the gfx942 reference "
        "entry deselects them, and the gfx950 one exits on the CI runners "
        "(AICK-3411); its gfx1151, gfx1200 and gfx1201 reference cases wait for those "
        "runners: the gfx942 reference entry deselects them, and theirs exit on the "
        "CI runners",
        _LIBRARY,
        "library/tests/test_sdpa_pinned_reference.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its device cases need gfx1250, which no pull-request runner has",
        _LIBRARY,
        "library/tests/test_conv_fwd_correctness.py",
        "library/tests/test_conv_winograd_dispatch_gpu.py",
        "library/tests/test_conv_winograd_fwd_gpu.py",
        "library/tests/test_conv_winograd_fwd_rt_gpu.py",
        "library/tests/test_conv_winograd_gemm_wmma.py",
        "library/tests/test_conv_winograd_gen_gpu.py",
        "library/tests/test_dgrad_stem_wmma.py",
        "library/tests/test_direct_depthwise_fwd_cpl.py",
        "library/tests/test_direct_dgrad_wmma.py",
        "library/tests/test_direct_dw_fwd_wmma.py",
        "library/tests/test_direct_fwd_gstream_wmma.py",
        "library/tests/test_direct_fwd_tapouter_wmma.py",
        "library/tests/test_direct_fwd_wmma.py",
        "library/tests/test_fwd_small_wmma.py",
        "library/tests/test_gfx1250_attention.py",
    ),
    _GFX950_RUNNERS.waiting(
        "library/tests/test_conv_dgrad_correctness.py",
        "its cases use the (32, 32, 16) bf16 and fp16 warp tile, which gfx942 does "
        "not support, so they run on gfx950",
        _LIBRARY,
        node="TestConvDgradUniformKDecode",
    ),
    _OTHER_RUNNERS.waiting(
        "library/tests/test_conv_wgrad_correctness.py",
        "WMMA split-K wgrad: its atomics are not enabled on gfx942, so it runs on "
        "gfx1250",
        _LIBRARY,
        node="TestConvWgradCorrectness::test_split_k_wmma",
    ),
    _OTHER_RUNNERS.waiting(
        "library/tests/test_conv_wgrad_correctness.py",
        "WMMA split-K wgrad: its atomics are not enabled on gfx942, so it runs on "
        "gfx1250",
        _LIBRARY,
        node="TestConvWgradCorrectness::test_grouped_split_k_wmma",
    ),
    _OTHER_RUNNERS.waiting(
        "library/tests/test_conv_wgrad_correctness.py",
        "WMMA split-K wgrad: its atomics are not enabled on gfx942, so it runs on "
        "gfx1250",
        _LIBRARY,
        node="TestConvWgradCorrectness::test_wide_tile_spec_at_degree_cap_gfx1250",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its device cases need gfx1151, gfx1200 or gfx1201, which no "
        "pull-request runner has",
        _LIBRARY,
        "library/tests/dispatch/attention/test_gfx1151_attention_dispatch_numeric.py",
        "library/tests/test_wmma_fmha_fwd_v2_features.py",
        "library/tests/test_wmma_fmha_fwd_v2_numeric.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its device cases need gfx950, which no pull-request runner has "
        "(AICK-3411); its device cases need gfx1250, which no pull-request "
        "runner has",
        _PLATFORM,
        "platform/python/rocke/tests/helpers/tiling/mma/test_mma_k_coupling.py",
    ),
    *_waiting(
        _GFX950_RUNNERS,
        "its device cases need gfx950 (the multi-GPU sweep, two of them), which no CI "
        "GPU stage has",
        _PLATFORM,
        "platform/python/rocke/benchmark/gemm/tests/test_fp16_rcr_multigpu.py",
        "platform/tests/core/test_f8f6f4_16x16x128.py",
        "platform/tests/core/test_xf32_bf16x3_device.py",
        "platform/tests/instances/test_gfx950_mixed_scaled_gemm_numeric.py",
        "platform/tests/instances/test_gfx950_mxfp4_numeric.py",
        "platform/tests/instances/test_gfx950_mxfp6_numeric.py",
        "platform/tests/instances/test_gfx950_mxfp8_numeric.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its device cases need gfx1250, which no pull-request runner has",
        _PLATFORM,
        "platform/tests/core/test_gpu_checked_value.py",
        "platform/tests/instances/test_gfx1250_mixed_scaled_gemm_numeric.py",
        "platform/tests/instances/test_gfx1250_mxfp4_numeric.py",
        "platform/tests/instances/test_gfx1250_mxfp6_numeric.py",
        "platform/tests/instances/test_gfx1250_mxfp8_numeric.py",
        "platform/tests/instances/test_gfx1250_mxfp_examples.py",
        "platform/tests/instances/test_gfx1250_nvfp4_numeric.py",
        "platform/tests/instances/test_gfx1250_scale_formats_numeric.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its device case runs on gfx1151 or gfx1201 only, which no pull-request "
        "runner has",
        _PLATFORM,
        "platform/tests/instances/test_matmul_nbits_numeric.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its GPU cases compile for gfx90a only (39 cases in these files); they pass "
        "on a gfx90a node",
        _PLATFORM,
        "platform/python/rocke/tests/helpers/tiling/kernels/test_tiling_gemm_interleaved_demo.py",
        "platform/python/rocke/tests/helpers/tiling/kernels/test_tiling_gemm_manual_demo.py",
        "platform/python/rocke/tests/helpers/tiling/test_fragment_storage.py",
        "platform/python/rocke/tests/helpers/tiling/test_lds_descriptor_addressing.py",
        "platform/python/rocke/tests/helpers/tiling/test_leading_axes.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its GPU case checks gfx90a instructions on gfx90a only",
        _PLATFORM,
        "platform/tests/core/test_u8_arith.py",
        "platform/tests/numeric/test_gfx90a_mfma_ops.py",
    ),
    *_waiting(
        _GFX950_RUNNERS,
        "its device cases need gfx950, which no pull-request runner has",
        _PLATFORM,
        "platform/tests/instances/test_flatmm_numeric.py",
        "platform/tests/instances/test_gfx950_grouped_gemm.py",
        "platform/tests/numeric/test_gfx950_gemm_cshuffle_aliased_numeric.py",
        "platform/tests/numeric/test_warp_shuffle_xor_dpp_numeric.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its device cases need gfx1151, gfx1200 or gfx1201, which no "
        "pull-request runner has",
        _PLATFORM,
        "platform/tests/instances/test_attention_fwd_ext_numeric.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its case follows a change of the current device, which needs two GPUs",
        _PLATFORM,
        "platform/tests/support/test_gpu.py",
    ),
    *_waiting(
        _OTHER_RUNNERS,
        "its gfx1151 cases need a gfx1151 GPU, which no pull-request runner has",
        _PLATFORM,
        "platform/tests/instances/test_rocke_numeric.py",
    ),
    *_waiting(
        _SOURCE_CHECKOUT,
        "its cases that read rocke/tools, rocke/agents, the C++ headers or the "
        "examples, which the installed test tree omits, skip in CI; run_all.py runs "
        "them",
        _PLATFORM,
        "platform/tests/core/test_debug_info.py",
        "platform/tests/instances/test_gfx950_grouped_gemm.py",
        "platform/tests/tools/test_compliance_patterns.py",
    ),
    *_waiting(
        _BUILD_VARIANT_TOOLS,
        "its cases need tools or a compiler build the CI test step lacks (Ninja and "
        "a C++ compiler; a COMGR whose committed column rejects gfx1154)",
        _PLATFORM,
        "platform/tests/core/test_compile_target_with_this_hosts_compiler.py",
        "platform/tests/support/test_cmake_file_api.py",
        "platform/tests/support/test_platform_build.py",
        "platform/tests/tools/test_run_all.py",
    ),
    *_waiting_tests(
        _SCHEDULED_TIERS,
        "its native-engine cases of a concrete MMA op do not run (native LLVM lowers "
        "the neutral tile.mma only); they are kept on purpose until the engine "
        "supports them",
        _PLATFORM,
        "platform/tests/core/test_gfx1250_scaled_wmma.py",
        "test_scaled_lowering_rejects_accumulator_types",
        "test_scaled_lowering_rejects_arity",
        "test_scaled_lowering_rejects_sources",
    ),
    *_waiting_tests(
        _SCHEDULED_TIERS,
        "its decode cases at head widths no decode bucket serves do not run; they "
        "are kept on purpose until a decode bucket serves those widths",
        _LIBRARY,
        "library/tests/dispatch/attention/test_gfx1151_attention_dispatch_numeric.py",
        "test_dispatch_unequal_head_dims",
        "test_runtime_head_dims_serve_every_width_in_a_bucket",
        "test_runtime_head_dims_unequal_widths",
    ),
)


_ATTENTION_BUILDS = "library/tests/test_attention_builds.py"
_GDN_DECODE_FUSED = "library/tests/test_gdn_decode_fused.py"
_GDN_DECODE_SPEC = "library/tests/test_gdn_decode_spec.py"
_MLA_PREFILL = "library/tests/test_mla_prefill_gfx942.py"
_COMPILER_20 = "ROCm 7.1 (AMD clang 20.0.0git, roc-7.1.0 25425)"
# The llvm-project commits of six LLVM 24 compiler builds: the one CI pinned
# when most records here were measured, the one CI used after its TheRock
# update to 38faae63e02b, the one the hipDNN superbuild CI uses since its
# TheRock update to ed701ce717a4, the one the TheRock test jobs of that pin
# load, the one the TheRock Multi-Arch CI test jobs load at its pin
# aa242fc2daef (the first that build rocKE, HIPKERNELPROVIDER_ENABLE_ROCKE),
# and one a ROCm install ships.
_LLVM_24_CI_COMMIT = "1c9b04d70bd8"
_LLVM_24_THEROCK_38FAAE6_COMMIT = "d196b6e0be62"
_LLVM_24_THEROCK_ED701CE_COMMIT = "0b12d57f0b92"
_LLVM_24_THEROCK_ED701CE_TEST_COMMIT = "79da138facb8"
_LLVM_24_THEROCK_AA242FC_COMMIT = "a8cc917579af"
_LLVM_24_ROCM_INSTALL_COMMIT = "d6f6cb691863"
# The LLVM 24 build of the ROCm 10.2 release (the 10.1 release ships the one above).
_LLVM_24_ROCM_10_2_COMMIT = "bdc35841c97f"
_COMPILER_24 = f"AMD clang 24.0.0git (llvm-project {_LLVM_24_CI_COMMIT})"
_LLVM_20 = Compilers(llvm_major=20)
_LLVM_24 = Compilers(llvm_major=24)
# CI's current LLVM 24 builds (TheRock ed701ce717a4, a ROCm 10.4 development
# build): the superbuild's and the TheRock test jobs'. The kernels the TheRock
# test jobs report as over their budget spill there the bytes recorded for the
# superbuild's build.
_LLVM_24_THEROCK_ED701CE = Compilers(
    llvm_major=24,
    llvm_commits=(
        _LLVM_24_THEROCK_ED701CE_COMMIT,
        _LLVM_24_THEROCK_ED701CE_TEST_COMMIT,
    ),
)
# The LLVM 24 build the TheRock Multi-Arch CI test jobs load at its TheRock pin
# aa242fc2daef, whose gfx94X hipkernelprovider shards run rocKE's library tests.
_LLVM_24_THEROCK_AA242FC = Compilers(
    llvm_major=24, llvm_commits=(_LLVM_24_THEROCK_AA242FC_COMMIT,)
)
# CI's LLVM 24 builds before its TheRock update to ed701ce717a4.
_LLVM_24_CI_BEFORE_ED701CE = Compilers(
    llvm_major=24,
    llvm_commits=(_LLVM_24_CI_COMMIT, _LLVM_24_THEROCK_38FAAE6_COMMIT),
)
# The LLVM 24 builds of the ROCm 10.1 and 10.2 releases. A kernel measured on several
# builds gets one record per build, each with that build's own count.
_LLVM_24_ROCM_10_1 = Compilers(
    llvm_major=24, llvm_commits=(_LLVM_24_ROCM_INSTALL_COMMIT,)
)
_LLVM_24_ROCM_10_2 = Compilers(llvm_major=24, llvm_commits=(_LLVM_24_ROCM_10_2_COMMIT,))
_BWD_ACCESS = "library/tests/test_attention_bwd_access.py"
_DENSE_BWD_IR = "library/tests/test_attention_dense_bwd_ir.py"
_BWD_MIRROR = "library/tests/test_attention_bwd_mirror.py"
_BWD_DQ = "library/tests/test_attention_bwd_dq.py"
_BWD_DQ_SCHED = "library/tests/test_attention_bwd_dq_sched.py"
_BWD_RING_SCHED = "library/tests/test_attention_bwd_ring_sched.py"
# The cases of the exhaustive backward gate tests that the comprehensive
# entry's covering sample (test_attention_bwd_exhaustive_sample.py) runs. The
# full exhaustive tests find more on this build; they run in no CI entry.
_BWD_SAMPLED_GATE = (
    "the non-default dQ and schedule values of the exhaustive backward resource "
    "gate, in the cases its covering sample runs: CI's LLVM 24 build "
    f"(llvm-project {_LLVM_24_THEROCK_ED701CE_COMMIT}) spills this many bytes"
)
# The issue that tracks the spill retunes, and the one date by which every
# measured budget is re-decided.
_SPILL_RETUNE_ISSUE = "AICK-3472"
_SPILL_RETUNE_EXPIRES = "2026-12-31"


def _measured(
    path: str, compilers: Compilers, reason: str, *allowances: tuple[str, int]
) -> tuple[MeasuredBudget, ...]:
    """One spill-retune budget per ``(kernel name, bytes)``, all for one reason."""
    return tuple(
        MeasuredBudget(
            path,
            kernel_name,
            scratch_bytes,
            compilers,
            reason,
            _LIBRARY,
            _SPILL_RETUNE_ISSUE,
            _SPILL_RETUNE_EXPIRES,
        )
        for kernel_name, scratch_bytes in allowances
    )


def _measured_sgpr_spills(
    path: str, compilers: Compilers, reason: str, *allowances: tuple[str, int]
) -> tuple[MeasuredBudget, ...]:
    """One spill-retune budget per ``(kernel name, spilled SGPRs)`` without
    scratch, all for one reason."""
    return tuple(
        MeasuredBudget(
            path,
            kernel_name,
            0,
            compilers,
            reason,
            _LIBRARY,
            _SPILL_RETUNE_ISSUE,
            _SPILL_RETUNE_EXPIRES,
            sgpr_spills=sgpr_spills,
        )
        for kernel_name, sgpr_spills in allowances
    )


MEASURED_BUDGETS: tuple[MeasuredBudget, ...] = (
    *_measured(
        _ATTENTION_BUILDS,
        _LLVM_20,
        "gfx942 fp16 D128 tiled-2d, the shipped default geometry (wpe2): "
        f"{_COMPILER_20} caps VGPR at 256 for its 2-wave tuning and spills this "
        f"many bytes; {_COMPILER_24} compiles it with no scratch",
        (
            "rocke_uattn2d_tiled_d128_b64_g4_fp16_w4_wpe2_mw32_mfma32x8_stqk_s1_mask1_hoist_mlim_kvcpall_cfvst_ksring_rd2",
            44,
        ),
    ),
    *_measured(
        _ATTENTION_BUILDS,
        _LLVM_20,
        "gfx942 fp16 D128 paged prefill at the BN=64 tile (wpe2; paged V takes the "
        f"DMA path): {_COMPILER_20} caps VGPR at 256 and spills this many bytes; "
        f"{_COMPILER_24} compiles it with no scratch",
        (
            "rocke_attention_dense_d128_hq32_kv8_bn64_fp16_sq8192_sk8192_causal_swa4096_pgd16_nb512_lazyrs_gfx942_b1_wpe2",
            28,
        ),
    ),
    *_measured(
        _ATTENTION_BUILDS,
        _LLVM_24,
        "gfx942 D128 paged prefill at the BN=32 tile (wpe2, window skip): "
        f"{_COMPILER_24} caps VGPR at 256 for its 2-wave tuning and spills this "
        "many bytes (fp16, bf16); ROCm 7.1 (LLVM 20) compiles both with no scratch",
        (
            "rocke_attention_dense_d128_hq16_kv4_bn32_fp16_bm128_sq1024_sk1024_causal_swa256_pgd16_nb128_lazyrs_gfx942_b1_wpe2_wskip",
            44,
        ),
        (
            "rocke_attention_dense_d128_hq16_kv4_bn32_bf16_bm128_sq1024_sk1024_causal_swa256_pgd16_nb128_lazyrs_gfx942_b1_wpe2_wskip",
            24,
        ),
    ),
    *_measured(
        _ATTENTION_BUILDS,
        _LLVM_24,
        "gfx942 dispatched bf16 D64 causal prefill (wpe4, K padded to 8): "
        f"{_COMPILER_24} caps VGPR at 128 and spills this many bytes (without, "
        "with LSE); ROCm 7.1 (LLVM 20) compiles both with no scratch",
        (
            "rocke_attention_dense_d64_bn64_bf16_kpad8_causal_lazyrs_npbthkvmin_gfx942_wpe4",
            40,
        ),
        (
            "rocke_attention_dense_d64_bn64_bf16_kpad8_causal_lazyrs_npbthkvmin_gfx942_wpe4_lse",
            44,
        ),
    ),
    # The fp8 K/V twins of the two dispatched dense rows above and below. An fp8
    # cache cannot ride the DMA (it has no register stop for the dequant), so the
    # sync-dequant loader holds a chunk of each tile live where the bf16 path
    # holds none, and the fp8 specs inherit their waves_per_eu from the bf16 row
    # of the same (head_size, dtype) -- a cap picked by a measurement that had no
    # fp8 in it. These are what that costs on each compiler. Which compiler
    # spills is the inverse of the bf16 case in each pair, so the counts are keyed
    # per build rather than shared.
    *_measured(
        _ATTENTION_BUILDS,
        _LLVM_24,
        "gfx942 dispatched bf16 D64 causal prefill with an fp8 K/V cache (wpe4 "
        f"inherited from the bf16 row, K padded to 8): {_COMPILER_24} caps VGPR "
        "at 128 and spills this many bytes (without, with LSE); ROCm 7.1 "
        "(LLVM 20) compiles both at 111 / 114 VGPR with no scratch",
        (
            "rocke_attention_dense_d64_bn64_bf16_kvfp8e4m3_kpad8_causal_lazyrs_npbthkvmin_gfx942_wpe4",
            28,
        ),
        (
            "rocke_attention_dense_d64_bn64_bf16_kvfp8e4m3_kpad8_causal_lazyrs_npbthkvmin_gfx942_wpe4_lse",
            32,
        ),
    ),
    *_measured(
        _ATTENTION_BUILDS,
        _LLVM_20,
        "gfx942 dispatched fp16 D128 causal prefill with an fp8 K/V cache (wpe2, "
        f"non-persistent, V not transposed): {_COMPILER_20} caps VGPR at 256 and "
        "spills this many bytes (without, with LSE); the LLVM 24 build compiles "
        "both at 188 VGPR with no scratch",
        (
            "rocke_attention_dense_d128_bn64_fp16_kvfp8e4m3_causal_lazyrs_npbthkvmin_gfx942_wpe2_cfvst0",
            28,
        ),
        (
            "rocke_attention_dense_d128_bn64_fp16_kvfp8e4m3_causal_lazyrs_npbthkvmin_gfx942_wpe2_cfvst0_lse",
            32,
        ),
    ),
    *_measured(
        _GDN_DECODE_FUSED,
        _LLVM_24,
        "gfx950 single-wave conv_once decode, f32 state, WTK 4, conv only: "
        f"{_COMPILER_24} spills this many bytes more loading the rows first than "
        "late (0 B late); ROCm 7.1 (LLVM 20) spills neither",
        (
            "rocke_gdn_decode_bf16_kh16_vh16_dk128_dv128_w1k4b1_stf32_lhnt_shnt_l2_cv_rn_xcd_sr_co",
            36,
        ),
    ),
    # Its interleaved-columns twin spills a different amount on the LLVM 24
    # build of llvm-project 0b12d57f0b92, so it holds one record per measured
    # count. The ROCm 10.1 and 10.2 releases' builds spill neither.
    *_measured(
        _GDN_DECODE_FUSED,
        _LLVM_24_CI_BEFORE_ED701CE,
        "gfx950 single-wave conv_once decode, f32 state, WTK 4, conv only, "
        "interleaved columns: the LLVM 24 builds of llvm-project "
        f"{_LLVM_24_CI_COMMIT} and {_LLVM_24_THEROCK_38FAAE6_COMMIT} spill this "
        "many bytes more loading the rows first than late (0 B late); ROCm 7.1 "
        "(LLVM 20) spills neither",
        (
            "rocke_gdn_decode_bf16_kh16_vh16_dk128_dv128_w1k4b1_stf32_lhnt_shnt_l2_cv_rn_xcd_sr_ic_co",
            36,
        ),
    ),
    *_measured(
        _GDN_DECODE_FUSED,
        _LLVM_24_THEROCK_ED701CE,
        "gfx950 single-wave conv_once decode, f32 state, WTK 4, conv only, "
        "interleaved columns: CI's LLVM 24 build (llvm-project "
        f"{_LLVM_24_THEROCK_ED701CE_COMMIT}) spills this many bytes more loading "
        "the rows first than late (0 B late)",
        (
            "rocke_gdn_decode_bf16_kh16_vh16_dk128_dv128_w1k4b1_stf32_lhnt_shnt_l2_cv_rn_xcd_sr_ic_co",
            84,
        ),
    ),
    *_measured(
        _GDN_DECODE_FUSED,
        _LLVM_24,
        "gfx950 single-wave conv_once decode, f32 state, WTK 4, KDA gate, conv and "
        f"norm with out_lds and norm_gate_once: {_COMPILER_24} spills this many "
        "bytes more loading the rows first than late (0 B late); ROCm 7.1 "
        "(LLVM 20) spills neither",
        (
            "rocke_gdn_decode_bf16_kh16_vh16_dk128_dv128_w1k4b1_stf32_kda_lhnt_shnt_l2_cv_rn_xcd_sr_co_ngo_olds",
            24,
        ),
        (
            "rocke_gdn_decode_bf16_kh16_vh16_dk128_dv128_w1k4b1_stf32_kda_lhnt_shnt_l2_cv_rn_xcd_sr_ic_co_ngo_olds",
            24,
        ),
    ),
    *_measured(
        _GDN_DECODE_SPEC,
        _LLVM_24_THEROCK_ED701CE,
        "gfx950 unfused decode, f32 state, head_k_dim 192: the tile (1, 2, 2) "
        "that auto dispatch picks there, the first its register rule admits. CI's "
        f"LLVM 24 build (llvm-project {_LLVM_24_THEROCK_ED701CE_COMMIT}) fills the "
        "wave's 512 registers and spills this many bytes; the build of "
        f"{_LLVM_24_THEROCK_38FAAE6_COMMIT} holds it at 484 with no scratch",
        ("rocke_gdn_decode_bf16_kh16_vh32_dk192_dv128_w1k2b2_stf32_l2", 60),
    ),
    # Keyed by MlaPrefillSpec.fwd_kernel_identity(), the name without the
    # device's XCD count: the 6- and 8-XCD variants spill the same bytes. Keyed
    # by LLVM major, not commit: CI's compiler moves with each TheRock update,
    # and two of its builds spill the same bytes.
    *_measured(
        _MLA_PREFILL,
        _LLVM_24,
        "gfx942 bf16 MLA prefill forward, the shipped layout (4 waves, VGPR cap "
        f"256): the LLVM 24 builds of llvm-project {_LLVM_24_CI_COMMIT} and "
        f"{_LLVM_24_THEROCK_38FAAE6_COMMIT} (CI's, before and after a TheRock "
        "update) spill this many bytes; the build of "
        f"{_LLVM_24_ROCM_INSTALL_COMMIT} compiles it with no scratch, and LLVM 20 "
        "does not accept the -amdgpu-mfma-vgpr-form option it needs",
        (
            "mla_prefill_fwd_gfx942_h128_n128r64v128_rkv512_q32k16_rt32_w4_hpw2_qpw2_bf16",
            12,
        ),
    ),
    *_measured(
        _DENSE_BWD_IR,
        _LLVM_24_THEROCK_ED701CE,
        "gfx942 bf16 d128 dense backward split dQ kernels of the golden dense "
        "instances: CI's LLVM 24 build (llvm-project "
        f"{_LLVM_24_THEROCK_ED701CE_COMMIT}) holds them at 256 arch VGPRs and "
        "spills this many bytes",
        ("rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl", 84),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_30433b78db",
            144,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_b2_bedd9a13a1",
            84,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_ce08fa13f1",
            52,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_e1452a710f",
            144,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_win63x0tl_1db0306f3a",
            36,
        ),
    ),
    *_measured(
        _BWD_DQ,
        _LLVM_24_THEROCK_ED701CE,
        f"gfx942 d128 split dQ kernels: {_BWD_SAMPLED_GATE}",
        ("rocke_attn_bwd_dq_bf16_d128_thd_none_sv1_0406d70c22", 64),
        ("rocke_attn_bwd_dq_bf16_d128_thd_none_sv1_7957efd87e", 64),
        ("rocke_attn_bwd_dq_bf16_d128_thd_none_sv1_ace0e44d0b", 64),
        ("rocke_attn_bwd_dq_fp16_d128_batched_band_sv8_0406d70c22", 64),
        ("rocke_attn_bwd_dq_fp16_d128_batched_band_sv8_7957efd87e", 64),
        ("rocke_attn_bwd_dq_fp16_d128_batched_band_sv8_ace0e44d0b", 64),
    ),
    *_measured(
        _BWD_DQ_SCHED,
        _LLVM_24_THEROCK_ED701CE,
        f"gfx942 d128 split dQ kernels: {_BWD_SAMPLED_GATE}",
        ("rocke_attn_bwd_dq_bf16_d128_thd_none_sv1_ace0e44d0b", 64),
        ("rocke_attn_bwd_dq_fp16_d128_batched_band_sv8_ace0e44d0b", 64),
    ),
    *_measured(
        _BWD_RING_SCHED,
        _LLVM_24_THEROCK_ED701CE,
        f"gfx950 fp16 d64 band main kernel on a ring schedule: {_BWD_SAMPLED_GATE}",
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_e090c50c61", 16),
    ),
    # The kernels the gfx94X hipkernelprovider shards of the TheRock Multi-Arch
    # CI find over their budget on its LLVM 24 build, each with the count that
    # build measures (the shards build their kernels for gfx942 and gfx950).
    *_measured(
        _DENSE_BWD_IR,
        _LLVM_24_THEROCK_AA242FC,
        "gfx942 bf16 d128 dense backward split dQ kernels of the golden dense "
        "instances: the TheRock Multi-Arch CI's LLVM 24 build (llvm-project "
        f"{_LLVM_24_THEROCK_AA242FC_COMMIT}) holds them at 256 arch VGPRs and "
        "spills this many bytes",
        ("rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl", 132),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_30433b78db",
            144,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_b2_bedd9a13a1",
            132,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_ce08fa13f1",
            132,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_causaltl_e1452a710f",
            128,
        ),
        (
            "rocke_attn_dense_bwd_dq_bf16_d128_bshd_sq256_sk256_hq8_hk2_win63x0tl_1db0306f3a",
            36,
        ),
    ),
    *_measured_sgpr_spills(
        _BWD_MIRROR,
        _LLVM_24_THEROCK_AA242FC,
        "fp16 d32 band mirror-pairing main kernels of the default configuration "
        "(gfx942, and gfx950 at edge tiles): the TheRock Multi-Arch CI's LLVM 24 "
        f"build (llvm-project {_LLVM_24_THEROCK_AA242FC_COMMIT}) spills this many "
        "SGPRs, with no scratch",
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_104442001d", 2),
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_8b161ea010", 2),
    ),
    *_measured(
        _GDN_DECODE_FUSED,
        _LLVM_24_THEROCK_AA242FC,
        "gfx950 single-wave conv_once decode, f32 state, WTK 4, conv only, "
        "interleaved columns: the TheRock Multi-Arch CI's LLVM 24 build "
        f"(llvm-project {_LLVM_24_THEROCK_AA242FC_COMMIT}) spills this many bytes "
        "more loading the rows first than late (0 B late)",
        (
            "rocke_gdn_decode_bf16_kh16_vh16_dk128_dv128_w1k4b1_stf32_lhnt_shnt_l2_cv_rn_xcd_sr_ic_co",
            36,
        ),
    ),
    *_measured(
        _GDN_DECODE_SPEC,
        _LLVM_24_THEROCK_AA242FC,
        "gfx950 unfused decode, f32 state, head_k_dim 192, the tile (1, 2, 2) "
        "auto dispatch picks there: the TheRock Multi-Arch CI's LLVM 24 build "
        f"(llvm-project {_LLVM_24_THEROCK_AA242FC_COMMIT}) fills the wave's 512 "
        "registers and spills this many bytes",
        ("rocke_gdn_decode_bf16_kh16_vh32_dk192_dv128_w1k2b2_stf32_l2", 60),
    ),
    *_measured_sgpr_spills(
        _BWD_MIRROR,
        _LLVM_24_THEROCK_ED701CE,
        "gfx942 fp16 band mirror-pairing main kernels of the default configuration (d32, d64, "
        "and the d64 one-tile twin at edge tiles): "
        "CI's LLVM 24 build spills this many SGPRs, with no scratch",
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_104442001d", 1),
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_c261cca1bd", 1),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_d8d6de58be", 1),
    ),
    *_measured_sgpr_spills(
        _BWD_ACCESS,
        _LLVM_24_ROCM_10_1,
        "gfx942 d64 band main kernels with the new access values (slice sinks, slab carry): "
        "the ROCm 10.1 release's LLVM 24 build spills this many SGPRs, with no scratch",
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_507520fcc7", 5),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_6f852f38e2", 5),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_c1c3e0a155", 5),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_f0472d6de6", 5),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_f33e88f6fe", 3),
        ("rocke_attn_bwd_main_bf16_d64_batched_direct_band_sv8_b53f69bd0c", 5),
        ("rocke_attn_bwd_main_bf16_d64_thd_atomic_band_sv8_507520fcc7", 1),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_507520fcc7", 3),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_6f852f38e2", 3),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_c1c3e0a155", 3),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_f0472d6de6", 3),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_f33e88f6fe", 3),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_b53f69bd0c", 5),
    ),
    *_measured_sgpr_spills(
        _BWD_MIRROR,
        _LLVM_24_ROCM_10_1,
        "gfx942 fp16 band mirror-pairing main kernels of the default configuration (d32, d64, "
        "and the d64 one-tile twin at edge tiles): "
        "the ROCm 10.1 release's LLVM 24 build spills this many SGPRs, with no scratch",
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_104442001d", 1),
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_c261cca1bd", 1),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_5ba4b1ae75", 2),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_d8d6de58be", 5),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_e14da34697", 1),
    ),
    *_measured_sgpr_spills(
        _BWD_ACCESS,
        _LLVM_24_ROCM_10_2,
        "gfx942 d64 band main kernels with the new access values (slice sinks, slab carry): "
        "the ROCm 10.2 release's LLVM 24 build spills this many SGPRs, with no scratch",
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_507520fcc7", 4),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_6f852f38e2", 4),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_c1c3e0a155", 4),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_f0472d6de6", 4),
        ("rocke_attn_bwd_main_bf16_d64_batched_atomic_band_sv8_f33e88f6fe", 2),
        ("rocke_attn_bwd_main_bf16_d64_batched_direct_band_sv8_b53f69bd0c", 1),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_507520fcc7", 2),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_6f852f38e2", 2),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_c1c3e0a155", 2),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_f0472d6de6", 2),
        ("rocke_attn_bwd_main_fp16_d64_batched_atomic_band_sv8_f33e88f6fe", 2),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_b53f69bd0c", 1),
    ),
    *_measured_sgpr_spills(
        _BWD_MIRROR,
        _LLVM_24_ROCM_10_2,
        "gfx942 fp16 band mirror-pairing main kernels of the default configuration (d32, d64, "
        "and the d64 one-tile twin at edge tiles): "
        "the ROCm 10.2 release's LLVM 24 build spills this many SGPRs, with no scratch",
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_104442001d", 1),
        ("rocke_attn_bwd_main_fp16_d32_batched_direct_band_sv8_c261cca1bd", 1),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_5ba4b1ae75", 1),
        ("rocke_attn_bwd_main_fp16_d64_batched_direct_band_sv8_d8d6de58be", 4),
    ),
)


def measured_budget_kernels(path: str) -> frozenset[str]:
    """The kernel names ``MEASURED_BUDGETS`` holds for the test file ``path``,
    whatever the compiler, so the test can fail a name it no longer builds."""
    return frozenset(
        budget.kernel_name for budget in MEASURED_BUDGETS if budget.path == path
    )


def measured_budget(
    path: str, kernel_name: str, build: CompilerBuild
) -> MeasuredBudget | None:
    """The measured budget the test file ``path`` holds for ``kernel_name`` on
    the compiler ``build`` (``rocke.tests.comgr.loaded_compiler_build()``), or
    None when it holds none for that compiler."""
    return next(
        (
            budget
            for budget in MEASURED_BUDGETS
            if budget.path == path
            and budget.kernel_name == kernel_name
            and budget.compilers.include(build)
        ),
        None,
    )


def measured_scratch_allowance(
    path: str, kernel_name: str, build: CompilerBuild
) -> int:
    """The scratch bytes the test file ``path`` allows ``kernel_name`` when
    built by ``build``: its measured budget's (:func:`measured_budget`), else 0."""
    budget = measured_budget(path, kernel_name, build)
    return budget.scratch_bytes if budget is not None else 0


_DGRAD_CORRECTNESS = (
    "library/tests/test_conv_dgrad_correctness.py::TestConvDgradCorrectness"
)
# What the LLVM 24 compiler builds below get wrong in some gfx950 dgrad kernels.
_SGPR_SPLIT_SPILL = (
    "the register allocator splits an SGPR tuple filled by one scalar load, "
    "copies only some of its pieces, spills the whole tuple and later reads a piece "
    "it never copied (a compiler defect: rocKE's IR is the same for every "
    "LLVM 24 build, and LLVM 20 builds these kernels correctly)"
)
# Where _SGPR_SPLIT_SPILL stands, which its quarantine records.
_SGPR_SPLIT_SPILL_STATUS = (
    "dispatch cannot select these kernels, since none is a registered instance "
    "(test_grouped_conv_dispatch.py checks; a known issue: "
    "platform/dsl_docs/architecture/gfx_support_audit.md); the expiry follows "
    "the compiler fix, which has no target date yet"
)
# The compiler issue that tracks _SGPR_SPLIT_SPILL.
_SGPR_SPLIT_SPILL_ISSUE = "LCOMPILER-3317"
# The quarantine of _SGPR_SPLIT_SPILL expires as late as the window allows
# while the compiler fix has no target date.
_SGPR_SPLIT_SPILL_EXPIRES = "2027-01-28"


QUARANTINED: tuple[QuarantinedTest, ...] = (
    # Keyed by LLVM major, not commit: CI's compiler moves with each TheRock
    # update, and each of its builds measured here miscompiles this kernel.
    QuarantinedTest(
        f"{_DGRAD_CORRECTNESS}FullSample::test_fp16_depthwise_stride2",
        _SGPR_SPLIT_SPILL_ISSUE,
        "the full sample builds every candidate of the dgrad sweep sample; with "
        f"CI's LLVM 24 builds ({_LLVM_24_CI_COMMIT} and "
        f"{_LLVM_24_THEROCK_38FAAE6_COMMIT}) the kernel at tile 256x64x32, warp "
        "tile 32x32x16, compv4 miscompares on gfx950 in this test (rel_err "
        f"0.89): {_SGPR_SPLIT_SPILL}; {_SGPR_SPLIT_SPILL_STATUS}",
        _LIBRARY,
        _SGPR_SPLIT_SPILL_EXPIRES,
        arches=("gfx950",),
        compilers=_LLVM_24,
    ),
    QuarantinedTest(
        f"{_DGRAD_CORRECTNESS}FullSample",
        _SGPR_SPLIT_SPILL_ISSUE,
        "the full sample builds every candidate of the dgrad sweep sample; with "
        "the LLVM 24 build a ROCm install ships (llvm-project "
        f"{_LLVM_24_ROCM_INSTALL_COMMIT}), kouter ukd kernels return NaN on gfx950 "
        "in the stride-1 tests and test_fp16_resnet_shape (tile 256x128x64, warp "
        "tile 32x32x16, compv3) and the stride-2 tests (tile 256x16x64, warp tile "
        "16x16x32, compv4), and ukd kernels at tiles 128x16x64 and 256x16x32, "
        "warp tile 16x16x32, compv4 miscompare in the depthwise large-filter test "
        "(rel_err 1.33). CI's LLVM 24 builds build all six correctly: "
        f"{_SGPR_SPLIT_SPILL}; {_SGPR_SPLIT_SPILL_STATUS}",
        _LIBRARY,
        _SGPR_SPLIT_SPILL_EXPIRES,
        arches=("gfx950",),
        compilers=Compilers(llvm_commits=(_LLVM_24_ROCM_INSTALL_COMMIT,)),
        tests=(
            "test_bf16_depthwise_large_filter",
            "test_bf16_stride1",
            "test_bf16_stride2",
            "test_fp16_resnet_shape",
            "test_fp16_stride1",
            "test_fp16_stride2",
        ),
    ),
    QuarantinedTest(
        "library/tests/test_attention_additive_bias_gfx950_numeric.py::"
        "test_additive_bias_with_features_matches_reference",
        "AICK-3375",
        "on gfx950 the attention selector routes the single-sequence bf16 "
        "sliding-window prefill (384 queries over 640 keys, window 64) to the "
        "transposed 32x32 score path, where the test's route pin expects 16x16, "
        "so the route assertion fails before launch, with torch and without, in "
        "each of its four bias-layout and head cases; the selector owners decide "
        "whether the pin or the selector is right",
        _LIBRARY,
        "2026-12-23",
        arches=("gfx950",),
        params=("tiled_window_1seq", "bf16"),
    ),
)


def waiting_entry(
    path: str,
    node_name: str,
    reason: str | None,
    *,
    deselected: bool = False,
    quarantined: Sequence[QuarantinedTest] | None = None,
) -> PendingTest | QuarantinedTest | None:
    """The record of why no CI lane ran the case ``node_name`` of the test file
    ``path`` (relative to the rocke directory), or None when nothing records it.

    ``reason`` is why a CI lane that collected the case did not run it: its
    skip or deselection reason (``deselected`` says which), or None when no CI
    lane collected it. The case is recorded by its quarantine (an entry of
    ``quarantined``; None: ``QUARANTINED``), or that of the test that runs its
    file (one that names arches or compilers, only where it was skipped as
    quarantined), or by an entry that covers it (:meth:`PendingTest.covers`),
    the one that names its test first.
    """
    entries = quarantine_entries(quarantined)
    quarantine = quarantined_test(path, node_name, quarantined=entries) or next(
        (entry for entry in entries if path in entry.runs_files), None
    )
    if quarantine is not None and (
        not (quarantine.arches or quarantine.compilers)
        or (reason is not None and reason.startswith(QUARANTINE_SKIP_PREFIX))
    ):
        return quarantine
    covering = [
        entry
        for entry in PENDING
        if entry.covers(path, node_name, reason, deselected=deselected)
    ]
    # The record of the test it names comes before its file's.
    return next((entry for entry in covering if entry.node), None) or next(
        iter(covering), None
    )


def python_files_under_test_roots(rocke_dir: Path) -> list[str]:
    """Every Python file under :data:`TEST_FILE_ROOTS` of the source checkout
    at ``rocke_dir``, relative to it, sorted: the files a run may collect tests
    from (an entry may name a test module that is not ``test_*.py``). Only the
    files git tracks or would track
    (:func:`~rocke.tests.source_tree.source_files`), so a build tree or virtual
    environment inside the checkout, which may hold copies of the tests, adds
    none."""
    return [
        path
        for path in source_files(rocke_dir)
        if path.endswith(".py")
        and any(path.startswith(f"{root}/") for root in TEST_FILE_ROOTS)
    ]


def tree_test_files(rocke_dir: Path) -> set[str]:
    """Every test file of the source checkout at ``rocke_dir``, relative to it:
    the ``test_*.py`` files of :func:`python_files_under_test_roots`."""
    return {
        path
        for path in python_files_under_test_roots(rocke_dir)
        if path.rsplit("/", 1)[-1].startswith("test_")
    }
