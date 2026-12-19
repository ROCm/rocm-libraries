# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks of a PR against the test reports of its head's CI: the tests and CTest entries it adds or changes that CI
skips, and the entry-time data it changes against CI's durations. Each is a peer check of the review's checks:
rkmon_lib/peer_checks.py registers them (CHECKS, KEYS, VALUES_ONLY, LINE_CHECKS and NEEDS below), runs them and
reports them. Git reads, and GitHub reads (GETs) of the head's check runs and of its CI test jobs' logs.

Both are leads, never flags: a review's checks often run before CI's test jobs finish, and a flag that reads NOT RUN
then would send each merge-only head to verification. `rk peer-checks N --check ciskips` (or citimes) reads them again
once CI has finished.

The CI test jobs: the latest attempt of each check run at the head whose name ci_tests' jobs matches, but those GitHub
never started. A check reads their logs only when the PR gives it something to check, and is not run (NotRun) while
one of them has not finished, when none ran, or when a log is not read: the job it could not read may be the one that
runs a test. What it reads in a log (`read_log`): pytest's results (`<file>::[<class>::]<test>[<params>] <STATE>`, the
file by its path from where pytest ran, or -rA's `<STATE> <file>::<test>`), its skip reasons (-rs: `SKIPPED [<n>]
<file>:<line>: <reason>`, n skips for that reason at that line) and its summaries (`== 3 passed, 9 skipped in 1.2s
==`); CTest's results (`<i>/<n> Test #<k>: <entry> .... <State> <s> sec`) and commands (`Test command: ...`). A line
of a CTest entry's output starts with the entry's number (`<k>: `), and a result, a skip reason, a summary or a command
on it is read as that entry's.

A test's skip reasons are those pytest gives at its lines, else at the lines of its file outside every test the jobs
collect (its helpers and fixtures, and the file's own skip when the jobs collect none of its tests); a test with none
there may have skipped for any reason the CTest entries that report its file give. A skip reason is by design when
ci_tests' skips_by_design matches it: a skip the repository's CI makes on purpose, such as a test another CI job runs
or one that needs hardware CI lacks.

Leads:
- ciskips: (1) the tests a PR adds or changes (the functions and methods of a test file under the watched folder that
  the PR adds a line to, decorators included) that every CI test job running their file skips: their results are all
  SKIPPED (a file of the log whose path from where pytest ran ends the test file's path, or that has its name and
  reports one of its tests: an installed copy under other folders), or the jobs collect no test
  of the file and give a skip reason at its lines. CI never runs them. But a test whose skip reasons, or the reasons of
  the entries that report its file when it has none, are all by design. One item per file, naming each test, whether
  the PR adds or changes it, and its skip reasons that are not by design. (2) a CTest entry the PR adds (named on a line
  the PR adds to a CMake file under the watched folder, and nowhere under the folder at the merge base) whose pytest
  runs, over the CI test jobs that run it, skip more tests than they run, beside the skips by design, or run none: CI
  checks little of it.
- citimes: for a PR that changes the entry-time data or its tools (entry_times, below), for each system the data times:
  (1) an entry whose CI time is over its recorded time by more than OVER_SHARE and by OVER_MIN_S seconds or more (for
  an entry that each job runs a share of, the sum of its results over the system's jobs; for any other, its slowest;
  an entry that did not pass in every job of the system is not compared); (2) a recorded entry that no CI test job of
  the system ran (one item for the system when its jobs ran none of the entries it records: CI does not run them); (3)
  an entry the system's jobs ran, of those the data must time, with no recorded time.

The repository's values are package keys of the section peer_checks (rkmon_lib/peer_checks.py): ci_tests, the CI test
reports: {jobs: a regular expression over the names of the CI jobs that report the watched folder's tests;
skips_by_design: a regular expression over the skip reasons that are by design (optional)}; entry_times, the
entry-time data: {file: its path under the watched folder; changed: a regular expression over the paths under the
watched folder of the tools that write or read it; times: the field of a system's record that maps each entry to its
seconds; systems: each system's key in the data -> a regular expression over the names of its CI test jobs; entries: a
regular expression over the CTest entries the data must time (while it is blank, rule (3) has nothing to check); split:
a regular expression over an entry's CTest command that marks an entry each job runs a share of}.
"""
from __future__ import annotations

import json
import re
import typing

from . import ci_runs, gh, gitops, job_logs, known_infra, prtree, shard_times
from .pr_lines import (
    CMAKE_FILE,
    def_span,
    file_texts,
    in_dir,
    is_comment,
    item,
    parse_py,
    py_functions,
    rel_path,
)

# check -> (status tag, status key, section title, lead)
CHECKS = {
    "ciskips": (
        "CISKIPS",
        "ciskips",
        "Lead, never a flag: tests and CTest entries of the PR that CI skips",
        True,
    ),
    "citimes": (
        "CITIMES",
        "citimes",
        "Lead, never a flag: entry-time data against the durations and entries of CI",
        True,
    ),
}
KEYS = {"ciskips": ("ci_tests",), "citimes": ("ci_tests", "entry_times")}
VALUES_ONLY = ("ciskips", "citimes")
NEEDS = {"ciskips": ("slug", "job_logs"), "citimes": ("slug", "job_logs")}

OVER_SHARE, OVER_MIN_S = 0.15, 5.0
NAMES_SHOWN, REASONS_SHOWN, REASON_CHARS = 6, 3, 120
NOT_STARTED = ("skipped",)  # the conclusion of a CI job GitHub never started
TEST_FILE = re.compile(r"(^|/)test_[^/]*\.py$|_test\.py$")
# A line of a CTest entry's output (`<k>: `), and a pytest worker's tag at the start of one (`[w0] `).
OUTPUT = re.compile(r"^(\d+): ")
WORKER = re.compile(r"^\[\w+\] ")
RESULT = re.compile(
    r"(\S+?\.py)::(\S.*?) "
    r"(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS|SUBPASSED|SUBFAILED|SUBSKIPPED)\b"
)
SHORT = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS) (\S+?\.py)::(\S+)")
SKIPS = frozenset({"SKIPPED", "SUBSKIPPED"})
REASON = re.compile(r"^SKIPPED \[(\d+)\] (\S+?\.py):(\d+): (.*)$")
SUMMARY = re.compile(r"^=+ (.+?) in [\d.]+s(?: \([\d:.]+\))? =+$")
COUNT = re.compile(
    r"(\d+) (subtests? )?(passed|failed|skipped|deselected|errors?|xfailed|xpassed)\b"
)
RAN = ("passed", "failed", "error", "errors", "xfailed", "xpassed")
COMMAND = "Test command: "


class Report(typing.NamedTuple):
    """What one CI job's log reports (read_log).

    results: (file as the log names it, test) -> its states. entries_of: file -> the CTest numbers whose output reports
    its results (None for a result outside every entry's output). reasons: (file, line, reason, CTest number or None,
    skips) of each skip reason. counts: CTest number -> pytest's counts over its summaries. entries: CTest number ->
    (entry, state, seconds). commands: CTest number -> its command.
    """

    results: dict[tuple[str, str], set[str]]
    entries_of: dict[str, set[int | None]]
    reasons: list[tuple[str, int, str, int | None, int]]
    counts: dict[int, dict[str, int]]
    entries: dict[int, tuple[str, str, float]]
    commands: dict[int, str]


def _file(path: str) -> str:
    """A file as a log names it, with forward slashes and no leading `./`."""
    return re.sub(r"^(?:\./)+", "", path.replace("\\", "/"))


def _name(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _test(node: str) -> str:
    """A test's id after its file, without its parameters: `Class::test` or `test`."""
    return re.split(r"[\s\[]", node, maxsplit=1)[0]


def read_log(text: str, files: frozenset[str] = frozenset()) -> Report:
    """What a CI job's log reports (the module's docstring): the results of the test files named in FILES (none while
    it is empty), every skip reason, and pytest's counts and CTest's results and commands by CTest number.
    """
    rep = Report({}, {}, [], {}, {}, {})
    for raw in text.split("\n"):
        ln = ci_runs.LOG_TIMESTAMP.sub("", raw).rstrip("\r")
        if "Test" in ln and "#" in ln:
            m = shard_times.CTEST_DONE.search(ln)
            if m:
                rep.entries[int(m["number"])] = (
                    m["name"],
                    m["state"].strip(),
                    float(m["seconds"]),
                )
                continue
        k = None
        m = OUTPUT.match(ln)
        if m:
            k, ln = int(m.group(1)), ln[m.end() :]
        ln = WORKER.sub("", ln, count=1)
        if k is not None and ln.startswith(COMMAND):
            rep.commands[k] = ln[len(COMMAND) :]
        elif k is not None and ln.startswith("=") and " in " in ln:
            s = SUMMARY.match(ln.strip())
            if s:
                got = rep.counts.setdefault(k, {})
                for n, sub, what in COUNT.findall(s.group(1)):
                    if not sub:
                        got[what] = got.get(what, 0) + int(n)
        elif ln.startswith("SKIPPED ["):
            m = REASON.match(ln)
            if m:
                rep.reasons.append(
                    (_file(m.group(2)), int(m.group(3)), m.group(4), k, int(m.group(1)))
                )
        elif files and ".py::" in ln:
            m = SHORT.match(ln)
            got = (m.group(2), m.group(3), m.group(1)) if m else None
            if not got:
                m = RESULT.search(ln)
                got = (m.group(1), m.group(2), m.group(3)) if m else None
            if got and _name(_file(got[0])) in files:
                f = _file(got[0])
                rep.results.setdefault((f, _test(got[1])), set()).add(got[2])
                rep.entries_of.setdefault(f, set()).add(k)
    return rep


def test_runs(slug: str, sha: str, jobs: str) -> list[dict]:
    """The latest attempt of each check run at SHA whose name JOBS (a regular expression) matches, but those GitHub never
    started; NotRun when the runs are not read, when none matches, while one of them has not finished, or when none
    ran."""
    if not slug:
        raise prtree.NotRun("no repository given (--slug)")
    try:
        runs = ci_runs.check_runs({"repo": slug}, sha)
    except gh.GhError as exc:
        raise prtree.NotRun(f"GitHub not read: {str(exc)[:160]}")
    pattern = re.compile(jobs)
    mine = [r for r in runs if pattern.search(r["name"])]
    if not mine:
        raise prtree.NotRun(f"no CI test job at {sha[:10]} (ci_tests)")
    names = {r["name"] for r in mine}
    waiting = {r["name"] for r in mine if ci_runs.running(r)}
    if waiting:
        raise prtree.NotRun(
            f"{len(waiting)} of the {len(names)} CI test jobs at {sha[:10]} have not finished"
        )
    ran = [
        r for r in ci_runs.latest(mine).values() if r["conclusion"] not in NOT_STARTED
    ]
    if not ran:
        raise prtree.NotRun(f"no CI test job ran at {sha[:10]}")
    return ran


def logs_of(
    slug: str, runs: list[dict], where: str | None = None
) -> typing.Iterator[tuple[dict, str]]:
    """(run, its job's log) for each of RUNS, one at a time, read through rkmon_lib/job_logs.py and kept in the folder
    WHERE (the checks' --job-logs; None: nothing kept); NotRun when one is not read."""
    for r in runs:
        job = known_infra.job_id(r)
        if job is None:
            raise prtree.NotRun(f"{r['name']}: its check run names no job")
        try:
            text = job_logs.text(slug, job, job_logs.finished(r), where)
        except gh.GhError as exc:
            raise prtree.NotRun(
                f"the log of {r['name']} was not read: {str(exc)[:120]}"
            )
        yield r, text


def ci_tests_values(spec) -> tuple[str, re.Pattern | None]:
    """ci_tests' jobs and its skips_by_design, compiled (None when it has none); ValueError when it names no jobs."""
    if not isinstance(spec, dict) or not spec.get("jobs"):
        raise ValueError("ci_tests has no jobs")
    by_design = spec.get("skips_by_design")
    return spec["jobs"], re.compile(by_design) if by_design else None


def _by_design(reasons: set[str], by_design: re.Pattern | None) -> bool:
    """Whether there are REASONS and every one is by design."""
    return bool(by_design and reasons and all(by_design.search(w) for w in reasons))


def _sha(repo: str, head: str) -> str:
    return gitops.git(repo, "rev-parse", f"{head}^{{commit}}").strip()


class Test(typing.NamedTuple):
    """A function or method of a test file, as ciskips reads it."""

    name: str  # its id after the file: `Class::test` or `test`
    span: frozenset[int]  # its lines, decorators included
    added: bool  # the PR adds its def line
    changed: bool  # the PR adds a line of its span


def file_tests(repo: str, head: str, diff: dict, K: str) -> dict[str, list[Test]]:
    """path -> every function and method of each test file under the watched folder K that the PR adds lines to,
    when it adds lines to one of them."""
    paths = [
        p
        for p, rec in sorted(diff.items())
        if rec["lines"] and p.startswith(K + "/") and TEST_FILE.search(p)
    ]
    texts = file_texts(repo, head, paths)
    out: dict[str, list[Test]] = {}
    for p in paths:
        tree = parse_py(texts[p])
        added = {n for n, _t in diff[p]["lines"]}
        fns = [
            Test(
                f"{cls.name}::{fn.name}" if cls else fn.name,
                frozenset(def_span(fn)),
                fn.lineno in added,
                bool(added & def_span(fn)),
            )
            for fn, cls in (py_functions(tree) if tree else ())
        ]
        if any(t.changed for t in fns):
            out[p] = fns
    return out


def _same_file(log_file: str, path: str) -> bool:
    """Whether a file as a log names it (its path from where pytest ran) is PATH: PATH ends with it."""
    return path == log_file or path.endswith("/" + log_file)


class Skips(typing.NamedTuple):
    """What ciskips gathers over the CI test jobs' logs for the PR's test files and CTest entries."""

    results: dict[tuple[str, str], set[str]]  # (file as a log names it, test) -> states
    reasons: set[
        tuple[str, int, str]
    ]  # (file, line, reason) at the lines of the PR's test files
    around: dict[
        str, set[str]
    ]  # file -> every reason the entries that report its results give
    entries: dict[
        str, list[tuple[dict, int]]
    ]  # entry -> (counts, skips by design) per job


def gather(
    slug: str,
    runs: list[dict],
    names: frozenset[str],
    by_design: re.Pattern | None,
    where: str | None = None,
) -> Skips:
    """Skips over the logs of RUNS (kept in WHERE: logs_of), for the test files named NAMES."""
    out = Skips({}, set(), {}, {})
    for _run, text in logs_of(slug, runs, where):
        rep = read_log(text, names)
        by_k: dict[int | None, list[tuple[str, int]]] = {}
        for f, line, why, k, n in rep.reasons:
            by_k.setdefault(k, []).append((why, n))
            if _name(f) in names:
                out.reasons.add((f, line, why))
        for key, states in rep.results.items():
            out.results.setdefault(key, set()).update(states)
        for f, ks in rep.entries_of.items():
            out.around.setdefault(f, set()).update(
                w for k in ks for w, _n in by_k.get(k, ())
            )
        for k, (entry, _state, _secs) in rep.entries.items():
            if k in rep.counts:
                designed = sum(
                    n for w, n in by_k.get(k, ()) if _by_design({w}, by_design)
                )
                out.entries.setdefault(entry, []).append((rep.counts[k], designed))
    return out


def _skipped_tests(
    path: str, fns: list[Test], got: Skips, by_design: re.Pattern | None, K: str
) -> dict | None:
    """ciskips' item for the changed tests of PATH that every CI job running their file skips, but by design; None when
    there is none."""
    defined = {t.name for t in fns}
    # A log's file is PATH when it ends PATH, or when it has PATH's name and reports a test PATH defines: a copy that
    # an install lays out under other folders.
    files = {
        f
        for f, name in got.results
        if _same_file(f, path) or (_name(f) == _name(path) and name in defined)
    } | {f for f, _n, _w in got.reasons if _same_file(f, path)}
    mine = {(n, w) for f, n, w in got.reasons if f in files}
    collected = {name for f, name in got.results if f in files}
    inside = set().union(*(t.span for t in fns if t.name in collected))
    helpers = {w for n, w in mine if n not in inside}
    whole = not collected and bool(helpers)  # the jobs skip the file itself
    around = set().union(*(got.around.get(f, set()) for f in files))
    flagged: list[Test] = []
    shown: set[str] = set()
    for t in fns:
        states = set().union(*(got.results.get((f, t.name), set()) for f in files))
        if not t.changed or not (states <= SKIPS if states else whole):
            continue
        own = {w for n, w in mine if n in t.span} or helpers
        if _by_design(own or around, by_design):
            continue
        flagged.append(t)
        shown |= {w for w in own if not _by_design({w}, by_design)}
    if not flagged:
        return None
    n = len(flagged)
    names = ", ".join(
        f"`{t.name}` ({'added' if t.added else 'changed'})"
        for t in flagged[:NAMES_SHOWN]
    )
    if n > NAMES_SHOWN:
        names += f", +{n - NAMES_SHOWN} more"
    what = (
        f"{n} tests the PR adds or changes skip in every CI job that runs their file: {names}"
        if n > 1
        else f"1 test the PR adds or changes skips in every CI job that runs its file: {names}"
    )
    if shown:
        why = "; ".join(w[:REASON_CHARS] for w in sorted(shown)[:REASONS_SHOWN])
        what += f"; skip reason{'s' * (len(shown) > 1)}: {why}"
    else:
        what += "; the logs give no skip reason in the file"
    return item(path, K, min(flagged[0].span), what)


def _known(repo: str, rev: str, K: str, name: str) -> bool:
    """Whether NAME is a word of a file under the watched folder K at REV."""
    return bool(
        gitops.git(
            repo, "grep", "-l", "-w", "-F", "-e", name, rev, "--", K, check=False
        ).strip()
    )


def _skipped_entries(
    cmake: list, entries: dict, K: str, known: typing.Callable[[str], bool]
) -> list[dict]:
    """ciskips' items for the CTest entries the PR adds (named on its added CMake lines, and not KNOWN at its merge
    base) whose pytest runs skip more than they run, beside the skips by design, or run none.
    """
    out = []
    for name, runs in sorted(entries.items()):
        named = re.compile(rf"(?<![\w.-]){re.escape(name)}(?![\w.-])")
        at = next(((p, n) for p, n, t in cmake if named.search(t)), None)
        if at is None:
            continue
        ran = sum(c.get(w, 0) for c, _d in runs for w in RAN)
        skipped = sum(c.get("skipped", 0) for c, _d in runs)
        designed = min(skipped, sum(d for _c, d in runs))
        if ran:
            thin = skipped - designed > ran
        else:  # it runs none: all its tests skip, some not by design, or it has none
            thin = skipped > designed or not skipped
        if not thin or known(name):
            continue
        jobs = f"{len(runs)} CI job{'s' * (len(runs) != 1)}"
        if skipped:
            what = f"CTest entry `{name}` skips {skipped} of the {skipped + ran} tests it runs in {jobs}"
            if designed:
                what += f" ({designed} of the skips by design)"
        else:
            what = f"CTest entry `{name}` runs no test in {jobs}"
        out.append(item(at[0], K, at[1], what))
    return out


def ciskips(
    repo: str,
    head: str,
    mb: str,
    diff: dict,
    K: str,
    slug: str,
    tests: dict,
    where: str | None = None,
) -> list[dict]:
    """The module's docstring: (1) per test file, its tests the PR adds or changes that every CI test job running their
    file skips, but by design; (2) the CTest entries the PR adds (its added CMake lines name them, the merge base MB
    does not) that skip more tests than they run in CI. TESTS: ci_tests.
    """
    jobs, by_design = ci_tests_values(tests)
    changed = file_tests(repo, head, diff, K)
    cmake = [
        (p, n, t)
        for p, rec in sorted(diff.items())
        if p.startswith(K + "/") and CMAKE_FILE.search(p)
        for n, t in rec["lines"]
        if not is_comment(p, t)
    ]
    if not changed and not cmake:
        return []
    runs = test_runs(slug, _sha(repo, head), jobs)
    got = gather(slug, runs, frozenset(_name(p) for p in changed), by_design, where)
    out = [
        x
        for path, fns in changed.items()
        for x in [_skipped_tests(path, fns, got, by_design, K)]
        if x
    ]
    return out + _skipped_entries(
        cmake, got.entries, K, lambda name: _known(repo, mb, K, name)
    )


def _ci_time(results: list[tuple[str, float, bool]]) -> float | None:
    """An entry's CI time from its results in a system's jobs, each (state, seconds, whether the job ran a share of it):
    the sum of its shares, else its slowest; None unless it passed in every job."""
    if not results or any(state != "Passed" for state, _s, _share in results):
        return None
    secs = [s for _state, s, _share in results]
    return sum(secs) if any(share for *_x, share in results) else max(secs)


def _line(rows: list[str], system: str, key: str) -> int:
    """The line of KEY's first mention after SYSTEM's first in the data's text (1-based); SYSTEM's own, else 1."""
    start = next((i for i, r in enumerate(rows) if f'"{system}"' in r), None)
    if start is None:
        return 1
    return next(
        (i + 1 for i in range(start, len(rows)) if f'"{key}"' in rows[i]), start + 1
    )


def citimes(
    repo: str,
    head: str,
    diff: dict,
    K: str,
    slug: str,
    tests: dict,
    spec: dict,
    where: str | None = None,
) -> list[dict]:
    """The module's docstring: for a PR that changes the entry-time data SPEC names or its tools, the entries whose CI
    time is over the recorded one, the recorded entries CI never ran and the entries CI ran with no recorded time.
    TESTS: ci_tests.
    """
    jobs, _by_design = ci_tests_values(tests)
    for key in ("file", "times", "systems"):
        if not spec.get(key):
            raise ValueError(f"entry_times has no {key}")
    data_path = in_dir(K, spec["file"])
    tools = re.compile(spec["changed"]) if spec.get("changed") else None
    if not any(
        p == data_path
        or (tools and p.startswith(K + "/") and tools.search(rel_path(p, K)))
        for p in diff
    ):
        return []
    text = file_texts(repo, head, [data_path])[data_path]
    if text is None:
        return []
    try:
        data = json.loads(text)
    except ValueError as exc:
        return [item(data_path, K, 1, f"the entry-time data is not JSON: {exc}")]
    runs = test_runs(slug, _sha(repo, head), jobs)
    systems = {s: re.compile(p) for s, p in spec["systems"].items()}
    timed = re.compile(spec["entries"]) if spec.get("entries") else None
    split = re.compile(spec["split"]) if spec.get("split") else None
    ran: dict[str, dict[str, list]] = {s: {} for s in systems}
    for run, log in logs_of(slug, runs, where):
        mine = [s for s, pattern in systems.items() if pattern.search(run["name"])]
        if not mine:
            continue
        rep = read_log(log)
        for k, (entry, state, secs) in rep.entries.items():
            share = bool(split and split.search(rep.commands.get(k, "")))
            for s in mine:
                ran[s].setdefault(entry, []).append((state, secs, share))
    rows = text.split("\n")
    out = []
    for s in systems:
        record = data.get(s) if isinstance(data, dict) else None
        rec = record.get(spec["times"]) if isinstance(record, dict) else None
        if not isinstance(rec, dict) or not ran[s]:
            continue
        for entry, results in sorted(ran[s].items()):
            ci = _ci_time(results)
            if entry not in rec:
                if timed and timed.search(entry):
                    took = f" ({ci:.0f} s)" if ci is not None else ""
                    out.append(
                        item(
                            data_path,
                            K,
                            _line(rows, s, spec["times"]),
                            f"{s}: `{entry}` ran in CI{took} with no recorded time",
                        )
                    )
                continue
            r = rec[entry]
            if (
                ci is None
                or not isinstance(r, (int, float))
                or ci <= r * (1 + OVER_SHARE)
                or ci - r < OVER_MIN_S
            ):
                continue
            over = f" (+{round(100 * (ci / r - 1))}%)" if r > 0 else ""
            out.append(
                item(
                    data_path,
                    K,
                    _line(rows, s, entry),
                    f"{s}: `{entry}` took {ci:.0f} s in CI against its recorded {r:.0f} s{over}",
                )
            )
        unrun = sorted(set(rec) - set(ran[s]))
        if unrun and len(unrun) == len(rec):  # CI ran none of them: one fact, one item
            out.append(
                item(
                    data_path,
                    K,
                    _line(rows, s, spec["times"]),
                    f"{s}: no {s} CI test job ran any of the {len(rec)} entries the data records",
                )
            )
            continue
        for entry in unrun:
            out.append(
                item(
                    data_path,
                    K,
                    _line(rows, s, entry),
                    f"{s}: `{entry}` has a recorded time, but no {s} CI test job ran it",
                )
            )
    return out


# check -> (function of the run's context, one item, many items, the pass line)
LINE_CHECKS = {
    "ciskips": (
        lambda c: ciskips(
            c.repo,
            c.head,
            c.mb,
            c.diff,
            c.K,
            c.slug,
            c.v["ci_tests"],
            c.job_logs,
        ),
        "test file or CTest entry CI skips",
        "test files or CTest entries CI skips",
        "no test or CTest entry the PR adds or changes is skipped in every CI job that runs it",
    ),
    "citimes": (
        lambda c: citimes(
            c.repo,
            c.head,
            c.diff,
            c.K,
            c.slug,
            c.v["ci_tests"],
            c.v["entry_times"],
            c.job_logs,
        ),
        "entry time out of line with CI",
        "entry times out of line with CI",
        "the entry-time data the PR changes matches CI's durations and entries",
    ),
}
