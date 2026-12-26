# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A job's results, as its `results` field says to read them from its output folder; its flaky rerun's; the per-test
history and the flake record; `base` from the last nightly; comparisons; reproduce blocks; and the failure stack.

- RESULTS_FILE: the results file a `json` job writes in its output folder (cases.RESULTS_FILE).
- HISTORY: the per-test results in the test runs' state folder (`history.jsonl`), one line per test of each job that
  ended with its tests read: `run` (the run's id), `job_run` (the run of the job), `job`, `selection` (the job's),
  `context`, `runner`, `accelerator`, `tier`, `module`, `test`, `status`, `reason`, `rerun` (the flaky rerun's pass or
  fail, or None), `outcome` (the job's). Comparisons, baselines and `base` read it.
- FLAKES: the flake record in the test runs' state folder (`flakes.jsonl`): one line per test that passed on its
  rerun: `run`, `job_run`, `context`, `runner`, `accelerator`, `module`, `test`, `reason` (the first attempt's).
- `read(job, output) -> (results, problem)`: JOB's results from its output folder OUTPUT: None and "" for a job judged
  by its exit code (`exit`); for `json`, RESULTS_FILE read as a `testruns.results` file; for `junit`, its JUnit files
  (cases.junit) as a `testruns.results` file's `tests`; else None with why ("results missing", "results unreadable:
  <why>", "results refused: <problem>", or for `hook`, whose parse hook is not run here, "results of kind hook are not
  read here").
- `reruns(job, record) -> {(module, test): "pass" | "fail"}`: the flaky rerun's answer per test it reran, from the
  job's record folder RECORD (script.RERUN_FOLDER): a test rerun alone passed when its command exited 0; a rerun of
  the whole command passed a test its results list as `pass` in the same module. A test the rerun did not reach
  failed. {} when there was none.
- `fill_base(tests, history, runner, accelerator, tier="") -> tests`: TESTS (a results file's) with `base: fails` set
  on each failure that has no `base`, when the last nightly run in HISTORY of the same runner, accelerator and tier
  (a test's own, else TIER) failed it with the same reason.
- `baseline_ran(history, context, job_run, accelerator, tier) -> int | None`: the tests that ran (pass, fail, error)
  in the last GREEN run in HISTORY of the same context, run of a job, accelerator and tier whose selection the
  baseline checks (plans.BASELINE_SELECTIONS; a line with none counts as `all`); None with none.
- NIGHTLY: the context whose last run gives `base` (`nightly`).
- `history_lines(run, entry, tests, verdict, reruns) -> [line]`: HISTORY's lines for ENTRY's TESTS.
- `flake_lines(run, entry, tests, verdict) -> [line]`: FLAKES' lines for the failures of TESTS that VERDICT says
  passed on rerun: named in its `passed_on_rerun`, neither among its `failures` nor failing on base.
- `record(store, name, lines)`: LINES appended to the state file NAME (HISTORY or FLAKES).
- `history(store) -> [line]`: HISTORY's lines, oldest first.
- `compare(current, earlier) -> [{module, test, mark}]`: each test of CURRENT (one job's HISTORY lines) against the
  EARLIER lines (oldest first) of the same context, accelerator, tier, module and test: a failure is `new` (it
  passed, or had no line, last time) or `still failing since <run>` (the first run of its streak); a pass that failed
  last time is `fixed`; a failure that passed on its rerun is `passed on rerun`.
- `reproduce(run, entry, test, command, pins, steps=()) -> [line]`: the reproduce block of a failure TEST: runner and
  owner, the commits, the merge (review), the PINS, the target and shard, the configure step of the results' STEPS,
  the command that reruns it (COMMAND), its last lines and `rk tests repro <run-id> <test>`.
- `stack(run, check=None) -> [line]`: the run's failure stack: its headline and gate, then each failure (context,
  runner, tier, module, test, reason, owner), the tests that passed on rerun, the failures that also fail on base, and
  the jobs that ended INCOMPLETE, CI BROKEN or not run with why. With CHECK, that check's alone: its headline and gate,
  and its jobs.
"""

from __future__ import annotations

import json
import os

from . import cases, envs, formats, outcome, plans, script

RESULTS_FILE = cases.RESULTS_FILE
HISTORY = "history.jsonl"
FLAKES = "flakes.jsonl"
NIGHTLY = "nightly"
_FORMAT = {"format": "testruns.results", "edition": 1}


def read(job: dict, output) -> tuple[dict | None, str]:
    """JOB's results from OUTPUT."""
    how = job.get("results") or "exit"
    if how == "exit":
        return None, ""
    if how == "junit":
        try:
            found = cases.junit(output)
        except ValueError as exc:
            return None, f"results unreadable: {exc}"
        if found is None:
            return None, "results missing"
        return dict(_FORMAT, tests=found), ""
    if how != "json":
        return None, f"results of kind {how} are not read here"
    path = os.path.join(str(output), RESULTS_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        return None, "results missing"
    except (OSError, ValueError) as exc:
        return None, f"results unreadable: {exc}"
    problems = formats.check(doc, "testruns.results")
    if problems:
        return None, f"results refused: {problems[0]}"
    return doc, ""


def _text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def reruns(job: dict, record) -> dict:
    """The flaky rerun's answer per test."""
    folder = os.path.join(str(record), script.RERUN_FOLDER)
    lines = (_text(os.path.join(folder, "tests")) or "").split("\n")
    keys = [(m, t) for t, _, m in (ln.partition("\t") for ln in lines) if t]
    if not keys:
        return {}
    if os.path.isdir(os.path.join(folder, "output")):
        try:
            found = cases.tests(
                os.path.join(folder, "output"), job.get("results") or ""
            )
        except ValueError:
            found = None
        passed = {cases.key(t) for t in found or [] if t.get("status") == "pass"}
        return {k: "pass" if k in passed else "fail" for k in keys}
    out = {}
    for k, one in enumerate(keys, start=1):
        rc = (_text(os.path.join(folder, f"{k}.rc")) or "").strip()
        out[one] = "pass" if rc == "0" else "fail"
    return out


def _last_run(lines: list) -> list:
    if not lines:
        return []
    last = lines[-1]["run"]
    return [ln for ln in lines if ln["run"] == last]


def fill_base(tests: list, history: list, runner, accelerator, tier: str = "") -> list:
    """TESTS with `base: fails` where the last nightly failed them with the same reason."""
    for t in tests or []:
        if t.get("status") not in outcome.FAILING or t.get("base"):
            continue
        t_tier = t.get("tier") or tier or ""
        last = _last_run(
            [
                ln
                for ln in history
                if ln.get("context") == NIGHTLY
                and ln.get("runner") == runner
                and ln.get("accelerator") == accelerator
                and (ln.get("tier") or "") == t_tier
            ]
        )
        same = [
            ln
            for ln in last
            if ln.get("module") == (t.get("module") or "")
            and ln.get("test") == t.get("test")
        ]
        if (
            same
            and same[-1].get("status") in outcome.FAILING
            and (same[-1].get("reason") or "") == (t.get("reason") or "")
        ):
            t["base"] = "fails"
    return tests


def baseline_ran(
    history: list, context: str, job_run: str, accelerator, tier
) -> int | None:
    """The tests that ran in the last GREEN run of the same context, run of a job, accelerator and tier."""
    last = _last_run(
        [
            ln
            for ln in history
            if ln.get("context") == context
            and ln.get("job_run") == job_run
            and ln.get("accelerator") == accelerator
            and (ln.get("tier") or "") == (tier or "")
            and ln.get("outcome") == outcome.GREEN
            and (ln.get("selection") or "all") in plans.BASELINE_SELECTIONS
        ]
    )
    if not last:
        return None
    return sum(1 for ln in last if ln.get("status") in ("pass",) + outcome.FAILING)


def _where(run: dict, entry: dict) -> dict:
    return {
        "run": run["id"],
        "job_run": entry["run"],
        "context": run["context"],
        "runner": entry["runner"],
        "accelerator": entry.get("target"),
    }


def history_lines(
    run: dict, entry: dict, tests: list, verdict: dict, reruns: dict
) -> list:
    """HISTORY's lines for ENTRY's TESTS."""
    where = _where(run, entry)
    return [
        dict(
            where,
            job=entry["job"],
            selection=entry.get("selection"),
            tier=t.get("tier") or entry.get("tier") or "",
            module=t.get("module") or "",
            test=t.get("test"),
            status=t.get("status"),
            reason=t.get("reason") or "",
            rerun=(
                (reruns or {}).get(cases.key(t))
                if t.get("status") in outcome.FAILING
                else None
            ),
            outcome=verdict.get("outcome"),
        )
        for t in tests or []
    ]


def flake_lines(run: dict, entry: dict, tests: list, verdict: dict) -> list:
    """FLAKES' lines for the tests that passed on rerun."""
    names = set(verdict.get("passed_on_rerun") or [])
    blocking = {cases.key(t) for t in verdict.get("failures") or []}
    where = _where(run, entry)
    out = []
    for t in tests or []:
        if (
            t.get("test") in names
            and t.get("status") in outcome.FAILING
            and t.get("base") != "fails"
            and cases.key(t) not in blocking
        ):
            out.append(
                dict(
                    where,
                    module=t.get("module") or "",
                    test=t.get("test"),
                    reason=t.get("reason") or "",
                )
            )
    return out


def record(store, name: str, lines: list) -> None:
    """LINES appended to the state file NAME."""
    if not lines:
        return
    folder = envs.ledger_folder(store.dir)
    folder.mkdir(parents=True, exist_ok=True)
    store.append_jsonl(f"{folder.name}/{name}", lines)


def history(store) -> list:
    """HISTORY's lines, oldest first."""
    return store.read_jsonl(
        f"{envs.ledger_folder(store.dir).name}/{HISTORY}", lenient=True
    )


def _key(ln: dict) -> tuple:
    return (
        ln.get("context"),
        ln.get("accelerator"),
        ln.get("tier") or "",
        ln.get("module") or "",
        ln.get("test"),
    )


def _failed(ln: dict) -> bool:
    return ln.get("status") in outcome.FAILING and ln.get("rerun") != "pass"


def compare(current: list, earlier: list) -> list:
    """Each test of CURRENT marked against the EARLIER lines."""
    past: dict = {}
    for ln in earlier:
        past.setdefault(_key(ln), []).append(ln)
    out = []
    for ln in current:
        before = past.get(_key(ln)) or []
        mark = ""
        if ln.get("status") in outcome.FAILING and ln.get("rerun") == "pass":
            mark = "passed on rerun"
        elif _failed(ln):
            if before and _failed(before[-1]):
                since = before[-1]
                for old in reversed(before):
                    if not _failed(old):
                        break
                    since = old
                mark = f"still failing since {since['run']}"
            else:
                mark = "new"
        elif before and _failed(before[-1]):
            mark = "fixed"
        if mark:
            out.append(
                {"module": ln.get("module") or "", "test": ln.get("test"), "mark": mark}
            )
    return out


def reproduce(
    run: dict, entry: dict, test: dict, command: list, pins: dict, steps=()
) -> list:
    """The reproduce block of a failure."""
    shas = run.get("shas") or {}
    short = {k: str(shas.get(k) or "")[:8] for k in ("head", "base", "merge")}
    commits = "  ".join(f"{k} {v}" for k, v in short.items() if v)
    lines = [
        f"runner:   {entry['runner']}          owner: {entry.get('owner') or 'none named'}",
        f"commits:  {commits}",
    ]
    if short["head"] and short["base"]:
        lines.append(
            f"merge:    git checkout {short['base']} && git merge --no-ff {short['head']}"
        )
    lines.append(
        "pins:     "
        + (" · ".join(f"{c} {p}" for c, p in sorted((pins or {}).items())) or "none")
    )
    shards = entry.get("shards") if isinstance(entry.get("shards"), int) else 1
    lines.append(
        f"target:   {entry.get('target') or 'any'}"
        + (f"       shard: {entry['shard']} of {shards}" if entry.get("shard") else "")
    )
    for step in steps or []:
        if step.get("name") == "configure" and step.get("command"):
            lines.append("configure: " + " ".join(str(a) for a in step["command"]))
    lines.append("test:     " + " ".join(str(a) for a in command))
    tail = test.get("tail") or []
    if tail:
        lines.append("last lines of its output:")
        lines += [f"  {ln}" for ln in tail]
    lines.append(f"rerun:    rk tests repro {run['id']} {test.get('test')}")
    return lines


def _reasons(entry: dict) -> str:
    return (
        "; ".join((entry.get("verdict") or {}).get("reasons") or [])
        or "no reason given"
    )


def stack(run: dict, check: str | None = None) -> list:
    """The run's failure stack; with CHECK, that check's."""
    o = outcome.outcome(run)
    if check is not None:
        o = o["checks"].get(check) or outcome.outcome(None)
    lines = [f"{run['context']} · {run['id']} · {o['headline']} · gate {o['gate']}"]
    rerun, on_base, other = [], [], []
    for e in run.get("jobs") or []:
        if check is not None and (e.get("check") or plans.CONTEXT_CHECK) != check:
            continue
        v = e.get("verdict") or {}
        where = f"{run['context']} · {e['runner']} · {e.get('tier') or 'no tier'}"
        for t in v.get("failures") or []:
            lines.append(
                f"{where} · {t.get('module') or e['job']} · {t.get('test')} · "
                f"{t.get('reason') or 'no reason given'} · {e.get('owner') or 'no owner'}"
            )
        rerun += [
            f"{e['runner']} · {e.get('tier') or 'no tier'} · {t}"
            for t in v.get("passed_on_rerun") or []
        ]
        on_base += [
            f"{e['runner']} · {e.get('tier') or 'no tier'} · {t}"
            for t in v.get("also_fail_on_base") or []
        ]
        if e.get("state") == "not_run":
            other.append(f"{e['run']} · not run · {_reasons(e)}")
        elif v.get("outcome") in (outcome.INCOMPLETE, outcome.CI_BROKEN):
            other.append(
                f"{e['run']} · {v['outcome']} · {_reasons(e)} · {e.get('owner') or 'no owner'}"
            )
        elif v.get("outcome") == outcome.RED and not v.get("failures"):
            other.append(
                f"{e['run']} · RED · {_reasons(e)} · {e.get('owner') or 'no owner'}"
            )
    for title, items in (
        ("Passed on rerun (counted as passed)", rerun),
        ("Also fails on base (not blocking)", on_base),
        ("Not passed", other),
    ):
        if items:
            lines += ["", title, *items]
    return lines
