# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A job's verdict, its test counts, and `outcome(run)`: the one answer the row, the cards, the merge gate and the commit
status read. Nothing else combines outcomes.

Primitives:
- Verdicts: GREEN, PARTIAL, RED, INCOMPLETE, CI_BROKEN, CANNOT_RUN_HERE (moved to another runner), SKIPPED (nothing to
  do). SEVERITY lists them most severe first; one job with several signals takes the most severe.
- MEANING_VERDICT: an exit code's meaning (plans.MEANINGS) -> its verdict.
- `counts(tests) -> dict`: pass, fail, error and skip among TESTS (a results file's `tests`), and `ran` (pass + fail +
  error).
- `count_problem(counts, selected, selection, baseline_ran) -> (problem, note)`: the PARTIAL reason a job's counts
  give, else "", and the note they give a pass. PARTIAL when ran is 0; ran is more than DROP_SHARE below the selected
  count; for a selection the baseline checks (plans.BASELINE_SELECTIONS: `all`, `recorded`), ran is more than
  DROP_SHARE below the baseline's ran (the last GREEN run of the same job, target and tier); or more than half the
  tests were skipped. The reason gives the numbers ("ran 120; last green
  ran 812"). With no selected count and no baseline the note is "no baseline yet".
- `cannot_run_here(block) -> (verdict, reason)`: a `cannot_run_here` block by its kind: `missing_capability` is
  CANNOT_RUN_HERE (the job moves); `missing_input` is INCOMPLETE, "input from <job> missing" (the run says "blocked by
  <job> (<outcome>)" when that job didn't end GREEN); `refused_command`, or no kind, is INCOMPLETE, "refused by the
  job: <reason>".
- `plain(outcome, reason="", block=None) -> verdict`: a verdict with only an outcome, its reason and its
  `cannot_run_here` block, for a job the monitor judged before or without its signals (blocked, timed out twice).
- `judge(job, table, ...) -> verdict`: one run of JOB (plans.job) judged from every signal it gave: the preflight, a
  kill, the exit code under TABLE (plans.exit_table), the results file with its steps and tests, the flaky rerun's
  results (RERUNS: cases.key, (module, test) -> "pass" or "fail") and the baseline. A verdict is a dict: `outcome`,
  `reasons`, `notes`, `counts` (with `selected` and `total`), `failures` (the tests that make it RED),
  `also_fail_on_base`, `passed_on_rerun` (names), `cannot_run_here` (the block, or None). A failure whose `base` is
  `fails`, or that passed on its rerun (the same module and name), doesn't count; when it is the only kind, a `failed`
  exit code counts as passed and the job is GREEN with its note ("<n> also fail on base", "passed on rerun: <tests>").

The run:
- A run record (runs.py writes it) holds `draft`, `bypass` (None or {"reason"}), `counted_runners` (settings.
  counted_runners), `checks` (plans.checks), `not_placed` ([{job, why, check}]) and `jobs`: one entry per run of a job,
  with `run` (its run name), `job`, `runner`, `kind`, `owner`, `gate`, `check`, `audit`, `tier`, `selection`,
  `selection_reason`, `recorded_selection` (for `selection: recorded`, how many tests `selected_tests` names, else
  None), `state` (one of STATES) and, once done, `verdict`. `not_run` is a job planned but never run (no
  runner left after its moves).
- HEADLINES: a check's headlines, in the order the first that applies wins, plus NOT_RUN for a PR with no record.
- `outcome(run) -> dict`: `gate` (PASS, FAIL or PENDING: PASS only when every check passes, FAIL when any fails),
  `headline` (the first of the checks' headlines in HEADLINES' order), `beside` and `checks`, one per check name:
  - `gate`: PASS with a bypass; FAIL when a counted job is RED; PENDING when a counted job is CI BROKEN, INCOMPLETE,
    PARTIAL, can't run here, waiting, queued, running or not run, or for a draft or no record; else PASS.
  - `headline`, and `beside`: the outcome found beside BYPASSED, CI BROKEN beside RED.
  - `status`: the commit status, {state, description} (at most 140 characters), None for a draft or no record.
  - `shown`: what the views list beside the counted jobs: counts per runner, the test selection's words, warnings,
    report-only jobs, non-blocking runners' jobs, audit jobs and their failures, jobs not placed, not run and blocked,
    the tests that passed on rerun and the failures that also fail on base.
  Counted jobs are a check's blocking jobs on the counted runners, audit jobs left out.
- `counted(run, check) -> [entry]`: CHECK's counted jobs.
- PASS, FAIL, PENDING and NOT_RUN are the test results interface's words (rkmon_lib/test_results.py).
"""

from __future__ import annotations

from ..test_results import FAIL, NOT_RUN, PASS, PENDING
from . import cases, plans

GREEN = "GREEN"
PARTIAL = "PARTIAL"
RED = "RED"
INCOMPLETE = "INCOMPLETE"
CI_BROKEN = "CI BROKEN"
CANNOT_RUN_HERE = "can't run here"
SKIPPED = "skipped"
SEVERITY = (CI_BROKEN, RED, INCOMPLETE, CANNOT_RUN_HERE, PARTIAL, GREEN, SKIPPED)
MEANING_VERDICT = {
    "passed": GREEN,
    "failed": RED,
    "incomplete": INCOMPLETE,
    "cannot_run_here": CANNOT_RUN_HERE,
    "ci_broken": CI_BROKEN,
    "skipped": SKIPPED,
}
DROP_SHARE = 0.2

DRAFT = "DRAFT"
BYPASSED = "BYPASSED"
RUNNING = "RUNNING"
WARNING = "WARNING"
NOTHING_TO_RUN = "NOTHING TO RUN"
HEADLINES = (
    DRAFT,
    BYPASSED,
    RUNNING,
    RED,
    CI_BROKEN,
    INCOMPLETE,
    PARTIAL,
    WARNING,
    GREEN,
    NOTHING_TO_RUN,
    NOT_RUN,
)
STATES = ("waiting", "queued", "running", "done", "not_run")
ACTIVE = ("waiting", "queued", "running")
STATUS_MAX = 140
FAILING = ("fail", "error")


def counts(tests: list) -> dict:
    """Pass, fail, error, skip and ran among TESTS."""
    c = {
        s: sum(1 for t in tests if t.get("status") == s)
        for s in ("pass", "fail", "error", "skip")
    }
    c["ran"] = c["pass"] + c["fail"] + c["error"]
    return c


def count_problem(c: dict, selected, selection, baseline_ran) -> tuple[str, str]:
    """The PARTIAL reason C gives, else "", and the note a pass gets."""
    ran, skip = c["ran"], c["skip"]
    if ran == 0:
        return "ran 0 tests", ""
    if selected and ran < selected * (1 - DROP_SHARE):
        return f"ran {ran} of {selected} selected", ""
    if (
        selection in plans.BASELINE_SELECTIONS
        and baseline_ran
        and ran < baseline_ran * (1 - DROP_SHARE)
    ):
        return f"ran {ran}; last green ran {baseline_ran}", ""
    if skip * 2 > ran + skip:
        return f"skipped {skip} of {ran + skip}", ""
    if not selected and not baseline_ran:
        return "", "no baseline yet"
    return "", ""


def cannot_run_here(block: dict | None) -> tuple[str, str]:
    """A `cannot_run_here` block's verdict and reason, by its kind."""
    block = block or {}
    kind = block.get("kind")
    if kind == "missing_capability":
        missing = ", ".join(str(m) for m in block.get("missing") or [])
        return CANNOT_RUN_HERE, (
            f"missing: {missing}" if missing else "missing a capability"
        )
    if kind == "missing_input":
        return INCOMPLETE, f"input from {block.get('job')} missing"
    return INCOMPLETE, f"refused by the job: {block.get('reason') or 'no reason given'}"


def _worst(signals: list) -> str:
    return min((v for v, _ in signals), key=SEVERITY.index)


def plain(outcome: str, reason: str = "", block=None) -> dict:
    """A verdict with only an outcome, its reason and its block."""
    return {
        "outcome": outcome,
        "reasons": [reason] if reason else [],
        "notes": [],
        "counts": None,
        "failures": [],
        "also_fail_on_base": [],
        "passed_on_rerun": [],
        "cannot_run_here": block,
    }


def judge(
    job: dict,
    table: dict,
    *,
    exit_code=None,
    killed: str | None = None,
    preflight: dict | None = None,
    results: dict | None = None,
    results_problem: str = "",
    reruns: dict | None = None,
    baseline_ran=None,
) -> dict:
    """One run of JOB judged from every signal it gave."""
    verdict = plain(GREEN)
    ending = plain

    if preflight and preflight.get("verdict") != "ok":
        if preflight.get("verdict") == "cannot_run_here":
            block = preflight.get("cannot_run_here") or {}
            return ending(*cannot_run_here(block), block=block)
        return ending(
            INCOMPLETE,
            f"preflight broken: {preflight.get('reason') or 'no reason given'}",
        )
    if killed:
        return ending(INCOMPLETE, killed)
    word, why = plans.meaning(table, exit_code)
    signals: list = []
    notes: list = []
    block = None
    if job.get("results", "exit") != "exit":
        if results is None:
            return ending(INCOMPLETE, results_problem or "results missing")
        tests = results.get("tests") or []
        reruns = reruns or {}
        failing = [t for t in tests if t.get("status") in FAILING]
        on_base = [t for t in failing if t.get("base") == "fails"]
        passed_again = [
            t
            for t in failing
            if t not in on_base and reruns.get(cases.key(t)) == "pass"
        ]
        blocking = [t for t in failing if t not in on_base and t not in passed_again]
        verdict["failures"] = blocking
        verdict["also_fail_on_base"] = [t["test"] for t in on_base]
        verdict["passed_on_rerun"] = [t["test"] for t in passed_again]
        if word == "failed" and not blocking and (on_base or passed_again):
            word, why = "passed", ""
        if blocking:
            first = blocking[0]
            signals.append((RED, f"{len(blocking)} failed: {first['test']}"))
        if results.get("complete") is False:
            signals.append((INCOMPLETE, "results incomplete"))
        for step in results.get("steps") or []:
            step_word = step.get("verdict")
            step_verdict = MEANING_VERDICT.get(step_word, RED)
            if step_word == "passed" or (
                step_word == "failed" and not blocking and (on_base or passed_again)
            ):
                continue
            signals.append((step_verdict, f"step {step.get('name')}: {step_word}"))
        if results.get("cannot_run_here"):
            block = results["cannot_run_here"]
        c = counts(tests)
        selection = results.get("selection") or {}
        selected = selection.get("selected") or job.get("expect_tests")
        c.update(selected=selected, total=selection.get("total"))
        verdict["counts"] = c
        if job.get("kind") == "test" and not blocking:
            problem, note = count_problem(
                c, selected, job.get("selection") or "all", baseline_ran
            )
            if problem:
                signals.append((PARTIAL, problem))
            elif note:
                notes.append(note)
        for t in tests:
            if t.get("status") == "skip" and not t.get("reason"):
                signals.append((PARTIAL, f"a skip has no reason: {t.get('test')}"))
                break
        if on_base:
            notes.append(f"{len(on_base)} also fail on base")
        if passed_again:
            notes.append("passed on rerun: " + ", ".join(verdict["passed_on_rerun"]))
    if word == "cannot_run_here" or block:
        v, r = cannot_run_here(block)
        signals.append((v, r))
    else:
        signals.append((MEANING_VERDICT[word], why))
    worst = _worst(signals)
    verdict.update(
        outcome=worst,
        reasons=[r for v, r in signals if v == worst and r],
        cannot_run_here=block if worst in (CANNOT_RUN_HERE, INCOMPLETE) else None,
        notes=notes if worst == GREEN else [],
    )
    if (
        word == "cannot_run_here"
        and not block
        and worst in (CANNOT_RUN_HERE, INCOMPLETE)
    ):
        verdict["cannot_run_here"] = {"kind": "refused_command", "reason": ""}
    return verdict


def _final(entry: dict) -> str:
    """A job entry's verdict for the gate: its outcome once done, INCOMPLETE when planned but not run."""
    if entry.get("state") == "not_run":
        return INCOMPLETE
    return (entry.get("verdict") or {}).get("outcome") or INCOMPLETE


def _clip(text: str) -> str:
    return text if len(text) <= STATUS_MAX else text[: STATUS_MAX - 1] + "…"


def _selection_words(jobs: list) -> list[str]:
    tests = [
        j
        for j in jobs
        if j.get("kind") == "test" and ((j.get("verdict") or {}).get("counts"))
    ]
    out = []
    changed = [j for j in tests if j.get("selection") == "changed"]
    if changed:
        ran = sum(
            ((j.get("verdict") or {}).get("counts") or {}).get("ran") or 0
            for j in changed
        )
        totals = [
            ((j.get("verdict") or {}).get("counts") or {}).get("total") for j in changed
        ]
        if all(totals):
            out.append(f"ran {ran} of {sum(totals)} tests, selected by change")
        else:
            out.append(f"ran {ran} tests, selected by change")
    recorded = [j for j in tests if j.get("selection") == "recorded"]
    if recorded:
        n = sum(int(j.get("recorded_selection") or 0) for j in recorded)
        out.append(f"all tests, {n} selected by change (recorded)")
    reasons = []
    for j in tests:
        if j.get("selection") not in ("changed", "recorded"):
            r = j.get("selection_reason") or ""
            if r not in reasons:
                reasons.append(r)
    out += [f"all tests: {r}" if r else "all tests" for r in reasons]
    return out


def _named(entries: list) -> list[dict]:
    return [
        {
            "run": e.get("run"),
            "runner": e.get("runner"),
            "owner": e.get("owner"),
            "state": e.get("state"),
            "outcome": (
                (e.get("verdict") or {}).get("outcome")
                if e.get("state") == "done"
                else e.get("state")
            ),
            "reasons": (e.get("verdict") or {}).get("reasons") or [],
        }
        for e in entries
    ]


def _mine(run: dict, name: str) -> list:
    return [
        j
        for j in run.get("jobs") or []
        if (j.get("check") or plans.CONTEXT_CHECK) == name
    ]


def _on_counted(run: dict, mine: list) -> list:
    counted_runners = set(run.get("counted_runners") or [])
    return [
        j for j in mine if j.get("runner") in counted_runners and not j.get("audit")
    ]


def counted(run: dict, check: str) -> list:
    """CHECK's counted jobs: its blocking jobs on the counted runners, audit jobs left out."""
    return [
        j
        for j in _on_counted(run, _mine(run, check))
        if j.get("gate", "blocking") == "blocking"
    ]


def _check(run: dict, name: str) -> dict:
    counted_runners = set(run.get("counted_runners") or [])
    mine = _mine(run, name)
    on_counted = _on_counted(run, mine)
    counted = [j for j in on_counted if j.get("gate", "blocking") == "blocking"]
    warnings = [j for j in on_counted if j.get("gate") == "warning"]
    finals = [_final(j) for j in counted if j.get("state") not in ACTIVE]
    active = [j for j in counted if j.get("state") in ACTIVE]
    beside: list = []
    if active:
        found = RUNNING
    elif RED in finals:
        found = RED
        if CI_BROKEN in finals:
            beside.append(CI_BROKEN)
    elif CI_BROKEN in finals:
        found = CI_BROKEN
    elif INCOMPLETE in finals or CANNOT_RUN_HERE in finals:
        found = INCOMPLETE
    elif PARTIAL in finals:
        found = PARTIAL
    elif any(
        j.get("state") == "done" and _final(j) not in (GREEN, SKIPPED) for j in warnings
    ):
        found = WARNING
    elif GREEN in finals:
        found = GREEN
    else:
        found = NOTHING_TO_RUN
    if run.get("draft"):
        gate, headline, beside = PENDING, DRAFT, []
    elif run.get("bypass"):
        gate, headline, beside = PASS, BYPASSED, [found] + beside
    else:
        headline = found
        if RED in finals:
            gate = FAIL
        elif active or any(f not in (GREEN, SKIPPED) for f in finals):
            gate = PENDING
        else:
            gate = PASS
    shown = _shown(run, name, mine, counted, counted_runners)
    return {
        "gate": gate,
        "headline": headline,
        "beside": beside,
        "status": _status(run, headline, counted, shown),
        "shown": shown,
    }


def _status(run: dict, headline: str, counted: list, shown: dict) -> dict | None:
    if headline == DRAFT:
        return None
    if headline == BYPASSED:
        return {
            "state": "success",
            "description": _clip(
                f"bypassed by admin: {run['bypass'].get('reason') or ''}"
            ),
        }
    if headline == RUNNING:
        done = sum(1 for j in counted if j.get("state") not in ACTIVE)
        return {
            "state": "pending",
            "description": f"running: {done} of {len(counted)} jobs done",
        }
    if headline in (GREEN, WARNING, NOTHING_TO_RUN):
        text = "nothing to run" if headline == NOTHING_TO_RUN else "passed"
        rerun = len(shown["passed_on_rerun"])
        return {
            "state": "success",
            "description": text + (f" · passed on rerun: {rerun}" if rerun else ""),
        }
    first = [
        j for j in counted if _final(j) == headline and j.get("state") not in ACTIVE
    ]
    if headline == RED:
        failures = [
            t for j in first for t in (j.get("verdict") or {}).get("failures") or []
        ]
        if failures:
            text = f"{len(failures)} failed: {failures[0].get('test')}"
        else:
            text = f"{len(first)} failed: {first[0].get('run')}"
        return {"state": "failure", "description": _clip(text)}
    if headline == CI_BROKEN:
        return {
            "state": "error",
            "description": _clip(f"CI broken: {first[0].get('run')}"),
        }
    word = {INCOMPLETE: "incomplete", PARTIAL: "partial"}[headline]
    if not first:
        first = [j for j in counted if _final(j) == CANNOT_RUN_HERE]
    entry = first[0]
    if entry.get("state") == "not_run":
        reason = f"planned, not run: {entry.get('run')}"
    else:
        reasons = (entry.get("verdict") or {}).get("reasons") or ["no reason given"]
        reason = f"{entry.get('run')}: {reasons[0]}"
    return {"state": "error", "description": _clip(f"{word}: {reason}")}


def _shown(
    run: dict, name: str, mine: list, counted: list, counted_runners: set
) -> dict:
    per_runner: dict = {}
    for j in mine:
        c = (j.get("verdict") or {}).get("counts") or {}
        r = per_runner.setdefault(
            j.get("runner"), {"passed": 0, "failed": 0, "jobs": 0}
        )
        r["jobs"] += 1
        r["passed"] += c.get("pass") or 0
        r["failed"] += (c.get("fail") or 0) + (c.get("error") or 0)
    verdicts = [j.get("verdict") or {} for j in mine]
    return {
        "runners": per_runner,
        "selection": _selection_words(counted),
        "warnings": _named(
            [
                j
                for j in mine
                if j.get("gate") == "warning" and j.get("runner") in counted_runners
            ]
        ),
        "report": _named([j for j in mine if j.get("gate") == "report"]),
        "non_blocking": _named(
            [
                j
                for j in mine
                if j.get("runner") not in counted_runners
                and j.get("gate") != "report"
                and not j.get("audit")
            ]
        ),
        "audit": _named([j for j in mine if j.get("audit")]),
        "audit_failures": [
            t
            for j in mine
            if j.get("audit")
            for t in (j.get("verdict") or {}).get("failures") or []
        ],
        "not_placed": [
            p
            for p in run.get("not_placed") or []
            if (p.get("check") or plans.CONTEXT_CHECK) == name
        ],
        "not_run": _named([j for j in mine if j.get("state") == "not_run"]),
        "blocked": _named(
            [
                j
                for j in mine
                if any(
                    str(r).startswith("blocked by ")
                    for r in (j.get("verdict") or {}).get("reasons") or []
                )
            ]
        ),
        "passed_on_rerun": [
            t for v in verdicts for t in v.get("passed_on_rerun") or []
        ],
        "also_fail_on_base": [
            t for v in verdicts for t in v.get("also_fail_on_base") or []
        ],
    }


def outcome(run: dict | None, draft: bool = False) -> dict:
    """The run's state: its gate, headline and one answer per check. RUN None is no record (DRAFT for a draft)."""
    if run is None:
        headline = DRAFT if draft else NOT_RUN
        check = {
            "gate": PENDING,
            "headline": headline,
            "beside": [],
            "status": None,
            "shown": {},
        }
        return {
            "gate": PENDING,
            "headline": headline,
            "beside": [],
            "checks": {plans.CONTEXT_CHECK: check},
        }
    names = list(run.get("checks") or [])
    for j in run.get("jobs") or []:
        c = j.get("check") or plans.CONTEXT_CHECK
        if c not in names:
            names.append(c)
    if plans.CONTEXT_CHECK not in names:
        names.insert(0, plans.CONTEXT_CHECK)
    checks = {n: _check(run, n) for n in names}
    gates = [c["gate"] for c in checks.values()]
    gate = FAIL if FAIL in gates else PASS if all(g == PASS for g in gates) else PENDING
    headline = min((c["headline"] for c in checks.values()), key=HEADLINES.index)
    beside = [
        b for c in checks.values() if c["headline"] == headline for b in c["beside"]
    ]
    if headline == RED and any(c["headline"] == CI_BROKEN for c in checks.values()):
        beside.append(CI_BROKEN)
    return {
        "gate": gate,
        "headline": headline,
        "beside": list(dict.fromkeys(beside)),
        "checks": checks,
    }
