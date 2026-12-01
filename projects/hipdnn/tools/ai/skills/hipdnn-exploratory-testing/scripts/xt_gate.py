#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks and bookkeeping for the gate after each wave of an exploratory-testing run.

Usage: xt_gate.py coverage   <run dir> <lane> [LANE OPTIONS]
       xt_gate.py checkpoint <run dir> <lane> [LANE OPTIONS] [--cycle N]
       xt_gate.py drafts     <run dir> <lane>
       xt_gate.py dispose    <run dir> <lane> <draft> --outcome pass|duplicate|bad-assertion
                             [--arch A] [--ref R] [--entry-point E --observation O] [--note N]
       xt_gate.py progress   <run dir> <draft> <runner> <variant> <state> [--job J] [--cycle N]
       xt_gate.py reconcile  <run dir> <runner> [--cycle N]
LANE OPTIONS: [--lanes-dir D] [--hazard-dir D] [--operation-support F]
Every command also takes [--now UTC] (or `XT_NOW`).

  coverage    `enumeration: complete` must name every checklist section of the lane brief
              (`<lanes-dir>/<lane>.md`, default `lanes/` of the skill); prints a summary line.
  checkpoint  `coverage`, plus: NOTES.md exists, every `issue:<draft>` cell has its draft and
              test, every `pending:<job>` cell has a job in `c<N>/jobs/`. Prints `ok` or fails.
  drafts      Prints `<draft>\\tready|not-ready\\t<reason>`; a draft is ready only when a cell
              says `issue:<draft>` and both `drafts/<draft>.md` and its test exist.
  dispose     Resolves an unpromoted draft: `pass` -> the draft's cells `open` on `--arch` and a
              `CANDIDATES.md` row; `duplicate` -> `known:<ref>`; `bad-assertion` -> `open` and a
              line in NOTES.md.
  progress    Upserts a `c<N>/gate/progress.tsv` row (key: draft, runner, variant).
  reconcile   Compares the runner's `list` with `c<N>/jobs/`; prints `unlisted: <job>` for a job
              submitted outside `xt_runner.py` and fails, `unreported: <job>` for a recorded job
              the runner no longer lists. Without an unlisted job, the runner's `done` progress
              rows become `reconciled`.

Formats are in `report.md`; parsing lives in `xt_state.py`.
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xt_runner as xr  # noqa: E402
import xt_state as xs  # noqa: E402

SCRIPT = "xt_gate.py"
CANDIDATE_COLS = "lane entry_point observation arch".split()
OUTCOMES = ("pass", "duplicate", "bad-assertion")
DEFAULT_LANES_DIR = Path(__file__).resolve().parent.parent / "lanes"


def now_of(value):
    return (
        xs.parse_time(value) if value else datetime.datetime.now(datetime.timezone.utc)
    )


def cycle_of(run, cycle):
    if cycle is not None:
        return cycle
    return max(xs.parse_status(xs.read_text(Path(run) / "STATUS", "STATUS")).cycle, 1)


def lane_paths(run, lane):
    d = Path(run) / "lanes" / lane
    return d / "COVERAGE.md", d / "NOTES.md", d / "drafts"


def read_coverage(run, lane):
    path = lane_paths(run, lane)[0]
    return xs.parse_coverage(xs.read_text(path, "COVERAGE.md"))


def coverage_problem(cov, a):
    """(summary, problem or None): checklist-completeness check of `cov` against the lane's brief."""
    brief = xs.parse_lane_brief(
        Path(a.lanes_dir) / f"{a.lane}.md", a.hazard_dir, a.operation_support
    )
    missing = xs.missing_sections(cov, brief.sections)
    summary = f"enumeration: {cov.enumeration} sections: {len(brief.sections)} missing: {len(missing)}"
    if cov.enumeration == "complete" and missing:
        return (
            summary,
            f"{a.lane} COVERAGE.md is `enumeration: complete` but names no row for: {' '.join(missing)}",
        )
    return summary, None


def issue_cells(cov):
    """{draft: [(row item, arch)]} for every `issue:<draft>` cell."""
    out = {}
    for row in cov.rows:
        for cell in row.cells():
            for arch, state in cell.items():
                if state.startswith("issue:"):
                    out.setdefault(state[len("issue:") :], []).append((row.item, arch))
    return out


def draft_test(drafts_dir, draft):
    """The test file beside the draft, or None.

    A gtest draft is `<draft>.cpp` (any extension except `.md`, or the bare name); a pytest
    draft is `test_<draft>.py`, the name pytest collects.
    """
    return next(
        (
            p
            for p in sorted(drafts_dir.glob("*"))
            if p.name == draft
            or (p.stem == draft and p.suffix != ".md")
            or p.name == f"test_{draft}.py"
        ),
        None,
    )


def draft_status(drafts_dir, issues):
    """[(draft, reason or '')]: '' means ready."""
    names = {p.stem for p in drafts_dir.glob("*.md")} if drafts_dir.is_dir() else set()
    out = []
    for draft in sorted(names | set(issues)):
        if draft not in issues:
            reason = "no coverage cell says issue:" + draft
        elif draft not in names:
            reason = f"draft file {draft}.md is missing"
        elif draft_test(drafts_dir, draft) is None:
            reason = f"test {draft} is missing"
        else:
            reason = ""
        out.append((draft, reason))
    return out


# Subcommands
def cmd_coverage(a):
    """Check `enumeration: complete` against the lane brief's checklist sections."""
    summary, problem = coverage_problem(read_coverage(a.run_dir, a.lane), a)
    if problem:
        raise xs.XtError(problem)
    print(summary)


def cmd_checkpoint(a):
    """Check a lane's checkpoint files for consistency."""
    run = Path(a.run_dir)
    cov = read_coverage(run, a.lane)
    _, notes, drafts = lane_paths(run, a.lane)
    problems = []
    problem = coverage_problem(cov, a)[1]
    if problem:
        problems.append(problem)
    if not notes.exists():
        problems.append(f"{a.lane} has no NOTES.md")
    issues = issue_cells(cov)
    for draft, reason in draft_status(drafts, issues):
        if draft in issues and reason:
            problems.append(f"issue:{draft}: {reason}")
    jobs = run / f"c{cycle_of(run, a.cycle)}" / "jobs"
    for row in cov.rows:
        for cell in row.cells():
            for arch, state in cell.items():
                if (
                    state.startswith("pending:")
                    and not (jobs / state[len("pending:") :]).is_dir()
                ):
                    problems.append(
                        f"{row.item} {arch}: {state} has no job in {jobs.parent.name}/jobs"
                    )
    if problems:
        raise xs.XtError("; ".join(problems))
    print("ok")


def cmd_drafts(a):
    """Print each draft of a lane with its readiness."""
    run = Path(a.run_dir)
    cov = read_coverage(run, a.lane)
    for draft, reason in draft_status(lane_paths(run, a.lane)[2], issue_cells(cov)):
        print(f"{draft}\t{'not-ready' if reason else 'ready'}\t{reason or '-'}")


def cmd_dispose(a):
    """Resolve an unpromoted draft (device PASS, duplicate, or bad assertion)."""
    run = Path(a.run_dir)
    if a.outcome == "pass" and not (a.arch and a.entry_point and a.observation):
        raise xs.XtError("`pass` needs --arch, --entry-point and --observation")
    if a.outcome == "duplicate" and not a.ref:
        raise xs.XtError("`duplicate` needs --ref")
    if a.outcome == "bad-assertion" and not a.note:
        raise xs.XtError("`bad-assertion` needs --note")
    cov_path, notes_path, _ = lane_paths(run, a.lane)
    cov = xs.parse_coverage(xs.read_text(cov_path, "COVERAGE.md"))
    new_state = f"known:{a.ref}" if a.outcome == "duplicate" else "open"
    changed = 0
    for row in cov.rows:
        for cell in row.cells():
            for arch, state in cell.items():
                if state == f"issue:{a.draft}" and a.arch in (None, arch):
                    cell[arch] = new_state
                    changed += 1
    if not changed:
        raise xs.XtError(
            f"no `issue:{a.draft}` cell in {a.lane} COVERAGE.md"
            + (f" on {a.arch}" if a.arch else "")
        )
    xs.atomic_write(cov_path, xs.write_coverage(cov))
    if a.outcome == "pass":
        cand = run / "CANDIDATES.md"
        rows = (
            xs.parse_table(
                xs.read_text(cand, "CANDIDATES.md"), CANDIDATE_COLS, "CANDIDATES.md"
            )
            if cand.exists()
            else []
        )
        rows.append(
            {
                "lane": a.lane,
                "entry_point": a.entry_point,
                "observation": a.observation,
                "arch": a.arch,
            }
        )
        xs.atomic_write(cand, xs.write_table(CANDIDATE_COLS, rows))
    elif a.outcome == "bad-assertion":
        stamp = now_of(a.now).strftime(xs.TIME_FMT)
        old = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
        sep = "" if not old or old.endswith("\n") else "\n"
        xs.atomic_write(
            notes_path, f"{old}{sep}- {stamp} {a.draft}: bad assertion: {a.note}\n"
        )
    print(f"{a.outcome}: {changed} cell(s) of {a.draft}")


def cmd_progress(a):
    """Upsert one row of the cycle's gate progress."""
    if a.state not in xs.PROGRESS_STATES:
        raise xs.XtError(
            f"state {a.state!r} is not one of {' '.join(xs.PROGRESS_STATES)}"
        )
    path = (
        Path(a.run_dir) / f"c{cycle_of(a.run_dir, a.cycle)}" / "gate" / "progress.tsv"
    )
    rows = (
        xs.parse_progress(xs.read_text(path, "progress.tsv")) if path.exists() else []
    )
    row = next(
        (
            r
            for r in rows
            if (r["draft"], r["runner"], r["variant"]) == (a.draft, a.runner, a.variant)
        ),
        None,
    )
    if row is None:
        row = {"draft": a.draft, "runner": a.runner, "variant": a.variant, "job": ""}
        rows.append(row)
    row["state"] = a.state
    row["job"] = a.job or row["job"]
    row["updated"] = now_of(a.now).strftime(xs.TIME_FMT)
    xs.atomic_write(path, xs.write_progress(rows))


def cmd_reconcile(a):
    """Reconcile the runner's `list` with the recorded jobs of the cycle."""
    ctx = xr.Context(a.run_dir, a.runner, a.cycle, a.now)
    listed = [ln.split()[0] for ln in ctx.call("list").splitlines() if ln.strip()]
    recorded = {job for job, _ in ctx.own_jobs()}
    unlisted = [j for j in listed if j not in recorded]
    for j in unlisted:
        print(f"unlisted: {j}")
    for j in sorted(recorded - set(listed)):
        print(f"unreported: {j}")
    if unlisted:
        raise xs.XtError(
            f"{len(unlisted)} job(s) listed by {a.runner} were not submitted through xt_runner.py"
        )
    path = ctx.cdir / "gate" / "progress.tsv"
    if path.exists():
        rows = xs.parse_progress(xs.read_text(path, "progress.tsv"))
        stamp = ctx.now.strftime(xs.TIME_FMT)
        for r in rows:
            if r["runner"] == a.runner and r["state"] == "done":
                r["state"], r["updated"] = "reconciled", stamp
        xs.atomic_write(path, xs.write_progress(rows))
    print("ok")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *positional, lane_options=False, cycle=False):
        s = sub.add_parser(name, help=fn.__doc__)
        s.add_argument("run_dir")
        for q in positional:
            s.add_argument(q)
        if lane_options:
            s.add_argument("--lanes-dir", default=str(DEFAULT_LANES_DIR))
            s.add_argument("--hazard-dir")
            s.add_argument("--operation-support")
        if cycle:
            s.add_argument("--cycle", type=int)
        s.add_argument(
            "--now",
            default=os.environ.get("XT_NOW"),
            help="UTC time override (or XT_NOW)",
        )
        s.set_defaults(fn=fn)
        return s

    add("coverage", cmd_coverage, "lane", lane_options=True)
    add("checkpoint", cmd_checkpoint, "lane", lane_options=True, cycle=True)
    add("drafts", cmd_drafts, "lane")
    s = add("dispose", cmd_dispose, "lane", "draft")
    s.add_argument("--outcome", required=True, choices=OUTCOMES)
    s.add_argument("--arch")
    s.add_argument("--ref")
    s.add_argument("--entry-point")
    s.add_argument("--observation")
    s.add_argument("--note")
    s = add("progress", cmd_progress, "draft", "runner", "variant", "state", cycle=True)
    s.add_argument("--job")
    add("reconcile", cmd_reconcile, "runner", cycle=True)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except xs.XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
