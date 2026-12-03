#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks and bookkeeping for the gate after each wave of an exploratory-testing run.

Usage: xt_gate.py coverage   <run dir> <lane> [LANE OPTIONS]
       xt_gate.py checkpoint <run dir> <lane> [LANE OPTIONS]
       xt_gate.py drafts     <run dir> <lane>
       xt_gate.py verdict    <lane> <draft> <outcomes.tsv>
       xt_gate.py dispose    <run dir> <lane> <draft>
                             --outcome pass|duplicate|bad-assertion|error|skip
                             [--arch A] [--ref R] [--entry-point E --observation O] [--note N]
       xt_gate.py progress   <run dir> <draft> <runner> <variant> <state> [--job J] [--cycle N]
       xt_gate.py reconcile  <run dir> <runner> [--cycle N]
       xt_gate.py reopen-changed <run dir> <lane> --earlier <earlier run dir> <outcomes.tsv>...
LANE OPTIONS: [--lanes-dir D] [--hazard-dir D] [--operation-support F]
Every command also takes [--now UTC] (or `XT_NOW`).

  coverage    `enumeration: complete` must name every checklist section of the lane brief
              (`<lanes-dir>/<lane>.md`, default `lanes/` of the skill); prints a summary line.
              A `<arch>=probe:<P>` cell fails when the latest fetched outcome of probe `P` on that
              arch, over this run's jobs for the lane (newest `submitted` last), is `SKIP`: no config
              of the probe executed there. One line per such cell names the row, arch and probe.
              `host=` cells and cells with no outcome yet are not checked.
  checkpoint  `coverage`, plus: NOTES.md exists, every `issue:<draft>` cell has its draft and
              test, every `pending:<job>` cell has a job in the `c<N>/jobs/` of any cycle.
              Prints `unmarked: <job>` for a tester job of the lane that is neither fetched nor
              named by a `pending:` cell, and fails. Prints `ok` otherwise.
  drafts      Prints `<draft>\\tready|not-ready\\t<reason>`; a draft is ready only when a cell
              says `issue:<draft>` and both `drafts/<draft>.md` and its test exist. The test is
              `drafts/<draft>.cpp` (gtest suite) or `drafts/test_<draft>.py` (pytest function).
  verdict     Prints `<arch>\\t<outcome>` per arch for a draft, combined over its outcome rows
              (`FAIL`, then `ERROR`, then `PASS`, then `SKIP`): its cases, a listing or collection
              failure, and the lane's `build` row. Prints `none` when no row belongs to it.
  dispose     Resolves an unpromoted draft: `pass` -> the draft's cells `open` on `--arch` and a
              `CANDIDATES.md` row; `duplicate` -> `known:<ref>`; `bad-assertion` -> `open` and a
              line in NOTES.md; `skip` (every case skipped) -> as `pass`, the row marked `not
              confirmed`; `error` -> the first time only reports `pending` (the draft keeps its
              `issue:` cell and is retried at the next gate), the second time as `skip`. The
              attempts of a draft are the most `progress.tsv` rows one (runner, variant) holds
              for it across all cycles. A resolved draft's files (`drafts/<draft>.*`,
              `drafts/test_<draft>.*`) move to `<lane>/disposed/`; promoted drafts stay in `drafts/`.
  progress    Updates the newest `c<N>/gate/progress.tsv` row of (draft, runner, variant); a
              `queued` state after that row is `reconciled` appends a new row (a retry).
  reconcile   Compares the runner's `list` with the jobs recorded in every cycle; prints
              `unlisted: <job>` for a job submitted outside `xt_runner.py` and fails,
              `unreported: <job>` for a recorded job the runner no longer lists. Without an
              unlisted job, the runner's `done` progress rows of this cycle become `reconciled`. The result is also written to
              `c<N>/gate/reconcile-<runner>.txt` (`N` is the cycle of STATUS, or `--cycle`),
              overwritten on each call.
  reopen-changed  Compares the probe outcomes in the given `outcomes.tsv` files with the latest
              outcome of the same probe on the same arch in the fetched jobs of the earlier run for
              the lane. A `probe:` cell whose outcome differs becomes `open`; a probe with no outcome
              on either side is left alone. A `<lane>/build` `ERROR` row, or a `.listing` or
              `.collect` `ERROR` row, on an arch reopens every `probe:` cell of the lane on that
              arch. Prints one `reopened:` line per cell and rewrites COVERAGE.md.

Formats are in `report.md`; parsing lives in `xt_state.py`.
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xt_ledger as xl  # noqa: E402
import xt_runner as xr  # noqa: E402
import xt_state as xs  # noqa: E402

SCRIPT = "xt_gate.py"
OUTCOMES = ("pass", "duplicate", "bad-assertion", "error", "skip")
CANDIDATE_OUTCOMES = ("pass", "error", "skip")
ATTEMPTS = 2  # a draft that only errors is tried this many times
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
    """The test file of the draft, or None.

    A gtest draft is `<draft>.cpp` (the suite `<draft>`); a pytest draft is
    `test_<draft>.py` (the function `test_<draft>`). Nothing else beside the draft counts.
    """
    return next(
        (
            p
            for n in (f"{draft}.cpp", f"test_{draft}.py")
            if (p := drafts_dir / n).is_file()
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
            reason = f"test {draft}.cpp or test_{draft}.py is missing"
        else:
            reason = ""
        out.append((draft, reason))
    return out


def attempts(run, draft):
    """How often the draft was submitted: most distinct jobs one (runner, variant) has, any cycle."""
    jobs = {}
    for cdir in xr.cycle_dirs(run):
        path = cdir / "gate" / "progress.tsv"
        if path.exists():
            for r in xs.parse_progress(xs.read_text(path, "progress.tsv")):
                if r["draft"] == draft:
                    key = (r["runner"], r["variant"])
                    jobs.setdefault(key, set()).add(r["job"] or ("row", id(r)))
    return max((len(j) for j in jobs.values()), default=0)


def fetched_outcomes(run, lane):
    """Parsed `outcomes.tsv` rows of each fetched job of `lane` in the run, oldest `submitted` first."""
    found = []
    for cdir in xr.cycle_dirs(run):
        jobs = cdir / "jobs"
        for d in sorted(jobs.iterdir()) if jobs.is_dir() else []:
            meta_path, out = d / "JOB", d / "outcomes.tsv"
            if not (meta_path.is_file() and out.is_file()):
                continue
            meta = xs.parse_pin(xs.read_text(meta_path, f"job {d.name}"))
            if lane in meta.get("lanes", "").split(","):
                found.append(
                    (
                        meta.get("submitted", ""),
                        xs.parse_outcomes(xs.read_text(out, "outcomes.tsv")),
                    )
                )
    return [rows for _, rows in sorted(found, key=lambda f: f[0])]


def latest_outcomes(batches, lane):
    """{(arch, name): outcome} of `lane` rows over `batches` of outcome rows, later batches winning.

    Rows of one name and arch inside a batch combine as `xt_ledger.combine`.
    """
    latest = {}
    for rows in batches:
        per = {}
        for o in rows:
            o_lane, name = xs.split_test(o["test"])
            if o_lane == lane:
                per.setdefault((o["arch"], name), set()).add(o["outcome"])
        latest.update({k: xl.combine(v) for k, v in per.items()})
    return latest


def skipped_probes(run, lane, cov):
    """One line per device probe cell whose latest outcome on its arch is `SKIP`."""
    latest = latest_outcomes(fetched_outcomes(run, lane), lane)
    return [
        f"{row.item} {arch} {state}: latest outcome is SKIP, no config executed on {arch}"
        for row in cov.rows
        for cell in row.cells()
        for arch, state in cell.items()
        if arch != "host"
        and state.startswith("probe:")
        and latest.get((arch, state[len("probe:") :])) == "SKIP"
    ]


# Subcommands
def cmd_coverage(a):
    """Check `enumeration: complete` against the lane brief's checklist sections."""
    cov = read_coverage(a.run_dir, a.lane)
    summary, problem = coverage_problem(cov, a)
    skipped = skipped_probes(a.run_dir, a.lane, cov)
    for line in skipped:
        print(line)
    problems = ([problem] if problem else []) + (
        [f"{len(skipped)} probe cell(s) rest on a SKIP"] if skipped else []
    )
    if problems:
        raise xs.XtError("; ".join(problems))
    print(summary)


def pending_jobs(cov):
    """The job ids named by the coverage's `pending:<job>` cells."""
    return {
        state[len("pending:") :]
        for row in cov.rows
        for cell in row.cells()
        for state in cell.values()
        if state.startswith("pending:")
    }


def unmarked_jobs(run, lane, marked):
    """Tester jobs of the lane, in any cycle, that are not fetched and not in `marked`."""
    out = []
    for cdir in xr.cycle_dirs(run):
        jobs = cdir / "jobs"
        for d in sorted(jobs.iterdir()) if jobs.is_dir() else []:
            path = d / "JOB"
            if not path.is_file() or d.name in marked:
                continue
            meta = xs.parse_pin(xs.read_text(path, f"job {d.name}"))
            lanes = [i for i in meta.get("lanes", "").split(",") if i]
            if (
                meta.get("share") == "tester"
                and meta.get("state") != "fetched"
                and lane in lanes
            ):
                out.append(d.name)
    return out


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
    skipped = skipped_probes(run, a.lane, cov)
    for line in skipped:
        print(line)
    if skipped:
        problems.append(f"{len(skipped)} probe cell(s) rest on a SKIP")
    issues = issue_cells(cov)
    for draft, reason in draft_status(drafts, issues):
        if draft in issues and reason:
            problems.append(f"issue:{draft}: {reason}")
    marked = pending_jobs(cov)
    for row in cov.rows:
        for cell in row.cells():
            for arch, state in cell.items():
                if state.startswith("pending:") and not xr.locate_job(
                    run, state[len("pending:") :]
                ):
                    problems.append(f"{row.item} {arch}: {state} has no job in the run")
    unmarked = unmarked_jobs(run, a.lane, marked)
    for job in unmarked:
        print(f"unmarked: {job}")
    if unmarked:
        problems.append(
            f"{len(unmarked)} tester job(s) of {a.lane} are named by no `pending:` cell; "
            "fetch each and hand it on"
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


def cmd_verdict(a):
    """Print a draft's combined outcome per arch from an `outcomes.tsv`."""
    outcomes = xs.parse_outcomes(xs.read_text(a.outcomes, "outcomes.tsv"))
    per_arch = xl.draft_outcomes(outcomes, a.lane, a.draft)
    for arch, outcome in sorted(per_arch.items()):
        print(f"{arch}\t{outcome}")
    if not per_arch:
        print("none")


def add_candidate(run, lane, entry_point, observation, arch):
    path = run / "CANDIDATES.md"
    rows = (
        xs.parse_table(
            xs.read_text(path, "CANDIDATES.md"), xs.CANDIDATE_COLS, "CANDIDATES.md"
        )
        if path.exists()
        else []
    )
    rows.append(
        {
            "lane": lane,
            "entry_point": entry_point,
            "observation": observation,
            "arch": arch,
        }
    )
    xs.atomic_write(path, xs.write_table(xs.CANDIDATE_COLS, rows))


def cmd_dispose(a):
    """Resolve an unpromoted draft (device PASS, duplicate, bad assertion, skip or error)."""
    run = Path(a.run_dir)
    if a.outcome in CANDIDATE_OUTCOMES and not (
        a.arch and a.entry_point and a.observation
    ):
        raise xs.XtError(f"`{a.outcome}` needs --arch, --entry-point and --observation")
    if a.outcome == "duplicate" and not a.ref:
        raise xs.XtError("`duplicate` needs --ref")
    if a.outcome == "bad-assertion" and not a.note:
        raise xs.XtError("`bad-assertion` needs --note")
    if a.outcome == "error":
        tried = attempts(run, a.draft)
        if tried < ATTEMPTS:
            print(
                f"pending: {a.draft} attempt {tried} of {ATTEMPTS}; "
                "it keeps its issue cell and is submitted again at the next gate"
            )
            return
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
    if a.outcome in CANDIDATE_OUTCOMES:
        observation = (
            a.observation if a.outcome == "pass" else f"not confirmed: {a.observation}"
        )
        add_candidate(run, a.lane, a.entry_point, observation, a.arch)
    elif a.outcome == "bad-assertion":
        stamp = now_of(a.now).strftime(xs.TIME_FMT)
        old = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
        sep = "" if not old or old.endswith("\n") else "\n"
        xs.atomic_write(
            notes_path, f"{old}{sep}- {stamp} {a.draft}: bad assertion: {a.note}\n"
        )
    if a.draft not in issue_cells(cov):
        disposed = run / "lanes" / a.lane / "disposed"
        for p in sorted(lane_paths(run, a.lane)[2].glob("*")):
            if p.name.startswith((f"{a.draft}.", f"test_{a.draft}.")):
                disposed.mkdir(exist_ok=True)
                os.replace(p, disposed / p.name)
    print(f"{a.outcome}: {changed} cell(s) of {a.draft}")


def cmd_progress(a):
    """Update one row of the cycle's gate progress (a retry appends a new row)."""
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
    key = (a.draft, a.runner, a.variant)
    row = next(
        (r for r in reversed(rows) if (r["draft"], r["runner"], r["variant"]) == key),
        None,
    )
    if row is None or (row["state"] == "reconciled" and a.state == "queued"):
        row = {"draft": a.draft, "runner": a.runner, "variant": a.variant, "job": ""}
        rows.append(row)
    row["state"] = a.state
    row["job"] = a.job or row["job"]
    row["updated"] = now_of(a.now).strftime(xs.TIME_FMT)
    xs.atomic_write(path, xs.write_progress(rows))


def cmd_reconcile(a):
    """Reconcile the runner's `list` with the jobs recorded in every cycle."""
    ctx = xr.Context(a.run_dir, a.runner, a.cycle, a.now)
    listed = [job for job, _ in xr.listed_jobs(ctx)]
    recorded = {job for job, _ in ctx.own_jobs()}
    unlisted = [j for j in listed if j not in recorded]
    lines = [f"unlisted: {j}" for j in unlisted]
    lines += [f"unreported: {j}" for j in sorted(recorded - set(listed))]
    if not unlisted:
        lines.append("ok")
    xs.atomic_write(
        ctx.cdir / "gate" / f"reconcile-{a.runner}.txt", "\n".join(lines) + "\n"
    )
    print("\n".join(lines))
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


def cmd_reopen_changed(a):
    """Reopen `probe:` cells whose outcome differs from the earlier run's, or whose lane did not build."""
    cov_path = lane_paths(a.run_dir, a.lane)[0]
    cov = xs.parse_coverage(xs.read_text(cov_path, "COVERAGE.md"))
    new_rows = [
        o
        for f in a.outcomes
        for o in xs.parse_outcomes(xs.read_text(f, "outcomes.tsv"))
    ]
    new = latest_outcomes([new_rows], a.lane)
    old = latest_outcomes(fetched_outcomes(a.earlier, a.lane), a.lane)
    broken = {
        arch
        for (arch, name), out in new.items()
        if out == "ERROR"
        and (name == "build" or name.endswith((".listing", ".collect")))
    }
    for row in cov.rows:
        for cell in row.cells():
            for arch, state in cell.items():
                if not state.startswith("probe:"):
                    continue
                key = (arch, state[len("probe:") :])
                if arch in broken:
                    why = f"{a.lane} did not build or list on {arch}"
                elif key in new and key in old and new[key] != old[key]:
                    why = f"{old[key]} -> {new[key]}"
                else:
                    continue
                cell[arch] = "open"
                print(f"reopened: {row.item} {arch} {state}: {why}")
    xs.atomic_write(cov_path, xs.write_coverage(cov))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *positional, lane_options=False, cycle=False, run=True):
        s = sub.add_parser(name, help=fn.__doc__)
        if run:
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
    add("checkpoint", cmd_checkpoint, "lane", lane_options=True)
    add("drafts", cmd_drafts, "lane")
    add("verdict", cmd_verdict, "lane", "draft", "outcomes", run=False)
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
    s = add("reopen-changed", cmd_reopen_changed, "lane")
    s.add_argument("--earlier", required=True)
    s.add_argument("outcomes", nargs="+")
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except xs.XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
