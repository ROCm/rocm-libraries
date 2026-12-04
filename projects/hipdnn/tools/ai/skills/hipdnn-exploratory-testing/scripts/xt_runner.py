#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Envelope-counted wrapper over the runners registered in a run's `PIN.md`.

Usage: xt_runner.py describe <run dir> <runner> [--record]
       xt_runner.py prepare  <run dir> <runner> --share tester|orchestrator <head> <variant>
       xt_runner.py submit   <run dir> <runner> --share tester|orchestrator -- <install-id> <out-dir>
                             <lane-dir>[:<filter>]... [--env K=V]... [--timeout S]
       xt_runner.py status   <run dir> <runner> <job>
       xt_runner.py fetch    <run dir> <runner> <job>
       xt_runner.py list     <run dir> <runner>
Options on every command: [--cycle N] [--now UTC]. The cycle defaults to the one in `STATUS`
(setup counts as cycle 1).

A runner is registered in `PIN.md` as `<name> <executable> [fixed args...]` and runs as an
argv without a shell: `<executable> [fixed args...] <command> ...`, with the run id in the
environment variable `XT_RUN_ID`. Output of the runner passes through on stdout.

`describe --record` stores the runner's `describe` output as its `describe:` line in
`PIN.md` (`<name> key=value ...`), replacing an earlier line of that runner; the other
keys of `PIN.md` keep their values and are rewritten in canonical order.

`prepare` and `submit` take the runner's lock (`c<N>/jobs/.lock-<runner>`) and hold it while
they check the cycle envelope and call the runner. The counters are then added under the
run-wide envelope lock (`c<N>/jobs/.lock-envelope`), which re-reads `c<N>/ENVELOPE.md`, so
runners never overwrite each other's counters. A runner with an envelope row is refused once
the chosen share is spent, and at the row's jobs-at-once limit, where the refusal also
prints `retry-after: <UTC>` on stdout. Failed jobs count, and so does a `submit` on which
the runner exits non-zero (the remote job may exist). A runner without a row is allowed only
when its `describe` line in `PIN.md` says `approval=none`; its jobs are recorded but not
counted.

Jobs belong to the run, not to a cycle: a job is recorded under the `c<N>/jobs/` of the
cycle that submitted it and found there from every later cycle (`status`, `fetch`, jobs
at once). Only the envelope of the current cycle is counted.

Writes only `c<N>/ENVELOPE.md` counters and `c<N>/jobs/<job>/`: `JOB` (key: value lines
`runner`, `share`, `state`, `submitted`, `out`, and for a `submit` the comma-joined lane ids
of its lane directories as `lanes`) and, after `fetch`, a copy of `outcomes.tsv`.
`prepare` calls the runner's `list` before and after the runner's `prepare` and records each
job that newly appears (state from `list`) as `jobs/<job>/`, counting one per job; a
`prepare` that adds no job records and counts nothing.
"""

import argparse
import contextlib
import datetime
import fcntl
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xt_state as xs  # noqa: E402

SCRIPT = "xt_runner.py"
# Share name -> ENVELOPE.md column prefix.
SHARES = {"tester": "tester", "orchestrator": "orch"}
LIVE_STATES = ("submitted", "queued", "running")
RETRY_AFTER = datetime.timedelta(minutes=5)


class RunnerFailed(xs.XtError):
    """The runner exited non-zero."""


def cycle_dirs(run):
    """The run's `c<N>` directories, oldest first."""
    found = [
        (int(p.name[1:]), p)
        for p in Path(run).glob("c[0-9]*")
        if p.is_dir() and p.name[1:].isdigit()
    ]
    return [p for _, p in sorted(found)]


def locate_job(run, job):
    """The `c<N>/jobs/<job>` directory in any cycle of the run, or None."""
    if not job or "/" in job or job.startswith("."):
        return None
    return next((d for c in cycle_dirs(run) if (d := c / "jobs" / job).is_dir()), None)


@contextlib.contextmanager
def _flock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Context:
    """The run directory, pinned runner and cycle a command acts on."""

    def __init__(self, run_dir, name, cycle=None, now=None):
        self.run = Path(run_dir)
        pin = xs.parse_pin(xs.read_text(self.run / "PIN.md", "PIN.md"))
        registered = {r.name: r for r in map(xs.parse_runner, pin.get("runners", []))}
        if name not in registered:
            raise xs.XtError(f"runner {name!r} is not registered in PIN.md")
        self.name = name
        self.argv = registered[name].argv
        self.approval = xs.describe_map(pin).get(name, {}).get("approval", "per-cycle")
        self.run_id = pin.get("run") or self.run.name
        if cycle is None:
            status = xs.parse_status(xs.read_text(self.run / "STATUS", "STATUS"))
            cycle = max(status.cycle, 1)
        self.cycle = cycle
        self.now = (
            xs.parse_time(now) if now else datetime.datetime.now(datetime.timezone.utc)
        )
        self.cdir = self.run / f"c{cycle}"
        self.jobs = self.cdir / "jobs"
        self.envelope = self.cdir / "ENVELOPE.md"

    def call(self, command, *args):
        """Run the runner with `command`; stdout on success, RunnerFailed on a non-zero exit."""
        env = dict(os.environ, XT_RUN_ID=self.run_id)
        try:
            r = subprocess.run(
                [*self.argv, command, *args], env=env, capture_output=True, text=True
            )
        except OSError as e:
            raise xs.XtError(
                f"runner {self.name}: cannot run {self.argv[0]}: {e.strerror}"
            ) from e
        if r.returncode != 0:
            raise RunnerFailed(
                f"runner {self.name} {command} exited {r.returncode}: {r.stderr.strip() or r.stdout.strip()}"
            )
        return r.stdout

    def lock(self):
        """This runner's lock, held across the envelope check and the runner call."""
        return _flock(self.jobs / f".lock-{self.name}")

    def envelope_lock(self):
        """The run-wide lock for read-modify-write of this cycle's `ENVELOPE.md`."""
        return _flock(self.jobs / ".lock-envelope")

    def job_dir(self, job):
        """The directory of a recorded job (any cycle); a new job goes under this cycle."""
        return locate_job(self.run, job) or self.jobs / job

    def read_job(self, job):
        return xs.parse_pin(xs.read_text(self.job_dir(job) / "JOB", f"job {job}"))

    def write_job(self, job, meta):
        xs.atomic_write(self.job_dir(job) / "JOB", xs.write_pin(meta))

    def own_jobs(self):
        """(job id, JOB meta) of this runner's recorded jobs in every cycle."""
        out = []
        for cdir in cycle_dirs(self.run):
            jobs = cdir / "jobs"
            for d in sorted(jobs.iterdir()) if jobs.is_dir() else []:
                if (d / "JOB").is_file():
                    meta = self.read_job(d.name)
                    if meta.get("runner") == self.name:
                        out.append((d.name, meta))
        return out

    def envelope_row(self):
        if not self.envelope.exists():
            return None, []
        rows = xs.parse_envelope(xs.read_text(self.envelope, "ENVELOPE.md"))
        return next((r for r in rows if r["runner"] == self.name), None), rows


def job_name(text):
    """The job id a runner's `submit` printed (first token of its first line)."""
    rows = xs.parse_runner_list(text.strip().split("\n", 1)[0])
    if not rows:
        raise xs.XtError("runner printed no job id")
    return rows[0][0]


def lane_ids(args):
    """The lane ids of a `submit`: the basename of each `<lane-dir>[:<filter>]`, filter dropped.

    The lane directories end at the first option of the submit (`--env`, `--timeout`).
    """
    out = []
    for arg in args:
        if arg.startswith("--"):
            break
        out.append(Path(arg.partition(":")[0]).name)
    return out


def refresh_live(ctx):
    """Query `status` of every job still thought live; return how many are."""
    live = 0
    for job, meta in ctx.own_jobs():
        if meta.get("state") not in LIVE_STATES:
            continue
        try:
            state = ctx.call("status", job).strip().split()[0]
        except (xs.XtError, IndexError):
            state = meta["state"]
        if state != meta["state"]:
            meta["state"] = state
            ctx.write_job(job, meta)
        live += state in LIVE_STATES
    return live


def admit(ctx, share):
    """Check the envelope under the runner lock; raise when the job may not be submitted."""
    row, _ = ctx.envelope_row()
    if row is None:
        if ctx.approval != "none":
            raise xs.XtError(
                f"runner {ctx.name} needs an approved envelope row in c{ctx.cycle}/ENVELOPE.md"
            )
        return
    col = SHARES[share]
    if row[f"{col}_used"] >= row[f"{col}_share"]:
        raise xs.XtError(
            f"refused: {share} share of {ctx.name} spent "
            f"({row[f'{col}_used']} of {row[f'{col}_share']} jobs in c{ctx.cycle})"
        )
    live = refresh_live(ctx)
    if live >= row["at_once"]:
        print(f"retry-after: {(ctx.now + RETRY_AFTER).strftime(xs.TIME_FMT)}")
        raise xs.XtError(
            f"refused: {ctx.name} has {live} jobs at once (limit {row['at_once']}); "
            f"retry after {(ctx.now + RETRY_AFTER).strftime(xs.TIME_FMT)}"
        )


def record_job(ctx, share, job, state, out="", lanes=""):
    meta = {
        "runner": ctx.name,
        "share": share,
        "state": state,
        "submitted": ctx.now.strftime(xs.TIME_FMT),
        "out": out,
    }
    if lanes:
        meta["lanes"] = lanes
    ctx.write_job(job, meta)


def count_jobs(ctx, share, n):
    """Add `n` to this runner's used counter of `share`; a runner without a row counts nothing."""
    if n <= 0:
        return
    with ctx.envelope_lock():
        row, rows = ctx.envelope_row()
        if row is not None:
            row[f"{SHARES[share]}_used"] += n
            xs.atomic_write(ctx.envelope, xs.write_envelope(rows))


def listed_jobs(ctx):
    """(job id, state or '') of each line of the runner's `list`."""
    return xs.parse_runner_list(ctx.call("list"))


def counted_call(ctx, share, command, *args, out="", state="submitted", lanes=""):
    """Admit, call the runner, record the job and count it; print the runner's output."""
    with ctx.lock():
        admit(ctx, share)
        try:
            stdout = ctx.call(command, *args)
        except RunnerFailed:
            count_jobs(ctx, share, 1)
            raise
        job = job_name(stdout)
        if locate_job(ctx.run, job):
            raise xs.XtError(f"job {job} is already recorded in {ctx.run.name}")
        record_job(ctx, share, job, state, out, lanes)
        count_jobs(ctx, share, 1)
    sys.stdout.write(stdout)


def prepare_call(ctx, share, head, variant):
    """Admit, call the runner's `prepare`, record and count each job it newly lists; print its output.

    A failed `prepare` still records and counts the jobs it listed (one job when the
    listing fails too, since the remote job may exist) before the error is re-raised.
    """
    with ctx.lock():
        admit(ctx, share)
        before = {j for j, _ in listed_jobs(ctx)}
        failure = None
        try:
            stdout = ctx.call("prepare", head, variant)
        except RunnerFailed as err:
            failure, stdout = err, ""
        try:
            new = [
                (j, s)
                for j, s in listed_jobs(ctx)
                if j not in before and locate_job(ctx.run, j) is None
            ]
        except xs.XtError:
            if failure is None:
                raise
            count_jobs(ctx, share, 1)
            raise failure
        default = "failed" if failure else "submitted"
        for j, s in new:
            record_job(ctx, share, j, s or default)
        count_jobs(ctx, share, len(new))
        if failure is not None:
            raise failure
    sys.stdout.write(stdout)


def cmd_describe(a):
    """Print the runner's `describe` output; --record stores it in PIN.md."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    text = ctx.call("describe")
    if not a.record:
        sys.stdout.write(text)
        return
    path = ctx.run / "PIN.md"
    pin = xs.parse_pin(xs.read_text(path, "PIN.md"))
    line = xs.describe_line(ctx.name, text)
    kept = [d for d in pin.get("describe", []) if d.partition(" ")[0] != ctx.name]
    pin["describe"] = kept + [line]
    xs.atomic_write(path, xs.write_pin(pin))
    print(f"describe: {line}")


def cmd_prepare(a):
    """Make an install through the runner; counts one job per job it newly lists."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    prepare_call(ctx, a.share, a.head, a.variant)


def cmd_submit(a):
    """Submit a lane batch through the runner; counts as one job."""
    if len(a.rest) < 3:
        raise xs.XtError("want `-- <install-id> <out-dir> <lane-dir>[:<filter>]...`")
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    counted_call(
        ctx,
        a.share,
        "submit",
        *a.rest,
        out=a.rest[1],
        lanes=",".join(lane_ids(a.rest[2:])),
    )


def _read_owned_job(ctx, job):
    meta = ctx.read_job(job)
    owner = meta.get("runner")
    if owner != ctx.name:
        raise xs.XtError(f"job {job} belongs to runner {owner!r}, not {ctx.name!r}")
    return meta


def cmd_status(a):
    """Print a job's state; record it unless the job is already fetched."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    meta = _read_owned_job(ctx, a.job)
    state = ctx.call("status", a.job).strip()
    if meta.get("state") != "fetched":
        meta["state"] = state.split()[0] if state else meta["state"]
        ctx.write_job(a.job, meta)
    print(state)


def cmd_fetch(a):
    """Fetch a finished job; validate its `outcomes.tsv` and copy it into the job directory."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    meta = _read_owned_job(ctx, a.job)
    sys.stdout.write(ctx.call("fetch", a.job))
    if meta.get("out"):
        out = Path(meta["out"]) / "outcomes.tsv"
        if not out.exists():
            raise xs.XtError(f"job {a.job}: {out} not found after fetch")
        text = xs.read_text(out, "outcomes.tsv")
        rows = xs.parse_outcomes(text)
        xs.atomic_write(ctx.job_dir(a.job) / "outcomes.tsv", text)
        print(f"outcomes: {len(rows)}")
    meta["state"] = "fetched"
    ctx.write_job(a.job, meta)


def cmd_list(a):
    """Print the runner's jobs for this run id."""
    sys.stdout.write(Context(a.run_dir, a.runner, a.cycle, a.now).call("list"))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *extra, share=False):
        s = sub.add_parser(name, help=fn.__doc__)
        s.add_argument("run_dir")
        s.add_argument("runner")
        for e in extra:
            s.add_argument(e)
        if share:
            s.add_argument("--share", required=True, choices=SHARES)
        s.add_argument("--cycle", type=int)
        s.add_argument(
            "--now",
            default=os.environ.get("XT_NOW"),
            help="UTC time override (or XT_NOW)",
        )
        s.set_defaults(fn=fn)
        return s

    add("describe", cmd_describe).add_argument("--record", action="store_true")
    add("prepare", cmd_prepare, "head", "variant", share=True)
    add("submit", cmd_submit, share=True)
    add("status", cmd_status, "job")
    add("fetch", cmd_fetch, "job")
    add("list", cmd_list)
    args = p.parse_args(argv)
    args.rest = rest
    try:
        args.fn(args)
    except xs.XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
