#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Envelope-counted wrapper over the runners registered in a run's `PIN.md`.

Usage: xt_runner.py describe <run dir> <runner>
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

`prepare` and `submit` take the runner's lock (`c<N>/jobs/.lock-<runner>`) and hold it while
they check the cycle envelope, call the runner and write the counters, so concurrent callers
never exceed a share. A runner with an envelope row is refused once the chosen share is spent
(failed jobs count), and at the row's jobs-at-once limit, where the refusal also prints
`retry-after: <UTC>` on stdout. A runner without a row is allowed only when its `describe`
line in `PIN.md` says `approval=none`; its jobs are recorded but not counted.

Writes only `c<N>/ENVELOPE.md` counters and `c<N>/jobs/<job>/`: `JOB` (key: value lines
`runner`, `share`, `state`, `submitted`, `out`) and, after `fetch`, a copy of `outcomes.tsv`.
`prepare` calls the runner's `list` before and after the runner's `prepare` and records each job that newly appears (state from `list`) as `jobs/<job>/`, counting one per job; a `prepare` that adds no job records and counts nothing.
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
        self.approval = xs._describe_map(pin).get(name, {}).get("approval", "per-cycle")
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
        """Run the runner with `command`; stdout on success, XtError on a non-zero exit."""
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
            raise xs.XtError(
                f"runner {self.name} {command} exited {r.returncode}: {r.stderr.strip() or r.stdout.strip()}"
            )
        return r.stdout

    @contextlib.contextmanager
    def lock(self):
        self.jobs.mkdir(parents=True, exist_ok=True)
        with open(self.jobs / f".lock-{self.name}", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def job_file(self, job):
        return self.jobs / job / "JOB"

    def read_job(self, job):
        return xs.parse_pin(xs.read_text(self.job_file(job), f"job {job}"))

    def write_job(self, job, meta):
        xs.atomic_write(self.job_file(job), xs.write_pin(meta))

    def own_jobs(self):
        """(job id, JOB meta) of this runner's recorded jobs."""
        out = []
        for d in (
            sorted(p for p in self.jobs.iterdir() if p.is_dir())
            if self.jobs.is_dir()
            else []
        ):
            if (d / "JOB").exists():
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
    job = text.strip().splitlines()[0].split()[0] if text.strip() else ""
    if not job or "/" in job or job.startswith("."):
        raise xs.XtError(f"runner printed no usable job id: {text.strip()!r}")
    return job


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
    """Check the envelope under the lock; return (row, rows) to count the new job against."""
    row, rows = ctx.envelope_row()
    if row is None:
        if ctx.approval != "none":
            raise xs.XtError(
                f"runner {ctx.name} needs an approved envelope row in c{ctx.cycle}/ENVELOPE.md"
            )
        return None, rows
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
    return row, rows


def record_job(ctx, share, job, state, out=""):
    ctx.write_job(
        job,
        {
            "runner": ctx.name,
            "share": share,
            "state": state,
            "submitted": ctx.now.strftime(xs.TIME_FMT),
            "out": out,
        },
    )


def count_jobs(ctx, share, row, rows, n):
    if row is not None and n:
        row[f"{SHARES[share]}_used"] += n
        xs.atomic_write(ctx.envelope, xs.write_envelope(rows))


def listed_jobs(ctx):
    """(job id, state or '') of each line of the runner's `list`."""
    out = []
    for line in ctx.call("list").splitlines():
        parts = line.split()
        if parts:
            out.append((job_name(parts[0]), parts[1] if len(parts) > 1 else ""))
    return out


def counted_call(ctx, share, command, *args, out="", state="submitted"):
    """Admit, call the runner, record the job and count it; print the runner's output."""
    with ctx.lock():
        row, rows = admit(ctx, share)
        stdout = ctx.call(command, *args)
        job = job_name(stdout)
        if ctx.job_file(job).exists():
            raise xs.XtError(f"job {job} is already recorded in c{ctx.cycle}/jobs")
        record_job(ctx, share, job, state, out)
        count_jobs(ctx, share, row, rows, 1)
    sys.stdout.write(stdout)


def prepare_call(ctx, share, head, variant):
    """Admit, call the runner's `prepare` and record each job it newly lists; print its output."""
    with ctx.lock():
        row, rows = admit(ctx, share)
        before = {j for j, _ in listed_jobs(ctx)}
        stdout = ctx.call("prepare", head, variant)
        new = [
            (j, s)
            for j, s in listed_jobs(ctx)
            if j not in before and not ctx.job_file(j).exists()
        ]
        for j, s in new:
            record_job(ctx, share, j, s or "submitted")
        count_jobs(ctx, share, row, rows, len(new))
    sys.stdout.write(stdout)


def cmd_describe(a):
    """Print the runner's `describe` output."""
    sys.stdout.write(Context(a.run_dir, a.runner, a.cycle, a.now).call("describe"))


def cmd_prepare(a):
    """Make an install through the runner; counts one job per job it newly lists."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    prepare_call(ctx, a.share, a.head, a.variant)


def cmd_submit(a):
    """Submit a lane batch through the runner; counts as one job."""
    if len(a.rest) < 3:
        raise xs.XtError("want `-- <install-id> <out-dir> <lane-dir>[:<filter>]...`")
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    counted_call(ctx, a.share, "submit", *a.rest, out=a.rest[1])


def cmd_status(a):
    """Print a job's state and record it."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    meta = ctx.read_job(a.job)
    state = ctx.call("status", a.job).strip()
    meta["state"] = state.split()[0] if state else meta["state"]
    ctx.write_job(a.job, meta)
    print(state)


def cmd_fetch(a):
    """Fetch a finished job; validate its `outcomes.tsv` and copy it into the job directory."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    meta = ctx.read_job(a.job)
    sys.stdout.write(ctx.call("fetch", a.job))
    out = Path(meta["out"]) / "outcomes.tsv" if meta.get("out") else None
    if out is not None and out.exists():
        text = xs.read_text(out, "outcomes.tsv")
        rows = xs.parse_outcomes(text)
        xs.atomic_write(ctx.jobs / a.job / "outcomes.tsv", text)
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

    add("describe", cmd_describe)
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
