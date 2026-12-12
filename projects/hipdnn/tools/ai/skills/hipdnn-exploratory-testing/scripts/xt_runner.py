#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Envelope-counted wrapper over the runners registered in a run's `run.json`.

Usage: xt_runner.py describe  <run-dir> <runner> [--record]
       xt_runner.py prepare   <run-dir> <runner> --share tester|orchestrator <head> <variant>
       xt_runner.py submit    <run-dir> <runner> --share tester|orchestrator -- <install-id> <out-dir>
                              <lane-dir>[:<filter>]... [--env K=V]... [--timeout S]
       xt_runner.py status    <run-dir> <runner> <job>
       xt_runner.py fetch     <run-dir> <runner> <job>
       xt_runner.py list      <run-dir> <runner>
       xt_runner.py reconcile <run-dir> <runner>
Options on every command: [--cycle N] [--now UTC]. Cycle defaults to `status.cycle` (1 if 0).
"""

import argparse
import contextlib
import datetime
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = "xt_runner.py"
SCHEMA_VERSION = 2
TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
SHARES = {"tester": "tester", "orchestrator": "orch"}
LIVE_STATES = ("submitted", "queued", "running")
VALID_OUTCOMES = frozenset({"PASS", "FAIL", "SKIP", "ERROR"})
RETRY_AFTER = datetime.timedelta(minutes=5)


class XtError(ValueError):
    """A malformed file, an invalid argument, or an unsatisfied precondition."""


class RunnerFailed(XtError):
    """The runner exited non-zero."""


def parse_time(value):
    try:
        return datetime.datetime.strptime(value, TIME_FMT).replace(
            tzinfo=datetime.timezone.utc
        )
    except ValueError as e:
        raise XtError(f"bad UTC time {value!r} (want YYYY-MM-DDTHH:MM:SSZ)") from e


def atomic_write(path, text):
    """Write `text` to `path` via a temp file in the same directory and `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_text(path, what=None):
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise XtError(f"cannot read {what or 'file'} {path}: {e.strerror}") from e


def read_json(path, what=None):
    text = read_text(path, what)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise XtError(f"malformed JSON in {what or path}: {e}") from e
    if not isinstance(data, dict):
        raise XtError(f"expected JSON object in {what or path}")
    return data


def write_json(path, data):
    atomic_write(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


@contextlib.contextmanager
def _flock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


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


def parse_runner_list(text):
    """Parse runner `list` or `submit` output into `[(job, state)]`."""
    out = []
    for ln in filter(str.strip, text.splitlines()):
        parts = ln.split()
        job = parts[0]
        if "/" in job or job.startswith("."):
            raise XtError(f"runner printed no usable job id: {ln.strip()!r}")
        state = parts[1] if len(parts) > 1 else ""
        out.append((job, state))
    return out


def parse_outcomes(text):
    """Parse 7-column headerless `outcomes.tsv` into a list of row dicts."""
    rows = []
    for ln in filter(str.strip, text.splitlines()):
        cells = ln.split("\t")
        if len(cells) != 7:
            raise XtError(f"outcomes.tsv: {len(cells)} columns, want 7: {ln!r}")
        test, head, arch, variant, outcome, seconds, log = cells
        lane, sep, name = test.partition("/")
        if not sep or not lane or not name:
            raise XtError(f"outcomes.tsv: test {test!r} must have <lane>/<name>")
        if outcome not in VALID_OUTCOMES:
            raise XtError(f"outcomes.tsv {test}: bad outcome {outcome!r}")
        rows.append(
            {
                "test": test,
                "head": head,
                "arch": arch,
                "variant": variant,
                "outcome": outcome,
                "seconds": seconds,
                "log": log,
            }
        )
    if not rows:
        raise XtError("outcomes.tsv: empty")
    return rows


def parse_describe(text):
    """Parse runner `describe` `key: value` lines, preserving `limits` verbatim."""
    parsed = {}
    for ln in text.splitlines():
        if not ln.strip():
            continue
        k, sep, v = ln.partition(":")
        if sep and k.strip():
            parsed[k.strip().lower()] = v.strip()
    return parsed


class Context:
    """The run directory, pinned runner, and cycle a command acts on."""

    def __init__(self, run_dir, name, cycle=None, now=None):
        self.run = Path(run_dir)
        self.run_json = self.run / "run.json"
        run_data = read_json(self.run_json, "run.json")
        runners = run_data.get("runners", {})
        if not isinstance(runners, dict) or name not in runners:
            raise XtError(f"runner {name!r} is not registered in run.json")
        argv = runners[name]
        if not isinstance(argv, list) or not argv:
            raise XtError(f"runner {name!r} has invalid argv in run.json")
        self.name = name
        self.argv = [str(x) for x in argv]
        describe = run_data.get("describe", {})
        self.approval = describe.get(name, {}).get("approval", "per-cycle")
        self.run_id = run_data.get("run") or self.run.name
        if cycle is None:
            status_cycle = int(run_data.get("status", {}).get("cycle", 0))
            cycle = max(status_cycle, 1)
        if cycle < 1:
            raise XtError(f"bad cycle {cycle}: want >= 1")
        self.cycle = cycle
        self.now = (
            parse_time(now) if now else datetime.datetime.now(datetime.timezone.utc)
        )
        self.cdir = self.run / f"c{cycle}"
        self.jobs = self.cdir / "jobs"
        self.envelope = self.cdir / "envelope.json"

    def call(self, command, *args):
        """Run the runner with `command`; return stdout on success, raise RunnerFailed otherwise."""
        env = dict(os.environ, XT_RUN_ID=self.run_id)
        try:
            r = subprocess.run(
                [*self.argv, command, *args], env=env, capture_output=True, text=True
            )
        except OSError as e:
            raise XtError(
                f"runner {self.name}: cannot run {self.argv[0]}: {e.strerror}"
            ) from e
        if r.returncode != 0:
            detail = r.stderr.strip() or r.stdout.strip()
            raise RunnerFailed(
                f"runner {self.name} {command} exited {r.returncode}: {detail}"
            )
        return r.stdout

    def lock(self):
        return _flock(self.run / f".lock-runner-{self.name}")

    def envelope_lock(self):
        return _flock(self.jobs / ".lock-envelope")

    def run_lock(self):
        return _flock(self.run / ".lock-run")

    def job_dir(self, job):
        """The directory of a recorded job in any cycle; a new job goes under this cycle."""
        return locate_job(self.run, job) or self.jobs / job

    def read_job(self, job):
        return read_json(self.job_dir(job) / "job.json", f"job {job}")

    def write_job(self, job, meta):
        payload = {"schema_version": SCHEMA_VERSION, **meta}
        write_json(self.job_dir(job) / "job.json", payload)

    def own_jobs(self):
        """List of `(job_id, meta)` for this runner's recorded jobs across all cycles."""
        out = []
        for cdir in cycle_dirs(self.run):
            jobs = cdir / "jobs"
            for d in sorted(jobs.iterdir()) if jobs.is_dir() else []:
                if (d / "job.json").is_file():
                    meta = read_json(d / "job.json", f"job {d.name}")
                    if meta.get("runner") == self.name:
                        out.append((d.name, meta))
        return out

    def envelope_row(self):
        if not self.envelope.exists():
            return None, {"schema_version": SCHEMA_VERSION, "runners": {}}
        data = read_json(self.envelope, "envelope.json")
        runners = data.setdefault("runners", {})
        return runners.get(self.name), data


def job_name(text):
    """The job id a runner's `submit` printed (first token of its first line)."""
    rows = parse_runner_list(text.strip().split("\n", 1)[0])
    if not rows:
        raise XtError("runner printed no job id")
    return rows[0][0]


def lane_ids(args):
    """Extract lane ids from `<lane-dir>[:<filter>]...` until the first `--` option."""
    out = []
    for arg in args:
        if arg.startswith("--"):
            break
        out.append(Path(arg.split(":", 1)[0]).name)
    return out


def refresh_live(ctx):
    """Query `status` of every live job across all cycles; never downgrade `fetched`."""
    live = 0
    for job, meta in ctx.own_jobs():
        if meta.get("state") not in LIVE_STATES:
            continue
        try:
            state = ctx.call("status", job).strip().split()[0]
        except (XtError, IndexError):
            state = meta["state"]
        if state != meta["state"]:
            current = ctx.read_job(job)
            if current.get("state") != "fetched":
                current["state"] = state
                ctx.write_job(job, current)
        live += state in LIVE_STATES
    return live


def admit(ctx, share):
    """Check envelope share and jobs-at-once limits under the runner lock."""
    row, _ = ctx.envelope_row()
    if row is None:
        if ctx.approval != "none":
            raise XtError(
                f"runner {ctx.name} needs an approved envelope row in c{ctx.cycle}/envelope.json"
            )
        return
    col = SHARES[share]
    used = int(row.get(f"{col}_used", 0))
    limit = int(row.get(f"{col}_share", 0))
    if used >= limit:
        raise XtError(
            f"refused: {share} share of {ctx.name} spent "
            f"({used} of {limit} jobs in c{ctx.cycle})"
        )
    live = refresh_live(ctx)
    at_once = int(row.get("at_once", 0))
    if live >= at_once:
        retry_utc = (ctx.now + RETRY_AFTER).strftime(TIME_FMT)
        print(f"retry-after: {retry_utc}")
        raise XtError(
            f"refused: {ctx.name} has {live} jobs at once (limit {at_once}); "
            f"retry after {retry_utc}"
        )


def record_job(ctx, share, job, state, out="", lanes=None):
    meta = {
        "schema_version": SCHEMA_VERSION,
        "runner": ctx.name,
        "share": share,
        "state": state,
        "submitted": ctx.now.strftime(TIME_FMT),
        "out": out,
        "lanes": list(lanes) if lanes is not None else [],
    }
    ctx.write_job(job, meta)


def count_jobs(ctx, share, n):
    """Add `n` to this runner's used counter for `share` under `.lock-envelope`."""
    if n <= 0:
        return
    with ctx.envelope_lock():
        row, data = ctx.envelope_row()
        if row is not None:
            col = f"{SHARES[share]}_used"
            row[col] = int(row.get(col, 0)) + n
            data["schema_version"] = SCHEMA_VERSION
            write_json(ctx.envelope, data)


def listed_jobs(ctx):
    return parse_runner_list(ctx.call("list"))


def _read_owned_job(ctx, job):
    if locate_job(ctx.run, job) is None:
        raise XtError(f"job {job} is not recorded in {ctx.run.name}")
    meta = ctx.read_job(job)
    owner = meta.get("runner")
    if owner != ctx.name:
        raise XtError(f"job {job} belongs to runner {owner!r}, not {ctx.name!r}")
    return meta


# Subcommands
def cmd_describe(a):
    """Print the runner's `describe` output; `--record` stores it in `run.json`."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    text = ctx.call("describe")
    if a.record:
        parsed = parse_describe(text)
        with ctx.run_lock():
            run_data = read_json(ctx.run_json, "run.json")
            run_data.setdefault("describe", {})[ctx.name] = parsed
            write_json(ctx.run_json, run_data)
    sys.stdout.write(text)


def cmd_prepare(a):
    """Prepare an install through the runner; counts one job per newly listed job."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        admit(ctx, a.share)
        before = {j for j, _ in listed_jobs(ctx)}
        failure = None
        try:
            stdout = ctx.call("prepare", a.head, a.variant)
        except RunnerFailed as err:
            failure, stdout = err, ""
        try:
            new = [
                (j, s)
                for j, s in listed_jobs(ctx)
                if j not in before and locate_job(ctx.run, j) is None
            ]
        except XtError:
            if failure is None:
                raise
            count_jobs(ctx, a.share, 1)
            raise failure
        default_state = "failed" if failure else "submitted"
        for j, s in new:
            record_job(ctx, a.share, j, s or default_state, out="", lanes=[])
        count_jobs(ctx, a.share, len(new))
        if failure is not None:
            raise failure
    sys.stdout.write(stdout)


def cmd_submit(a):
    """Submit a lane batch through the runner; counts as one job."""
    if len(a.rest) < 3:
        raise XtError("want `-- <install-id> <out-dir> <lane-dir>[:<filter>]...`")
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        admit(ctx, a.share)
        try:
            stdout = ctx.call("submit", *a.rest)
        except RunnerFailed:
            count_jobs(ctx, a.share, 1)
            raise
        job = job_name(stdout)
        if locate_job(ctx.run, job):
            raise XtError(f"job {job} is already recorded in {ctx.run.name}")
        record_job(
            ctx,
            a.share,
            job,
            "submitted",
            out=a.rest[1],
            lanes=lane_ids(a.rest[2:]),
        )
        count_jobs(ctx, a.share, 1)
    sys.stdout.write(stdout)


def cmd_status(a):
    """Print a job's state; update `job.json` unless already `fetched`."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        _read_owned_job(ctx, a.job)
        state = ctx.call("status", a.job).strip()
        current = ctx.read_job(a.job)
        if current.get("state") != "fetched":
            current["state"] = state.split()[0] if state else current["state"]
            ctx.write_job(a.job, current)
    print(state)


def cmd_fetch(a):
    """Fetch a finished job; validate `outcomes.tsv`, copy it, and summarize SKIP/ERROR rows."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        meta = _read_owned_job(ctx, a.job)
        sys.stdout.write(ctx.call("fetch", a.job))
        rows = []
        if meta.get("out"):
            out = Path(meta["out"]) / "outcomes.tsv"
            if not out.exists():
                raise XtError(f"job {a.job}: {out} not found after fetch")
            text = read_text(out, "outcomes.tsv")
            rows = parse_outcomes(text)
            atomic_write(ctx.job_dir(a.job) / "outcomes.tsv", text)
            print(f"outcomes: {len(rows)}")
            for r in rows:
                if r["outcome"] == "SKIP":
                    print(f"skipped: {r['test']} {r['arch']} {r['variant']} {r['log']}")
                elif r["outcome"] == "ERROR":
                    print(f"errored: {r['test']} {r['arch']} {r['variant']} {r['log']}")
        meta["state"] = "fetched"
        ctx.write_job(a.job, meta)


def cmd_list(a):
    """Print the runner's jobs for this run id."""
    sys.stdout.write(Context(a.run_dir, a.runner, a.cycle, a.now).call("list"))


def cmd_reconcile(a):
    """Reconcile the runner's `list` against all recorded jobs across all cycles."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        listed = [job for job, _ in listed_jobs(ctx)]
        own = ctx.own_jobs()
    recorded = {job for job, _ in own}
    unlisted = [j for j in listed if j not in recorded]
    unreported = sorted(recorded - set(listed))
    unfetched = [
        (job, meta)
        for job, meta in own
        if meta.get("share") == "tester" and meta.get("state") != "fetched"
    ]
    lines = [f"unlisted: {j}" for j in unlisted]
    lines += [f"unreported: {j}" for j in unreported]
    lines += [
        f"unfetched: {job} lanes={','.join(meta.get('lanes', []))} out={meta.get('out', '')}"
        for job, meta in unfetched
    ]
    if not lines:
        lines.append("ok")
    report = "\n".join(lines) + "\n"
    atomic_write(ctx.cdir / "gate" / f"reconcile-{a.runner}.txt", report)
    sys.stdout.write(report)
    if unlisted:
        raise XtError(
            f"{len(unlisted)} job(s) listed by {a.runner} were not submitted through {SCRIPT}"
        )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cycle", type=int, default=None, help="Cycle number override")
    p.add_argument(
        "--now",
        default=os.environ.get("XT_NOW"),
        help="UTC time override (or XT_NOW)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *extra, share=False):
        s = sub.add_parser(name, help=fn.__doc__)
        s.add_argument("run_dir")
        s.add_argument("runner")
        for e in extra:
            s.add_argument(e)
        if share:
            s.add_argument("--share", required=True, choices=SHARES)
        s.add_argument("--cycle", type=int, default=argparse.SUPPRESS)
        s.add_argument("--now", default=argparse.SUPPRESS)
        s.set_defaults(fn=fn)
        return s

    add("describe", cmd_describe).add_argument("--record", action="store_true")
    add("prepare", cmd_prepare, "head", "variant", share=True)
    add("submit", cmd_submit, share=True)
    add("status", cmd_status, "job")
    add("fetch", cmd_fetch, "job")
    add("list", cmd_list)
    add("reconcile", cmd_reconcile)
    args = p.parse_args(argv)
    args.rest = rest
    try:
        args.fn(args)
    except XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
