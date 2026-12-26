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
       xt_runner.py check     <run-dir> <runner> --install-id <id> [--concurrency] [--concurrency-jobs N]
                              [--test-timeout S] [--wait-timeout S]
       xt_runner.py summary   <run-dir> [--cycle N]
Options on every command: [--cycle N] [--now UTC]. Cycle defaults to `status.cycle` (1 if 0).
"""

import argparse
import contextlib
import datetime
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT = "xt_runner.py"
SCHEMA_VERSION = 2
TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
SHARES = {"tester": "tester", "orchestrator": "orch"}
LIVE_STATES = ("submitted", "queued", "running")
VALID_OUTCOMES = frozenset({"PASS", "FAIL", "SKIP", "ERROR"})
VALID_RUNNER_STATES = frozenset({"queued", "running", "done", "failed"})
RETRY_AFTER = datetime.timedelta(minutes=5)
DEVICE_ACCESS_ERROR_RE = re.compile(
    r"no ROCm-capable device|no HIP device visible|No HIP GPUs are available|"
    r"failed to open /dev/kfd|HIP driver version is insufficient|"
    r"hipGetDeviceCount failed:|"
    r"hipMalloc.*hipError(NoDevice|InsufficientDriver|InitializationError|NotInitialized)|"
    r"HIP device access error"
)
SMOKE_DEVICE_RE = re.compile(r"^SMOKE_DEVICE:\s*(.+)$", re.MULTILINE)
SMOKE_ENGINES_RE = re.compile(r"^SMOKE_ENGINES:\s*(.*)$", re.MULTILINE)
DEVICE_TEST_RE = re.compile(r"(^|[./_])Device|^test_[Dd]evice")
HOST_TEST_RE = re.compile(r"(^|[./_])Host|^test_[Hh]ost|^test_python_import$")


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


def _read_bounded_log(out_dir, rel_log, max_half=65536):
    """Read at most `max_half` bytes from head and tail of a log strictly under `out_dir`."""
    if not out_dir or not rel_log:
        return ""
    try:
        base = Path(out_dir).resolve()
        target = (base / rel_log).resolve()
    except OSError:
        return ""
    if not target.is_relative_to(base) or not target.is_file():
        return ""
    try:
        size = target.stat().st_size
        with open(target, "rb") as f:
            if size <= 2 * max_half:
                data = f.read()
            else:
                head = f.read(max_half)
                f.seek(-max_half, os.SEEK_END)
                tail = f.read(max_half)
                data = head + b"\n...\n" + tail
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _parse_smoke_device(text):
    """Parse `SMOKE_DEVICE: key=value ...` from log text, or return None."""
    m = SMOKE_DEVICE_RE.search(text)
    if not m:
        return None
    fields = {}
    for tok in m.group(1).split():
        k, sep, v = tok.partition("=")
        if sep and k:
            fields[k] = v
    required = ("host", "pci", "arch", "gcn_arch", "devices", "start_ms", "end_ms")
    if any(k not in fields for k in required):
        return None
    return fields


def _validate_status(raw):
    """Validate runner `status` output and return its normalized first token."""
    tokens = raw.strip().split()
    if not tokens or tokens[0] not in VALID_RUNNER_STATES:
        got = tokens[0] if tokens else "<empty>"
        raise XtError(
            f"invalid runner status {got!r} (expected one of {sorted(VALID_RUNNER_STATES)})"
        )
    return tokens[0]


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
            state = _validate_status(ctx.call("status", job))
        except XtError:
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
            f"refused: {ctx.name} has used {used} of {limit} {share} jobs allowed for cycle {ctx.cycle} "
            "(each job counts once and is not freed when it finishes)"
        )
    live = refresh_live(ctx)
    at_once = int(row.get("at_once", 0))
    if live >= at_once:
        retry_utc = (ctx.now + RETRY_AFTER).strftime(TIME_FMT)
        print(f"retry-after: {retry_utc}")
        raise XtError(
            f"refused: {ctx.name} already has {live} unfinished job(s) (limit {at_once} at once); "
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


def _validate_submit_paths(out_arg, lane_args):
    """Validate `<out-dir>` does not overlap `<lane-dir>` or contain prior run artifacts."""
    if not str(out_arg).strip():
        raise XtError("out-dir must not be empty")
    out_dir = Path(out_arg).resolve()
    for arg in lane_args:
        if arg.startswith("-"):
            break
        lane_path = Path(arg.split(":", 1)[0]).resolve()
        if (
            out_dir == lane_path
            or out_dir.is_relative_to(lane_path)
            or lane_path.is_relative_to(out_dir)
        ):
            raise XtError(f"out-dir {out_dir} must not overlap lane-dir {lane_path}")
    if (out_dir / "outcomes.tsv").exists() or (out_dir / "lanes").exists():
        raise XtError(f"out-dir {out_dir} already contains outcomes.tsv or lanes/")
    return out_dir


def _check_duplicate_out(ctx, out_dir):
    """Refuse if any recorded job across all cycles and runners already owns `out_dir`."""
    for job_path in ctx.run.glob("c*/jobs/*/job.json"):
        try:
            existing = read_json(job_path, f"job {job_path.parent.name}")
        except XtError:
            continue
        existing_out = existing.get("out")
        if existing_out and Path(existing_out).resolve() == out_dir:
            raise XtError(
                f"out-dir {out_dir} is already used by job {job_path.parent.name}"
            )


def cmd_submit(a):
    """Submit a lane batch through the runner; counts as one job."""
    if len(a.rest) < 3:
        raise XtError("want `-- <install-id> <out-dir> <lane-dir>[:<filter>]...`")
    out_dir = _validate_submit_paths(a.rest[1], a.rest[2:])
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        _check_duplicate_out(ctx, out_dir)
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
            out=str(out_dir),
            lanes=lane_ids(a.rest[2:]),
        )
        count_jobs(ctx, a.share, 1)
    sys.stdout.write(stdout)


def cmd_status(a):
    """Print a job's state; update `job.json` unless already `fetched`."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        _read_owned_job(ctx, a.job)
        raw = ctx.call("status", a.job)
        state = _validate_status(raw)
        current = ctx.read_job(a.job)
        if current.get("state") != "fetched":
            current["state"] = state
            ctx.write_job(a.job, current)
    print(raw.strip())


def _fetch_locked(ctx, job, emit=True):
    """Query status, enforce terminal state, call runner fetch, validate outcomes, and mark fetched."""
    meta = _read_owned_job(ctx, job)
    state = _validate_status(ctx.call("status", job))
    if state not in ("done", "failed"):
        if meta.get("state") != "fetched":
            meta["state"] = state
            ctx.write_job(job, meta)
        raise XtError(
            f"job {job} is still {state}; wait until done or failed before fetch"
        )
    fetch_stdout = ctx.call("fetch", job)
    if emit:
        sys.stdout.write(fetch_stdout)
    rows = []
    if meta.get("out"):
        out = Path(meta["out"]) / "outcomes.tsv"
        if not out.exists():
            raise XtError(f"job {job}: {out} not found after fetch")
        text = read_text(out, "outcomes.tsv")
        rows = parse_outcomes(text)
        atomic_write(ctx.job_dir(job) / "outcomes.tsv", text)
        if emit:
            print(f"outcomes: {len(rows)}")
            for r in rows:
                if r["outcome"] == "SKIP":
                    print(f"skipped: {r['test']} {r['arch']} {r['variant']} {r['log']}")
                elif r["outcome"] == "ERROR":
                    print(f"errored: {r['test']} {r['arch']} {r['variant']} {r['log']}")
                    log_text = _read_bounded_log(meta["out"], r["log"])
                    if log_text and DEVICE_ACCESS_ERROR_RE.search(log_text):
                        print(
                            f"device-access-error: {r['test']} {r['arch']} {r['variant']} {r['log']}"
                        )
    meta["state"] = "fetched"
    ctx.write_job(job, meta)
    return rows


def cmd_fetch(a):
    """Fetch a finished job; validate `outcomes.tsv`, copy it, and summarize SKIP/ERROR rows."""
    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)
    with ctx.lock():
        _fetch_locked(ctx, a.job, emit=True)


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


def _fresh_check_out_dir(ctx):
    ts = ctx.now.strftime("%Y%m%dT%H%M%SZ")
    out_root = ctx.cdir / "out"
    used_outs = set()
    for job_path in ctx.run.glob("c*/jobs/*/job.json"):
        try:
            existing_out = read_json(job_path, f"job {job_path.parent.name}").get("out")
        except XtError:
            continue
        if existing_out:
            used_outs.add(Path(existing_out).resolve())
    seq = 1
    while True:
        candidate = out_root / f"check-{ts}-{seq}"
        if not candidate.exists() and candidate.resolve() not in used_outs:
            return candidate
        seq += 1


def _poll_until_terminal(ctx, job, deadline, wait_timeout):
    sleep_s = 0.05
    while True:
        with ctx.lock():
            state = _validate_status(ctx.call("status", job))
            meta = ctx.read_job(job)
            if meta.get("state") != "fetched":
                meta["state"] = state
                ctx.write_job(job, meta)
        if state in ("done", "failed"):
            return state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise XtError(
                f"job {job} timed out after {wait_timeout}s (last state: {state})"
            )
        time.sleep(min(sleep_s, remaining))
        sleep_s = min(sleep_s * 2, 2.0)


def _submit_check_job(ctx, rest, lanes):
    out_dir = _validate_submit_paths(rest[1], rest[2:])
    with ctx.lock():
        _check_duplicate_out(ctx, out_dir)
        admit(ctx, "orchestrator")
        try:
            stdout = ctx.call("submit", *rest)
        except RunnerFailed:
            count_jobs(ctx, "orchestrator", 1)
            raise
        job = job_name(stdout)
        if locate_job(ctx.run, job):
            raise XtError(f"job {job} is already recorded in {ctx.run.name}")
        record_job(
            ctx,
            "orchestrator",
            job,
            "submitted",
            out=str(out_dir),
            lanes=lanes,
        )
        count_jobs(ctx, "orchestrator", 1)
    return job


def _validate_smoke_outcomes(arch, out_dir, rows):
    if arch != "host":
        bad = [r for r in rows if r["outcome"] != "PASS"]
        if bad:
            return False, f"{len(bad)} non-PASS SMOKE row(s)"
        smoke_dev = None
        smoke_engines = ""
        for r in rows:
            log_text = _read_bounded_log(out_dir, r["log"])
            if not log_text:
                continue
            if smoke_dev is None:
                smoke_dev = _parse_smoke_device(log_text)
            m_eng = SMOKE_ENGINES_RE.search(log_text)
            if m_eng and m_eng.group(1).strip():
                smoke_engines = m_eng.group(1).strip()
        if smoke_dev is None:
            return False, "SMOKE_DEVICE line missing in SMOKE logs"
        if smoke_dev["arch"] != arch:
            return (
                False,
                f"SMOKE_DEVICE arch {smoke_dev['arch']!r} != describe arch {arch!r}",
            )
        if not smoke_engines:
            return False, "SMOKE_ENGINES line missing or empty in SMOKE logs"
        return True, ""
    py_rows = [r for r in rows if r["test"] == "SMOKE/test_python_import"]
    if not py_rows or py_rows[0]["outcome"] != "PASS":
        return False, "SMOKE/test_python_import did not PASS"
    bad = [r for r in rows if r["outcome"] in ("FAIL", "ERROR")]
    if bad:
        return False, f"{len(bad)} FAIL/ERROR SMOKE row(s) on host runner"
    return True, ""


def cmd_check(a):
    """Run end-to-end health, isolation, and optional concurrency checks on a runner."""
    run_concurrency = bool(a.concurrency) or (a.concurrency_jobs is not None)
    if a.concurrency_jobs is not None and a.concurrency_jobs < 2:
        raise XtError("--concurrency-jobs must be >= 2")
    if a.wait_timeout <= 0:
        raise XtError("--wait-timeout must be > 0")
    if a.test_timeout is not None and a.test_timeout <= 0:
        raise XtError("--test-timeout must be > 0")

    ctx = Context(a.run_dir, a.runner, a.cycle, a.now)

    # Step 1: describe
    desc_text = ctx.call("describe")
    parsed = parse_describe(desc_text)
    required_keys = ("arch", "variants", "approval", "limits", "latency")
    missing = [k for k in required_keys if not parsed.get(k)]
    if missing:
        raise XtError(f"describe missing required key(s): {', '.join(missing)}")
    if not parsed.get("resources"):
        print("warning: describe omitted optional 'resources' key")
    if parsed["approval"] not in ("none", "per-cycle"):
        raise XtError(
            f"invalid describe approval {parsed['approval']!r}; want 'none' or 'per-cycle'"
        )
    if parsed["latency"] not in ("sync", "async"):
        raise XtError(
            f"invalid describe latency {parsed['latency']!r}; want 'sync' or 'async'"
        )
    gpu_sharing = parsed.get("gpu-sharing", "exclusive")
    if gpu_sharing not in ("exclusive", "shared"):
        raise XtError(
            f"invalid describe gpu-sharing {gpu_sharing!r}; want 'exclusive' or 'shared'"
        )
    ctx.approval = parsed["approval"]
    arch = parsed["arch"]
    latency = parsed["latency"]
    failed = False

    # Step 2: submit SMOKE
    out_dir = _fresh_check_out_dir(ctx)
    smoke_lane = str(ctx.run / "lanes" / "SMOKE")
    rest = [a.install_id, str(out_dir), smoke_lane]
    if a.test_timeout is not None:
        rest += ["--timeout", str(a.test_timeout)]
    t0 = time.monotonic()
    job = _submit_check_job(ctx, rest, ["SMOKE"])
    submit_s = time.monotonic() - t0
    if latency == "async" and submit_s > 60.0:
        print(f"submit-promptness: FAIL ({submit_s:.1f}s > 60s)")
        failed = True
    else:
        print(f"submit: PASS ({job}, {submit_s:.2f}s)")

    # Step 3: validate initial status
    with ctx.lock():
        init_state = _validate_status(ctx.call("status", job))
        meta = ctx.read_job(job)
        if meta.get("state") != "fetched":
            meta["state"] = init_state
            ctx.write_job(job, meta)
    print(f"status: {job} {init_state}")

    # Step 4: early-fetch check
    if init_state in ("queued", "running"):
        env = dict(os.environ, XT_RUN_ID=ctx.run_id)
        r = subprocess.run(
            [*ctx.argv, "fetch", job], env=env, capture_output=True, text=True
        )
        partial_outcomes = out_dir / "outcomes.tsv"
        if r.returncode == 0 or partial_outcomes.exists():
            with ctx.lock():
                after_state = _validate_status(ctx.call("status", job))
            if r.returncode == 0 and after_state in ("done", "failed"):
                print("early-fetch: SKIP (completed before early-fetch check)")
            else:
                print(
                    f"early-fetch: FAIL (runner exited {r.returncode}, "
                    f"state={after_state}, outcomes_exists={partial_outcomes.exists()})"
                )
                failed = True
            if out_dir.exists():
                shutil.rmtree(out_dir)
        else:
            print("early-fetch: PASS")
    else:
        print("early-fetch: SKIP (completed before poll)")

    # Step 5: poll until terminal and fetch
    deadline = time.monotonic() + a.wait_timeout
    _poll_until_terminal(ctx, job, deadline, a.wait_timeout)
    with ctx.lock():
        rows = _fetch_locked(ctx, job, emit=False)
    step5_ok, reason = _validate_smoke_outcomes(arch, out_dir, rows)
    if step5_ok:
        print("smoke-validate: PASS")
    else:
        print(f"smoke-validate: FAIL ({reason})")
        failed = True

    # Step 6: list isolation
    with ctx.lock():
        listed_ids = {j for j, _ in listed_jobs(ctx)}
    if job not in listed_ids:
        print(f"list-self: FAIL (submitted job {job} missing from runner list)")
        failed = True
    else:
        print("list-self: PASS")

    foreign = set()
    for job_path in ctx.run.glob("c*/jobs/*/job.json"):
        try:
            jmeta = read_json(job_path, f"job {job_path.parent.name}")
        except XtError:
            continue
        if jmeta.get("runner") != ctx.name:
            foreign.add(job_path.parent.name)
    if not foreign:
        print("list-isolation: SKIP (no other runner has recorded jobs in this run)")
    else:
        leaked = sorted(foreign & listed_ids)
        if leaked:
            print(f"list-isolation: FAIL (foreign jobs in list: {', '.join(leaked)})")
            failed = True
        else:
            print("list-isolation: PASS")

    # Step 7: optional concurrency check
    if run_concurrency:
        if arch == "host":
            print("concurrency: SKIP (host-only runner)")
        elif not step5_ok:
            print("concurrency: SKIP (smoke validation failed)")
        else:
            with ctx.lock():
                row, _ = ctx.envelope_row()
                if a.concurrency_jobs is not None:
                    n_jobs = a.concurrency_jobs
                elif row is not None and "at_once" in row:
                    n_jobs = int(row["at_once"])
                else:
                    m_lim = re.search(r"jobs-at-once=(\d+)", parsed["limits"])
                    if not m_lim:
                        raise XtError(
                            "cannot determine concurrency job count from envelope or describe limits"
                        )
                    n_jobs = int(m_lim.group(1))
                if n_jobs < 1:
                    raise XtError(f"concurrency check requires >= 1 job, got {n_jobs}")
                skip_single = a.concurrency_jobs is None and n_jobs == 1
                if not skip_single:
                    if n_jobs < 2:
                        raise XtError(
                            f"concurrency check requires >= 2 jobs, got {n_jobs}"
                        )
                    if row is None:
                        if ctx.approval != "none":
                            raise XtError(
                                f"runner {ctx.name} needs an approved envelope row in c{ctx.cycle}/envelope.json"
                            )
                    else:
                        live = refresh_live(ctx)
                        at_once = int(row.get("at_once", 0))
                        available_slots = at_once - live
                        orch_remaining = int(row.get("orch_share", 0)) - int(
                            row.get("orch_used", 0)
                        )
                        if available_slots < n_jobs:
                            raise XtError(
                                f"concurrency check needs {n_jobs} free concurrency slot(s), "
                                f"only {max(available_slots, 0)} available (at_once={at_once}, live={live})"
                            )
                        if orch_remaining < n_jobs:
                            raise XtError(
                                f"concurrency check needs {n_jobs} orchestrator jobs, only {orch_remaining} remaining"
                            )

            if skip_single:
                print("concurrency: SKIP (single-slot runner; jobs-at-once=1)")
            else:
                submitted_conc = []
                conc_rows = []
                conc_errors = []
                conc_target = f"{smoke_lane}:Smoke.DeviceListLoadedEngines"
                try:
                    for _ in range(n_jobs):
                        cout = _fresh_check_out_dir(ctx)
                        crest = [
                            a.install_id,
                            str(cout),
                            conc_target,
                            "--env",
                            "XT_CONCURRENCY_HOLD_S=15",
                        ]
                        if a.test_timeout is not None:
                            crest += ["--timeout", str(a.test_timeout)]
                        cj = _submit_check_job(ctx, crest, ["SMOKE"])
                        submitted_conc.append((cj, cout))
                finally:
                    conc_deadline = time.monotonic() + a.wait_timeout
                    for cj, cout in submitted_conc:
                        try:
                            _poll_until_terminal(ctx, cj, conc_deadline, a.wait_timeout)
                            with ctx.lock():
                                crows = _fetch_locked(ctx, cj, emit=False)
                            conc_rows.append((cj, cout, crows))
                        except XtError as exc:
                            conc_errors.append((cj, str(exc)))
                            failed = True

                devices = []
                parse_err = None
                if conc_errors:
                    parse_err = "; ".join(f"{cj}: {msg}" for cj, msg in conc_errors)
                else:
                    for cj, cout, crows in conc_rows:
                        match = [
                            r
                            for r in crows
                            if r["test"] == "SMOKE/Smoke.DeviceListLoadedEngines"
                        ]
                        if not match or match[0]["outcome"] != "PASS":
                            parse_err = f"job {cj} missing passing SMOKE/Smoke.DeviceListLoadedEngines row"
                            break
                        log_text = _read_bounded_log(cout, match[0]["log"])
                        sdev = _parse_smoke_device(log_text) if log_text else None
                        if sdev is None:
                            parse_err = f"job {cj} missing SMOKE_DEVICE line"
                            break
                        try:
                            devices.append(
                                (
                                    sdev["host"],
                                    sdev["pci"],
                                    int(sdev["start_ms"]),
                                    int(sdev["end_ms"]),
                                )
                            )
                        except ValueError:
                            parse_err = (
                                f"job {cj} has non-integer SMOKE_DEVICE timestamps"
                            )
                            break

                if parse_err is not None:
                    print(f"concurrency: FAIL ({parse_err})")
                    failed = True
                else:
                    overlap_fail = False
                    serial_warn = False
                    for i in range(len(devices)):
                        h1, p1, s1, e1 = devices[i]
                        for j in range(i + 1, len(devices)):
                            h2, p2, s2, e2 = devices[j]
                            if h1 == h2 and p1 == p2 and p1 != "unknown":
                                if max(s1, s2) < min(e1, e2):
                                    if gpu_sharing != "shared":
                                        overlap_fail = True
                                else:
                                    serial_warn = True
                    if overlap_fail:
                        print("concurrency: FAIL (overlapping execution on same GPU)")
                        failed = True
                    elif gpu_sharing != "shared" and any(
                        p == "unknown" for _, p, _, _ in devices
                    ):
                        print(
                            "concurrency: WARN / INCONCLUSIVE (PCI bus id unknown; cannot verify GPU isolation)"
                        )
                    elif serial_warn:
                        print(
                            "concurrency: WARN / INCONCLUSIVE (jobs ran serially; no overlap observed)"
                        )
                    else:
                        print(f"concurrency: PASS ({n_jobs} jobs)")

    if failed:
        raise XtError("check failed")


def _find_smoke_history(run, rname, max_cycle):
    """Scan fetched SMOKE logs from `c<max_cycle>` down to `c1` newest-first.

    Returns `(observed_arch, has_passing_smoke_device)`.
    """
    observed_arch = None
    has_passing_smoke_device = False
    for c in range(max_cycle, 0, -1):
        jobs_dir = run / f"c{c}" / "jobs"
        if not jobs_dir.is_dir():
            continue
        candidates = []
        for job_path in jobs_dir.glob("*/job.json"):
            try:
                meta = read_json(job_path, f"job {job_path.parent.name}")
            except XtError:
                continue
            if meta.get("runner") != rname or meta.get("state") != "fetched":
                continue
            candidates.append(
                (meta.get("submitted", ""), job_path.parent.name, job_path, meta)
            )
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, job_path, meta in candidates:
            out_dir = meta.get("out", "")
            outcomes_path = job_path.parent / "outcomes.tsv"
            if not out_dir or not outcomes_path.is_file():
                continue
            try:
                rows = parse_outcomes(read_text(outcomes_path, "outcomes.tsv"))
            except XtError:
                continue
            for r in rows:
                lane, _, test_part = r["test"].partition("/")
                if lane != "SMOKE":
                    continue
                if (
                    r["outcome"] == "PASS"
                    and test_part != "test_python_import"
                    and not HOST_TEST_RE.search(test_part)
                ):
                    has_passing_smoke_device = True
                if observed_arch is None:
                    log_text = _read_bounded_log(out_dir, r["log"])
                    sdev = _parse_smoke_device(log_text) if log_text else None
                    if sdev is not None:
                        observed_arch = sdev["arch"]
            if observed_arch is not None and has_passing_smoke_device:
                return observed_arch, True
    return observed_arch, has_passing_smoke_device


def _empty_bucket():
    return {"PASS": 0, "FAIL": 0, "SKIP": 0, "ERROR": 0}


def cmd_summary(a):
    """Summarize cycle outcomes per runner and surface device-coverage warnings."""
    run = Path(a.run_dir)
    run_data = read_json(run / "run.json", "run.json")
    if a.cycle is None:
        cycle = max(int(run_data.get("status", {}).get("cycle", 0)), 1)
    else:
        cycle = a.cycle
    if cycle < 1:
        raise XtError(f"bad cycle {cycle}: want >= 1")

    runners_map = run_data.get("runners", {})
    describe_map = run_data.get("describe", {})

    jobs_by_runner = {name: [] for name in runners_map}
    c_jobs = run / f"c{cycle}" / "jobs"
    if c_jobs.is_dir():
        for job_path in sorted(c_jobs.glob("*/job.json")):
            meta = read_json(job_path, f"job {job_path.parent.name}")
            rname = meta.get("runner", "")
            if rname:
                jobs_by_runner.setdefault(rname, []).append((job_path.parent, meta))

    device_runners = [
        name
        for name in runners_map
        if describe_map.get(name, {}).get("arch", "unknown") != "host"
    ]
    print(f"summary: cycle={cycle}")
    if not device_runners:
        print("WARNING: HOST-ONLY RUN — NO GPU ACCESS; ALL DEVICE BEHAVIOR UNVERIFIED")

    for rname in sorted(jobs_by_runner):
        declared_arch = describe_map.get(rname, {}).get("arch", "unknown")
        observed_arch, has_smoke_device_pass = _find_smoke_history(run, rname, cycle)
        smoke = _empty_bucket()
        exploratory = {
            "device": _empty_bucket(),
            "host": _empty_bucket(),
            "draft_other": _empty_bucket(),
        }
        device_access_errors = 0

        for jdir, meta in jobs_by_runner[rname]:
            if meta.get("state") != "fetched":
                continue
            out_dir = meta.get("out", "")
            outcomes_path = jdir / "outcomes.tsv"
            if not out_dir or not outcomes_path.is_file():
                continue
            rows = parse_outcomes(read_text(outcomes_path, "outcomes.tsv"))
            for r in rows:
                outcome = r["outcome"]
                lane, _, test_part = r["test"].partition("/")
                if lane == "SMOKE":
                    smoke[outcome] += 1
                else:
                    if DEVICE_TEST_RE.search(test_part):
                        bucket = "device"
                    elif HOST_TEST_RE.search(test_part):
                        bucket = "host"
                    else:
                        bucket = "draft_other"
                    exploratory[bucket][outcome] += 1
                if outcome == "ERROR":
                    log_text = _read_bounded_log(out_dir, r["log"])
                    if log_text and DEVICE_ACCESS_ERROR_RE.search(log_text):
                        device_access_errors += 1

        dev = exploratory["device"]
        host = exploratory["host"]
        draft = exploratory["draft_other"]
        print(
            f"runner: {rname} arch={declared_arch} observed_arch={observed_arch or 'none'} "
            f"smoke={smoke['PASS']}/{smoke['FAIL']}/{smoke['SKIP']}/{smoke['ERROR']} "
            f"device={dev['PASS']}/{dev['FAIL']}/{dev['SKIP']}/{dev['ERROR']} "
            f"host={host['PASS']}/{host['FAIL']}/{host['SKIP']}/{host['ERROR']} "
            f"draft_other={draft['PASS']}/{draft['FAIL']}/{draft['SKIP']}/{draft['ERROR']} "
            f"device_access_errors={device_access_errors}"
        )

        if declared_arch != "host":
            if (
                observed_arch is not None
                and declared_arch != "unknown"
                and observed_arch != declared_arch
            ):
                print(
                    f"WARNING: ARCH MISMATCH ON {rname}: "
                    f"declared={declared_arch} observed={observed_arch}"
                )
            if not has_smoke_device_pass:
                print(f"WARNING: SMOKE DEVICE VERIFICATION MISSING ON {rname}")
            if (dev["PASS"] + dev["FAIL"] + draft["PASS"] + draft["FAIL"]) == 0:
                print(f"WARNING: NO DEVICE EXECUTION VERIFIED ON {rname}")
        if device_access_errors > 0:
            print(f"WARNING: DEVICE ACCESS ERRORS ON {rname}: {device_access_errors}")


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

    chk = add("check", cmd_check)
    chk.add_argument("--install-id", required=True)
    chk.add_argument("--concurrency", action="store_true")
    chk.add_argument("--concurrency-jobs", type=int, default=None)
    chk.add_argument("--test-timeout", type=int, default=None)
    chk.add_argument("--wait-timeout", type=int, default=1800)

    sm = sub.add_parser("summary", help=cmd_summary.__doc__)
    sm.add_argument("run_dir")
    sm.add_argument("--cycle", type=int, default=argparse.SUPPRESS)
    sm.add_argument("--now", default=argparse.SUPPRESS)
    sm.set_defaults(fn=cmd_summary)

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
