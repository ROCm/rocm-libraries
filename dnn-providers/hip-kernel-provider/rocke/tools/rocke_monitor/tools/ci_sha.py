#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GET-only: for a commit SHA, list the runs of the watched workflows and grep the logs of their jobs that test the
watched folder for a pattern.

Usage: ci_sha.py SHA PATTERN
The repository, the scratch folder, the watched workflows (config develop_watched_workflows) and the jobs that test the
watched folder (config develop_rocke_job_pattern, matched without regard to case; blank: every job of those workflows)
come from the monitor home's configuration, as rk reads it: REFUSED, exit 4, when it cannot be read. PATTERN is a
regular expression (Python syntax, which covers the extended POSIX patterns the checks pass). A job that passed or was
skipped is named on its run's line (NO_LOG), its log not read; each other job's log is read through
rkmon_lib/job_logs.py, which keeps a finished job's. The runs and the jobs are read as ci_attempts.py reads them
(ci_runs.head_runs, ci_runs.run_jobs), so a checks job reads them once. Exit 1 when a GitHub read failed (its line
says "not read" or "not available", gh's error is on stderr), so the checks run it once more when it failed on the
network (rkmon_lib/review.py, NET_FN); else 0.
"""

import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True  # the toolkit's folder is read-only at run time
sys.path.insert(0, str(ROOT))
from rkmon_lib import (
    applied,
    ci_runs,
    config,
    gh,
    job_logs,
    registry,
    store,
)  # noqa: E402

LOWERER = b"fell back to the Python lowerer"
# A job that ended so: its log holds no failure to grep, and is not read.
NO_LOG = (b"success", b"skipped")
STAMP = re.compile(rb"^[0-9T:.Z-]+ ")
CTEST = re.compile(rb"ctest .*-L [^ ]+")


def say(line: bytes) -> None:
    sys.stdout.buffer.write(line + b"\n")
    sys.stdout.buffer.flush()


def lines_of(data: bytes) -> list[bytes]:
    parts = data.split(b"\n")
    if parts and parts[-1] == b"":
        parts.pop()
    return parts


def main(argv: list[str]) -> int:
    try:  # the monitor home's configuration (RKMON_HOME), as rk reads it
        cfg = store.load_config()
    except config.ConfigError as exc:
        return applied.refuse(exc)
    gh.configure(cfg)  # the gh binary and its login's folder, as rk sets them
    head = argv[1] if len(argv) > 1 else ""
    pat = re.compile(os.fsencode(argv[2] if len(argv) > 2 else ""))
    watched = set(registry.value(cfg, "develop_watched_workflows"))
    tests = re.compile(registry.value(cfg, "develop_rocke_job_pattern") or "", re.I)
    kept = job_logs.folder(cfg)
    try:
        runs = ci_runs.head_runs(cfg["repo"], head)
    except gh.GhError as exc:
        sys.stderr.write(f"{exc}\n")
        say(f"-- CI runs for {head}: not read (GitHub API error)".encode())
        return 1
    failed = False  # a GitHub read that failed: exit 1
    picked = []
    for run in runs:
        if run.get("name") not in watched:
            continue
        cells = ("id", "name", "status", "conclusion", "created_at")
        say("\t".join(str(run.get(k) or "-") for k in cells).encode())
        if run.get("conclusion") != "cancelled":
            picked.append(run["id"])
    for run in picked:
        try:
            jobs = ci_runs.run_jobs(cfg["repo"], run)
        except gh.GhError as exc:
            sys.stderr.write(f"{exc}\n")
            say(f"-- run {run}: job list not read (GitHub API error)".encode())
            failed = True
            continue
        no_log: dict[bytes, list[bytes]] = {}
        for job in jobs:
            name = os.fsencode(job.get("name") or "")
            state = os.fsencode(job.get("conclusion") or job.get("status") or "")
            if not tests.search(job.get("name") or ""):
                continue
            if state in NO_LOG:
                no_log.setdefault(state, []).append(name)
                continue
            j = b"%d" % job["id"]
            n = name + b" [" + state + b", attempt %d]" % (job.get("run_attempt") or 1)
            try:
                data = job_logs.text(
                    cfg["repo"], job["id"], job_logs.finished(job), kept
                ).encode("utf-8", "surrogateescape")
            except gh.GhError as exc:
                sys.stderr.write(f"{exc}\n")
                data = b""
                failed = True
            if not data:
                say(b"-- job " + j + b": " + n + b" (log not available)")
                continue
            m = None
            for line in lines_of(data):
                m = CTEST.search(line)
                if m:
                    break
            label = m.group(0)[:80] if m else b""
            say(
                b"-- job "
                + j
                + b": "
                + n
                + b" (%d lines); ctest label: " % data.count(b"\n")
                + label
            )
            # the cpp->Python lowerer fallback warnings carry "BackendError:" and would crowd out the real failures
            shown = 0
            for line in lines_of(data):
                if shown == 8:
                    break
                if pat.search(line) and LOWERER not in line:
                    say(b"     " + STAMP.sub(b"", line, count=1)[:200])
                    shown += 1
        for state, names in no_log.items():
            say(
                b"-- run %d: %d %s, logs not read: " % (run, len(names), state)
                + b"; ".join(names)
            )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
