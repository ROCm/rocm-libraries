# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CI job logs, each downloaded once: the one home of a job log's read (GitHub's actions/jobs/<ID>/logs).

A finished job's log never changes (a re-run is a new job), so it is kept and read from disk after its first download;
a job still running is read each time and never kept, so no kept log is ever half-written. GitHub may still be writing
the log for a few minutes after the job's completed_at, so a job counts as finished, and its log is kept, only
SETTLE_MIN minutes after it.

- `read(cfg, job, ended=None)`: job JOB's whole log, for the repository CFG names, kept in folder(cfg).
- `text(repo, job, ended, where, download=None)`: the same for REPO, kept in the folder WHERE (None: nothing kept).
  It reads the kept copy, path(where, job), first; else it downloads the log once, DOWNLOAD(url) -> str (gh.raw by
  default), and keeps it when ENDED. ENDED None: one read of the job asks GitHub whether it has ended, before the
  log's download, so a log kept is the whole log. gh.GhError when the log is not read. A copy that cannot be read or
  kept is passed over.
- `finished(run, now=None)`: a check run (ci_runs.check_runs) or a job (a run's job list) has ended and its log is
  whole: its status is "completed" and its completed_at is SETTLE_MIN minutes before NOW (or missing).
- `folder(cfg)`: <cache>/job_logs (FOLDER); None when the cache folder is not configured.
- `path(where, job)`: <where>/<ID>.log.gz, gzip, written whole (rkmon_lib/whole_file.py) at the mode of the files the
  monitor and the writer share (worker/perms.py), as both keep logs there.

The folder is a kept folder (rkmon_lib/retention.py, "CI job logs"): retention.job_logs_days, retention.job_logs_max_mb.
"""

from __future__ import annotations

import datetime as dt
import gzip
import os
import pathlib
from typing import Callable

from . import gh, paths, whole_file

FOLDER = "job_logs"  # in the cache folder (paths.cache)
SETTLE_MIN = 5  # minutes after a job's completed_at its log counts as whole


def finished(run: dict, now: dt.datetime | None = None) -> bool:
    if run.get("status") != "completed":
        return False
    at = run.get("completed_at")
    if not at:
        return True
    try:
        end = dt.datetime.fromisoformat(str(at).replace("Z", "+00:00"))
    except ValueError:
        return False
    now = now or dt.datetime.now(dt.timezone.utc)
    return now - end >= dt.timedelta(minutes=SETTLE_MIN)


def folder(cfg: dict) -> pathlib.Path | None:
    try:
        return pathlib.Path(paths.get(cfg, "cache"), FOLDER)
    except (paths.PathsError, KeyError):
        return None


def path(where, job: int) -> pathlib.Path:
    return pathlib.Path(where, f"{int(job)}.log.gz")


def _ended_now(repo: str, job: int) -> bool:
    """Whether job JOB is `finished` by GitHub's word; False when it does not answer."""
    try:
        got = gh.rest(f"repos/{repo}/actions/jobs/{job}", jq=ENDED_JQ)
    except gh.GhError:
        return False
    return isinstance(got, dict) and finished(got)


ENDED_JQ = "{status, completed_at}"


def _kept(where, job: int) -> str | None:
    try:
        return gzip.decompress(path(where, job).read_bytes()).decode("utf-8", "replace")
    except (OSError, EOFError, gzip.BadGzipFile):
        return None


def _keep(where, job: int, text: str) -> None:
    try:
        os.makedirs(where, exist_ok=True)
        data = gzip.compress(text.encode("utf-8", "surrogateescape"), mtime=0)
        whole_file.write(
            path(where, job), data, paths.worker_module("perms").SHARED_FILE_MODE
        )
    except (OSError, UnicodeError):
        pass


def text(
    repo: str,
    job: int,
    ended: bool | None,
    where,
    download: Callable[[str], str] | None = None,
) -> str:
    job = int(job)
    if where is not None:
        got = _kept(where, job)
        if got is not None:
            return got
        if ended is None:
            ended = _ended_now(repo, job)
    if download:
        log = download(f"repos/{repo}/actions/jobs/{job}/logs")
    else:
        log = gh.raw(f"repos/{repo}/actions/jobs/{job}/logs")
    if where is not None and ended:
        _keep(where, job, log)
    return log


def read(cfg: dict, job: int, ended: bool | None = None) -> str:
    return text(cfg["repo"], job, ended, folder(cfg))
