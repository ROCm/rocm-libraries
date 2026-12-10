# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Read once: GitHub's answers kept for one piece of work, so the readers that need the same answer share one read.

- `Reads(folder=None, max_age_s=None)`: kept answers, raw parsed JSON, keyed by a REST GET's (path, paginate) or a
  GraphQL query's (text, variables). Thread-safe: threads that ask for one answer at once make one read. With a
  FOLDER, each answer is also a file there (written whole), so the processes of one job share it; a file older than
  MAX_AGE_S answers nothing (None: any age). A read that fails is not kept: the next asker reads again. `live` counts
  the reads it made.
- `scope(reads)`: inside it, `rest(path, paginate)` and `graphql(query, **variables)` answer from READS, in every
  thread of the process. Outside a
  scope it answers from the folder the environment variable RKMON_GH_READS (ENV) names, which a job sets for the tools
  it runs; else they read live, as gh.rest and gh.graphql do.
- `kept(cfg, max_age_s)`: answers kept across ticks and commands in <cache>/gh_reads (folder(cfg); FOLDER), a kept
  folder (rkmon_lib/retention.py, "kept GitHub answers", KEEP_H).
- `login(row)`: the login of a REST row's user (an issue comment's, a review's), None when it has none.

Each answer is raw: its readers filter it in Python, so one answer serves them all. Each reader gets its own copy.

The scopes: a tick, from the change fingerprint to the end of the poll (rkmon.py run_tick), which share the PR
searches' short rows (snapshot.slim_rows) and develop's runs; `rk facts`
(facts.render); a review's checks job (rkmon_lib/review.py sets ENV), whose tools share the runs and the jobs at the
head. The repository's visibility is kept a day (facts.visibility).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import threading
import time

from . import gh, paths, whole_file

ENV = "RKMON_GH_READS"
FOLDER = "gh_reads"  # in the cache folder (paths.cache)
KEEP_H = 24  # the kept folder's files go after this many hours: no reader keeps an answer longer
DAY_S = 24 * 3600


class _Slot:
    """One answer: `found` and `value` when it was kept; else the reader sets `value`, which is kept."""

    found = False
    value = None


class Reads:
    """KEEP: which answers may be kept and served again (a test of the answer; None: every one). One it refuses is
    read again each time, and a kept copy of it (in the folder, from before) is not served.
    """

    def __init__(self, folder=None, max_age_s: float | None = None, keep=None):
        self.folder = pathlib.Path(folder) if folder else None
        self.max_age_s = max_age_s
        self.keep = keep
        self.live = 0
        self._kept: dict[str, str] = {}
        self._busy: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def slot(self, key: tuple):
        """The answer to KEY (_Slot): a kept one is a fresh copy; else the caller reads it into the slot, and it is kept
        when the block ends without an error. One reader at a time per key."""
        k = json.dumps(key, sort_keys=True)
        with self._lock:
            busy = self._busy.setdefault(k, threading.Lock())
        with busy:
            s = _Slot()
            text = self._kept.get(k)
            if text is None:
                text = self._from_folder(k)
            if text is not None and self.keep is not None:
                if not self.keep(json.loads(text)):
                    text = None
            if text is not None:
                self._kept[k] = text
                s.found, s.value = True, json.loads(text)
                yield s
                return
            yield s
            self.live += 1
            if self.keep is not None and not self.keep(s.value):
                return
            self._kept[k] = text = json.dumps(s.value)
            self._to_folder(k, text)

    def _file(self, k: str) -> pathlib.Path:
        return self.folder / (hashlib.sha256(k.encode()).hexdigest()[:32] + ".json")

    def _from_folder(self, k: str) -> str | None:
        if self.folder is None:
            return None
        p = self._file(k)
        try:
            if (
                self.max_age_s is not None
                and time.time() - p.stat().st_mtime > self.max_age_s
            ):
                return None
            key, _, text = p.read_text(encoding="utf-8").partition("\n")
        except (OSError, UnicodeError):
            return None
        return text if key == k and text else None

    def _to_folder(self, k: str, text: str) -> None:
        if self.folder is None:
            return
        try:
            os.makedirs(self.folder, exist_ok=True)
            whole_file.write(
                self._file(k),
                f"{k}\n{text}".encode("utf-8"),
                paths.worker_module("perms").SHARED_FILE_MODE,
            )
        except (OSError, UnicodeError):
            pass  # the answer still serves this process


_LOCK = threading.Lock()
# Process-wide, not per thread, so a tick's threads share its scope. Another thread's read inside a scope is safe:
# a key is the whole GET (its path, with the repository and the query) or the GraphQL query with its variables, so
# whichever scope answers, the answer is that same read's.
_SCOPES: list[Reads] = []
_FROM_ENV: dict[str, Reads] = {}


def current() -> Reads | None:
    """The reads `rest` answers from: the innermost scope's, else ENV's folder's, else None (live)."""
    with _LOCK:
        if _SCOPES:
            return _SCOPES[-1]
        where = os.environ.get(ENV)
        if not where:
            return None
        if where not in _FROM_ENV:
            _FROM_ENV[where] = Reads(where)
        return _FROM_ENV[where]


@contextlib.contextmanager
def scope(reads: Reads):
    with _LOCK:
        _SCOPES.append(reads)
    try:
        yield reads
    finally:
        with _LOCK:
            _SCOPES.remove(reads)


def rest(path: str, paginate: bool = False):
    """A REST GET's answer (gh.rest without jq): with paginate, the list of every page's items."""
    reads = current()
    if reads is None:
        return gh.rest(path, paginate=paginate)
    with reads.slot(("GET", path, paginate)) as s:
        if not s.found:
            s.value = gh.rest(path, paginate=paginate)
        return s.value


def graphql(query: str, attempts: int = 3, **variables) -> dict:
    """A GraphQL query's answer (gh.graphql, which runs reads alone), keyed by its text and VARIABLES."""
    reads = current()
    if reads is None:
        return gh.graphql(query, attempts=attempts, **variables)
    with reads.slot(("POST", query, variables)) as s:
        if not s.found:
            s.value = gh.graphql(query, attempts=attempts, **variables)
        return s.value


def folder(cfg: dict) -> pathlib.Path | None:
    try:
        return pathlib.Path(paths.get(cfg, "cache"), FOLDER)
    except (paths.PathsError, KeyError):
        return None


def kept(cfg: dict, max_age_s: float, keep=None) -> Reads:
    return Reads(folder(cfg), min(max_age_s, KEEP_H * 3600), keep)


def login(row: dict) -> str | None:
    return (row.get("user") or {}).get("login")
