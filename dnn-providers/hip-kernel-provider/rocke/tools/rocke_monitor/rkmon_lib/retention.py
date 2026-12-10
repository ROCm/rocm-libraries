# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The monitor's logs and the folders it writes stay bounded (config `retention`): the one home of what goes when.

Each full tick (`rotate`) moves an append-only log past `retention.log_max_mb` to `<name>.1`, replacing the one before,
so each takes at most twice that. The readers read `<name>.1` then `<name>` (Store.read_jsonl, Store.journal_lines,
usage's reader), so a rotation loses nothing a window of recent days needs. The service's own log (web.log), which
`rk serve` holds open for appending, is copied and then truncated instead of renamed.

The unsent items (state_store.UNSENT_FILE) are one of the logs: an item is kept until its rotated copy is replaced,
then dropped, and none is ever sent. Their file moves under the lock a keep takes (state_store.locked_in): a page's keep
writes the file whole, and would write the moved lines back.

The ledger, actions.jsonl, is never rotated: every outward write checks it whole (one post per head, the rate limits,
a ticket filed once), and it grows by one short line per outward action.

Kept folders (KEPT): each folder the monitor writes entries into (files, or folders at its top level) and keeps for a
while, each a `Kept(name, path, max_age_h, max_mb=None, may_go=None, newest_inside=False)`:
- NAME, as the lines say it; PATH(cfg, store), the folder; MAX_AGE_H(cfg), the hours an entry stays; MAX_MB(cfg), the
  megabytes the folder may hold (None: no cap); MAY_GO(cfg, st), made once a trim, tells an entry that may go (None:
  every entry may); NEWEST_INSIDE: an entry's age counts from its newest file, so one still written to stays.
- `kept(name)`: the folder of that name.
- `entries(cfg, st, store, folder)`: the entries that may go, oldest first, each an Entry(path, at).
- `trim(cfg, st, store, folder, now=None, dry=False)`: removes each entry older than its hours, then the oldest while
  the folder holds more than its cap: a Trimmed(removed, freed, lines), a RETENTION line when any went.
- `trim_all(cfg, st, store, now=None, dry=False)`: every folder's trim, each full tick and in `rk cleanup`.
- `trim_for_room(cfg, st, store, free, want, min_age_h=ROOM_MIN_AGE_H, now=None, dry=False)`: while FREE() is under
  WANT bytes, removes the oldest entry of any folder at least MIN_AGE_H old, whatever its folder's hours.
No folder's trim removes an entry a job in use names (jobs.in_use: the folder of a job the state names, whatever
its rc, or that runs, and the folders such a job writes, such as a running sanity run's or bisect's output).
The folders: the job folders (`retention.job_days`), the develop sanity outputs (the same days), the review copies
rkmon_lib/review_keep.py keeps (`retention.kept_reviews_h` once nothing in one changed; a review in flight stays), the
CI job logs rkmon_lib/job_logs.py keeps (`retention.job_logs_days`, at most `retention.job_logs_max_mb`), the clash
scan's facts (rkmon_lib/clashes.py, CACHE_DAYS since one was last used), the kept GitHub answers (rkmon_lib/gh_reads.py,
KEEP_H), and the files of UNREAD_FOLDERS, which nothing reads (UNREAD_H). What a merged or closed pull request left
(cleanup.sweep) is no kept folder: it goes by the pull request's state, not by age.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import time
from dataclasses import dataclass
from typing import Callable, NamedTuple

from . import paths, registry, state_store
from .state_store import UNSENT_FILE

DEFAULTS = registry.package_section("retention")
LOGS = (
    "journal.md",
    "events.jsonl",
    "metrics.jsonl",
    "ci_runs.jsonl",
    "conflicts.jsonl",
    "scaler.jsonl",
    "triage.jsonl",
    "claude_usage.jsonl",
    "daylog.jsonl",
    "scoreboard_events.jsonl",
    UNSENT_FILE,
    "web.log",
)
HELD_OPEN = (
    "web.log",
)  # copied, then truncated: its writer keeps appending to the same file


def settings(cfg: dict | None) -> dict:
    return dict(DEFAULTS, **((cfg or {}).get("retention") or {}))


def older(path: pathlib.Path) -> pathlib.Path:
    """The rotated copy of a log: `<name>.1`."""
    return path.with_name(path.name + ".1")


def with_older(path: pathlib.Path) -> list[pathlib.Path]:
    """The files that hold a log, oldest first: `<name>.1` (when there is one), then `<name>`."""
    return [p for p in (older(path), path) if p.exists()]


def rotate(cfg: dict, store) -> list[str]:
    """Rotate each log past `log_max_mb`; the lines to print (one per log rotated). Never fails a tick: a log that
    cannot be moved is said and left."""
    limit = float(settings(cfg)["log_max_mb"]) * 2**20
    out = []
    for name in LOGS:
        p = pathlib.Path(store.dir) / name
        try:
            size = p.stat().st_size
        except OSError:
            continue
        if size <= limit:
            continue
        try:
            with (
                state_store.locked_in(store.dir)
                if name == UNSENT_FILE
                else contextlib.nullcontext()
            ):
                if name in HELD_OPEN:
                    shutil.copyfile(p, older(p))
                    with open(p, "r+b") as f:
                        f.truncate(0)
                else:
                    os.replace(p, older(p))
        except OSError as exc:
            out.append(f"(retention: {name} not rotated: {exc})")
            continue
        out.append(f"RETENTION {name}: {size / 2**20:.1f} MB moved to {older(p).name}")
        store.journal(
            "retention", f"{name}: {size / 2**20:.1f} MB moved to {older(p).name}"
        )
    return out


# --- kept folders ---------------------------------------------------------------------------------------------------

ROOM_MIN_AGE_H = (
    1  # trim_for_room never removes an entry younger than this: it may be in use
)


class Entry(NamedTuple):
    path: pathlib.Path
    at: float  # the time its age counts from (epoch seconds): its own modification time, or its newest file's


class Trimmed(NamedTuple):
    removed: list  # the Entry of each entry removed (or that a dry run would remove)
    freed: int  # their bytes
    lines: list  # the lines to print


@dataclass(frozen=True)
class Kept:
    name: str
    path: Callable
    max_age_h: Callable
    max_mb: Callable | None = None
    may_go: Callable | None = None
    newest_inside: bool = False


def kept(name: str) -> Kept:
    """The kept folder NAME (KeyError for none)."""
    for k in KEPT:
        if k.name == name:
            return k
    raise KeyError(name)


def _tree(p: pathlib.Path) -> tuple[float, int]:
    """(the newest modification time, the bytes) of P and everything in it; links are not followed."""
    s = p.lstat()
    newest, size = s.st_mtime, s.st_size
    if p.is_dir() and not p.is_symlink():
        for root, dirs, files in os.walk(p):
            for name in dirs + files:
                try:
                    s = os.lstat(os.path.join(root, name))
                except OSError:
                    continue
                newest, size = max(newest, s.st_mtime), size + s.st_size
    return newest, size


def _size(p: pathlib.Path) -> int:
    try:
        return _tree(p)[1]
    except OSError:
        return 0


def _named(p: pathlib.Path, held: set) -> bool:
    """P is, or holds, a path a job in use names."""
    p = pathlib.Path(os.path.abspath(p))
    return any(h == p or p in h.parents for h in held)


def entries(cfg: dict, st: dict, store, folder: Kept) -> list:
    """FOLDER's entries that may go, oldest first: none a job in use names (jobs.in_use)."""
    from . import jobs  # call-time import: jobs loads the tick's parts

    try:
        where = folder.path(cfg, store)
    except paths.PathsError:
        return []
    if where is None or not pathlib.Path(where).is_dir():
        return []
    may_go = folder.may_go(cfg, st) if folder.may_go else None
    held = jobs.in_use(st, store, cfg)
    out = []
    for p in pathlib.Path(where).iterdir():
        if may_go is not None and not may_go(p):
            continue
        if _named(p, held):
            continue
        try:
            at = _tree(p)[0] if folder.newest_inside else p.lstat().st_mtime
        except OSError:
            continue
        out.append(Entry(p, at))
    return sorted(out, key=lambda e: (e.at, e.path.name))


def _remove(p: pathlib.Path) -> None:
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p, ignore_errors=True)
    else:
        with contextlib.suppress(FileNotFoundError):
            p.unlink()


def _mb(n: int) -> str:
    return f"{n / 2**20:.0f} MB"


def trim(
    cfg: dict,
    st: dict,
    store,
    folder: Kept,
    now: float | None = None,
    dry: bool = False,
) -> Trimmed:
    """Remove FOLDER's entries older than its hours, then its oldest while it holds more than its cap."""
    now = time.time() if now is None else now
    found = entries(cfg, st, store, folder)
    hours = float(folder.max_age_h(cfg))
    old = [e for e in found if e.at < now - hours * 3600]
    sizes = {e.path: _size(e.path) for e in old}
    over = []
    cap = folder.max_mb(cfg) if folder.max_mb else None
    if cap is not None:
        rest = [e for e in found if e.path not in sizes]
        held = sum(sizes.setdefault(e.path, _size(e.path)) for e in rest)
        for e in rest:  # oldest first
            if held <= float(cap) * 2**20:
                break
            over.append(e)
            held -= sizes[e.path]
    gone = old + over
    if not dry:
        for e in gone:
            _remove(e.path)
    freed = sum(sizes[e.path] for e in gone)
    why = [f"{len(old)} older than {hours:g} h"] if old else []
    why += [f"{len(over)} over its {float(cap):g} MB"] if over else []
    lines = (
        [
            f"RETENTION {folder.name}: {'would remove' if dry else 'removed'} {' and '.join(why)} ({_mb(freed)})"
        ]
        if gone
        else []
    )
    return Trimmed(gone, freed, lines)


def trim_all(
    cfg: dict, st: dict, store, now: float | None = None, dry: bool = False
) -> Trimmed:
    """Every kept folder's trim, in KEPT's order. Never fails: a folder that cannot be trimmed is said and left."""
    removed, freed, lines = [], 0, []
    for folder in KEPT:
        try:
            t = trim(cfg, st, store, folder, now=now, dry=dry)
        except OSError as exc:
            lines.append(f"(retention: {folder.name} not trimmed: {exc})")
            continue
        removed += t.removed
        freed += t.freed
        lines += t.lines
    return Trimmed(removed, freed, lines)


def trim_for_room(
    cfg: dict,
    st: dict,
    store,
    free: Callable[[], int],
    want: int,
    min_age_h: float = ROOM_MIN_AGE_H,
    now: float | None = None,
    dry: bool = False,
) -> Trimmed:
    """While FREE() is under WANT bytes, remove the oldest entry of any kept folder that is at least MIN_AGE_H old,
    whatever its folder's hours (a dry run counts what it would free)."""
    now = time.time() if now is None else now
    pool = sorted(
        (
            (e, k.name)
            for k in KEPT
            for e in entries(cfg, st, store, k)
            if e.at < now - min_age_h * 3600
        ),
        key=lambda en: (en[0].at, en[0].path.name),
    )
    removed, freed, by = [], 0, {}
    for e, name in pool:
        if free() + (freed if dry else 0) >= want:
            break
        size = _size(e.path)
        if not dry:
            _remove(e.path)
        removed.append(e)
        freed += size
        by[name] = by.get(name, 0) + 1
    lines = (
        [
            f"RETENTION low disk: {'would remove' if dry else 'removed'} the oldest "
            + ", ".join(f"{n} of the {name}" for name, n in by.items())
            + f" ({_mb(freed)})"
        ]
        if removed
        else []
    )
    return Trimmed(removed, freed, lines)


def _days_h(key: str) -> Callable:
    return lambda cfg: float(settings(cfg)[key]) * 24


def _jobs_folder(cfg: dict, store) -> pathlib.Path:
    return pathlib.Path(store.dir) / "jobs"


def _folders_only(cfg: dict, st: dict) -> Callable:
    return lambda p: p.is_dir() and not p.is_symlink()


def _sanity_folder(cfg: dict, store) -> pathlib.Path:
    return pathlib.Path(paths.get(cfg, "scratch")) / "sanity"


def _kept_reviews_folder(cfg: dict, store) -> pathlib.Path:
    from . import review_keep  # call-time imports, as above

    return review_keep.keep_dir(cfg)


def _kept_reviews_hours(cfg: dict) -> float:
    from . import review_keep

    return review_keep.quiet_hours(cfg)


def _kept_reviews_may_go(cfg: dict, st: dict) -> Callable:
    from . import prep, review_keep  # prep loads most of the package

    live = review_keep.in_flight(st)

    def may_go(p: pathlib.Path) -> bool:
        n = prep.review_dir_pr(p.name)
        return n is not None and n not in live and p.is_dir() and not p.is_symlink()

    return may_go


def _files_only(cfg: dict, st: dict) -> Callable:
    return lambda p: p.is_file() and not p.is_symlink()


def _job_logs_folder(cfg: dict, store) -> pathlib.Path | None:
    from . import job_logs  # call-time imports, as above

    return job_logs.folder(cfg)


def _job_logs_mb(cfg: dict) -> float:
    return float(settings(cfg)["job_logs_max_mb"])


def _clash_folder(cfg: dict, store) -> pathlib.Path:
    from . import clashes

    return pathlib.Path(paths.get(cfg, "cache"), clashes.CACHE_FOLDER)


def _clash_hours(cfg: dict) -> float:
    from . import clashes

    return clashes.CACHE_DAYS * 24.0


def _gh_reads_folder(cfg: dict, store) -> pathlib.Path | None:
    from . import gh_reads

    return gh_reads.folder(cfg)


def _gh_reads_hours(cfg: dict) -> float:
    from . import gh_reads

    return float(gh_reads.KEEP_H)


# Folders of files nothing reads, (the paths key, the folder under it): an old CI-at-a-SHA log cache and an old CI
# scope cache. Their files go once UNREAD_H old.
UNREAD_FOLDERS = (("scratch", "ci_sha"), ("cache", "ci_scope"))
UNREAD_H = 1.0


def _unread_folder(key: str, sub: str) -> Callable:
    return lambda cfg, store: pathlib.Path(paths.get(cfg, key), sub)


KEPT = (
    Kept("job folders", _jobs_folder, _days_h("job_days"), may_go=_folders_only),
    Kept(
        "develop sanity outputs",
        _sanity_folder,
        _days_h("job_days"),
        may_go=_folders_only,
    ),
    Kept(
        "kept review copies",
        _kept_reviews_folder,
        _kept_reviews_hours,
        may_go=_kept_reviews_may_go,
        newest_inside=True,
    ),
    Kept(
        "CI job logs",
        _job_logs_folder,
        _days_h("job_logs_days"),
        max_mb=_job_logs_mb,
        may_go=_files_only,
    ),
    Kept("clash facts", _clash_folder, _clash_hours, may_go=_files_only),
    Kept("kept GitHub answers", _gh_reads_folder, _gh_reads_hours, may_go=_files_only),
    *(
        Kept(
            f"unread {sub}",
            _unread_folder(key, sub),
            lambda cfg: UNREAD_H,
            may_go=_files_only,
        )
        for key, sub in UNREAD_FOLDERS
    ),
)
