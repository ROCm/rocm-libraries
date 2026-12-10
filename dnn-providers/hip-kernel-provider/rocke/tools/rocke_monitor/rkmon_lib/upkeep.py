# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The clone's daily upkeep, and the free-disk floor (config `upkeep`).

The clone is partial (its blobs come on demand), and each fetch, blob read and staging leaves a pack or loose objects
that nothing else packs. Once a day, at `upkeep.time` in the monitor's time zone (rkmon_lib/schedule.py, DAILY), the
full tick starts one job (`tick`; kind KIND; none while there is no clone) that runs `rk upkeep --scheduled`;
`rk upkeep` runs it by hand. A run (`run`):
1. reads the free disk on the working folder's filesystem; under `upkeep.min_free_gb` it removes the oldest entries of
   the kept folders until there is that much, never one under an hour old (retention.trim_for_room);
2. takes the clone's lock (gitops.clone_lock) for the checks (a lock file it cannot open fails the run, saying
   why: gitops.lock_problem): a scheduled run waits LOCK_TRY_S, then leaves the run
   to a tick RETRY_MIN later, within WINDOW_H hours of its time; by hand it waits. A deep run needs free disk of the
   clone's packs and a tenth more (DEEP_SPARE) above the floor; short of it the run is light, and says why. A light
   run's repack needs free disk of the packs it would rewrite (`geometric_rewrite`) above the floor; short of it the
   repack does not run, and the run says so (the record's `skipped`; the tick says UPKEEP_SKIPPED);
3. removes the temporary files of the pack folder older than TMP_AGE_H hours (a fetch or a repack cut off leaves them);
4. `git prune --expire=<upkeep.grace_h>`: the loose objects nothing reaches, once that old;
5. a light run: `git repack -d --geometric=2 --write-midx`, which merges the small packs, the promisor packs too;
   a deep run (every `upkeep.deep_days`, or `--deep`): `git repack -d --cruft --cruft-expiration=<grace>
   --write-midx`, which packs what nothing reaches apart and drops it once older than the grace, then gc.log goes.
Each git step takes the clone's lock on its own (the same wait), so the ticks' fetches and the stagings run between
them; a step whose lock stays busy does not run, nor do the ones after it (the run is cut short, and is not the
day's run: a tick starts another RETRY_MIN later, within WINDOW_H hours of its time). The prune takes it
sole (worker/steps.py's clone_lock): it rewrites the shallow file, which a fetch beside it would fail on, so no waiter
goes on without the lock while it runs. A fetch may run beside a repack: the repack removes only the packs it rewrote,
and leaves the shallow file alone.
Never `git multi-pack-index repack` or `git maintenance`'s incremental repack: in a partial clone they write a pack
that is no promisor pack, and fsck then finds broken links. Each git step gets what is left of `upkeep.budget_min`
(0: no limit), and is stopped with every process it started when that runs out; the steps after it do not run. A step
stopped leaves only temporary files, which the next run removes. No step fetches (GIT_NO_LAZY_FETCH). `rk upkeep`
ends on a SIGTERM (rk stop, the job's time limit, a container's stop) as on an exit: its git step is stopped with
every process it started, and the clone's lock goes.

st["upkeep"], the record (`remember`): `ran`, when the last run that took the lock and was not cut short by it
started (a light or a deep one: "already ran today" is a run at or after today's time in the zone); `deep`, when the
last deep run that finished started; `line`, its outcome; `skipped`, why a light run's repack did not run (else None);
`short`, which git steps the last run did not run because the clone's lock stayed busy (else None); `free_gb`,
`packs`, `loose` and `pack_mb` after it; `job` and `tried`, the tick's job and when it started. The tick says
UPKEEP_FAILED once when the job fails, UPKEEP_SKIPPED once when its run skipped the repack, and UPKEEP_SHORT once a
day when the day's WINDOW_H hours end with `short` set (`short_said`, the day's time it was said for). A stop or a
drain does not wait for it: a step killed loses nothing.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import pathlib
import shlex
import shutil
import signal
import subprocess
import time
from typing import NamedTuple

from . import config, gitops, idle, jobs, paths, registry, retention, schedule
from .store import halted, now, parse_ts

KIND = "upkeep"
NAME = "clone upkeep"  # its schedule in schedule.DAILY
TMP_AGE_H = 6
LOCK_TRY_S = 60
FOREVER_S = 24 * 3600  # by hand, the lock is waited for this long
RETRY_MIN = 15
WINDOW_H = 6
DEEP_SPARE = 0.10
TMP_PREFIXES = ("tmp_", ".tmp-")
JOB_SPARE_MIN = 15  # the job's time limit beyond its budget and its wait for the lock
UNLIMITED_JOB_MIN = 24 * 60
TS = "%Y-%m-%dT%H:%M:%SZ"


class Outcome(NamedTuple):
    lines: list
    record: (
        dict | None
    )  # what `remember` keeps; None when nothing ran (the lock was busy, or a dry run)
    ok: bool


class Ran(NamedTuple):
    rc: int | None  # None: stopped when the budget ran out
    out: str


def number(cfg: dict, key: str) -> float:
    return registry.number(cfg, f"upkeep.{key}", float)


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def due_at(cfg: dict, st: dict, when: dt.datetime) -> dt.datetime:
    """The moment the tick next starts a run: the schedule's (`schedule.next_due`, within WINDOW_H), but no sooner
    than RETRY_MIN after the last start."""
    rec = st.get("upkeep") or {}
    at, tz = schedule.at_of(cfg, NAME), schedule.zone(cfg)
    last = parse_ts(rec["ran"]) if rec.get("ran") else None
    t = schedule.next_due(at, tz, last, when, WINDOW_H)
    if rec.get("tried"):
        retry = parse_ts(rec["tried"]) + dt.timedelta(minutes=RETRY_MIN)
        if retry > t:
            t = (
                retry
                if schedule.due(at, tz, last, retry, WINDOW_H)
                else schedule.next_due(at, tz, last, retry, WINDOW_H)
            )
    return t


def deep_due(cfg: dict, rec: dict, when: dt.datetime) -> bool:
    return not rec.get("deep") or when - parse_ts(rec["deep"]) >= dt.timedelta(
        days=number(cfg, "deep_days")
    )


def has_clone(cfg: dict) -> bool:
    try:
        return gitops.clone_lock_path(str(paths.get(cfg, "repo"))) is not None
    except paths.PathsError:
        return False


@idle.timer("upkeep", again=True)
def _due(cfg: dict, st: dict, store):
    """When the next clone upkeep starts: none without a clone, while one runs or while nothing new may start."""
    rec = st.get("upkeep") or {}
    if (
        not has_clone(cfg)
        or halted(st)
        or (rec.get("job") and jobs.status(store, rec["job"]) == "running")
    ):
        return
    yield NAME, due_at(cfg, st, _utcnow()).strftime(TS)


def tick(cfg: dict, st: dict, store, when: dt.datetime | None = None) -> list[str]:
    """Start the day's run when it is due; say UPKEEP_FAILED once for a job that failed."""
    when = when or _utcnow()
    rec = st.setdefault("upkeep", {})
    out = []
    job = rec.get("job")
    if job:
        s = jobs.status(store, job)
        if s == "running":
            return out
        if s == "timeout":
            jobs.kill(store, job)
        if s != "done":
            out.append(
                f"UPKEEP_FAILED {job['id']}: {s}; its log: rk jobs {job['id']}. The next run is at its time "
                f"({schedule.shown(due_at(cfg, st, when), schedule.zone(cfg))})"
            )
        elif rec.get("skipped"):
            out.append(f"UPKEEP_SKIPPED {job['id']}: {rec['skipped']}")
        rec["job"] = None
    out += _short(cfg, st, when)
    if not has_clone(cfg) or halted(st) or due_at(cfg, st, when) > when:
        return out
    deep = deep_due(cfg, rec, when)
    budget = number(cfg, "budget_min")
    script = f"{shlex.quote(str(paths.PACKAGE / 'rk'))} --home {shlex.quote(str(config.home()))} upkeep --scheduled"
    rec["job"] = jobs.start(
        store,
        KIND,
        "deep" if deep else "light",
        script + (" --deep" if deep else ""),
        timeout_min=(
            int(budget + LOCK_TRY_S / 60 + JOB_SPARE_MIN)
            if budget > 0
            else UNLIMITED_JOB_MIN
        ),
    )
    rec["tried"] = when.strftime(TS)
    out.append(
        f"UPKEEP_START the clone's {'deep' if deep else 'light'} upkeep run ({rec['job']['id']})"
    )
    return out


def _short(cfg: dict, st: dict, when: dt.datetime) -> list[str]:
    """UPKEEP_SHORT, once a day: the day's WINDOW_H hours ended with a run's steps not run for a busy lock."""
    rec = st.get("upkeep") or {}
    if not rec.get("short"):
        return []
    tz = schedule.zone(cfg)
    day = schedule.latest(schedule.at_of(cfg, NAME), tz, when)
    said = day.astimezone(dt.timezone.utc).strftime(TS)
    if when < day + dt.timedelta(hours=WINDOW_H) or rec.get("short_said") == said:
        return []
    rec["short_said"] = said
    return [
        f"UPKEEP_SHORT the clone's upkeep did not finish within {WINDOW_H:g} h of its time: {rec['short']} at each "
        f"try. The next run is at its time ({schedule.shown(due_at(cfg, st, when), tz)})"
    ]


def _gb(n: float) -> str:
    return f"{n / 2**30:.1f}"


def counts(repo: str) -> dict:
    """`git count-objects -v`: count (loose objects), size-pack (KiB), packs, ...; {} when it cannot be read."""
    try:
        text = gitops.git(repo, "count-objects", "-v", lazy=False, timeout=120)
    except gitops.GitError:
        return {}
    out = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        with contextlib.suppress(ValueError):
            out[k.strip()] = int(v.strip())
    return out


def _git_dir(repo: str) -> pathlib.Path:
    return pathlib.Path(
        gitops.git(
            repo,
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
            lazy=False,
            timeout=60,
        ).strip()
    )


def tmp_files(git_dir: pathlib.Path, now_s: float, dry: bool) -> list[str]:
    """Remove the pack folder's temporary files older than TMP_AGE_H; its line."""
    pack = git_dir / "objects" / "pack"
    gone, size = 0, 0
    if pack.is_dir():
        for p in pack.iterdir():
            try:
                s = p.lstat()
            except OSError:
                continue
            if (
                p.name.startswith(TMP_PREFIXES)
                and s.st_mtime < now_s - TMP_AGE_H * 3600
            ):
                if not dry:
                    with contextlib.suppress(FileNotFoundError):
                        p.unlink()
                gone, size = gone + 1, size + s.st_size
    return (
        [
            f"UPKEEP {'would remove' if dry else 'removed'} {gone} temporary pack files ({size / 2**20:.0f} MB)"
        ]
        if gone
        else []
    )


def git_step(repo: str, args: list, timeout: float | None) -> Ran:
    """One git step, with no fetch; when TIMEOUT runs out, every process it started is stopped (its own session, so
    the pack-objects it runs goes too: gitops.git stops only git itself)."""
    p = subprocess.Popen(
        ["git", "-C", repo, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1"),
    )
    try:
        out, _ = p.communicate(timeout=timeout)
        return Ran(p.returncode, out)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return Ran(None, out)
    except BaseException:  # an exit (a SIGTERM: `command`) stops the step too
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        raise


def pack_sizes(git_dir: pathlib.Path) -> list[int]:
    """The bytes of each pack of the clone (its .pack files)."""
    out = []
    for p in (git_dir / "objects" / "pack").glob("*.pack"):
        with contextlib.suppress(OSError):
            out.append(p.stat().st_size)
    return out


def geometric_rewrite(sizes: list[int], factor: int = 2) -> int:
    """The bytes `git repack --geometric=FACTOR` rewrites, near enough: git's split of the packs into the ones it rolls
    up and the progression it keeps, weighed by size where git weighs object counts."""
    s = sorted(sizes)
    i = len(s) - 1
    while i > 0 and s[i] >= factor * s[i - 1]:
        i -= 1
    split = i + 1 if i else 0
    total = sum(s[:split])
    while split < len(s) and s[split] < factor * total:
        total += s[split]
        split += 1
    return total


def steps(cfg: dict, deep: bool) -> list:
    grace = f"--expire={number(cfg, 'grace_h'):g}.hours.ago"
    repack = (
        [
            "repack",
            "-d",
            "--cruft",
            "--cruft-expiration=" + grace.split("=", 1)[1],
            "--write-midx",
        ]
        if deep
        else ["repack", "-d", "--geometric=2", "--write-midx"]
    )
    return [["prune", grace], repack]


def room(cfg: dict, st: dict, store, free, dry: bool) -> list[str]:
    """The free-disk floor: the kept folders' oldest entries go while the disk has less than `upkeep.min_free_gb`."""
    floor = number(cfg, "min_free_gb") * 2**30
    before = free()
    if before >= floor:
        return []
    t = retention.trim_for_room(cfg, st, store, free, floor, dry=dry)
    return t.lines + [
        f"UPKEEP low disk: {_gb(before)} GB free, floor {_gb(floor)} GB, {'would trim' if dry else 'trimmed'} "
        f"{_gb(t.freed)} GB"
    ]


def run(
    cfg: dict,
    st: dict,
    store,
    deep: bool = False,
    budget_min: float | None = None,
    dry: bool = False,
    lock_wait_s: float = FOREVER_S,
    clock=time.monotonic,
) -> Outcome:
    """One run (the module's docstring). ST is read only: `remember` keeps the record."""
    started = now()
    budget = number(cfg, "budget_min") if budget_min is None else float(budget_min)
    end = None if budget <= 0 else clock() + budget * 60
    where = paths.get(cfg, "working_dir")

    def free() -> int:
        return shutil.disk_usage(where).free

    lines = room(cfg, st, store, free, dry)
    repo = str(paths.get(cfg, "repo"))
    if gitops.clone_lock_path(repo) is None:
        line = f"UPKEEP no clone at {repo}: nothing to do"
        return Outcome(
            lines + [line], None if dry else {"ran": started, "line": line}, True
        )
    problem = gitops.lock_problem(repo)
    if problem:
        line = f"UPKEEP failed: {problem}; nothing ran"
        return Outcome(lines + [line], {"ran": started, "line": line}, False)
    with gitops.clone_lock(repo, wait_s=lock_wait_s) as held:
        if not held:
            return Outcome(
                lines
                + [
                    "UPKEEP busy: the clone's lock is held (a staging or a fetch); a later tick tries again"
                ],
                None,
                True,
            )
        before = counts(repo)
        git_dir = _git_dir(repo)
        floor = number(cfg, "min_free_gb") * 2**30
        need = before.get("size-pack", 0) * 1024 * (1 + DEEP_SPARE) + floor
        if deep and free() < need:
            lines.append(
                f"UPKEEP deep run skipped: it needs {_gb(need)} GB free (the packs, a tenth more and the floor), "
                f"there are {_gb(free())}; a light run instead"
            )
            deep = False
        kind, skipped = "deep" if deep else "light", None
        todo = steps(cfg, deep)
        if not deep:
            need = geometric_rewrite(pack_sizes(git_dir)) + floor
            if free() < need:
                skipped = (
                    f"the light run's repack did not run: it needs {_gb(need)} GB free (the packs it would rewrite "
                    f"and the floor, upkeep.min_free_gb), there are {_gb(free())}; free some disk"
                )
                lines.append(f"UPKEEP {skipped}")
                todo = [a for a in todo if a[0] != "repack"]
        lines += tmp_files(git_dir, time.time(), dry)
    ok, finished, short = True, True, None
    for args in todo:
        if dry:
            lines.append(f"UPKEEP would run: git {' '.join(args)}")
            continue
        left = None if end is None else end - clock()
        if left is not None and left <= 0:
            lines.append(
                f"UPKEEP {kind}: the {budget:g} min budget ran out before git {args[0]}"
            )
            finished = False
            break
        wait = lock_wait_s if left is None else min(lock_wait_s, left)
        with gitops.clone_lock(repo, wait_s=wait, sole=args[0] == "prune") as held:
            if not held:
                rest = [a[0] for a in todo[todo.index(args) :]]
                short = f"git {', git '.join(rest)} did not run: the clone's lock stayed busy"
                lines.append(f"UPKEEP {kind}: {short}")
                finished = False
                break
            r = git_step(repo, args, None if end is None else end - clock())
        if r.rc is None:
            lines.append(
                f"UPKEEP {kind}: git {args[0]} stopped: the {budget:g} min budget ran out"
            )
            finished = False
            break
        if r.rc:
            lines.append(
                f"UPKEEP {kind}: git {args[0]} failed (rc {r.rc}): {r.out.strip()[-300:]}"
            )
            ok = False
            break
    if deep and finished and ok and not dry:
        with contextlib.suppress(FileNotFoundError):
            (git_dir / "gc.log").unlink()
    after = before if dry else counts(repo)
    line = (
        f"UPKEEP {kind} run{'' if finished and ok else ' cut short'}: packs {before.get('packs', '?')} -> "
        f"{after.get('packs', '?')}, loose objects {before.get('count', '?')} -> {after.get('count', '?')}, "
        f"{after.get('size-pack', 0) / 1024:.0f} MB of packs; {_gb(free())} GB free"
    )
    rec = {
        "ran": started,
        "line": line,
        "skipped": skipped,
        "short": short,
        "free_gb": round(free() / 2**30, 1),
        "packs": after.get("packs"),
        "loose": after.get("count"),
        "pack_mb": round(after.get("size-pack", 0) / 1024),
    }
    if deep and finished and ok:
        rec["deep"] = started
    if short:
        del rec["ran"]  # not the day's run: a tick tries again
    return Outcome(lines + [line], None if dry else rec, ok)


@contextlib.contextmanager
def _exit_on_term():
    """While the block runs, a SIGTERM raises SystemExit(128 + 15), which runs every `finally` on the way out; the
    handler before it comes back after. Only the main thread sets handlers: elsewhere nothing changes.
    """

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    try:
        before = signal.signal(signal.SIGTERM, stop)
    except ValueError:
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before if before is not None else signal.SIG_DFL)


def remember(st: dict, record: dict) -> None:
    st.setdefault("upkeep", {}).update(record)


def command(
    cfg: dict, store, deep: bool, budget_min, dry: bool, scheduled: bool, say=print
) -> int:
    """`rk upkeep`: one run, its lines, its record kept; exit 1 when a step failed. A SIGTERM ends it as an exit does
    (SystemExit 143), so its git step is stopped and its locks go (the module's docstring).
    """
    with _exit_on_term():
        o = run(
            cfg,
            store.load(),
            store,
            deep=deep,
            budget_min=budget_min,
            dry=dry,
            lock_wait_s=LOCK_TRY_S if scheduled else FOREVER_S,
        )
    for line in o.lines:
        say(line)
    if o.record is not None:
        with store.locked(wait=True):
            st = store.load()
            remember(st, o.record)
            store.save(st)
    return 0 if o.ok else 1
