# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The CI that finishes after our post: a review posted while the PR's CI still ran says nothing of what came after.
The tick applies the post gate's CI premise (premises.ci_premise) to such a review once that CI has finished, and
queues the review again where the gate would now refuse its light, or where the light it let stand no longer holds.

Each tick (rkmon.py full_tick, with review drafts on), `after_post` looks at each open PR whose head is the head of our
last review (rec["ours"]["head"], posted or kept at rec["ours"]["at"]) and that no review is under way for or skipped
(review.unpickable).
- A review whose header light (rec["ours"]["verdict"]) is above red, and whose CI rollup (the snapshot's corrected
  rollup, rec["ci_rollup"]) is FAILURE, or SUCCESS for a green review whose coverage is not yet checked: the tick reads
  the check runs at the head when the rollup changed since its last read, and again every READ_EVERY_MIN minutes while
  a check run still ran at that read or, for WATCH_HOURS after the post, while the rollup is FAILURE (a re-run, or a
  late GPU job, can fail again with the rollup unchanged).
  - Failures: the watched CI jobs (ci_scope.test_pattern) whose latest attempt failed and completed after our review,
    and that it has not seen before, go to known_infra.explain against the PR's base (`_base`): a job it does not
    explain (no known signature, the base not failing the same, no other open PRs failing the same today) is a failure
    the base does not have. That holds for a job the verifier kept the light over (a notes line `ci: <job> WHY`) too:
    a later run of it that fails so queues the review.
  - Coverage, for a green review, once the CI jobs it reads have finished (ci_scope.coverage): an item of a gating
    rule (ci_scope.items_at on the checks' facts for the head, ci_scope.GATING) is CI that does not cover the PR. It
    is checked once for the head and the post.
- A red review whose header the CI premise held red for failing jobs alone ("forced", `mark_jobs`): the tick reads the
  check runs when the rollup changed, and every READ_EVERY_MIN minutes for WATCH_HOURS after the post; once every one
  of those jobs passes, the review is queued again, once.
The step stops starting PRs, and explain stops starting jobs, STEP_LIMIT_S seconds into a tick; the next tick starts
at the PR after the one it stopped on (st["ci_after_next"]), and a PR whose jobs were not all explained is read again
when its turn comes. The step's PRs share one log reader and one read of each commit's check runs for the tick.
Each queues the review again (review.queue_add, `again`), with a CI_AFTER_POST line saying why; the re-review's post
gate puts its light where the premise does. rec["ci_after"] keeps, for the head and the post: {"head", "at", "rollup",
"read", "running", "seen", "queued", "covered", "kept", "forced", "released"}. GETs only; a read that fails is tried on
a later tick.
"""

from __future__ import annotations

import re
import time
import urllib.parse

from . import ci_runs, ci_scope, config, gh, gitops, known_infra, review, snapshot
from .store import minutes_since, now

READ_EVERY_MIN = 30  # while a check run still ran at the last read, the check runs are read again at most this often
WATCH_HOURS = 24  # after our post, how long a failing rollup, or a job that alone held the header red, is read again
SHOWN = 2  # the failing jobs a line names
# A tick's time for this step; the PRs it does not reach start the next tick's.
STEP_LIMIT_S = 180
RED, GREEN = "\U0001f534", "\U0001f7e2"


def mark_jobs(rec: dict, sha: str, kept=(), forced=()) -> bool:
    """After our post at SHA (rec["ours"]): the watched CI jobs the CI premise let it stand over, on rec["ci_after"] for
    the tick: KEPT, the jobs a notes line kept the light over, and FORCED, the failing jobs that alone held the header
    red. False, and nothing kept, when our last review or the PR's head is not at SHA.
    """
    ours = rec.get("ours") or {}
    head = rec.get("head") or ""
    if not ours.get("at") or not snapshot.same_commit(ours.get("head"), sha):
        return False
    if not snapshot.same_commit(head, sha):
        return False
    rec["ci_after"] = {
        "head": head,
        "at": ours["at"],
        "seen": [],
        "queued": [],
        "kept": sorted(kept),
        "forced": sorted(forced),
    }
    return True


def marked_line(jobs: dict) -> str:
    """The post's line for the jobs mark_jobs keeps."""
    if jobs.get("forced"):
        return (
            f"ci jobs: the tick queues the review again once {', '.join(jobs['forced'])} "
            f"{'pass' if len(jobs['forced']) != 1 else 'passes'} (read for {WATCH_HOURS} h, and whenever the rollup "
            "changes)"
        )
    return (
        f"ci jobs: the tick reads {', '.join(jobs['kept'])} again for {WATCH_HOURS} h; a later run that fails, and "
        "that the base does not fail the same, queues the review again"
    )


def after_post(cfg: dict, st: dict, store, limit_s: float = STEP_LIMIT_S) -> list[str]:
    """The tick step: a CI_AFTER_POST line for each PR whose review it queued again. Past LIMIT_S seconds it stops,
    and the next tick starts at the PR after the one it ended on."""
    pat = ci_scope.test_pattern(cfg)
    # Each base branch's newest commits; job logs and each commit's check runs: read once a tick.
    bases: dict[str, list[str]] = {}
    reads = (known_infra.JobLogs(cfg), {})
    deadline = time.monotonic() + limit_s
    busy = review.unpickable(st)
    keys = sorted(st.get("prs", {}), key=int)
    start = st.pop("ci_after_next", None)
    if start is not None:
        keys = [k for k in keys if int(k) >= start] + [
            k for k in keys if int(k) < start
        ]
    out = []
    for i, key in enumerate(keys):
        if int(key) in busy:
            continue
        line = _watch(cfg, st, store, int(key), pat, bases, reads, deadline)
        if line:
            out.append(line)
        if time.monotonic() > deadline:
            if i + 1 < len(keys):
                st["ci_after_next"] = int(keys[i + 1])
            break
    return out


def _due(mark: dict, rollup, at: str, failing: bool) -> bool:
    """Whether the check runs are read again: never read for this head and post, the rollup changed since, or
    READ_EVERY_MIN minutes since the last read while a check run still ran then or, for WATCH_HOURS after the post,
    while FAILING."""
    if not mark.get("read") or mark.get("rollup") != rollup:
        return True
    if minutes_since(mark["read"]) < READ_EVERY_MIN:
        return False
    return bool(mark.get("running")) or (
        failing and minutes_since(at) < WATCH_HOURS * 60
    )


def _watch(
    cfg: dict,
    st: dict,
    store,
    n: int,
    pat: re.Pattern,
    bases: dict,
    reads: tuple,
    deadline: float,
) -> str | None:
    rec = st["prs"][str(n)]
    ours = rec.get("ours") or {}
    head, at, light = rec.get("head") or "", ours.get("at") or "", ours.get("verdict")
    if (
        rec.get("status") != "open"
        or not at
        or not snapshot.same_commit(ours.get("head"), head)
    ):
        return None
    mark = rec.get("ci_after") or {}
    if mark.get("head") != head or mark.get("at") != at:
        mark = {"head": head, "at": at, "seen": [], "queued": []}
    rollup = rec.get("ci_rollup")
    if light == RED:
        return _forced(cfg, st, store, n, mark, rollup)
    cover = light == GREEN and not mark.get("covered")
    if rollup != "FAILURE" and not (rollup == "SUCCESS" and cover):
        if rec.get("ci_after"):
            rec["ci_after"] = dict(mark, rollup=rollup)
        return None
    if not _due(mark, rollup, at, rollup == "FAILURE"):
        return None
    try:
        last = ci_runs.latest(ci_runs.check_runs(cfg, head))
    except gh.GhError:
        return None
    running = sum(1 for r in last.values() if ci_runs.running(r))
    mark.update(rollup=rollup, read=now(), running=running)
    rec["ci_after"] = mark
    why = _failures(cfg, st, n, mark, last, pat, bases, reads, deadline)
    if why is None:  # the check runs were not read again: tried on a later tick
        mark["read"] = ""
        return None
    if cover:
        why += _coverage(cfg, n, head, mark, last)
    if not why:
        return None
    review.queue_add(st, store, [n], again=True)
    return f"CI_AFTER_POST #{n} at {head[:10]}: {'; '.join(why)}: the review is queued again"


def _forced(cfg: dict, st: dict, store, n: int, mark: dict, rollup) -> str | None:
    """A red review whose header the CI premise held red for failing jobs alone (MARK's "forced"): queued again, once,
    when every one of them passes."""
    forced = mark.get("forced") or []
    if not forced or mark.get("released") or not _due(mark, rollup, mark["at"], True):
        return None
    try:
        last = ci_runs.latest(ci_runs.check_runs(cfg, mark["head"]))
    except gh.GhError:
        return None
    mark.update(
        rollup=rollup,
        read=now(),
        running=sum(1 for r in last.values() if ci_runs.running(r)),
    )
    st["prs"][str(n)]["ci_after"] = mark
    if not all(_passed(last.get(k)) for k in forced):
        return None
    mark["released"] = True
    review.queue_add(st, store, [n], again=True)
    shown = "; ".join(forced[:SHOWN]) + (
        f" (+{len(forced) - SHOWN} more)" if len(forced) > SHOWN else ""
    )
    return (
        f"CI_AFTER_POST #{n} at {mark['head'][:10]}: {shown} now "
        f"{'pass' if len(forced) != 1 else 'passes'}, which alone held our review {RED}: the review is queued again"
    )


def _passed(run: dict | None) -> bool:
    return bool(run) and run["status"] == "completed" and run["conclusion"] == "success"


def _failures(
    cfg: dict,
    st: dict,
    n: int,
    mark: dict,
    last: dict,
    pat: re.Pattern,
    bases: dict,
    reads: tuple,
    deadline: float,
) -> list[str] | None:
    """The reason to review PR n again for the watched CI jobs that failed after our review (MARK's head and post) and
    that the base does not fail the same ([] when there are none); None when known_infra could not read the check runs.
    """
    head, at = mark["head"], mark["at"]
    new = sorted(
        k
        for k, r in last.items()
        if pat.search(k)
        and ci_runs.failed(r)
        and (r.get("completed") or "") > at
        and k not in mark["seen"]
    )
    if not new:
        return []
    base, name = _base(cfg, st, st["prs"][str(n)], bases)
    why = known_infra.explain(
        cfg,
        st,
        n,
        head,
        new,
        base=base,
        base_name=name,
        logs=reads[0],
        runs=reads[1],
        deadline=deadline,
    )
    if why is None:
        return None
    mark["seen"] = sorted({*mark["seen"], *why})
    if len(why) < len(
        new
    ):  # the jobs explain did not reach: read again on the next tick
        mark["read"] = ""
    unknown = [k for k in new if not why.get(k)]
    if not unknown:
        return []
    mark["queued"] = sorted({*mark["queued"], *unknown})
    shown = "; ".join(unknown[:SHOWN]) + (
        f" (+{len(unknown) - SHOWN} more)" if len(unknown) > SHOWN else ""
    )
    return [
        f"{shown} failed after our review ({at}), and {name} does not fail the same (not known infrastructure)"
    ]


def _coverage(cfg: dict, n: int, head: str, mark: dict, last: dict) -> list[str]:
    """The gating coverage items at the head once the CI jobs the coverage rules read have finished, on the checks'
    facts (none without them); nothing, and not yet checked, while those jobs still run.
    """
    facts = ci_scope.read_facts(cfg, n, head)
    if facts is None:
        mark["covered"] = True
        return []
    items, seen = ci_scope.items_at(cfg, last, facts)
    if seen.get("running"):
        return []
    mark["covered"] = True
    gating = [i for i in items if i["rule"] in ci_scope.GATING]
    if not gating:
        return []
    return [
        f"the CI at the head finished after our green review and does not cover the PR ({gating[0]['what']})"
    ]


def _base(cfg: dict, st: dict, rec: dict, bases: dict) -> tuple[list[str], str]:
    """The commits the PR's failures are compared with, newest first (known_infra.BASE_COMMITS at most), and the
    base's name: develop's as the state has them (its latest SHA, then the newest first-parent commits whose CI the
    tick reads), or the base branch's newest commits read from GitHub ([] when they cannot be read).
    """
    branch, develop = rec.get("base"), config.base_branch(cfg)
    if gitops.is_develop(branch, develop):
        dev = st.get("develop") or {}
        shas = [s for s in dict.fromkeys([dev.get("sha"), *(dev.get("ci") or {})]) if s]
        return shas[: known_infra.BASE_COMMITS], develop
    if branch not in bases:
        try:
            got = gh.rest(
                f"repos/{cfg['repo']}/commits?sha={urllib.parse.quote(branch, safe='')}"
                f"&per_page={known_infra.BASE_COMMITS}",
                jq="[.[].sha]",
            )
            bases[branch] = [str(s) for s in got or [] if s]
        except gh.GhError:
            bases[branch] = []
    return bases[branch], f"the base {branch}"
