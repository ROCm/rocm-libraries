# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Known CI infrastructure failures: for a merge-only follow-up (review.advance, `classify`), for the post gate's CI
premise (premises.ci_premise) and for the tick's read of CI that finished after our post (ci_watch), `explain`.

A merge-only head whose only flag is CI failing at the head and not at our reviewed head is recorded as covered, like
a clean merge-only head, when every one of those failing jobs is known infrastructure (`classify`):
- its log holds a known signature (`signatures`, below) whose job scope takes the job and that has not ended for this
  head; or
- its first error line is also the first error line of the same job (by name) failing at develop's latest SHA (the
  base's newest commit with a completed run of the job, for `explain` given the PR's base); or
- of the same job failing at the heads of at least OTHER_PRS other open PRs, its run completed today (UTC).
A failing job that is none of these is a failure the base does not have.

The signatures are data: config `ci_infra_signatures` (a repository's own, from its repository defaults), then the
state's `site.ci_infra_signatures` (the configuration's `ci_infra_site_signatures`: the failures this site's own
infrastructure causes, learned on this site), whose entry with the same pattern replaces the repository's. An entry is
a plain substring, or an object:
- `pattern`: the text the job's log holds (a plain substring; a regular expression when `regex` is true);
- `jobs`: a regular expression the job's name must match (searched, case-insensitive); blank: any job;
- `unless`: a regular expression that, when the log also holds it, leaves the job unknown (the PR's own failures
  beside the infrastructure's);
- `ends_at`: a develop commit that ends the signature: a head that contains it (the commit is an ancestor of the
  head, so the head's merge base with develop has it) is past the fix, and the signature no longer counts there. An
  ancestry that cannot be read counts as ended (the job goes to verification);
- `note`: what it is, for people.
An entry with a bad regular expression is left out.

A job's first error line is its log's first `##[error]` line, or else its first line that reads as a failure
(ci_runs.LOG_HITS), with the timestamp cut; the runner's closing "Process completed with exit code N" says nothing
about the cause and is skipped. Any read that fails (a check-run list, a log) leaves the job unknown, so the head goes
to verification as before. GETs only.
"""

from __future__ import annotations

import datetime as dt
import re
import time

from . import ci_runs, gh, job_logs

OTHER_PRS = 2  # other open PRs failing the same job the same way today
BASE_COMMITS = (
    6  # the base branch's newest commits `explain`'s callers compare a failing job with
)
OTHER_PRS_READ = (
    25  # at most this many other open PRs' check runs are read, newest heads first
)
ERROR = re.compile(r"##\[error\]")
GENERIC = re.compile(r"Process completed with exit code \d+")
JOB = re.compile(r"/job/(\d+)")


def _entry(raw) -> dict | None:
    """One signature, normalized: {pattern, regex, jobs, unless, ends_at, note, rx, jobs_rx, unless_rx}; None when
    it has no pattern or a regular expression does not compile."""
    if isinstance(raw, str):
        raw = {"pattern": raw}
    if not isinstance(raw, dict) or not str(raw.get("pattern") or "").strip():
        return None
    e = {
        "pattern": str(raw["pattern"]),
        "regex": bool(raw.get("regex")),
        "jobs": str(raw.get("jobs") or ""),
        "unless": str(raw.get("unless") or ""),
        "ends_at": str(raw.get("ends_at") or "").strip(),
        "note": str(raw.get("note") or ""),
    }
    try:
        e["rx"] = re.compile(e["pattern"] if e["regex"] else re.escape(e["pattern"]))
        e["jobs_rx"] = re.compile(e["jobs"], re.I) if e["jobs"] else None
        e["unless_rx"] = re.compile(e["unless"]) if e["unless"] else None
    except re.error:
        return None
    return e


def signatures(cfg: dict) -> list[dict]:
    """The known signatures: config `ci_infra_signatures`, then the state's `site.ci_infra_signatures` (the
    configuration's `ci_infra_site_signatures`); a site entry replaces the entry with the same pattern.
    """
    out: dict[str, dict] = {}
    for raw in [
        *(cfg.get("ci_infra_signatures") or []),
        *(cfg.get("ci_infra_site_signatures") or []),
    ]:
        e = _entry(raw)
        if e:
            out[e["pattern"]] = e
    return list(out.values())


def match(sigs: list[dict], name: str, text: str, ended=None) -> dict | None:
    """The first signature that marks job `name`'s failure (its log `text`) as known infrastructure: its pattern in the
    log, its job scope taking the name, no `unless` text in the log, and not ended (`ended(sha)`: whether the head
    contains that develop commit; without it no signature has ended)."""
    for e in sigs:
        if not e["rx"].search(text):
            continue
        if e["jobs_rx"] and not e["jobs_rx"].search(name):
            continue
        if e["unless_rx"] and e["unless_rx"].search(text):
            continue
        if e["ends_at"] and ended is not None and ended(e["ends_at"]):
            continue
        return e
    return None


class Ancestry:
    """Whether a head contains a develop commit (a signature's `ends_at`), read once per pair through GitHub's compare
    (GET): "ahead" or "identical" means the commit is the head's ancestor. A read that fails counts as contained, so
    an ended signature never hides a failure."""

    def __init__(self, cfg: dict, head: str):
        self.cfg, self.head, self.seen = cfg, head, {}

    def __call__(self, sha: str) -> bool:
        if sha not in self.seen:
            try:
                status = gh.rest(
                    f"repos/{self.cfg['repo']}/compare/{sha}...{self.head}",
                    jq=".status",
                )
                self.seen[sha] = status in ("ahead", "identical")
            except gh.GhError:
                self.seen[sha] = True
        return self.seen[sha]


def first_error(text: str) -> str:
    """The log's first error line, timestamp and `##[error]` cut, white space collapsed; "" when it has none."""
    lines = [ci_runs.LOG_TIMESTAMP.sub("", ln).rstrip("\r") for ln in text.split("\n")]
    for pick in (
        lambda ln: ERROR.search(ln),
        lambda ln: ci_runs.LOG_HITS.search(ln) and "error: 0" not in ln,
    ):
        for ln in lines:
            if pick(ln) and not GENERIC.search(ln):
                return re.sub(r"\s+", " ", ERROR.sub("", ln)).strip()[:200]
    return ""


def job_id(run: dict) -> int | None:
    m = JOB.search(run.get("url") or "")
    return int(m.group(1)) if m else None


class JobLogs:
    """CI job logs, read through rkmon_lib/job_logs.py. A log's whole text is not held; its first error line is, per
    job, so the calls that share one reader (one explain, or every explain of a tick's CI-after-post step) read each
    job's log once.
    """

    def __init__(self, cfg: dict):
        self.cfg, self.firsts = cfg, {}

    def text(self, run: dict) -> str | None:
        """The log of RUN's job (job_logs.read); None when it is not read."""
        job = job_id(run)
        if job is None:
            return None
        try:
            text = job_logs.read(self.cfg, job, job_logs.finished(run))
        except gh.GhError:
            self.firsts[job] = None
            return None
        self.firsts[job] = first_error(text)
        return text

    def first(self, run: dict) -> str | None:
        """first_error of the log of RUN's job, read once; None when it is not read."""
        job = job_id(run)
        if job is None:
            return None
        if job not in self.firsts:
            self.text(run)
        return self.firsts[job]


def _failing(cfg: dict, sha: str) -> dict[str, dict]:
    return {
        name: r
        for name, r in ci_runs.latest(ci_runs.check_runs(cfg, sha)).items()
        if ci_runs.failed(r)
    }


def classify(
    cfg: dict, st: dict, n: int, head: str, names: list[str], today: str | None = None
) -> dict | None:
    """{job name: why it is known infrastructure} when every one of `names` (jobs failing at PR n's `head`) is; None
    when one is not, or cannot be told."""
    got = explain(cfg, st, n, head, names, today, first_unknown=True)
    if got is None or len(got) < len(set(names)) or not all(got.values()):
        return None
    return got


def explain(
    cfg: dict,
    st: dict,
    n: int,
    head: str,
    names: list[str],
    today: str | None = None,
    base: list[str] | None = None,
    base_name: str = "",
    first_unknown: bool = False,
    logs: JobLogs | None = None,
    runs: dict[str, dict[str, dict]] | None = None,
    deadline: float | None = None,
) -> dict[str, str] | None:
    """{job name: why it is known infrastructure, "" when it is not} for each of `names` (jobs failing at PR n's
    `head`): a known signature in its log; the same first error line in the base's latest completed run of the job
    (`base`: the base branch's commits, newest first, the newest with a completed run of the job deciding, named
    `base_name`; by default develop's latest SHA, st["develop"]["sha"], named as config.base_branch names it); or the
    same first error at the heads of at least OTHER_PRS other open PRs, completed today (UTC). A job whose log is not
    read, or that has no first error line, is not known. None when the check runs at the head are not read.
    `first_unknown`: stop at the first job that is not known (the jobs after it are left out). `logs` and `runs` (each
    commit's latest attempts): readers shared with other calls, so each log and commit is read once across them.
    `deadline` (a time.monotonic() value): no job after the first is started past it; the jobs not started are left
    out."""
    today = today or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    logs = logs if logs is not None else JobLogs(cfg)
    try:
        at_head = _failing(cfg, head)
    except gh.GhError:
        return None
    if base is None:
        dev = (st.get("develop") or {}).get("sha")
        base = [dev] if dev else []
    if not base_name:
        from . import config  # a call-time import: the configuration's module is large

        base_name = config.base_branch(cfg)
    sigs, ended = signatures(cfg), Ancestry(cfg, head)
    runs = runs if runs is not None else {}
    others: list[tuple[int, str]] | None = None
    out: dict[str, str] = {}
    for i, name in enumerate(names):
        if i and deadline is not None and time.monotonic() > deadline:
            break
        run = at_head.get(name)
        text = logs.text(run) if run else None
        why = ""
        if text is not None:
            sig = match(sigs, name, text, ended)
            first = "" if sig else first_error(text)
            if sig:
                why = f"signature `{sig['pattern']}`"
            elif first:
                why = _same_at_base(cfg, logs, runs, base, base_name, name, first)
                if not why:
                    if others is None:
                        others = _other_heads(st, n)
                    why = _same_on_others(cfg, logs, runs, others, name, first, today)
        out[name] = why
        if not why and first_unknown:
            break
    return out


def _latest(cfg: dict, runs: dict, sha: str) -> dict[str, dict]:
    """The latest attempts at `sha`, read once into `runs`; {} when they are not read."""
    if sha not in runs:
        try:
            runs[sha] = ci_runs.latest(ci_runs.check_runs(cfg, sha))
        except gh.GhError:
            runs[sha] = {}
    return runs[sha]


def _same_at_base(
    cfg: dict,
    logs: JobLogs,
    runs: dict,
    base: list[str],
    base_name: str,
    name: str,
    first: str,
) -> str:
    """Why job `name` is known by the base (its newest completed run of the job failing with the same first error
    line), or ""."""
    for sha in base:
        r = _latest(cfg, runs, sha).get(name)
        if not r or ci_runs.running(r):
            continue
        if ci_runs.failed(r) and logs.first(r) == first:
            return f"{base_name} {sha[:10]} fails the same: `{first}`"
        return ""
    return ""


def _same_on_others(
    cfg: dict,
    logs: JobLogs,
    runs: dict,
    others: list[tuple[int, str]],
    name: str,
    first: str,
    today: str,
) -> str:
    """Why job `name` is known by other open PRs (OTHER_PRS of them failing it today with the same first error line),
    or ""."""
    same = []
    for k, sha in others:
        r = _latest(cfg, runs, sha).get(name)
        if (
            r
            and ci_runs.failed(r)
            and (r.get("completed") or "")[:10] == today
            and logs.first(r) == first
        ):
            same.append(k)
            if len(same) >= OTHER_PRS:
                return (
                    f"the same on {', '.join(f'#{k}' for k in same)} today: `{first}`"
                )
    return ""


def _other_heads(st: dict, n: int) -> list[tuple[int, str]]:
    """Other open PRs' heads, the most recently pushed first, at most OTHER_PRS_READ."""
    recs = [
        r
        for k, r in st.get("prs", {}).items()
        if int(k) != n and r.get("status") == "open" and r.get("head")
    ]
    recs.sort(key=lambda r: r.get("head_seen_at") or "", reverse=True)
    return [(int(r["n"]), r["head"]) for r in recs[:OTHER_PRS_READ]]


def line(n: int, head: str, known: dict) -> str:
    """The tick line: the PR, each job and why it is known infrastructure."""
    return (
        f"CI_INFRA #{n} at {head[:10]}: merge-only, and its only flag is known CI infrastructure: "
        + "; ".join(f"{name} ({why})" for name, why in known.items())
    )
