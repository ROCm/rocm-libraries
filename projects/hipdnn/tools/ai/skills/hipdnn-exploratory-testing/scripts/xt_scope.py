#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Score lanes over a commit window, rank them into tiers and apply scout adjustments.

Usage: xt_scope.py score --repo R --briefs DIR --head H --digest OUT
                         [--since S] [--lanes SPEC] [--pin PIN.md]
                         [--hazard-dir D] [--operation-support F]
       xt_scope.py adjust --digest scope/digest.md --focus scope/focus.md
       xt_scope.py merge-focus <scope dir>

`score` runs `git diff --numstat` over the window and writes `scope/digest.md`
(table `lane kind tier score commits prs`, one row per lane of the run's lane set). A lane's score
is the sum of added plus deleted lines in files that match its `paths:` globs. A file
matching several lanes counts fully for each; test, data, generated and binary files do not
count; public-surface files count three times. Tiers rank within each kind: lanes with score
0 are `none`; of the other `n` lanes the top `ceil(n/4)` are `high`, the next `ceil(n/4)`
`med`, the rest `low`; ties break by `risk:`. Without `--since` every lane is `none`.

The lane set comes from `--lanes` (write `--lanes=-A1` for an exclusion; or the `lanes:` line of `--pin`): bare ids are exactly the
lane set, `-<id>` removes a lane from the default set (every non-optional lane brief).
`adjust` prints each lane's script tier moved by the lane's `adjust:` line in `focus.md`
(one tier, clamped) as a table on stdout. Each scout writes `scope/focus-<group>.md`;
`merge-focus` joins every such file of the scope directory into `scope/focus.md` and fails
when a lane appears in two files. The digest format is parsed and written by `xt_state.py`.

Stdout is machine-readable `key: value` lines; errors are `xt_scope.py <cmd>: <msg>` on
stderr, exit 1. Importable: glob_regex, file_weight, score_lanes, assign_tiers, quota,
adjust_tier, window_start, read_numstat, read_log, lane_commits, load_briefs,
default_lane_set, merge_focus.
"""

import argparse
import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import xt_state
from xt_state import XtError

SCRIPT = "xt_scope.py"

# Files that never score: tests, test data, goldens, generated output, binaries.
EXCLUDE_GLOBS = (
    "**/test*/**",
    "**/integration-test-bundles/**",
    "**/golden*/**",
    "**/*.json",
    "**/generated/**",
    "**/_generated/**",
    "**/build/**",
    "**/__pycache__/**",
    "**/*_generated.*",
    "**/*.[oa]",
    "**/*.so",
    "**/*.so.*",
    "**/*.dll",
    "**/*.lib",
    "**/*.obj",
    "**/*.exe",
    "**/*.bin",
    "**/*.co",
    "**/*.hsaco",
    "**/*.fatbin",
    "**/*.pyc",
    "**/*.png",
    "**/*.jpg",
    "**/*.jpeg",
    "**/*.gif",
    "**/*.pdf",
    "**/*.zip",
    "**/*.gz",
    "**/*.whl",
)
# Public-surface files count three times.
SURFACE_GLOBS = (
    "**/include/**",
    "**/docs/**",
    "**/*.md",
    "projects/hipdnn/python/**",
    "projects/hipdnn/samples/**",
)
SURFACE_WEIGHT = 3
QUOTA = {"high": 3, "med": 2, "low": 1, "none": 0}
TIERS = xt_state.TIERS
OPERATION_SUPPORT = "projects/hipdnn/docs/OperationSupport.md"


@lru_cache(maxsize=None)
def glob_regex(glob):
    """Compile a repo-root glob: `**` crosses `/`, `*` and `?` do not; `[..]` is a class."""
    if glob.endswith("/"):
        glob += "**"
    out, i = [], 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        elif glob[i] == "[":
            j = glob.find("]", i + 2)
            if j < 0:
                out.append(re.escape(glob[i]))
                i += 1
            else:
                out.append(glob[i : j + 1])
                i = j + 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return re.compile("".join(out))


def _any(globs, path):
    return any(glob_regex(g).fullmatch(path) for g in globs)


def file_weight(path):
    """0 for an excluded file, 3 for a public-surface file, else 1."""
    if _any(EXCLUDE_GLOBS, path):
        return 0
    return SURFACE_WEIGHT if _any(SURFACE_GLOBS, path) else 1


def score_lanes(lanes, files):
    """`lanes` {id: [globs]}, `files` [(path, changed lines)] -> {id: weighted score}."""
    scores = dict.fromkeys(lanes, 0)
    for path, changed in files:
        w = file_weight(path)
        if not w:
            continue
        for lane, globs in lanes.items():
            if _any(globs, path):
                scores[lane] += changed * w
    return scores


def assign_tiers(lanes, scores):
    """Tiers within each kind. `lanes` {id: (kind, risk)}, `scores` {id: int} -> {id: tier}."""
    tiers = {}
    for kind in xt_state.KINDS:
        ranked = sorted(
            (lane for lane, (k, _) in lanes.items() if k == kind),
            key=lambda lane: (-scores[lane], lanes[lane][1], lane),
        )
        scored = [lane for lane in ranked if scores[lane] > 0]
        q = math.ceil(len(scored) / 4)
        for n, lane in enumerate(scored):
            tiers[lane] = "high" if n < q else "med" if n < 2 * q else "low"
        for lane in ranked:
            tiers.setdefault(lane, "none")
    return tiers


def quota(tier):
    return QUOTA[tier]


def adjust_tier(tier, adjust):
    """Move a tier one step: +1 toward `high`, -1 toward `none`; clamped."""
    i = TIERS.index(tier) - adjust
    return TIERS[min(max(i, 0), len(TIERS) - 1)]


# git


def _git(repo, *args, check=True):
    try:
        p = subprocess.run(
            ["git", "-C", str(repo), "-c", "core.quotepath=off", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as e:
        raise XtError(f"cannot run git: {e.strerror}") from e
    if check and p.returncode:
        raise XtError(f"git {args[0]} failed: {p.stderr.strip()}")
    return p


def _commit(repo, rev, what):
    if rev.startswith("-"):
        raise XtError(f"{what} {rev!r} is not a commit")
    p = _git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}", check=False)
    if p.returncode:
        raise XtError(f"unknown commit for {what}: {rev}")
    return p.stdout.strip()


def window_start(repo, since, head):
    """-> (start sha, head sha, note). A non-ancestor `since` starts at merge-base(since, head)."""
    h = _commit(repo, head, "head")
    s = _commit(repo, since, "since")
    if _git(repo, "merge-base", "--is-ancestor", s, h, check=False).returncode == 0:
        return s, h, ""
    p = _git(repo, "merge-base", s, h, check=False)
    if p.returncode or not p.stdout.strip():
        raise XtError(f"since {since} shares no history with head {head}")
    base = p.stdout.strip()
    return (
        base,
        h,
        f"since is not an ancestor of head; window starts at merge-base {base[:12]}",
    )


def read_numstat(repo, start, head):
    """`git diff --numstat` over start..head -> [(path, added + deleted)]; binary files skipped."""
    out = _git(repo, "diff", "--numstat", "--no-renames", "-z", start, head).stdout
    files = []
    for rec in filter(None, out.split("\0")):
        added, deleted, path = rec.split("\t", 2)
        if added == "-" or deleted == "-":
            continue
        files.append((path, int(added) + int(deleted)))
    return files


def read_log(repo, start, head):
    """Commits in start..head -> [(sha, subject, [paths])]."""
    out = _git(
        repo,
        "log",
        "--no-renames",
        "--diff-merges=first-parent",
        "--name-only",
        "--format=%x01%H%x02%s",
        f"{start}..{head}",
    ).stdout
    commits = []
    for block in out.split("\x01")[1:]:
        lines = block.splitlines()
        sha, _, subject = lines[0].partition("\x02")
        commits.append((sha, subject, [ln for ln in lines[1:] if ln]))
    return commits


def _pr_numbers(subject):
    nums = re.findall(r"\(#(\d+)\)\s*$", subject)
    nums += re.findall(r"^Merge pull request #(\d+)", subject)
    return nums


def lane_commits(lanes, log):
    """`lanes` {id: [globs]}, `log` read_log() -> {id: (commit count, sorted PR numbers)}.

    A commit counts for a lane when it touches a scoring file the lane's globs match.
    """
    out = {}
    for lane, globs in lanes.items():
        n, prs = 0, set()
        for _, subject, paths in log:
            if any(file_weight(p) and _any(globs, p) for p in paths):
                n += 1
                prs.update(_pr_numbers(subject))
        out[lane] = (n, sorted(prs, key=int))
    return out


# lane set


def load_briefs(briefs_dir, hazard_dir=None, operation_support=None):
    """`lanes/*.md` -> {id: frontmatter}, read through `parse_lane_brief`."""
    paths = sorted(Path(briefs_dir).glob("*.md"))
    briefs = {}
    for p in paths:
        if p.name == "common.md":
            continue
        fm = xt_state.parse_lane_brief(p, hazard_dir, operation_support).frontmatter
        if fm["id"] in briefs:
            raise XtError(f"{p}: duplicate lane id {fm['id']!r}")
        briefs[fm["id"]] = fm
    if not briefs:
        raise XtError(f"no lane briefs in {briefs_dir}")
    return briefs


def default_lane_set(briefs):
    """Every catalog lane that is not `optional`."""
    return [lane for lane, fm in briefs.items() if fm["kind"] != "optional"]


def run_lane_set(briefs, lanes_value=""):
    """The run's lane set (ids in brief order); every id must have a brief."""
    include, exclude = xt_state.parse_lanes(lanes_value)
    unknown = [lane for lane in include + exclude if lane not in briefs]
    if unknown:
        raise XtError(f"lanes: no lane brief for {', '.join(unknown)}")
    ids = xt_state.resolve_lane_set(default_lane_set(briefs), lanes_value)
    if not ids:
        raise XtError("lanes: the lane set is empty")
    return ids


def sources_from(pin, repo=None, hazard_dir=None, operation_support=None):
    """Checklist sources for `parse_lane_brief`: explicit, then the pin, then the repo copy."""
    hazard_dir = hazard_dir or pin.get("hazard-knowledge")
    if not hazard_dir and not operation_support and repo:
        default = Path(repo) / OPERATION_SUPPORT
        if default.is_file():
            operation_support = default
    return hazard_dir, operation_support


# focus
def merge_focus(paths):
    """{lane: Focus} from several `focus-<group>.md` files; a lane may appear in only one."""
    merged = {}
    for path in paths:
        for lane, f in xt_state.parse_focus(
            xt_state.read_text(path, "focus file")
        ).items():
            if lane in merged:
                raise XtError(f"lane {lane} appears in more than one focus file")
            merged[lane] = f
    return merged


# commands


def cmd_score(a):
    """Score the lane set over since..head and write the digest."""
    pin = xt_state.parse_pin(xt_state.read_text(a.pin, "PIN.md")) if a.pin else {}
    head = a.head or pin.get("head")
    if not head:
        raise XtError("no head: give --head or --pin with a head: line")
    since = a.since if a.since is not None else pin.get("since", "")
    lanes_value = a.lanes if a.lanes is not None else pin.get("lanes", "")
    hazard, opsup = sources_from(pin, a.repo, a.hazard_dir, a.operation_support)
    briefs = load_briefs(a.briefs, hazard, opsup)
    ids = run_lane_set(briefs, lanes_value)
    globs = {lane: briefs[lane]["paths"] for lane in ids}
    kinds = {
        lane: (xt_state.lane_kind(briefs[lane]["kind"]), briefs[lane]["risk"])
        for lane in ids
    }
    if since:
        start, head_sha, note = window_start(a.repo, since, head)
        scores = score_lanes(globs, read_numstat(a.repo, start, head_sha))
        tiers = assign_tiers(kinds, scores)
        counts = lane_commits(globs, read_log(a.repo, start, head_sha))
    else:
        head_sha, start, note = _commit(a.repo, head, "head"), "", ""
        scores = dict.fromkeys(ids, 0)
        tiers = dict.fromkeys(ids, "none")
        counts = {lane: (0, []) for lane in ids}
    rows = [
        {
            "lane": lane,
            "kind": kinds[lane][0],
            "tier": tiers[lane],
            "score": scores[lane],
            "commits": counts[lane][0],
            "prs": ",".join(f"#{n}" for n in counts[lane][1]),
        }
        for lane in ids
    ]
    xt_state.atomic_write(a.digest, xt_state.write_digest(rows, head_sha, start, note))
    print(f"head: {head_sha}")
    print(f"window-start: {start}")
    print(f"window-note: {note}")
    print(f"digest: {a.digest}")
    for r in rows:
        print(f"lane: {r['lane']} {r['kind']} {r['tier']} {r['score']}")


def adjusted_tiers(rows, focus):
    """-> {lane: (script tier, adjust, final tier, reason)} for digest `rows`."""
    unknown = [lane for lane in focus if lane not in {r["lane"] for r in rows}]
    if unknown:
        raise XtError(
            f"focus.md names lanes outside the lane set: {', '.join(unknown)}"
        )
    out = {}
    for r in rows:
        f = focus.get(r["lane"])
        adj = f.adjust if f else 0
        out[r["lane"]] = (
            r["tier"],
            adj,
            adjust_tier(r["tier"], adj),
            f.reason if f else "",
        )
    return out


def cmd_adjust(a):
    """Print each lane's tier after the `focus.md` adjustment."""
    rows = xt_state.parse_digest(xt_state.read_text(a.digest, "digest.md"))
    focus = xt_state.parse_focus(xt_state.read_text(a.focus, "focus.md"))
    for lane, (script, adj, final, reason) in adjusted_tiers(rows, focus).items():
        print(f"{lane}\t{script}\t{adj:+d}\t{final}\t{reason or '-'}")


def cmd_merge_focus(a):
    """Merge `scope/focus-<group>.md` files into `scope/focus.md`."""
    scope = Path(a.scope_dir)
    paths = sorted(scope.glob("focus-*.md"))
    if not paths:
        raise XtError(f"no focus-<group>.md file in {scope}")
    merged = merge_focus(paths)
    xt_state.atomic_write(scope / "focus.md", xt_state.write_focus(merged))
    print(f"merged: {len(paths)} files, {len(merged)} lanes")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help=cmd_score.__doc__)
    s.add_argument("--repo", required=True)
    s.add_argument("--briefs", required=True, help="directory of lane briefs")
    s.add_argument("--head")
    s.add_argument("--since")
    s.add_argument("--lanes")
    s.add_argument("--pin")
    s.add_argument("--hazard-dir")
    s.add_argument("--operation-support")
    s.add_argument("--digest", required=True)
    s.set_defaults(fn=cmd_score)
    s = sub.add_parser("adjust", help=cmd_adjust.__doc__)
    s.add_argument("--digest", required=True)
    s.add_argument("--focus", required=True)
    s.set_defaults(fn=cmd_adjust)
    s = sub.add_parser("merge-focus", help=cmd_merge_focus.__doc__)
    s.add_argument("scope_dir")
    s.set_defaults(fn=cmd_merge_focus)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
