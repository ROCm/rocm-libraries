#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Manage exploratory-testing run state, lane scoring, wave allocation, resume, and draft disposal."""

import argparse
import contextlib
import datetime
import fcntl
import functools
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

SCRIPT = "xt_run.py"
SCHEMA_VERSION = 2
TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")

VALID_PHASES = (
    "host-check",
    "pin",
    "awaiting-envelope",
    "install",
    "prepare",
    "smoke",
    "scope",
    "regress",
    "testing",
    "gating",
    "triage",
    "critical-review",
    "awaiting-user",
    "closed",
)
LANE_STATES = ("idle", "testing", "overrun", "done")
KINDS = ("black-box", "white-box")
TIERS = ("high", "med", "low", "none")
TIER_RANK = {t: i for i, t in enumerate(TIERS)}
FOCUS_WEIGHT = {"high": 2, "med": 1, "low": 0, "none": 0}
BRIEF_KINDS = (
    "black-box-api",
    "black-box-ops",
    "white-box",
    "white-box-fuzz",
    "optional",
)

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
UNMATCHED_IGNORE_DIRS = frozenset(
    {"test_sdk", "tools", "cmake", "scripts", "dockerfiles", "integration-tests"}
)
DIGEST_COLS = ("lane", "kind", "tier", "score", "commits", "prs")


class XtError(ValueError):
    """Invalid argument, malformed file, or unsatisfied precondition."""


@contextlib.contextmanager
def file_lock(lock_path):
    """Acquire an exclusive advisory lock on `lock_path`."""
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_write(path, text):
    """Write UTF-8 `text` to `path` via a temp file in the same directory and `os.replace`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def read_json(path, what="JSON file"):
    """Read and validate a JSON object file."""
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise XtError(f"cannot read {what} {p}: {exc.strerror}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise XtError(f"malformed {what} {p}: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise XtError(f"malformed {what} {p}: expected JSON object")
    return data


def write_json(path, data):
    """Serialize `data` as deterministic UTF-8 JSON and write atomically."""
    atomic_write(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def run_paths(run_dir):
    rd = Path(run_dir)
    return rd, rd / "run.json", rd / ".lock-run"


def parse_time(value):
    try:
        return datetime.datetime.strptime(value, TIME_FMT).replace(
            tzinfo=datetime.timezone.utc
        )
    except ValueError as exc:
        raise XtError(
            f"bad UTC time {value!r} (expected YYYY-MM-DDTHH:MM:SSZ)"
        ) from exc


def parse_duration(value):
    """Parse duration string such as `6 h`, `60 min`, `15m`, `90s` into a timedelta."""
    m = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*(h|hr|hours?|m|min|mins|minutes?|s|sec|seconds?)\s*",
        value,
    )
    if not m:
        raise XtError(f"bad duration {value!r}")
    n, unit = float(m.group(1)), m.group(2)[0]
    key = "hours" if unit == "h" else "minutes" if unit == "m" else "seconds"
    return datetime.timedelta(**{key: n})


def parse_runner_spec(value):
    """Parse `<name> <executable> [fixed args...]` into `(name, argv)`."""
    try:
        parts = shlex.split(value)
    except ValueError as exc:
        raise XtError(f"bad --runner {value!r}: {exc}") from exc
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise XtError(
            f"bad --runner {value!r}: expected '<name> <executable> [args...]'"
        )
    return parts[0], parts[1:]


def parse_lanes_spec(values):
    """Flatten comma-separated / repeatable `--lanes` arguments into non-empty tokens."""
    tokens = []
    for v in values or ():
        for part in v.split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)
    return tokens


def resolve_lanes(briefs, lanes_spec):
    """Resolve `lanes_spec` against loaded briefs, preserving brief order."""
    include = [t for t in lanes_spec if not t.startswith("-")]
    exclude = [t[1:] for t in lanes_spec if t.startswith("-")]
    unknown = [lid for lid in include + exclude if lid not in briefs]
    if unknown:
        raise XtError(f"lanes: no lane brief for {', '.join(unknown)}")
    default_lanes = [lid for lid, fm in briefs.items() if fm["kind"] != "optional"]
    base = include if include else default_lanes
    ids = [lid for lid in base if lid not in exclude]
    if not ids:
        raise XtError("lanes: the lane set is empty")
    return ids


def lane_kind(brief_kind):
    """Map lane brief kind to bucket kind (`black-box` or `white-box`)."""
    if brief_kind.startswith("black-box-"):
        return "black-box"
    if brief_kind in ("white-box", "white-box-fuzz", "optional"):
        return "white-box"
    raise XtError(f"unknown lane kind {brief_kind!r}")


# Git helpers


def _git(repo, *args, check=True):
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "-c", "core.quotepath=off", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise XtError(f"cannot run git: {exc.strerror}") from exc
    if check and proc.returncode:
        raise XtError(f"git {args[0]} failed: {proc.stderr.strip()}")
    return proc


def _commit(repo, rev, what):
    if rev.startswith("-"):
        raise XtError(f"{what} {rev!r} is not a commit")
    proc = _git(
        repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}", check=False
    )
    if proc.returncode:
        raise XtError(f"unknown commit for {what}: {rev}")
    return proc.stdout.strip().lower()


def compute_window_start(repo, since, head):
    """Return `(window_start_sha, head_sha, window_note)` using merge-base when diverged."""
    h = _commit(repo, head, "head")
    s = _commit(repo, since, "since")
    if _git(repo, "merge-base", "--is-ancestor", s, h, check=False).returncode == 0:
        return s, s, h, ""
    proc = _git(repo, "merge-base", s, h, check=False)
    if proc.returncode or not proc.stdout.strip():
        raise XtError(f"since {since} shares no history with head {head}")
    base = proc.stdout.strip().lower()
    return (
        s,
        base,
        h,
        f"since is not an ancestor of head; window starts at merge-base {base[:12]}",
    )


def read_numstat(repo, start, head):
    """Return `[(path, added + deleted)]` over `start..head`; binary files skipped."""
    out = _git(repo, "diff", "--numstat", "--no-renames", "-z", start, head).stdout
    files = []
    for rec in filter(None, out.split("\0")):
        added, deleted, path = rec.split("\t", 2)
        if added == "-" or deleted == "-":
            continue
        files.append((path, int(added) + int(deleted)))
    return files


def read_log(repo, start, head):
    """Return `[(sha, subject, [paths])]` for first-parent commits in `start..head`."""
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


# Glob and scoring helpers


@functools.lru_cache(maxsize=None)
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


def _any_glob(globs, path):
    return any(glob_regex(g).fullmatch(path) for g in globs)


def file_weight(path):
    """Return 0 for an excluded file, 3 for a public-surface file, else 1."""
    if _any_glob(EXCLUDE_GLOBS, path):
        return 0
    return SURFACE_WEIGHT if _any_glob(SURFACE_GLOBS, path) else 1


def score_lanes(lanes_globs, files):
    """Compute weighted line-change score per lane."""
    scores = dict.fromkeys(lanes_globs, 0)
    for path, changed in files:
        w = file_weight(path)
        if not w:
            continue
        for lid, globs in lanes_globs.items():
            if _any_glob(globs, path):
                scores[lid] += changed * w
    return scores


def assign_tiers(lanes_meta, scores):
    """Assign quartile tiers (`high`, `med`, `low`, `none`) independently per bucket kind."""
    tiers = {}
    for kind in KINDS:
        ranked = sorted(
            (lid for lid, (k, _) in lanes_meta.items() if k == kind),
            key=lambda lid: (-scores[lid], lanes_meta[lid][1], lid),
        )
        scored = [lid for lid in ranked if scores[lid] > 0]
        q = math.ceil(len(scored) / 4)
        for idx, lid in enumerate(scored):
            tiers[lid] = "high" if idx < q else "med" if idx < 2 * q else "low"
        for lid in ranked:
            tiers.setdefault(lid, "none")
    return tiers


def lane_commits(lanes_globs, log):
    """Return `{lane: (commit_count, sorted_pr_numbers)}`."""
    out = {}
    for lid, globs in lanes_globs.items():
        count, prs = 0, set()
        for _, subject, paths in log:
            if any(file_weight(p) and _any_glob(globs, p) for p in paths):
                count += 1
                prs.update(_pr_numbers(subject))
        out[lid] = (count, sorted(prs, key=int))
    return out


def find_unmatched_files(all_briefs, numstat):
    """Return sorted non-excluded component files under hipDNN/providers matching 0 lane briefs."""
    all_globs = [fm["paths"] for fm in all_briefs.values()]
    unmatched = []
    for path, _ in numstat:
        parts = path.split("/")
        if len(parts) >= 4 and parts[0] == "projects" and parts[1] == "hipdnn":
            subdir = parts[2]
        elif len(parts) >= 3 and parts[0] == "dnn-providers":
            subdir = parts[1]
        else:
            continue
        if subdir.startswith(".") or subdir in UNMATCHED_IGNORE_DIRS:
            continue
        if file_weight(path) == 0:
            continue
        if not any(_any_glob(globs, path) for globs in all_globs):
            unmatched.append(path)
    return sorted(set(unmatched))


# Frontmatter parsing (id, kind, risk, paths only)


def _split_inline_list(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += 1 if ch in "{[" else -1 if ch in "}]" else 0
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return [p.strip().strip("'\"") for p in parts + [cur] if p.strip()]


def parse_brief_frontmatter(path):
    """Parse YAML frontmatter from a lane brief for `id`, `kind`, `risk`, and `paths`."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise XtError(f"cannot read lane brief {p}: {exc.strerror}") from exc
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise XtError(f"{p}: missing YAML frontmatter")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise XtError(f"{p}: unterminated YAML frontmatter") from None
    fm, key = {}, None
    for ln in lines[1:end]:
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = re.fullmatch(r"\s*-\s+(.*?)\s*", ln)
        if m and key is not None and isinstance(fm[key], list):
            fm[key].append(m.group(1).strip("'\""))
            continue
        m = re.fullmatch(r"([A-Za-z][\w-]*):\s*(.*?)\s*", ln)
        if not m:
            raise XtError(f"{p}: bad frontmatter line {ln!r}")
        key, val = m.group(1), m.group(2)
        if val == "":
            fm[key] = []
        elif val.startswith("[") and val.endswith("]"):
            fm[key] = _split_inline_list(val[1:-1])
        else:
            fm[key] = val.strip("'\"")
    for req in ("id", "kind", "risk", "paths"):
        if req not in fm or fm[req] in ("", []):
            raise XtError(f"{p}: frontmatter lacks `{req}`")
    if fm["kind"] not in BRIEF_KINDS:
        raise XtError(f"{p}: kind {fm['kind']!r} not in {BRIEF_KINDS}")
    try:
        fm["risk"] = int(fm["risk"])
    except ValueError as exc:
        raise XtError(f"{p}: risk {fm['risk']!r} is not an integer") from exc
    if not isinstance(fm["paths"], list):
        fm["paths"] = [fm["paths"]]
    return fm


def load_briefs(briefs_dir):
    """Load all `*.md` lane briefs (excluding `common.md`) from `briefs_dir`."""
    bd = Path(briefs_dir)
    if not bd.is_dir():
        raise XtError(f"briefs directory does not exist: {bd}")
    briefs = {}
    for p in sorted(bd.glob("*.md")):
        if p.name == "common.md":
            continue
        fm = parse_brief_frontmatter(p)
        lid = fm["id"]
        if lid in briefs:
            raise XtError(f"{p}: duplicate lane id {lid!r}")
        briefs[lid] = fm
    if not briefs:
        raise XtError(f"no lane briefs found in {bd}")
    return briefs


def render_digest(rows, head, start, note, unmatched):
    """Format `scope/digest.md` markdown."""
    lines = [f"head: {head}"]
    if start:
        lines.append(f"window-start: {start}")
    if note:
        lines.append(f"window-note: {note}")
    lines.append("")
    lines.append("| " + " | ".join(DIGEST_COLS) + " |")
    lines.append("|" + "---|" * len(DIGEST_COLS))
    for r in rows:
        cells = [str(r[c]) if str(r[c]) else "-" for c in DIGEST_COLS]
        lines.append("| " + " | ".join(cells) + " |")
    if unmatched:
        lines.append("")
        for path in unmatched:
            lines.append(f"unmatched: {path}")
    return "\n".join(lines) + "\n"


# Subcommands


def cmd_init(a):
    rd, rj, lock = run_paths(a.run_dir)
    if a.update and not rj.exists():
        raise XtError(f"run.json does not exist in {rd}; omit --update to initialize")
    if not a.update and a.smoke_engines:
        raise XtError("--smoke-engines requires --update")
    if not a.update and a.runner_timeout:
        raise XtError("--runner-timeout requires --update")
    rd.mkdir(parents=True, exist_ok=True)
    with file_lock(lock):
        if a.update:
            if not rj.exists():
                raise XtError(
                    f"run.json does not exist in {rd}; omit --update to initialize"
                )
            immutable = []
            for flag, val in (
                ("--run", a.run),
                ("--head", a.head),
                ("--since", a.since),
                ("--evidence", a.evidence),
                ("--scratch", a.scratch),
                ("--cores", a.cores),
                ("--wave-time", a.wave_time),
                ("--grace", a.grace),
                ("--lanes", a.lanes),
                ("--repo", a.repo),
                ("--known", a.known),
                ("--hazard-knowledge", a.hazard_knowledge),
                ("--contract-knowledge", a.contract_knowledge),
                ("--terms", a.terms),
            ):
                if val is not None:
                    immutable.append(flag)
            if immutable:
                raise XtError(
                    f"cannot modify immutable flag(s) with --update: {', '.join(immutable)}"
                )
            data = read_json(rj, "run.json")
            data.setdefault("smoke_engines", {})
            data.setdefault("runner_timeouts", {})
            data.setdefault("repo", "")
            if a.install is not None:
                data["install"] = a.install
            if a.install_flags is not None:
                data["install_flags"] = a.install_flags
            if a.therock_revision is not None:
                data["therock_revision"] = a.therock_revision
            if a.runner:
                runners = dict(data.get("runners", {}))
                for spec in a.runner:
                    name, argv = parse_runner_spec(spec)
                    runners[name] = argv
                data["runners"] = runners
            if data.get("install") == "none" and not data.get("runners"):
                raise XtError("--install none requires at least one --runner")
            if a.smoke_engines:
                smoke_engines = dict(data.get("smoke_engines", {}))
                runners_map = data.get("runners", {})
                for spec in a.smoke_engines:
                    runner, sep, csv = spec.partition("=")
                    if not sep or not runner.strip():
                        raise XtError(
                            f"bad --smoke-engines {spec!r}: expected '<runner>=<csv>'"
                        )
                    if runner not in runners_map:
                        raise XtError(f"--smoke-engines unknown runner {runner!r}")
                    engines = sorted(
                        {part.strip() for part in csv.split(",") if part.strip()}
                    )
                    if not engines:
                        raise XtError(
                            f"bad --smoke-engines {spec!r}: empty engine list"
                        )
                    smoke_engines[runner] = engines
                data["smoke_engines"] = smoke_engines
            if a.runner_timeout:
                runner_timeouts = dict(data.get("runner_timeouts", {}))
                runners_map = data.get("runners", {})
                for spec in a.runner_timeout:
                    runner, sep, val_str = spec.partition("=")
                    runner = runner.strip()
                    val_str = val_str.strip()
                    if not sep or not runner:
                        raise XtError(
                            f"bad --runner-timeout {spec!r}: expected '<runner>=<seconds>'"
                        )
                    if runner not in runners_map:
                        raise XtError(f"--runner-timeout unknown runner {runner!r}")
                    try:
                        secs = int(val_str)
                    except ValueError as exc:
                        raise XtError(
                            f"bad --runner-timeout {spec!r}: expected positive integer seconds"
                        ) from exc
                    if secs <= 0:
                        raise XtError(
                            f"bad --runner-timeout {spec!r}: timeout must be > 0"
                        )
                    runner_timeouts[runner] = secs
                data["runner_timeouts"] = runner_timeouts
            if a.black_box is not None:
                if a.black_box < 0:
                    raise XtError("--black-box must be >= 0")
                data["black_box"] = a.black_box
            if a.white_box is not None:
                if a.white_box < 0:
                    raise XtError("--white-box must be >= 0")
                data["white_box"] = a.white_box
            if a.agents is not None:
                if a.agents < 1:
                    raise XtError("--agents must be >= 1")
                data["agents"] = a.agents
            if a.cycle_time is not None:
                parse_duration(a.cycle_time)
                data["cycle_time"] = a.cycle_time
            write_json(rj, data)
            print(f"updated: {data['run']}")
            return

        if rj.exists():
            raise XtError(f"run.json already exists in {rd}")
        missing = [
            flag
            for flag, val in (
                ("--run", a.run),
                ("--head", a.head),
                ("--evidence", a.evidence),
                ("--scratch", a.scratch),
            )
            if not val
        ]
        if missing:
            raise XtError(f"init requires {', '.join(missing)}")

        if a.repo:
            head_sha = _commit(a.repo, a.head, "head")
        elif SHA40_RE.fullmatch(a.head):
            head_sha = a.head.lower()
        else:
            raise XtError(
                f"head must be a 40-char hex SHA (or pass --repo): {a.head!r}"
            )

        if a.since is not None:
            if not a.repo:
                raise XtError("--since requires --repo")
            since_sha, win_start, head_sha, win_note = compute_window_start(
                a.repo, a.since, head_sha
            )
        else:
            since_sha, win_start, win_note = None, None, ""

        runners = {}
        for spec in a.runner or ():
            name, argv = parse_runner_spec(spec)
            runners[name] = argv
        if a.install == "none" and not runners:
            raise XtError("--install none requires at least one --runner")

        bb = 3 if a.black_box is None else a.black_box
        wb = 3 if a.white_box is None else a.white_box
        agents = 7 if a.agents is None else a.agents
        cores = 56 if a.cores is None else a.cores
        if bb < 0 or wb < 0:
            raise XtError("--black-box and --white-box must be >= 0")
        if agents < 1 or cores < 1:
            raise XtError("--agents and --cores must be >= 1")

        cycle_time = a.cycle_time if a.cycle_time is not None else "6 h"
        wave_time = a.wave_time if a.wave_time is not None else "60 min"
        grace = a.grace if a.grace is not None else "15 min"
        parse_duration(cycle_time)
        parse_duration(wave_time)
        parse_duration(grace)

        data = {
            "schema_version": SCHEMA_VERSION,
            "run": a.run,
            "head": head_sha,
            "since": since_sha,
            "window_start": win_start,
            "window_note": win_note,
            "black_box": bb,
            "white_box": wb,
            "agents": agents,
            "cores": cores,
            "cycle_time": cycle_time,
            "wave_time": wave_time,
            "grace": grace,
            "lanes_spec": parse_lanes_spec(a.lanes),
            "install": a.install if a.install is not None else "",
            "repo": a.repo if a.repo is not None else "",
            "install_flags": a.install_flags if a.install_flags is not None else "",
            "therock_revision": (
                a.therock_revision if a.therock_revision is not None else ""
            ),
            "runners": runners,
            "smoke_engines": {},
            "runner_timeouts": {},
            "describe": {},
            "known": list(a.known or ()),
            "hazard_knowledge": a.hazard_knowledge,
            "contract_knowledge": list(a.contract_knowledge or ()),
            "evidence": a.evidence,
            "scratch": a.scratch,
            "terms": a.terms,
            "status": {"cycle": 0, "phase": "pin", "wave": 0},
            "draft_errors": {},
            "lanes": {},
        }
        write_json(rj, data)
        print(f"run: {data['run']}")


def cmd_set_status(a):
    if a.phase not in VALID_PHASES:
        raise XtError(f"invalid phase {a.phase!r}")
    if a.cycle is not None and a.cycle < 0:
        raise XtError("--cycle must be >= 0")
    if a.wave is not None and a.wave < 0:
        raise XtError("--wave must be >= 0")
    _, rj, lock = run_paths(a.run_dir)
    with file_lock(lock):
        data = read_json(rj, "run.json")
        st = data["status"]
        st["phase"] = a.phase
        if a.cycle is not None:
            st["cycle"] = a.cycle
        if a.wave is not None:
            st["wave"] = a.wave
        write_json(rj, data)
    wave_suffix = f" wave {st['wave']}" if st["wave"] else ""
    print(f"status: cycle {st['cycle']} {st['phase']}{wave_suffix}")


def _new_lane(kind, risk, score=0, tier="none"):
    return {
        "kind": kind,
        "risk": risk,
        "score": score,
        "tier": tier,
        "tier_reason": "",
        "waves_worked": 0,
        "last_wave": 0,
        "state": "idle",
        "agent": "",
        "deadline": "",
    }


def cmd_score(a):
    rd, rj, lock = run_paths(a.run_dir)
    digest_path = Path(a.digest) if a.digest else rd / "scope" / "digest.md"
    with file_lock(lock):
        data = read_json(rj, "run.json")
        existing_lanes = data.get("lanes", {})
        worked = [
            lid
            for lid, info in existing_lanes.items()
            if info.get("waves_worked", 0) > 0
        ]
        if worked and not a.force:
            raise XtError(
                f"lanes already worked ({', '.join(worked)}); pass --force to rescore"
            )
        briefs = load_briefs(a.briefs)
        ids = resolve_lanes(briefs, data.get("lanes_spec", []))
        globs = {lid: briefs[lid]["paths"] for lid in ids}
        kinds = {
            lid: (lane_kind(briefs[lid]["kind"]), briefs[lid]["risk"]) for lid in ids
        }
        head = data["head"]
        start = data.get("window_start") or ""
        note = data.get("window_note") or ""
        if start:
            numstat = read_numstat(a.repo, start, head)
            scores = score_lanes(globs, numstat)
            tiers = assign_tiers(kinds, scores)
            counts = lane_commits(globs, read_log(a.repo, start, head))
            unmatched = find_unmatched_files(briefs, numstat)
        else:
            _commit(a.repo, head, "head")
            scores = dict.fromkeys(ids, 0)
            tiers = dict.fromkeys(ids, "none")
            counts = {lid: (0, []) for lid in ids}
            unmatched = []

        data["lanes"] = {
            lid: _new_lane(kinds[lid][0], kinds[lid][1], scores[lid], tiers[lid])
            for lid in ids
        }
        write_json(rj, data)

    rows = [
        {
            "lane": lid,
            "kind": kinds[lid][0],
            "tier": tiers[lid],
            "score": scores[lid],
            "commits": counts[lid][0],
            "prs": ",".join(f"#{n}" for n in counts[lid][1]),
        }
        for lid in ids
    ]
    atomic_write(digest_path, render_digest(rows, head, start, note, unmatched))
    print(f"head: {head}")
    print(f"window-start: {start}")
    print(f"window-note: {note}")
    print(f"digest: {digest_path}")
    for r in rows:
        print(f"lane: {r['lane']} {r['kind']} {r['tier']} {r['score']}")
    for path in unmatched:
        print(f"unmatched: {path}")


def cmd_set_tier(a):
    _, rj, lock = run_paths(a.run_dir)
    with file_lock(lock):
        data = read_json(rj, "run.json")
        lanes = data.get("lanes", {})
        if a.lane not in lanes:
            raise XtError(f"unknown lane {a.lane!r}")
        entry = lanes[a.lane]
        if a.bump is not None:
            idx = TIERS.index(entry["tier"]) - int(a.bump)
            new_tier = TIERS[min(max(idx, 0), len(TIERS) - 1)]
        else:
            new_tier = a.tier
        entry["tier"] = new_tier
        if a.reason is not None:
            entry["tier_reason"] = a.reason
        write_json(rj, data)
    print(f"tier: {a.lane} {new_tier}")


def _has_device_budget(rd, data):
    runners = data.get("runners", {})
    describe = data.get("describe", {})
    for name in runners:
        if describe.get(name, {}).get("approval") == "none":
            return True
    cyc = data["status"]["cycle"] or 1
    env_path = rd / f"c{cyc}" / "envelope.json"
    if env_path.exists():
        env = read_json(env_path, "envelope.json")
        env_runners = env.get("runners", {})
        for name in runners:
            info = env_runners.get(name)
            if info and (info.get("tester_share", 0) - info.get("tester_used", 0)) > 0:
                return True
    return False


def _shrink_slots(bb, wb, cap):
    while bb + wb > cap:
        if bb > wb:
            bb -= 1
        else:
            wb -= 1
    return bb, wb


def cmd_next_wave(a):
    rd, rj, lock = run_paths(a.run_dir)
    with file_lock(lock):
        data = read_json(rj, "run.json")
        lanes = data.get("lanes", {})
        last_wave = max((l["last_wave"] for l in lanes.values()), default=0)
        if a.wave < 1 or a.wave <= last_wave:
            raise XtError(
                f"wave {a.wave} must be > max(last_wave) ({last_wave}) and >= 1"
            )
        busy = [lid for lid, l in lanes.items() if l["state"] == "testing"]
        if busy:
            raise XtError(f"lane(s) still testing: {' '.join(busy)}")
        if not a.host_only and not _has_device_budget(rd, data):
            raise XtError(
                "no device budget: pass --host-only, configure an approval=none runner, or approve tester_share"
            )

        eligible = [(lid, l) for lid, l in lanes.items() if l["state"] == "idle"]
        if not eligible:
            print("none")
            return

        bb, wb = _shrink_slots(data["black_box"], data["white_box"], data["agents"])
        picks = []
        for kind, limit in (("black-box", bb), ("white-box", wb)):
            if limit <= 0:
                continue
            pool = [(lid, l) for lid, l in eligible if l["kind"] == kind]
            pool.sort(
                key=lambda item: (
                    max(0, item[1]["waves_worked"] - FOCUS_WEIGHT[item[1]["tier"]]),
                    item[1]["waves_worked"],
                    TIER_RANK[item[1]["tier"]],
                    -item[1]["score"],
                    item[1]["risk"],
                    item[0],
                )
            )
            picks.extend(pool[:limit])

        if not picks:
            print("none")
            return

        for lid, l in picks:
            l["state"] = "testing"
            l["waves_worked"] += 1
            l["last_wave"] = a.wave
            l["agent"] = ""
            l["deadline"] = ""
        if data["status"]["cycle"] == 0:
            data["status"]["cycle"] = 1
        data["status"]["phase"] = "testing"
        data["status"]["wave"] = a.wave
        write_json(rj, data)

    for lid, l in picks:
        print(f"{lid}\t{l['kind']}\t{l['tier']}")


def cmd_lane_state(a):
    if a.state not in LANE_STATES:
        raise XtError(f"invalid lane state {a.state!r}")
    if a.deadline:
        parse_time(a.deadline)
    _, rj, lock = run_paths(a.run_dir)
    with file_lock(lock):
        data = read_json(rj, "run.json")
        lanes = data.get("lanes", {})
        if a.lane not in lanes:
            raise XtError(f"unknown lane {a.lane!r}")
        entry = lanes[a.lane]
        entry["state"] = a.state
        if a.agent is not None:
            entry["agent"] = a.agent
        elif a.state in ("idle", "done"):
            entry["agent"] = ""
        if a.deadline is not None:
            entry["deadline"] = a.deadline
        elif a.state in ("idle", "done"):
            entry["deadline"] = ""
        write_json(rj, data)
    print(f"lane: {a.lane} {a.state}")


def cmd_add_lane(a):
    _, rj, lock = run_paths(a.run_dir)
    briefs = load_briefs(a.briefs)
    if a.lane not in briefs:
        raise XtError(f"lane brief not found for {a.lane!r} in {a.briefs}")
    fm = briefs[a.lane]
    kind = lane_kind(fm["kind"])
    with file_lock(lock):
        data = read_json(rj, "run.json")
        lanes = data.get("lanes", {})
        if a.lane in lanes:
            raise XtError(f"lane {a.lane!r} already exists in run.json")
        current_ids = resolve_lanes(briefs, data.get("lanes_spec", []))
        if a.lane not in current_ids:
            data["lanes_spec"] = current_ids + [a.lane]
        lanes[a.lane] = _new_lane(kind, fm["risk"])
        write_json(rj, data)
    print(f"lane: {a.lane} {kind} none")


def _compute_overruns(lanes, phase, live, now, grace):
    out = []
    for lid, l in lanes.items():
        st = l.get("state")
        if st == "overrun":
            reason = "marked"
        elif st != "testing":
            continue
        elif not l.get("agent"):
            reason = "no-agent" if phase == "gating" else ""
        elif l["agent"] not in live:
            reason = "agent-not-live"
        elif l.get("deadline") and now > parse_time(l["deadline"]) + grace:
            reason = "past-deadline"
        else:
            reason = ""
        if reason:
            out.append(f"{lid} {reason}")
    return out


def cmd_resume(a):
    rd, rj, _ = run_paths(a.run_dir)
    data = read_json(rj, "run.json")
    now = parse_time(a.now) if a.now else datetime.datetime.now(datetime.timezone.utc)
    live = set(a.live or ())
    grace = parse_duration(data.get("grace", "15 min"))
    st = data["status"]
    cyc, phase, wave = st["cycle"], st["phase"], st["wave"]
    lanes = data.get("lanes", {})
    last_wave = max((l["last_wave"] for l in lanes.values()), default=0)
    next_wave = last_wave + 1

    overruns = _compute_overruns(lanes, phase, live, now, grace)

    unfetched_jobs = 0
    for job_path in sorted(rd.glob("c*/jobs/*/job.json")):
        job = read_json(job_path, "job.json")
        if bool(job.get("out")) and job.get("state") != "fetched":
            unfetched_jobs += 1

    if phase == "awaiting-envelope":
        env_cyc = max(cyc, 1)
        env_path = rd / f"c{env_cyc}" / "envelope.json"
        env_runners = (
            read_json(env_path, "envelope.json").get("runners", {})
            if env_path.exists()
            else {}
        )
        described = data.get("describe", {})
        needs_env = [
            name
            for name in data.get("runners", {})
            if described.get(name, {}).get("approval", "per-cycle") == "per-cycle"
        ]
        missing = [n for n in needs_env if n not in env_runners]
        if missing:
            action = "request-envelope"
            detail = f"ask user to approve c{env_cyc} envelope for: {' '.join(missing)}"
        else:
            nxt = (
                ("prepare" if data.get("install") == "none" else "install")
                if cyc == 0
                else f"testing wave {next_wave}"
            )
            action = "advance"
            detail = f"envelope in place; set status to cycle {cyc} {nxt}"
    elif phase in ("testing", "gating"):
        unassigned = [
            lid
            for lid, l in lanes.items()
            if l.get("state") == "testing" and not l.get("agent")
        ]
        if overruns:
            action = "handle-overrun"
            detail = "cancel live overrun agents, reset lanes, mark idle; repeat phase"
        elif phase == "gating" and unfetched_jobs > 0:
            action = "fetch-jobs"
            detail = f"{unfetched_jobs} unfetched job(s) remaining; fetch and reconcile before finishing gate"
        elif phase == "gating":
            action = "finish-gate"
            detail = (
                "reconcile runner lists, render known-blackbox.md, set status to triage"
            )
        elif unassigned:
            action = "spawn-testers"
            detail = f"wave {wave} allocated; spawn testers for {' '.join(unassigned)} and record with lane-state"
        elif any(l.get("state") == "testing" for l in lanes.values()):
            action = "wait-testers"
            detail = "testers are live within their deadline"
        elif last_wave >= wave and wave > 0:
            action = "begin-gate"
            detail = f"wave {wave} is worked; set status to gating wave {wave}"
        else:
            action = "allocate"
            detail = f"run xt_run.py next-wave --wave {next_wave}, then spawn testers"
    elif phase == "awaiting-user":
        action = "ask-user"
        detail = "present c<N>/REPORT.md; user chooses continue, expand, or stop"
    elif phase == "closed":
        action = "none"
        detail = "run is closed"
    else:
        action = phase
        detail = f"continue phase {phase}"

    wave_suffix = f" wave {wave}" if wave else ""
    print(f"run: {data['run']}")
    print(f"status: cycle {cyc} {phase}{wave_suffix}")
    print(f"action: {action}")
    print(f"detail: {detail}")
    print(f"next_wave: {next_wave}")
    print(f"unfetched_jobs: {unfetched_jobs}")
    for ov in overruns:
        print(f"overrun: {ov}")


def cmd_dispose(a):
    rd, rj, lock = run_paths(a.run_dir)
    ledger_path = Path(a.ledger)
    drafts_dir = rd / "lanes" / a.lane / "drafts"
    disposed_dir = rd / "lanes" / a.lane / "disposed"
    with file_lock(lock):
        data = read_json(rj, "run.json")
        if ledger_path.exists():
            ledger = read_json(ledger_path, "ledger.json")
            for entry in ledger.get("entries", []):
                if entry.get("test") == a.draft:
                    status = str(entry.get("status", ""))
                    if not (
                        status.startswith("FIXED")
                        or status == "DISMISSED"
                        or status.startswith("MERGED:")
                    ):
                        raise XtError(
                            f"cannot dispose {a.draft}: ledger entry {entry.get('id', '?')} has status {entry.get('status')}"
                        )

        matching = (
            [
                p
                for p in sorted(drafts_dir.glob("*"))
                if p.is_file()
                and (
                    p.name.startswith(f"{a.draft}.")
                    or p.name.startswith(f"test_{a.draft}.")
                )
            ]
            if drafts_dir.is_dir()
            else []
        )
        key = f"{a.lane}/{a.draft}"
        if not matching:
            raise XtError(f"no draft files found for {key} in {drafts_dir}")
        if a.error:
            draft_errors = data.setdefault("draft_errors", {})
            count = int(draft_errors.get(key, 0)) + 1
            draft_errors[key] = count
            if count < 2:
                write_json(rj, data)
                print(f"retry: {key} attempt={count}")
                return
            disposed_dir.mkdir(parents=True, exist_ok=True)
            for p in matching:
                os.replace(p, disposed_dir / p.name)
            write_json(rj, data)
            print(f"disposed: {key} files={len(matching)}")
            return

        disposed_dir.mkdir(parents=True, exist_ok=True)
        for p in matching:
            os.replace(p, disposed_dir / p.name)
        print(f"disposed: {key} files={len(matching)}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("init", help="Initialize or patch run.json")
    sp.add_argument("run_dir")
    sp.add_argument("--update", action="store_true")
    sp.add_argument("--run", default=None)
    sp.add_argument("--head", default=None)
    sp.add_argument("--evidence", default=None)
    sp.add_argument("--scratch", default=None)
    sp.add_argument("--agents", type=int, default=None)
    sp.add_argument("--cores", type=int, default=None)
    sp.add_argument("--runner", action="append", default=None)
    sp.add_argument("--smoke-engines", action="append", default=None)
    sp.add_argument("--runner-timeout", action="append", default=None)
    sp.add_argument("--since", default=None)
    sp.add_argument("--repo", default=None)
    sp.add_argument("--black-box", type=int, default=None)
    sp.add_argument("--white-box", type=int, default=None)
    sp.add_argument("--cycle-time", default=None)
    sp.add_argument("--wave-time", default=None)
    sp.add_argument("--grace", default=None)
    sp.add_argument("--lanes", action="append", default=None)
    sp.add_argument("--install", default=None)
    sp.add_argument("--install-flags", default=None)
    sp.add_argument("--therock-revision", default=None)
    sp.add_argument("--known", action="append", default=None)
    sp.add_argument("--hazard-knowledge", default=None)
    sp.add_argument("--contract-knowledge", action="append", default=None)
    sp.add_argument("--terms", default=None)
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("set-status", help="Update run status phase, cycle, and wave")
    sp.add_argument("run_dir")
    sp.add_argument("--phase", required=True)
    sp.add_argument("--cycle", type=int, default=None)
    sp.add_argument("--wave", type=int, default=None)
    sp.set_defaults(fn=cmd_set_status)

    sp = sub.add_parser("score", help="Score lanes over window_start..head")
    sp.add_argument("run_dir")
    sp.add_argument("--repo", required=True)
    sp.add_argument("--briefs", required=True)
    sp.add_argument("--digest", default=None)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_score)

    sp = sub.add_parser("set-tier", help="Adjust or override a lane's tier")
    sp.add_argument("run_dir")
    sp.add_argument("lane")
    grp = sp.add_mutually_exclusive_group(required=True)
    grp.add_argument("--bump", choices=("+1", "-1"))
    grp.add_argument("--tier", choices=TIERS)
    sp.add_argument("--reason", default=None)
    sp.set_defaults(fn=cmd_set_tier)

    sp = sub.add_parser("next-wave", help="Allocate lanes for the next wave")
    sp.add_argument("run_dir")
    sp.add_argument("--wave", type=int, required=True)
    sp.add_argument("--host-only", action="store_true")
    sp.set_defaults(fn=cmd_next_wave)

    sp = sub.add_parser("lane-state", help="Update a lane's state, agent, and deadline")
    sp.add_argument("run_dir")
    sp.add_argument("lane")
    sp.add_argument("state", choices=LANE_STATES)
    sp.add_argument("--agent", default=None)
    sp.add_argument("--deadline", default=None)
    sp.set_defaults(fn=cmd_lane_state)

    sp = sub.add_parser("add-lane", help="Add a lane to run.json from its brief")
    sp.add_argument("run_dir")
    sp.add_argument("lane")
    sp.add_argument("--briefs", required=True)
    sp.set_defaults(fn=cmd_add_lane)

    sp = sub.add_parser("resume", help="Determine next action and detect overruns")
    sp.add_argument("run_dir")
    sp.add_argument("--live", action="append", default=[])
    sp.add_argument("--now", default=None)
    sp.set_defaults(fn=cmd_resume)

    sp = sub.add_parser("dispose", help="Dispose or retry a draft after gate review")
    sp.add_argument("run_dir")
    sp.add_argument("lane")
    sp.add_argument("draft")
    sp.add_argument("--ledger", required=True)
    grp = sp.add_mutually_exclusive_group(required=True)
    grp.add_argument("--error", action="store_true")
    grp.add_argument("--final", action="store_true")
    sp.set_defaults(fn=cmd_dispose)

    return p


def _normalize_dash_values(raw_argv):
    """Bind leading-dash values (e.g. `--lanes -WB_HKP`) with `=` so argparse accepts them."""
    dash_opts = ("--lanes", "--install-flags", "--bump", "--reason")
    out, i = [], 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if (
            tok in dash_opts
            and i + 1 < len(raw_argv)
            and raw_argv[i + 1].startswith("-")
        ):
            out.append(f"{tok}={raw_argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main(argv=None):
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_dash_values(raw))
    try:
        args.fn(args)
    except XtError as exc:
        print(f"{SCRIPT} {args.cmd}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
