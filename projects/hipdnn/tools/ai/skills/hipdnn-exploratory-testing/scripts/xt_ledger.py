#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Ledger management, outcome updates, verdicts, and diffs for exploratory-testing runs.

Usage: xt_ledger.py run-id        <evidence-dir> --head H [--date D]
       xt_ledger.py add           <ledger.json> --title T --severity S --reachable yes|no
                                  --lane L --test NAME [--arch A]... --head H
                                  [--status PENDING-DEVICE|UNVERIFIED] [--known-ref R]
                                  [--introduced V] [--window inside|outside|n/a]
       xt_ledger.py update        <ledger.json> [<outcomes.tsv>...] --head H [--repo DIR]
       xt_ledger.py update        <ledger.json> --set-triage XT-NNN --introduced V
                                  --window inside|outside|n/a
       xt_ledger.py review        <ledger.json> <id> --verdict confirmed|adjusted|dismissed|merged
                                  [--severity S] [--component C] [--merged-into XT-NNN]
                                  --reason TEXT
       xt_ledger.py verdict       <lane> <draft> <outcomes.tsv>...
       xt_ledger.py diff-outcomes --earlier-run <prev-run-dir> <current-outcomes.tsv>...
       xt_ledger.py render        <ledger.json> [--md <LEDGER.md>] [--known-blackbox <file>]
       xt_ledger.py runs-append   <RUNS.tsv> --run ID --head H [--since S] [--window-start W]
                                  [--date D] --cycles N --lanes-worked L --findings N
"""

import argparse
import contextlib
import datetime
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = "xt_ledger.py"
SCHEMA_VERSION = 2
GENERATED_HEADER = "<!-- Generated from ledger.json — do not edit by hand -->"
SEVERITIES = ("Critical", "High", "Medium", "Low")
INITIAL_STATUS = ("PENDING-DEVICE", "UNVERIFIED")
WINDOW_CHOICES = ("inside", "outside", "n/a")
VALID_COMPONENTS = (
    "hipdnn-frontend",
    "hipdnn-backend",
    "hipdnn-sdk",
    "hipdnn-python",
    "miopen-provider",
    "hip-kernel-provider",
    "hipblaslt-provider",
    "delegated-library",
    "docs",
    "other",
)
VALID_REVIEW_VERDICTS = ("confirmed", "adjusted", "dismissed", "merged")
VALID_OUTCOMES = frozenset({"PASS", "FAIL", "SKIP", "ERROR"})
WORST_FIRST = ("FAIL", "ERROR", "PASS", "SKIP")
ID_RE = re.compile(r"XT-(\d+)")

LEDGER_COLS = (
    "id",
    "title",
    "severity",
    "reachable",
    "lane",
    "status",
    "arches",
    "introduced",
    "window",
    "test",
    "known-ref",
    "component",
    "review",
)
KNOWN_BLACKBOX_COLS = [
    c for c in LEDGER_COLS if c not in ("introduced", "window", "component", "review")
]
RUNS_COLS = (
    "run",
    "head",
    "since",
    "window_start",
    "date",
    "cycles",
    "lanes_worked",
    "findings",
)


class XtError(ValueError):
    """A malformed file, an invalid argument, or an unsatisfied precondition."""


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


def ledger_lock(ledger_path):
    return _flock(Path(ledger_path).parent / ".lock-ledger")


def today(value=None):
    """`YYYYMMDD` or `YYYY-MM-DD` (argument, else `XT_TODAY`, else UTC today) -> date."""
    value = value or os.environ.get("XT_TODAY")
    if not value:
        return datetime.datetime.now(datetime.timezone.utc).date()
    try:
        return datetime.datetime.strptime(value.replace("-", ""), "%Y%m%d").date()
    except ValueError as e:
        raise XtError(f"bad date {value!r} (want YYYYMMDD or YYYY-MM-DD)") from e


def head12(head):
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", head):
        raise XtError(f"bad commit id {head!r}")
    return head.lower()[:12]


def run_id(evidence, head, date):
    """`<YYYYMMDD>-<head12>-<n>`; `n` is one more than runs already at that head and day."""
    prefix = f"{date:%Y%m%d}-{head12(head)}-"
    runs = Path(evidence) / "runs"
    taken = [
        int(m.group(1))
        for p in (runs.iterdir() if runs.is_dir() else [])
        if p.name.startswith(prefix)
        and (m := re.fullmatch(r"(\d+)", p.name[len(prefix) :]))
    ]
    return f"{prefix}{max(taken, default=0) + 1}"


def load_ledger(path):
    p = Path(path)
    if not p.exists():
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    data = read_json(p, "ledger.json")
    data.setdefault("schema_version", SCHEMA_VERSION)
    entries = data.setdefault("entries", [])
    if not isinstance(entries, list):
        raise XtError("ledger.json: 'entries' must be a list")
    return data


def next_id(ledger_path, entries):
    """`XT-NNN` one past the highest id in `entries` and in `issues/` beside `ledger.json`."""
    nums = [
        int(m.group(1)) for e in entries if (m := ID_RE.fullmatch(str(e.get("id", ""))))
    ]
    issues = Path(ledger_path).parent / "issues"
    if issues.is_dir():
        nums += [
            int(m.group(1))
            for p in issues.iterdir()
            if (m := re.fullmatch(r"XT-(\d+)\.md", p.name))
        ]
    return f"XT-{max(nums, default=0) + 1:03d}"


def format_arches(arches):
    return ",".join(
        f"{a['arch']}:{a['state']}{' ' + a['reason'] if a.get('reason') else ''}@{a['head']}"
        for a in arches
    )


def _cell_out(value):
    value = str(value)
    if "\n" in value or "\r" in value:
        raise XtError(f"table cell contains a newline or carriage return: {value!r}")
    return value.replace("|", "\\|") if value else "-"


def render_table(columns, entries):
    lines = [
        GENERATED_HEADER,
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for e in entries:
        verdict = e.get("review_verdict", "")
        note = e.get("review_note", "")
        review = f"{verdict}: {note}" if verdict and note else verdict or note
        row = {
            "id": e.get("id", ""),
            "title": e.get("title", ""),
            "severity": e.get("severity", ""),
            "reachable": e.get("reachable", ""),
            "lane": e.get("lane", ""),
            "status": e.get("status", ""),
            "arches": format_arches(e.get("arches", [])),
            "introduced": e.get("introduced", ""),
            "window": e.get("window", ""),
            "test": e.get("test", ""),
            "known-ref": e.get("known_ref", ""),
            "component": e.get("component", ""),
            "review": review,
        }
        lines.append("| " + " | ".join(_cell_out(row[c]) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def save_ledger(ledger_path, data):
    data["schema_version"] = SCHEMA_VERSION
    md_text = render_table(LEDGER_COLS, data["entries"])
    write_json(ledger_path, data)
    md_path = Path(ledger_path).parent / "LEDGER.md"
    atomic_write(md_path, md_text)


def parse_outcomes(text):
    """Parse 7-column headerless `outcomes.tsv` into a list of row dicts."""
    rows = []
    for ln in filter(str.strip, text.splitlines()):
        cells = ln.split("\t")
        if len(cells) != 7:
            raise XtError(f"outcomes.tsv: {len(cells)} columns, want 7: {ln!r}")
        test, head, arch, variant, outcome, seconds, log = cells
        split_test(test)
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
    return rows


def split_test(test):
    """`<lane>/<name>` -> `(lane, name)`."""
    lane, sep, name = test.partition("/")
    if not sep or not lane or not name:
        raise XtError(f"test {test!r}: want <lane>/<name>")
    return lane, name


def draft_matches(draft, name):
    """True when outcome test `name` (without lane prefix) belongs to `draft`."""
    return (
        name == "build"
        or name.startswith(draft + ".")
        or name in ("test_" + draft, f"test_{draft}.collect")
        or name.startswith("test_" + draft + "[")
    )


def combine(outcomes):
    for o in WORST_FIRST:
        if o in outcomes:
            return o
    raise XtError("empty outcome set")


def draft_outcomes(outcomes, lane, draft):
    """`{arch: combined outcome}` of rows belonging to `draft` of `lane`."""
    per_arch = {}
    for o in outcomes:
        o_lane, name = split_test(o["test"])
        if o_lane == lane and draft_matches(draft, name):
            per_arch.setdefault(o["arch"], set()).add(o["outcome"])
    return {arch: combine(outs) for arch, outs in per_arch.items()}


def lane_level_arches(outcomes, lane, draft, per_arch):
    """Arches whose rows for `draft` are all lane-level `ERROR`s (`build`, `.listing`, `.collect`)."""
    rows = {}
    for o in outcomes:
        o_lane, name = split_test(o["test"])
        if o_lane == lane and draft_matches(draft, name):
            lane_wide = name == "build" or name.endswith((".listing", ".collect"))
            rows.setdefault(o["arch"], []).append(lane_wide and o["outcome"] == "ERROR")
    return {a for a, flags in rows.items() if all(flags) and per_arch.get(a) == "ERROR"}


def descends(repo, ancestor, head):
    """True when `head` is `ancestor` or a descendant of it, per `git merge-base`."""
    r = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, head],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0:
        return True
    if r.returncode == 1:
        return False
    raise XtError(f"git merge-base {ancestor} {head} in {repo}: {r.stderr.strip()}")


def apply_arch(arches, arch, outcome, head, lane_level=False):
    """Updated per-arch list after one arch's combined outcome at `head` (12 chars)."""
    by = {a["arch"]: dict(a) for a in arches}
    if lane_level and arch in by and by[arch]["head"] == head:
        if by[arch]["state"] in ("OPEN", "PASS"):
            return arches
    if outcome == "FAIL":
        by[arch] = {"arch": arch, "state": "OPEN", "reason": "", "head": head}
    elif arch in by:
        if outcome == "PASS":
            by[arch] = {"arch": arch, "state": "PASS", "reason": "", "head": head}
        else:
            by[arch] = {
                "arch": arch,
                "state": "NOT-RUN",
                "reason": outcome.lower(),
                "head": head,
            }
    return list(by.values())


def summarize(prior_status, arches, failed, head, repo):
    """Compute entry summary status after an update."""
    m = re.fullmatch(r"FIXED@(\S+)", prior_status)
    if m:
        if failed and descends(repo, m.group(1), head):
            return "OPEN"
        return prior_status
    if failed or any(a["state"] == "OPEN" and a["head"] == head for a in arches):
        return "OPEN"
    if not arches:
        return prior_status
    if all(a["state"] == "PASS" and a["head"] == head for a in arches):
        return f"FIXED@{head}"
    return "UNCONFIRMED"


def update_ledger(entries, outcomes, head, repo):
    """Apply `outcomes` to ledger `entries` in place; return `(id, old, new)` changes."""
    h = head12(head)
    changed = []
    for entry in entries:
        old = entry["status"]
        if old == "DISMISSED" or old.startswith("MERGED:"):
            continue
        per_arch = draft_outcomes(outcomes, entry["lane"], entry["test"])
        if not per_arch:
            continue
        arches = list(entry.get("arches", []))
        failed = set()
        lane_wide = lane_level_arches(outcomes, entry["lane"], entry["test"], per_arch)
        for arch, outcome in sorted(per_arch.items()):
            if outcome == "FAIL":
                failed.add(arch)
            arches = apply_arch(arches, arch, outcome, h, arch in lane_wide)
        entry["arches"] = arches
        entry["status"] = summarize(old, arches, failed, h, repo)
        if entry["status"] != old:
            if entry["status"] == "OPEN":
                entry["review_verdict"] = ""
                entry["review_note"] = ""
            changed.append((entry["id"], old, entry["status"]))
    return changed


def _cycle_dirs(run):
    found = [
        (int(p.name[1:]), p)
        for p in Path(run).glob("c[0-9]*")
        if p.is_dir() and p.name[1:].isdigit()
    ]
    return sorted(found)


# Subcommands
def cmd_run_id(a):
    """Print the next run id for `--head` under `<evidence>/runs/`."""
    print(run_id(a.evidence, a.head, today(a.date)))


def cmd_add(a):
    """Append a ledger entry under `.lock-ledger`, render `LEDGER.md`, and print its id."""
    h = head12(a.head)
    with ledger_lock(a.ledger):
        data = load_ledger(a.ledger)
        new_id = next_id(a.ledger, data["entries"])
        arches_list = list(dict.fromkeys(a.arch))
        if a.status is not None:
            status = a.status
            arches = [
                {"arch": arch, "state": "NOT-RUN", "reason": "", "head": h}
                for arch in arches_list
            ]
        elif arches_list:
            status = "OPEN"
            arches = [
                {"arch": arch, "state": "OPEN", "reason": "", "head": h}
                for arch in arches_list
            ]
        else:
            status = "PENDING-DEVICE"
            arches = []
        data["entries"].append(
            {
                "id": new_id,
                "title": a.title,
                "severity": a.severity,
                "reachable": a.reachable,
                "lane": a.lane,
                "status": status,
                "arches": arches,
                "introduced": a.introduced or "",
                "window": a.window or "",
                "test": a.test,
                "known_ref": a.known_ref or "",
                "component": "",
                "review_verdict": "",
                "review_note": "",
            }
        )
        save_ledger(a.ledger, data)
    print(new_id)


def cmd_update(a):
    """Update ledger entries from `outcomes.tsv` files or set triage fields."""
    if a.set_triage:
        if a.introduced is None or a.window is None:
            raise XtError("--set-triage requires --introduced and --window")
        with ledger_lock(a.ledger):
            data = load_ledger(a.ledger)
            entry = next(
                (e for e in data["entries"] if e.get("id") == a.set_triage), None
            )
            if entry is None:
                raise XtError(f"entry {a.set_triage!r} not found in {a.ledger}")
            entry["introduced"] = a.introduced
            entry["window"] = a.window
            save_ledger(a.ledger, data)
        print(f"{entry['id']}\t{entry['introduced']}\t{entry['window']}")
        return

    if not a.head:
        raise XtError("outcomes mode requires --head")
    if not a.outcomes:
        raise XtError("outcomes mode requires at least one outcomes.tsv path")
    outcomes = [
        o for f in a.outcomes for o in parse_outcomes(read_text(f, "outcomes.tsv"))
    ]
    with ledger_lock(a.ledger):
        data = load_ledger(a.ledger)
        changed = update_ledger(data["entries"], outcomes, a.head, a.repo)
        save_ledger(a.ledger, data)
    for entry_id, old, new in changed:
        print(f"{entry_id}\t{old}\t{new}")


def cmd_review(a):
    """Record a critical-review verdict, optional component/severity, and reason for an OPEN entry."""
    reason = a.reason.strip()
    if not reason:
        raise XtError("--reason must be non-empty")
    if a.verdict == "adjusted":
        if a.severity is None:
            raise XtError("--verdict adjusted requires --severity")
    elif a.severity is not None:
        raise XtError(
            f"--severity is only allowed with --verdict adjusted, not {a.verdict}"
        )
    if a.verdict == "merged":
        if not a.merged_into:
            raise XtError("--verdict merged requires --merged-into")
        if a.merged_into == a.id:
            raise XtError(f"cannot merge {a.id} into itself")
    elif a.merged_into is not None:
        raise XtError(
            f"--merged-into is only allowed with --verdict merged, not {a.verdict}"
        )

    with ledger_lock(a.ledger):
        data = load_ledger(a.ledger)
        entries_list = data["entries"]
        entry = next((e for e in entries_list if e.get("id") == a.id), None)
        if entry is None:
            raise XtError(f"entry {a.id!r} not found in {a.ledger}")
        if entry.get("status") != "OPEN":
            raise XtError(
                f"entry {a.id} has status {entry.get('status')!r}; only OPEN entries can be reviewed"
            )
        if a.verdict in ("dismissed", "merged"):
            dependents = [
                e.get("id", "?")
                for e in entries_list
                if e.get("status") == f"MERGED:{a.id}"
            ]
            if dependents:
                raise XtError(
                    f"cannot mark {a.id} as {a.verdict}: {', '.join(dependents)} already merged into {a.id}"
                )
        if a.verdict == "merged":
            target = next(
                (e for e in entries_list if e.get("id") == a.merged_into), None
            )
            if target is None:
                raise XtError(
                    f"--merged-into target {a.merged_into!r} not found in {a.ledger}"
                )
            if target.get("status") != "OPEN":
                raise XtError(
                    f"--merged-into target {a.merged_into} has status {target.get('status')!r}; target must be OPEN"
                )
            entry["status"] = f"MERGED:{a.merged_into}"
        elif a.verdict == "dismissed":
            entry["status"] = "DISMISSED"
        elif a.verdict == "adjusted":
            entry["severity"] = a.severity

        entry["review_verdict"] = a.verdict
        entry["review_note"] = reason
        if a.component is not None:
            entry["component"] = a.component
        save_ledger(a.ledger, data)
    print(f"{entry['id']}\t{entry['status']}\t{entry['severity']}\t{a.verdict}")


def cmd_verdict(a):
    """Print a draft's combined outcome per arch from one or more `outcomes.tsv` files."""
    outcomes = [
        o for f in a.outcomes for o in parse_outcomes(read_text(f, "outcomes.tsv"))
    ]
    per_arch = draft_outcomes(outcomes, a.lane, a.draft)
    for arch, outcome in sorted(per_arch.items()):
        print(f"{arch}\t{outcome}")
    if not per_arch:
        print("none")


def _combine_outcomes(rows):
    """Combine outcome rows into `{(lane, arch, test_name): worst_outcome}`."""
    grouped = {}
    for o in rows:
        lane, name = split_test(o["test"])
        grouped.setdefault((lane, o["arch"], name), set()).add(o["outcome"])
    return {k: combine(v) for k, v in grouped.items()}


def cmd_diff_outcomes(a):
    """Compare current `outcomes.tsv` against an earlier run's fetched jobs."""
    if not Path(a.earlier_run).is_dir():
        raise XtError(f"earlier run directory not found: {a.earlier_run}")
    earlier_jobs = []
    for cycle_num, cdir in _cycle_dirs(a.earlier_run):
        jobs_dir = cdir / "jobs"
        if not jobs_dir.is_dir():
            continue
        for job_dir in sorted(jobs_dir.iterdir()):
            job_json = job_dir / "job.json"
            out_tsv = job_dir / "outcomes.tsv"
            if job_json.is_file() and out_tsv.is_file():
                meta = read_json(job_json, f"job {job_dir.name}")
                earlier_jobs.append(
                    (
                        meta.get("submitted", ""),
                        cycle_num,
                        job_dir.name,
                        parse_outcomes(read_text(out_tsv, "outcomes.tsv")),
                    )
                )
    earlier_jobs.sort(key=lambda item: (item[0], item[1], item[2]))
    earlier = {}
    for _, _, _, rows in earlier_jobs:
        earlier.update(_combine_outcomes(rows))

    current_rows = [
        o for f in a.outcomes for o in parse_outcomes(read_text(f, "outcomes.tsv"))
    ]
    current = _combine_outcomes(current_rows)

    for key in sorted(current):
        lane, arch, name = key
        new = current[key]
        is_lane_error = new == "ERROR" and (
            name == "build" or name.endswith((".listing", ".collect"))
        )
        if key in earlier:
            old = earlier[key]
            if old != new or is_lane_error:
                print(f"{lane}\t{arch}\t{name}\t{old}\t{new}")
        elif is_lane_error:
            print(f"{lane}\t{arch}\t{name}\tNONE\t{new}")


def cmd_render(a):
    """Render `LEDGER.md` and/or `known-blackbox.md` from `ledger.json`."""
    with ledger_lock(a.ledger):
        data = load_ledger(a.ledger)
        entries = data["entries"]
        render_md = a.md is not None or a.known_blackbox is None
        if render_md:
            md_path = (
                Path(a.md) if a.md is not None else Path(a.ledger).parent / "LEDGER.md"
            )
            atomic_write(md_path, render_table(LEDGER_COLS, entries))
        if a.known_blackbox is not None:
            atomic_write(a.known_blackbox, render_table(KNOWN_BLACKBOX_COLS, entries))


def cmd_runs_append(a):
    """Append one closed run to `RUNS.tsv` (writing header if file does not exist)."""
    path = Path(a.runs)
    header = "\t".join(RUNS_COLS) + "\n"
    if path.exists():
        existing = read_text(path, "RUNS.tsv")
        lines = [ln for ln in existing.splitlines() if ln.strip()]
        if not lines:
            existing = header
        elif lines[0].split("\t") != list(RUNS_COLS):
            raise XtError(
                f"RUNS.tsv: header {lines[0].split(chr(9))} != {list(RUNS_COLS)}"
            )
        elif not existing.endswith("\n"):
            existing += "\n"
    else:
        existing = header

    row_vals = [
        a.run,
        a.head,
        a.since or "",
        a.window_start or "",
        f"{today(a.date):%Y-%m-%d}",
        a.cycles,
        a.lanes_worked,
        a.findings,
    ]
    cells = [str(v) or "-" for v in row_vals]
    if any("\t" in c or "\n" in c for c in cells):
        raise XtError(f"RUNS.tsv row contains tab or newline: {cells!r}")
    atomic_write(path, existing + "\t".join(cells) + "\n")


_DEFAULT_KNOWN_OPTS = frozenset(
    {
        "-h",
        "--help",
        "--",
        "--arch",
        "--component",
        "--cycles",
        "--date",
        "--earlier-run",
        "--findings",
        "--head",
        "--introduced",
        "--known-blackbox",
        "--known-ref",
        "--lane",
        "--lanes-worked",
        "--md",
        "--merged-into",
        "--reachable",
        "--reason",
        "--repo",
        "--run",
        "--set-triage",
        "--severity",
        "--since",
        "--status",
        "--test",
        "--title",
        "--verdict",
        "--window",
        "--window-start",
    }
)


def _normalize_dash_values(raw_argv, known_opts=_DEFAULT_KNOWN_OPTS):
    """Bind leading-dash values (e.g. `--reason "-inf ..."`) with `=` so argparse accepts them."""
    dash_opts = ("--reason", "--title")
    out, i = [], 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok == "--":
            out.extend(raw_argv[i:])
            break
        if (
            tok in dash_opts
            and i + 1 < len(raw_argv)
            and raw_argv[i + 1].startswith("-")
            and raw_argv[i + 1].split("=", 1)[0] not in known_opts
        ):
            out.append(f"{tok}={raw_argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn):
        s = sub.add_parser(name, help=fn.__doc__)
        s.set_defaults(fn=fn)
        return s

    s = add("run-id", cmd_run_id)
    s.add_argument("evidence")
    s.add_argument("--head", required=True)
    s.add_argument("--date")

    s = add("add", cmd_add)
    s.add_argument("ledger")
    s.add_argument("--title", required=True)
    s.add_argument("--severity", required=True, choices=SEVERITIES)
    s.add_argument("--reachable", required=True, choices=("yes", "no"))
    s.add_argument("--lane", required=True)
    s.add_argument("--test", required=True)
    s.add_argument("--arch", action="append", default=[])
    s.add_argument("--head", required=True)
    s.add_argument("--status", choices=INITIAL_STATUS, default=None)
    s.add_argument("--known-ref")
    s.add_argument("--introduced")
    s.add_argument("--window", choices=WINDOW_CHOICES)

    s = add("update", cmd_update)
    s.add_argument("ledger")
    s.add_argument("outcomes", nargs="*")
    s.add_argument("--head")
    s.add_argument("--repo", default=".")
    s.add_argument("--set-triage", metavar="XT-NNN")
    s.add_argument("--introduced")
    s.add_argument("--window", choices=WINDOW_CHOICES)

    s = add("review", cmd_review)
    s.add_argument("ledger")
    s.add_argument("id")
    s.add_argument("--verdict", required=True, choices=VALID_REVIEW_VERDICTS)
    s.add_argument("--severity", choices=SEVERITIES)
    s.add_argument("--component", choices=VALID_COMPONENTS)
    s.add_argument("--merged-into")
    s.add_argument("--reason", required=True)

    s = add("verdict", cmd_verdict)
    s.add_argument("lane")
    s.add_argument("draft")
    s.add_argument("outcomes", nargs="+")

    s = add("diff-outcomes", cmd_diff_outcomes)
    s.add_argument("--earlier-run", required=True)
    s.add_argument("outcomes", nargs="+")

    s = add("render", cmd_render)
    s.add_argument("ledger")
    s.add_argument("--md")
    s.add_argument("--known-blackbox")

    s = add("runs-append", cmd_runs_append)
    s.add_argument("runs")
    s.add_argument("--run", required=True)
    s.add_argument("--head", required=True)
    s.add_argument("--since")
    s.add_argument("--window-start")
    s.add_argument("--date")
    s.add_argument("--cycles", required=True)
    s.add_argument("--lanes-worked", required=True)
    s.add_argument("--findings", required=True)

    known_opts = {"-h", "--help", "--"}
    for parser in (p, *sub.choices.values()):
        for action in parser._actions:
            known_opts.update(action.option_strings)
    raw = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(_normalize_dash_values(raw, known_opts=known_opts))
    try:
        args.fn(args)
    except XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
