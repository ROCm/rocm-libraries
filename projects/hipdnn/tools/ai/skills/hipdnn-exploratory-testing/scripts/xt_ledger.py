#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Ledger ids, per-arch outcome updates, run ids and records for an exploratory-testing run.

Usage: xt_ledger.py run-id <evidence dir> --head H [--date D]
       xt_ledger.py next-id <ledger>
       xt_ledger.py add <ledger> --title T --severity S --reachable yes|no --lane L --test NAME
                    [--arch ARCH]... --head H [--status PENDING-DEVICE|UNVERIFIED] [--known-ref R]
       xt_ledger.py update <ledger> <outcomes.tsv>... --head H [--repo DIR]
       xt_ledger.py known-blackbox <ledger> <out>
       xt_ledger.py runs-append <RUNS.tsv> --run ID --head H [--since S] [--window-start W]
                    [--date D] --cycles N --lanes-worked L --findings N

`--date` (or `XT_TODAY`) takes `YYYYMMDD` or `YYYY-MM-DD` and defaults to today in UTC.
Formats and the outcome rules are in `report.md`; parsing lives in `xt_state.py`.

`update` takes one or more `outcomes.tsv` files and applies all their rows in one pass, so an
entry's summary status is computed once from every arch. It joins the rows to a ledger entry: `lane` is the prefix of the row's test and
the ledger holds the draft name in `test`. A row belongs to the draft when its name is a case of
the gtest suite `<draft>` or the pytest function `test_<draft>`, a listing or collection failure
of either (`<draft>.listing`, `test_<draft>.collect`) or the lane's `build` row
(`xt_state.draft_matches`). Per arch, the matching outcomes of one update combine as `FAIL`, then
`ERROR`, then `PASS`, then `SKIP`. A `FAIL`
adds or sets the arch `OPEN`; `PASS`, `SKIP` and `ERROR` update only arches the entry
already lists (it lists the arches where it failed). An entry's summary status:

  prior `FIXED@f`         stays, unless a `FAIL` arrives at a head descending from `f`
  any `FAIL` this update, or an arch `OPEN` at this head   `OPEN` (any order of updates)
  every arch `PASS` at this head   `FIXED@<head12>`
  otherwise               `UNCONFIRMED` (an arch not run, skipped, errored, or `PASS` at an older head)

`update` prints `<id>\t<old status>\t<new status>` for each entry it changed.
"""

import argparse
import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xt_state as xs  # noqa: E402

SCRIPT = "xt_ledger.py"
INITIAL_STATUS = ("PENDING-DEVICE", "UNVERIFIED")
ID_RE = re.compile(r"XT-(\d+)")
# Combining order of several outcomes for one arch in one update.
_WORST_FIRST = ("FAIL", "ERROR", "PASS", "SKIP")


def today(value=None):
    """`YYYYMMDD` or `YYYY-MM-DD` (argument, else `XT_TODAY`, else UTC today) -> date."""
    value = value or os.environ.get("XT_TODAY")
    if not value:
        return datetime.datetime.now(datetime.timezone.utc).date()
    try:
        return datetime.datetime.strptime(value.replace("-", ""), "%Y%m%d").date()
    except ValueError as e:
        raise xs.XtError(f"bad date {value!r} (want YYYYMMDD or YYYY-MM-DD)") from e


def head12(head):
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", head):
        raise xs.XtError(f"bad commit id {head!r}")
    return head.lower()[:12]


def run_id(evidence, head, date):
    """`<YYYYMMDD>-<head12>-<n>`; `n` is one more than the runs already at that head and day."""
    prefix = f"{date:%Y%m%d}-{head12(head)}-"
    runs = Path(evidence) / "runs"
    taken = [
        int(m.group(1))
        for p in (runs.iterdir() if runs.is_dir() else [])
        if p.name.startswith(prefix)
        and (m := re.fullmatch(r"(\d+)", p.name[len(prefix) :]))
    ]
    return f"{prefix}{max(taken, default=0) + 1}"


def _ledger_rows(path):
    return xs.parse_ledger(xs.read_text(path, "ledger")) if Path(path).exists() else []


def next_id(ledger_path):
    """`XT-NNN` one past the highest id in the ledger and in `issues/` beside it."""
    nums = [
        int(ID_RE.fullmatch(r["id"]).group(1))
        for r in _ledger_rows(ledger_path)
        if ID_RE.fullmatch(r["id"])
    ]
    issues = Path(ledger_path).parent / "issues"
    if issues.is_dir():
        nums += [
            int(m.group(1))
            for p in issues.iterdir()
            if (m := re.fullmatch(r"XT-(\d+)\.md", p.name))
        ]
    return f"XT-{max(nums, default=0) + 1:03d}"


def format_arches(states):
    return ",".join(
        f"{a.arch}:{a.state}{' ' + a.reason if a.reason else ''}@{a.head}"
        for a in states
    )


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
    raise xs.XtError(f"git merge-base {ancestor} {head} in {repo}: {r.stderr.strip()}")


def combine(outcomes):
    for o in _WORST_FIRST:
        if o in outcomes:
            return o


def draft_outcomes(outcomes, lane, draft):
    """{arch: combined outcome} of the `outcomes` rows that belong to `draft` of `lane`.

    The rows are the draft's cases, its listing or collection failure and the lane's
    `build` row (`xt_state.draft_matches`).
    """
    per_arch = {}
    for o in outcomes:
        o_lane, name = xs.split_test(o["test"])
        if o_lane == lane and xs.draft_matches(draft, name):
            per_arch.setdefault(o["arch"], set()).add(o["outcome"])
    return {arch: combine(outs) for arch, outs in per_arch.items()}


def lane_level_arches(outcomes, lane, draft, per_arch):
    """Arches whose rows for `draft` are all lane-level `ERROR`s (`build`, `.listing`, `.collect`).

    Such a row says the lane did not run, not what the draft's tests do.
    """
    rows = {}
    for o in outcomes:
        o_lane, name = xs.split_test(o["test"])
        if o_lane == lane and xs.draft_matches(draft, name):
            lane_wide = name == "build" or name.endswith((".listing", ".collect"))
            rows.setdefault(o["arch"], []).append(lane_wide and o["outcome"] == "ERROR")
    return {a for a, flags in rows.items() if all(flags) and per_arch.get(a) == "ERROR"}


def apply_arch(states, arch, outcome, head, lane_level=False):
    """New per-arch list after one arch's combined outcome at `head` (12 chars).

    A lane-level `ERROR` keeps an `OPEN` or `PASS` recorded at `head`.
    """
    by = {s.arch: s for s in states}
    if lane_level and arch in by and by[arch].head == head:
        if by[arch].state in ("OPEN", "PASS"):
            return states
    if outcome == "FAIL":
        by[arch] = xs.ArchState(arch, "OPEN", "", head)
    elif arch in by:
        by[arch] = (
            xs.ArchState(arch, "PASS", "", head)
            if outcome == "PASS"
            else xs.ArchState(arch, "NOT-RUN", outcome.lower(), head)
        )
    return list(by.values())


def summarize(prior_status, states, failed, head, repo):
    """Summary status after an update; `failed` is the set of arches that failed in it."""
    m = re.fullmatch(r"FIXED@(\S+)", prior_status)
    if m:
        if failed and descends(repo, m.group(1), head):
            return "OPEN"
        return prior_status
    if failed or any(s.state == "OPEN" and s.head == head for s in states):
        return "OPEN"
    if not states:
        return prior_status
    if all(s.state == "PASS" and s.head == head for s in states):
        return f"FIXED@{head}"
    return "UNCONFIRMED"


def update_ledger(rows, outcomes, head, repo):
    """Apply `outcomes` (parsed outcomes.tsv) to ledger `rows` in place; list changed entries."""
    h = head12(head)
    changed = []
    for row in rows:
        per_arch = draft_outcomes(outcomes, row["lane"], row["test"])
        if not per_arch:
            continue
        states = xs.parse_arches(row["arches"])
        failed = set()
        lane_wide = lane_level_arches(outcomes, row["lane"], row["test"], per_arch)
        for arch, outcome in sorted(per_arch.items()):
            if outcome == "FAIL":
                failed.add(arch)
            states = apply_arch(states, arch, outcome, h, arch in lane_wide)
        old = row["status"]
        row["arches"] = format_arches(states)
        row["status"] = summarize(old, states, failed, h, repo)
        if row["status"] != old:
            changed.append((row["id"], old, row["status"]))
    return changed


# Subcommands
def cmd_run_id(a):
    """Print the next run id for `--head` under `<evidence>/runs/`."""
    print(run_id(a.evidence, a.head, today(a.date)))


def cmd_next_id(a):
    """Print the next free `XT-NNN` id."""
    print(next_id(a.ledger))


def cmd_add(a):
    """Append a ledger entry (one `OPEN` arch per `--arch`); print its id."""
    rows = _ledger_rows(a.ledger)
    new_id = next_id(a.ledger)
    h = head12(a.head)
    states = [xs.ArchState(arch, "OPEN", "", h) for arch in a.arch]
    rows.append(
        {
            "id": new_id,
            "title": a.title,
            "severity": a.severity,
            "reachable": a.reachable,
            "lane": a.lane,
            "status": "OPEN" if states else a.status,
            "arches": format_arches(states),
            "introduced": "",
            "window": "",
            "test": a.test,
            "known-ref": a.known_ref or "",
        }
    )
    xs.atomic_write(a.ledger, xs.write_ledger(rows))
    print(new_id)


def cmd_update(a):
    """Update per-arch states and summary statuses from one or more `outcomes.tsv` files."""
    rows = _ledger_rows(a.ledger)
    outcomes = [
        o
        for f in a.outcomes
        for o in xs.parse_outcomes(xs.read_text(f, "outcomes.tsv"))
    ]
    changed = update_ledger(rows, outcomes, a.head, a.repo)
    xs.atomic_write(a.ledger, xs.write_ledger(rows))
    for entry in changed:
        print("\t".join(entry))


def cmd_known_blackbox(a):
    """Write the ledger without its `introduced` and `window` columns."""
    xs.atomic_write(
        a.out, xs.write_table(xs.KNOWN_BLACKBOX_COLS, _ledger_rows(a.ledger))
    )


def cmd_runs_append(a):
    """Append one closed run to RUNS.tsv (header written when the file is new)."""
    path = Path(a.runs)
    rows = (
        xs.parse_tsv(xs.read_text(path, "RUNS.tsv"), xs.RUNS_COLS, "RUNS.tsv")
        if path.exists()
        else []
    )
    rows.append(
        {
            "run": a.run,
            "head": a.head,
            "since": a.since or "",
            "window_start": a.window_start or "",
            "date": f"{today(a.date):%Y-%m-%d}",
            "cycles": a.cycles,
            "lanes_worked": a.lanes_worked,
            "findings": a.findings,
        }
    )
    xs.atomic_write(path, xs.write_tsv(xs.RUNS_COLS, rows))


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
    s = add("next-id", cmd_next_id)
    s.add_argument("ledger")
    s = add("add", cmd_add)
    s.add_argument("ledger")
    s.add_argument("--title", required=True)
    s.add_argument("--severity", required=True)
    s.add_argument("--reachable", required=True, choices=("yes", "no"))
    s.add_argument("--lane", required=True)
    s.add_argument("--test", required=True)
    s.add_argument("--arch", action="append", default=[])
    s.add_argument("--head", required=True)
    s.add_argument("--status", choices=INITIAL_STATUS, default="PENDING-DEVICE")
    s.add_argument("--known-ref")
    s = add("update", cmd_update)
    s.add_argument("ledger")
    s.add_argument("outcomes", nargs="+")
    s.add_argument("--head", required=True)
    s.add_argument(
        "--repo", default=".", help="git checkout used for ancestry (default: cwd)"
    )
    s = add("known-blackbox", cmd_known_blackbox)
    s.add_argument("ledger")
    s.add_argument("out")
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
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except xs.XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
