#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Create `STATE.tsv` from the scope digest and allocate tester slots per wave.

Usage: xt_allocate.py init <run dir> --briefs DIR [--digest F] [--focus F] [--force]
                          [--repo R] [--hazard-dir D] [--operation-support F]
       xt_allocate.py wave <run dir> --briefs DIR [--wave K] [--dry-run]
                          [--repo R] [--hazard-dir D] [--operation-support F]
       xt_allocate.py add-lane <run dir> <lane> --briefs DIR
                          [--repo R] [--hazard-dir D] [--operation-support F]
       xt_allocate.py lane-state <run dir> <lane> testing --agent ID --deadline UTC
       xt_allocate.py lane-state <run dir> <lane> idle|overrun

`init` writes one `STATE.tsv` row per lane of the run's lane set (`lanes:` in `PIN.md`,
else every non-optional brief) from `scope/digest.md`, moving each tier by the lane's
`adjust:` line in `scope/focus.md`, with `quota_left` set from the tier (3, 2, 1, 0) and the
`COVERAGE.md` counts of each lane.

`wave` refreshes the counts, then picks one lane per slot for each kind:
  1. slots: `black-box:`/`white-box:` of the pin, shrunk evenly when they exceed `agents:`;
  2. focus credit per kind grows by `focus-share x slots`; the wave gets
     `min(floor(credit), slots - 1)` focus slots (`floor(credit)` with 1 slot) and the
     credit drops by that number and is capped at `slots`;
  3. focus slots go to open lanes with open focus rows and quota left: highest tier, most
     quota left, highest score;
  4. rotation slots (and focus slots left over) go to the remaining open lanes: lowest
     tier, fewest waves worked, `risk:`;
  5. `overrun` lanes and closed lanes are skipped. A lane is open unless `COVERAGE.md` is
     `enumeration: complete` with no open cell.
Every allocated lane gets `waves + 1`, `last_wave`, one quota wave and the state `testing`
with an empty `agent` (allocated, tester not yet recorded); the credit lines are written
back to `STATE.tsv`. Waves are numbered across the whole run: the next wave is one more than
the largest `last_wave`, and `--wave` must exceed it. `wave` refuses while a lane is still
`testing`.

`lane-state` is the orchestrator's record of a lane: `testing` takes the tester's agent id
and its deadline (`testing` -> `testing` re-records after a respawn); `idle` (the tester
returned or the lane was reset) clears both; `overrun` keeps them. `add-lane` adds a lane
that has a brief but no row, for a run expanded after `init`: it appends the lane to `lanes:`
in `PIN.md` (an empty `lanes:` or exclusions only becomes the current set plus the lane, as
bare ids), and adds the row with tier `none`, quota 0, existing rows untouched, so it gets
rotation slots only.
Stdout is `key: value` lines; errors are `xt_allocate.py <cmd>: <msg>`.

Importable: shrink_slots, plan_wave, refresh_rows, build_rows, new_row.
"""

import argparse
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import xt_scope
import xt_state
from xt_state import XtError

SCRIPT = "xt_allocate.py"
DEFAULT_SLOTS = 3
DEFAULT_SHARE = "2/3"
TIER_RANK = {t: i for i, t in enumerate(xt_state.TIERS)}  # high = 0 ... none = 3


def shrink_slots(requested, agents):
    """Shrink per-kind slots evenly until their sum fits `agents` (None: no cap).

    The kind with more slots gives one up first; on a tie, white-box does.
    """
    slots = dict(requested)
    if agents is None:
        return slots
    while sum(slots.values()) > agents:
        kind = max(
            reversed(xt_state.KINDS), key=lambda k: slots[k]
        )  # first maximum; white-box wins ties
        slots[kind] -= 1
    return slots


def _focus_eligible(r):
    return r["quota_left"] > 0 and r["focus_open"] > 0


def _focus_key(r):
    return (TIER_RANK[r["tier"]], -r["quota_left"], -r["score"], r["risk"], r["lane"])


def _rotation_key(r):
    return (-TIER_RANK[r["tier"]], r["waves"], r["risk"], r["lane"])


def plan_wave(rows, slots, share, credit):
    """Allocate one wave.

    `rows`: dicts with lane kind tier score quota_left focus_open waves state risk and
    `is_open` (bool). `slots` {kind: n}, `share` Fraction, `credit` {kind: Fraction}.
    Returns ([(kind, role, lane)], new credit {kind: Fraction}).
    """
    picks, new_credit = [], {}
    for kind in xt_state.KINDS:
        n = slots.get(kind, 0)
        cr = Fraction(credit.get(kind, 0))
        if n <= 0:
            new_credit[kind] = cr
            continue
        cr += share * n
        grant = math.floor(cr) if n == 1 else min(math.floor(cr), n - 1)
        new_credit[kind] = min(cr - grant, Fraction(n))
        cands = [
            r
            for r in rows
            if r["kind"] == kind and r["state"] != "overrun" and r["is_open"]
        ]
        focus = sorted(filter(_focus_eligible, cands), key=_focus_key)[:grant]
        picks += [(kind, "focus", r["lane"]) for r in focus]
        taken = {r["lane"] for r in focus}
        rest = sorted((r for r in cands if r["lane"] not in taken), key=_rotation_key)
        picks += [(kind, "rotation", r["lane"]) for r in rest[: n - len(focus)]]
    return picks, new_credit


def refresh_rows(rows, run_dir):
    """Update count columns and closed/idle state from each lane's `COVERAGE.md`.

    Returns {lane: open?} with `open` False only for a closed lane.
    """
    is_open = {}
    for r in rows:
        path = Path(run_dir) / "lanes" / r["lane"] / "COVERAGE.md"
        cov = (
            xt_state.parse_coverage(xt_state.read_text(path, "COVERAGE.md"))
            if path.is_file()
            else None
        )
        if cov is not None:
            n = xt_state.coverage_counts(cov)
            r.update({k: n[k] for k in ("open", "closed", "known", "na", "focus_open")})
        closed = xt_state.lane_closed(cov)
        is_open[r["lane"]] = not closed
        if r["state"] in ("idle", "closed"):
            r["state"] = "closed" if closed else "idle"
    return is_open


def new_row(lane, kind, tier, score):
    """A zero-count STATE.tsv row; `quota_left` follows the tier."""
    return {
        "lane": lane,
        "kind": kind,
        "tier": tier,
        "score": score,
        "quota_left": xt_scope.quota(tier),
        "focus_open": 0,
        "open": 0,
        "closed": 0,
        "known": 0,
        "na": 0,
        "waves": 0,
        "last_wave": 0,
        "state": "idle",
        "agent": "",
        "deadline": "",
    }


def build_rows(digest_rows, focus, briefs, lane_ids):
    """STATE.tsv rows (zero counts) for `lane_ids`, tiers adjusted by `focus`."""
    by_lane = {r["lane"]: r for r in digest_rows}
    missing = [lane for lane in lane_ids if lane not in by_lane]
    if missing:
        raise XtError(f"digest.md has no row for lane(s) {', '.join(missing)}")
    final = xt_scope.adjusted_tiers([by_lane[lane] for lane in lane_ids], focus)
    return [
        new_row(
            lane,
            xt_state.lane_kind(briefs[lane]["kind"]),
            final[lane][2],
            by_lane[lane]["score"],
        )
        for lane in lane_ids
    ]


# commands


def _context(a):
    run = Path(a.run_dir)
    pin = xt_state.parse_pin(xt_state.read_text(run / "PIN.md", "PIN.md"))
    hazard, opsup = xt_scope.sources_from(
        pin, a.repo, a.hazard_dir, a.operation_support
    )
    briefs = xt_scope.load_briefs(a.briefs, hazard, opsup)
    ids = xt_scope.run_lane_set(briefs, pin.get("lanes", ""))
    return run, pin, briefs, ids


def cmd_init(a):
    """Write STATE.tsv for the run's lane set."""
    run, _, briefs, ids = _context(a)
    state_path = run / "STATE.tsv"
    if state_path.exists() and not a.force:
        raise XtError(f"{state_path} exists (use --force to rewrite it)")
    digest = xt_state.parse_digest(
        xt_state.read_text(a.digest or run / "scope" / "digest.md", "digest.md")
    )
    focus_path = Path(a.focus) if a.focus else run / "scope" / "focus.md"
    focus = (
        xt_state.parse_focus(xt_state.read_text(focus_path, "focus.md"))
        if focus_path.is_file()
        else {}
    )
    rows = build_rows(digest, focus, briefs, ids)
    refresh_rows(rows, run)
    kinds = {r["kind"] for r in rows}
    credit = {k: Fraction(0) for k in xt_state.KINDS if k in kinds}
    xt_state.atomic_write(
        state_path, xt_state.write_state(xt_state.State(rows, credit))
    )
    print(f"state: {state_path}")
    for r in rows:
        print(f"lane: {r['lane']} {r['kind']} {r['tier']} quota {r['quota_left']}")


def _requested(pin, kind):
    value = pin.get(kind, str(DEFAULT_SLOTS))
    try:
        return int(value)
    except ValueError as e:
        raise XtError(f"PIN.md: {kind}: not an integer: {value!r}") from e


def cmd_wave(a):
    """Allocate one wave and update STATE.tsv."""
    run, pin, briefs, ids = _context(a)
    state_path = run / "STATE.tsv"
    state = xt_state.parse_state(xt_state.read_text(state_path, "STATE.tsv"))
    rows = [r for r in state.rows if r["lane"] in ids]
    if not rows:
        raise XtError("STATE.tsv has no row for any lane of the run's lane set")
    last = max(r["last_wave"] for r in state.rows)
    wave = a.wave if a.wave is not None else last + 1
    if wave <= last:
        raise XtError(f"wave {wave} is already allocated (last wave is {last})")
    busy = [r["lane"] for r in state.rows if r["state"] == "testing"]
    if busy:
        raise XtError(f"lane(s) still testing: {' '.join(busy)}; return them first")
    is_open = refresh_rows(rows, run)
    for r in rows:
        r["risk"], r["is_open"] = briefs[r["lane"]]["risk"], is_open[r["lane"]]
    requested = {k: _requested(pin, k) for k in xt_state.KINDS}
    agents = pin.get("agents")
    try:
        cap = int(agents) if agents else None
    except ValueError as e:
        raise XtError(f"PIN.md: bad agents {agents!r}") from e
    slots = shrink_slots(requested, cap)
    try:
        share = Fraction(pin.get("focus-share", DEFAULT_SHARE))
    except (ValueError, ZeroDivisionError) as e:
        raise XtError(f"PIN.md: bad focus-share {pin.get('focus-share')!r}") from e
    picks, credit = plan_wave(rows, slots, share, state.credit)
    by_lane = {r["lane"]: r for r in rows}
    for _, _, lane in picks:
        r = by_lane[lane]
        r["waves"] += 1
        r["last_wave"] = wave
        r["quota_left"] = max(r["quota_left"] - 1, 0)
        r["state"], r["agent"], r["deadline"] = "testing", "", ""
    for r in rows:
        r.pop("risk"), r.pop("is_open")
    state.credit.update(credit)
    if not a.dry_run:
        xt_state.atomic_write(state_path, xt_state.write_state(state))
    print(f"wave: {wave}")
    for kind in xt_state.KINDS:
        note = " shrunk" if slots[kind] != requested[kind] else ""
        print(f"slots: {kind} {slots[kind]} requested {requested[kind]}{note}")
        print(f"credit: {kind} {credit[kind]}")
    for kind, role, lane in picks:
        print(f"alloc: {kind} {role} {lane}")


_LANE_STATE_FROM = {
    "testing": ("idle", "testing"),
    "idle": ("idle", "testing", "overrun"),
    "overrun": ("testing", "overrun"),
}


def cmd_lane_state(a):
    """Record a lane as `testing` (agent, deadline), `idle` (returned or reset) or `overrun`."""
    path = Path(a.run_dir) / "STATE.tsv"
    state = xt_state.parse_state(xt_state.read_text(path, "STATE.tsv"))
    row = state.row(a.lane)
    if row is None:
        raise XtError(f"STATE.tsv has no row for lane {a.lane}")
    if row["state"] not in _LANE_STATE_FROM[a.state]:
        raise XtError(f"lane {a.lane} is {row['state']}; it cannot become {a.state}")
    if a.state == "testing":
        if not (a.agent and a.deadline):
            raise XtError("`testing` needs --agent and --deadline")
        xt_state.parse_time(a.deadline)
        row.update(state="testing", agent=a.agent, deadline=a.deadline)
    else:
        if a.agent or a.deadline:
            raise XtError(f"`{a.state}` takes no --agent or --deadline")
        row["state"] = a.state
        if a.state == "idle":
            row["agent"] = row["deadline"] = ""
    xt_state.atomic_write(path, xt_state.write_state(state))
    print(f"lane: {a.lane} {a.state}")


def _pin_with_lane(text, ids, lane):
    """PIN.md text whose `lanes:` is the bare ids `ids` plus `lane`."""
    line = f"lanes: {','.join(ids + [lane])}"
    new, n = re.subn(r"(?m)^lanes:.*$", line, text, count=1, flags=re.IGNORECASE)
    if n:
        return new
    return text + ("" if text.endswith("\n") else "\n") + line + "\n"


def cmd_add_lane(a):
    """Add a lane to the run: `PIN.md` `lanes:` and a STATE.tsv row (tier `none`, quota 0)."""
    run, pin, briefs, ids = _context(a)
    if a.lane not in briefs:
        raise XtError(f"{a.lane}: no lane brief")
    path = run / "STATE.tsv"
    state = xt_state.parse_state(xt_state.read_text(path, "STATE.tsv"))
    if state.row(a.lane):
        raise XtError(f"STATE.tsv already has a row for lane {a.lane}")
    if a.lane not in ids:
        pin_path = run / "PIN.md"
        text = _pin_with_lane(pin_path.read_text(encoding="utf-8"), ids, a.lane)
        xt_state.atomic_write(pin_path, text)
    kind = xt_state.lane_kind(briefs[a.lane]["kind"])
    row = new_row(a.lane, kind, "none", 0)
    refresh_rows([row], run)
    state.rows.append(row)
    state.credit.setdefault(kind, Fraction(0))
    xt_state.atomic_write(path, xt_state.write_state(state))
    print(f"lane: {a.lane} {kind} none quota 0")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("run_dir")
        s.add_argument("--briefs", required=True, help="directory of lane briefs")
        s.add_argument("--repo")
        s.add_argument("--hazard-dir")
        s.add_argument("--operation-support")

    s = sub.add_parser("init", help=cmd_init.__doc__)
    common(s)
    s.add_argument("--digest")
    s.add_argument("--focus")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)
    s = sub.add_parser("wave", help=cmd_wave.__doc__)
    common(s)
    s.add_argument("--wave", type=int)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_wave)
    s = sub.add_parser("add-lane", help=cmd_add_lane.__doc__)
    common(s)
    s.add_argument("lane")
    s.set_defaults(fn=cmd_add_lane)
    s = sub.add_parser("lane-state", help=cmd_lane_state.__doc__)
    s.add_argument("run_dir")
    s.add_argument("lane")
    s.add_argument("state", choices=tuple(_LANE_STATE_FROM))
    s.add_argument("--agent")
    s.add_argument("--deadline")
    s.set_defaults(fn=cmd_lane_state)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
