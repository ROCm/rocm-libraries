#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared parsers, writers and run-state subcommands for an exploratory-testing run.

Usage: xt_state.py carryover <coverage> [--ledger F] [--decisions F] [--out F]
       xt_state.py seed-focus <coverage> <focus.md> <lane> [--arch A]... [--out F]
       xt_state.py resume <run dir> [--live <agent id>]... [--now UTC]

Formats are defined in `report.md`. The other `xt_*.py` scripts import this module (by
path, as the tests do) and define no parser of their own. Importable API, all pure
functions over text unless noted:

  tables      parse_table, write_table, parse_tsv, write_tsv, atomic_write
  STATUS      parse_status, format_status, Status
  PIN.md      parse_pin, write_pin, parse_lanes, resolve_lane_set, parse_runner,
              describe_map, parse_describe, describe_line
  STATE.tsv   parse_state, write_state, State, lane_kind
  COVERAGE.md parse_coverage, write_coverage, parse_cell, format_cell, cell_closed,
              row_closed, coverage_counts, lane_closed, missing_sections
  carry-over  carry_over, seed_focus, strip_focus
  focus.md    parse_focus, write_focus
  scope       parse_digest, write_digest
  ledger etc. parse_ledger, write_ledger, parse_arches, parse_decisions,
              decision_answered, parse_queue, parse_envelope, write_envelope,
              parse_progress, write_progress, parse_outcomes, split_test, draft_matches,
              parse_runner_list; column lists RUNS_COLS (RUNS.tsv), CANDIDATE_COLS
  lane brief  parse_lane_brief -> LaneBrief(frontmatter, sections)
  resume      resume(run_dir, live, now) -> dict

Every failure raises `XtError`; the command line prints `xt_state.py <cmd>: <msg>` on
stderr and exits 1.
"""

import argparse
import datetime
import os
import re
import shlex
import sys
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

SCRIPT = "xt_state.py"
TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
FOCUS_TAG = "[focus] "


class XtError(ValueError):
    """A malformed file, an invalid argument or an unsatisfied precondition."""


# Generic tables and files
def _split_row(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]


def _cell_out(value):
    value = str(value)
    if "\n" in value:
        raise XtError(f"table cell contains a newline: {value!r}")
    return value.replace("|", "\\|") if value else "-"


def parse_table(text, columns, what="table"):
    """First Markdown pipe table in `text` -> list of dicts keyed by `columns`.

    The header must equal `columns` (case-insensitive). A cell `-` reads as "".
    """
    lines = [ln for ln in text.splitlines()]
    start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("|")), None)
    if start is None:
        raise XtError(f"{what}: no table found")
    header = [c.lower() for c in _split_row(lines[start])]
    if header != list(columns):
        raise XtError(f"{what}: columns {header} != {list(columns)}")
    rows = []
    for ln in lines[start + 2 :]:
        if not ln.lstrip().startswith("|"):
            break
        cells = _split_row(ln)
        if len(cells) != len(columns):
            raise XtError(
                f"{what}: row has {len(cells)} cells, want {len(columns)}: {ln}"
            )
        rows.append({c: ("" if v == "-" else v) for c, v in zip(columns, cells)})
    return rows


def write_table(columns, rows):
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        out.append("| " + " | ".join(_cell_out(r.get(c, "")) for c in columns) + " |")
    return "\n".join(out) + "\n"


def parse_tsv(text, columns, what="tsv"):
    """Tab-separated file with a header row; `#` lines are skipped. `-` reads as ""."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise XtError(f"{what}: empty")
    if lines[0].split("\t") != list(columns):
        raise XtError(f"{what}: header {lines[0].split(chr(9))} != {list(columns)}")
    rows = []
    for ln in lines[1:]:
        cells = ln.split("\t")
        if len(cells) != len(columns):
            raise XtError(
                f"{what}: row has {len(cells)} columns, want {len(columns)}: {ln!r}"
            )
        rows.append({c: ("" if v == "-" else v) for c, v in zip(columns, cells)})
    return rows


def write_tsv(columns, rows):
    out = ["\t".join(columns)]
    for r in rows:
        cells = [str(r.get(c, "")) or "-" for c in columns]
        if any("\t" in c or "\n" in c for c in cells):
            raise XtError(f"tsv cell contains a tab or newline: {r}")
        out.append("\t".join(cells))
    return "\n".join(out) + "\n"


def atomic_write(path, text):
    """Write `text` to `path` through a temporary file and `os.replace`."""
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


def slug(text):
    """Lowercase, runs of non-alphanumerics -> one `-`, ends trimmed."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_time(value):
    try:
        return datetime.datetime.strptime(value, TIME_FMT).replace(
            tzinfo=datetime.timezone.utc
        )
    except ValueError as e:
        raise XtError(f"bad UTC time {value!r} (want YYYY-MM-DDTHH:MM:SSZ)") from e


def parse_duration(value):
    """`6 h`, `60 min`, `15m`, `90s` -> timedelta."""
    m = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*(h|hr|hours?|m|min|mins|minutes?|s|sec|seconds?)\s*",
        value,
    )
    if not m:
        raise XtError(f"bad duration {value!r}")
    n, unit = float(m.group(1)), m.group(2)[0]
    return datetime.timedelta(
        **{"hours" if unit == "h" else "minutes" if unit == "m" else "seconds": n}
    )


def _int(value, what):
    try:
        return int(value)
    except ValueError as e:
        raise XtError(f"{what}: not an integer: {value!r}") from e


# STATUS

SETUP_PHASES = (
    "host-check pin awaiting-envelope install prepare smoke scope regress".split()
)
CYCLE_PHASES = (
    "awaiting-envelope prepare smoke testing gating triage awaiting-user closed".split()
)
WAVE_PHASES = ("testing", "gating", "triage")


class Status(NamedTuple):
    cycle: int
    phase: str
    wave: int = 0  # 0: none


def parse_status(text):
    """`cycle <N> <phase> [wave <k>]` -> Status; the phase must exist in that cycle."""
    m = re.fullmatch(r"cycle (\d+) ([a-z-]+)(?: wave (\d+))?", text.strip())
    if not m:
        raise XtError(f"bad STATUS line: {text.strip()!r}")
    cycle, phase, wave = int(m.group(1)), m.group(2), int(m.group(3) or 0)
    if phase not in (SETUP_PHASES if cycle == 0 else CYCLE_PHASES):
        raise XtError(f"phase {phase!r} is not valid in cycle {cycle}")
    if (phase in WAVE_PHASES) != bool(wave):
        raise XtError(
            f"phase {phase!r} {'needs' if phase in WAVE_PHASES else 'takes no'} a wave number"
        )
    return Status(cycle, phase, wave)


def format_status(st):
    return (
        f"cycle {st.cycle} {st.phase}" + (f" wave {st.wave}" if st.wave else "") + "\n"
    )


# PIN.md

PIN_KEYS = (
    "run head since window-start window-note black-box white-box agents cores cycle-time "
    "wave-time grace focus-share lanes install install-flags therock-revision runners "
    "describe known hazard-knowledge contract-knowledge evidence scratch terms"
).split()
PIN_REPEATED = ("runners", "describe", "known")


def parse_pin(text):
    """`key: value` lines -> dict. Keys are lowercased; repeated keys give lists."""
    pin = {}
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = re.fullmatch(r"([A-Za-z][A-Za-z0-9-]*):\s*(.*?)\s*", ln)
        if not m:
            raise XtError(f"PIN.md: not a `key: value` line: {ln!r}")
        key, value = m.group(1).lower(), m.group(2)
        if key in PIN_REPEATED:
            pin.setdefault(key, []).append(value)
        elif key in pin:
            raise XtError(f"PIN.md: duplicate key {key!r}")
        else:
            pin[key] = value
    return pin


def write_pin(pin):
    """Inverse of parse_pin; known keys first in `PIN_KEYS` order, then the rest sorted."""
    keys = [k for k in PIN_KEYS if k in pin] + sorted(
        k for k in pin if k not in PIN_KEYS
    )
    out = []
    for k in keys:
        values = pin[k] if k in PIN_REPEATED else [pin[k]]
        for v in values:
            if "\n" in str(v):
                raise XtError(f"PIN.md: value of {k!r} has a newline")
            out.append(f"{k}: {v}")
    return "\n".join(out) + "\n"


def parse_lanes(value):
    """`A1,A2,-O3` -> (bare ids, excluded ids)."""
    include, exclude = [], []
    for tok in (t.strip() for t in value.split(",")):
        if not tok:
            continue
        (exclude if tok.startswith("-") else include).append(tok.lstrip("-"))
    return include, exclude


def resolve_lane_set(default_lanes, lanes_value=""):
    """The run's lane set: bare ids replace the default set; `-id` removes from it."""
    include, exclude = parse_lanes(lanes_value)
    base = list(include) if include else list(default_lanes)
    return [lane for lane in base if lane not in exclude]


class Runner(NamedTuple):
    name: str
    argv: list  # <executable> [fixed args...]


def parse_runner(value):
    """`<name> <executable> [fixed args...]` -> Runner (argv form, no shell)."""
    try:
        parts = shlex.split(value)
    except ValueError as e:
        raise XtError(f"runner {value!r}: {e}") from e
    if len(parts) < 2:
        raise XtError(f"runner {value!r}: want `<name> <executable> [fixed args...]`")
    return Runner(parts[0], parts[1:])


def describe_map(pin):
    """PIN.md `describe:` lines (`<runner> k=v ...`) -> {runner: {key: value}}."""
    out = {}
    for ln in pin.get("describe", []):
        name, _, rest = ln.partition(" ")
        out[name] = dict(kv.split("=", 1) for kv in rest.split() if "=" in kv)
    return out


def _colon(line):
    return line.partition(":")


def describe_line(name, text):
    """The PIN.md `describe:` value `<runner> k=v ...` for a runner's `describe` output.

    Each `key: value` line becomes `key=value`; whitespace inside a value becomes `,`
    (`limits: jobs-at-once=2 walltime=1h` -> `limits=jobs-at-once=2,walltime=1h`).
    """
    kv = [
        (k.strip().lower(), ",".join(v.split()))
        for k, _, v in map(_colon, text.splitlines())
    ]
    return " ".join([name] + [f"{k}={v}" for k, v in kv if k and v])


# STATE.tsv

STATE_COLS = (
    "lane kind tier score quota_left focus_open open closed known na waves last_wave state agent deadline"
).split()
STATE_INTS = "score quota_left focus_open open closed known na waves last_wave".split()
KINDS = ("black-box", "white-box")
TIERS = ("high", "med", "low", "none")
LANE_STATES = ("idle", "testing", "overrun", "closed")
BRIEF_KINDS = "black-box-api black-box-ops white-box white-box-fuzz optional".split()


def lane_kind(brief_kind):
    """Lane-brief `kind` -> the two kinds used by tiers, slots and credit."""
    if brief_kind in ("black-box-api", "black-box-ops", "black-box"):
        return "black-box"
    if brief_kind in ("white-box", "white-box-fuzz", "optional"):
        return "white-box"
    raise XtError(f"unknown lane kind {brief_kind!r}")


@dataclass
class State:
    rows: list = field(
        default_factory=list
    )  # dicts keyed by STATE_COLS; ints converted
    credit: dict = field(default_factory=dict)  # kind -> Fraction

    def row(self, lane):
        return next((r for r in self.rows if r["lane"] == lane), None)


def parse_state(text):
    credit = {}
    for ln in text.splitlines():
        m = re.fullmatch(r"# credit (\S+) (\S+)\s*", ln)
        if m:
            if m.group(1) not in KINDS:
                raise XtError(f"STATE.tsv: credit for unknown kind {m.group(1)!r}")
            try:
                credit[m.group(1)] = Fraction(m.group(2))
            except (ValueError, ZeroDivisionError) as e:
                raise XtError(f"STATE.tsv: bad credit {m.group(2)!r}") from e
    rows = parse_tsv(text, STATE_COLS, "STATE.tsv")
    for r in rows:
        for c in STATE_INTS:
            r[c] = _int(r[c], f"STATE.tsv {r['lane']} {c}")
        for col, allowed in (("kind", KINDS), ("tier", TIERS), ("state", LANE_STATES)):
            if r[col] not in allowed:
                raise XtError(
                    f"STATE.tsv {r['lane']}: {col} {r[col]!r} not in {allowed}"
                )
    return State(rows, credit)


def write_state(state):
    out = write_tsv(STATE_COLS, state.rows)
    for kind in KINDS:
        if kind in state.credit:
            out += f"# credit {kind} {Fraction(state.credit[kind])}\n"
    return out


# COVERAGE.md

COV_CELLS = ("expected", "edge", "error")
COV_COLS = ("item", "section") + COV_CELLS
STATE_KINDS = ("probe", "pending", "issue", "known", "decision", "N/A")
_ARCH = re.compile(r"[A-Za-z0-9_.-]+")


def state_kind(state):
    if state == "open":
        return "open"
    m = re.fullmatch(r"(probe|pending|issue|known|decision|N/A):(\S.*)", state)
    if not m:
        raise XtError(f"bad cell state {state!r}")
    return m.group(1)


def parse_cell(text):
    """`gfx942=open;gfx950=probe:x` -> {arch: state}; host-only probes use `host=`."""
    cell = {}
    for part in text.split(";"):
        arch, eq, state = part.strip().partition("=")
        if not eq or not _ARCH.fullmatch(arch):
            raise XtError(
                f"bad coverage cell {text!r}: want `<arch>=<state>` joined by `;`"
            )
        if arch in cell:
            raise XtError(f"coverage cell {text!r}: duplicate arch {arch!r}")
        state_kind(state)
        cell[arch] = state
    return cell


def format_cell(cell):
    return ";".join(f"{a}={s}" for a, s in cell.items())


def cell_closed(cell):
    """Closed only when every runner's state is neither `open` nor `pending:`."""
    return all(state_kind(s) not in ("open", "pending") for s in cell.values())


@dataclass
class CovRow:
    item: str
    section: str
    expected: dict
    edge: dict
    error: dict

    def cells(self):
        return [getattr(self, c) for c in COV_CELLS]

    @property
    def focus(self):
        return self.item.startswith(FOCUS_TAG)


@dataclass
class Coverage:
    enumeration: str
    rows: list = field(default_factory=list)


def parse_coverage(text):
    m = re.search(r"^enumeration:\s*(partial|complete)\s*$", text, re.M)
    if not m:
        raise XtError("COVERAGE.md: missing `enumeration: partial|complete` header")
    rows = []
    for r in parse_table(text, COV_COLS, "COVERAGE.md"):
        rows.append(
            CovRow(r["item"], r["section"], *[parse_cell(r[c]) for c in COV_CELLS])
        )
    return Coverage(m.group(1), rows)


def write_coverage(cov):
    rows = [
        {
            "item": r.item,
            "section": r.section,
            **{c: format_cell(getattr(r, c)) for c in COV_CELLS},
        }
        for r in cov.rows
    ]
    return f"enumeration: {cov.enumeration}\n\n" + write_table(COV_COLS, rows)


def row_closed(row):
    return all(cell_closed(c) for c in row.cells())


def _row_class(row):
    if not row_closed(row):
        return "open"
    kinds = {state_kind(s) for c in row.cells() for s in c.values()}
    return "na" if kinds == {"N/A"} else "known" if kinds == {"known"} else "closed"


def coverage_counts(cov):
    """Row counts for STATE.tsv and the cycle report.

    A row is `open` unless every cell is closed; a closed row is `na` when all its
    states are `N/A:`, `known` when all are `known:`, else `closed`. `focus_open` counts
    open focus rows.
    """
    n = {"open": 0, "closed": 0, "known": 0, "na": 0, "focus_open": 0}
    for r in cov.rows:
        k = _row_class(r)
        n[k] += 1
        if k == "open" and r.focus:
            n["focus_open"] += 1
    return n


def lane_closed(cov):
    """Closed only with a COVERAGE.md that is `enumeration: complete` and has no open cell.

    A missing file (`cov` is None) and `enumeration: partial` both count as open.
    """
    return (
        cov is not None
        and cov.enumeration == "complete"
        and all(row_closed(r) for r in cov.rows)
    )


def missing_sections(cov, sections):
    """Checklist section ids that no row names (an `N/A:` row counts as naming it)."""
    named = {r.section for r in cov.rows}
    return [s for s in sections if s not in named]


# Carry-over and focus seeding
def strip_focus(item):
    return item[len(FOCUS_TAG) :] if item.startswith(FOCUS_TAG) else item


def _ledger_by_test(ledger):
    return {r["test"]: r for r in ledger if r["test"]}


def _ledger_fixed(row):
    return row["status"].startswith("FIXED@")


def carry_over(cov, ledger, decisions):
    """The next run's starting coverage from the newest earlier one.

    Per cell state: `open` stays; `probe:` stays (regress re-runs it); `pending:` ->
    `open`; `issue:<draft>` -> `known:<XT-id>` when a non-FIXED ledger entry's `test` is
    that draft, else `open`; `known:XT-n` stays unless that entry is absent or FIXED
    (other refs stay); `decision:<id>` stays until DECISIONS.md answers it; `N/A:`
    stays. `[focus] ` tags are stripped and the result is `enumeration: partial`.
    """
    by_test = _ledger_by_test(ledger)
    by_id = {r["id"]: r for r in ledger}

    def carry(state):
        kind = state_kind(state)
        value = state.partition(":")[2]
        if kind == "pending":
            return "open"
        if kind == "issue":
            e = by_test.get(value)
            return f"known:{e['id']}" if e and not _ledger_fixed(e) else "open"
        if kind == "known" and re.fullmatch(r"XT-\d+", value):
            e = by_id.get(value)
            return state if e and not _ledger_fixed(e) else "open"
        if kind == "decision":
            return "open" if decision_answered(decisions, value) else state
        return state

    rows = [
        CovRow(
            strip_focus(r.item),
            r.section,
            *[{a: carry(s) for a, s in c.items()} for c in r.cells()],
        )
        for r in cov.rows
    ]
    return Coverage("partial", rows)


def seed_focus(cov, items, arches):
    """Seed focus rows into `cov` in place; returns (reopened, added).

    A matching row (same item text, tag ignored) is tagged and every cell state is set
    to `open` except `N/A:`, `known:` and `decision:`. An item with no row is appended as
    an open row on `arches` with section `-`.
    """
    reopened = added = 0
    for item in items:
        row = next((r for r in cov.rows if strip_focus(r.item) == item), None)
        if row is None:
            open_cell = {a: "open" for a in arches}
            cov.rows.append(
                CovRow(
                    FOCUS_TAG + item,
                    "-",
                    dict(open_cell),
                    dict(open_cell),
                    dict(open_cell),
                )
            )
            added += 1
            continue
        row.item = FOCUS_TAG + item
        for cell in row.cells():
            for a, s in cell.items():
                if state_kind(s) not in ("N/A", "known", "decision"):
                    cell[a] = "open"
        reopened += 1
    return reopened, added


# scope/focus.md
@dataclass
class Focus:
    adjust: int = 0
    reason: str = ""
    items: list = field(default_factory=list)


def parse_focus(text):
    """`## <lane>` sections with `adjust: +1|0|-1 <reason>` and `- <item>` lines -> {lane: Focus}."""
    out, cur = {}, None
    for ln in text.splitlines():
        if not ln.strip() or ln.startswith("# "):
            continue
        m = re.fullmatch(r"##\s+(\S+)\s*", ln)
        if m:
            if m.group(1) in out:
                raise XtError(f"focus.md: duplicate section {m.group(1)!r}")
            cur = out[m.group(1)] = Focus()
            continue
        if cur is None:
            raise XtError(f"focus.md: line outside a `## <lane>` section: {ln!r}")
        m = re.fullmatch(r"adjust:\s*([+-]?[01])(?:\s+(.*?))?\s*", ln)
        if m:
            cur.adjust, cur.reason = int(m.group(1)), m.group(2) or ""
            if cur.adjust and not cur.reason:
                raise XtError(f"focus.md: adjust {m.group(1)} needs a reason")
            continue
        m = re.fullmatch(r"-\s+(.*\S)\s*", ln)
        if not m:
            raise XtError(f"focus.md: unrecognised line {ln!r}")
        cur.items.append(m.group(1))
    return out


def write_focus(focus):
    out = []
    for lane, f in focus.items():
        out.append(f"## {lane}\n")
        out.append(
            f"adjust: {f.adjust:+d}".replace("+0", "0")
            + (f" {f.reason}" if f.reason else "")
        )
        out.extend(f"- {i}" for i in f.items)
        out.append("")
    return "\n".join(out)


# scope/digest.md
DIGEST_COLS = "lane kind tier score commits prs".split()


def write_digest(rows, head="", start="", note=""):
    """`rows` dicts keyed by DIGEST_COLS -> `scope/digest.md` text."""
    lines = ["# Scope digest", ""]
    if head:
        lines.append(f"window: {start[:12] or 'none'}..{head[:12]}")
    if note:
        lines.append(f"note: {note}")
    return "\n".join(lines) + "\n\n" + write_table(DIGEST_COLS, rows)


def parse_digest(text):
    rows = parse_table(text, DIGEST_COLS, "digest.md")
    for r in rows:
        if r["tier"] not in TIERS:
            raise XtError(f"digest.md {r['lane']}: tier {r['tier']!r} not in {TIERS}")
        if r["kind"] not in KINDS:
            raise XtError(f"digest.md {r['lane']}: kind {r['kind']!r}")
        r["score"] = _int(r["score"], f"digest.md {r['lane']} score")
    return rows


# LEDGER.md, DECISIONS.md, DEVICE-QUEUE.md, ENVELOPE.md, gate progress, outcomes

LEDGER_COLS = "id title severity reachable lane status arches introduced window test known-ref".split()
KNOWN_BLACKBOX_COLS = [c for c in LEDGER_COLS if c not in ("introduced", "window")]
DECISION_COLS = "id question ruling grounding lanes".split()
QUEUE_COLS = "request lane test arch variant runner status job".split()
ENVELOPE_COLS = "runner approved walltime at_once tester_share orch_share tester_used orch_used".split()
ENVELOPE_INTS = "approved at_once tester_share orch_share tester_used orch_used".split()
PROGRESS_COLS = "draft runner variant state job updated".split()
PROGRESS_STATES = ("queued", "running", "done", "reconciled")
OUTCOME_COLS = "test head arch variant outcome seconds log".split()
OUTCOMES = ("PASS", "FAIL", "SKIP", "ERROR")
RUNS_COLS = "run head since window_start date cycles lanes_worked findings".split()
CANDIDATE_COLS = "lane entry_point observation arch".split()


def parse_ledger(text):
    return parse_table(text, LEDGER_COLS, "LEDGER.md")


def write_ledger(rows):
    return write_table(LEDGER_COLS, rows)


class ArchState(NamedTuple):
    arch: str
    state: str  # OPEN | PASS | NOT-RUN
    reason: str
    head: str


def parse_arches(value):
    """`gfx942:OPEN@abc,gfx950:NOT-RUN skip@abc` -> [ArchState]."""
    out = []
    for part in filter(None, (p.strip() for p in value.split(","))):
        arch, _, rest = part.partition(":")
        body, at, head = rest.rpartition("@")
        state, _, reason = body.partition(" ")
        if not (arch and at and head) or state not in ("OPEN", "PASS", "NOT-RUN"):
            raise XtError(f"bad arches entry {part!r}: want <arch>:<state>@<head12>")
        out.append(ArchState(arch, state, reason, head))
    return out


def parse_decisions(text):
    return parse_table(text, DECISION_COLS, "DECISIONS.md")


def decision_answered(decisions, decision_id):
    """Answered when DECISIONS.md has the id with a non-empty ruling."""
    return any(d["id"] == decision_id and d["ruling"] for d in decisions)


def parse_queue(text):
    return parse_table(text, QUEUE_COLS, "DEVICE-QUEUE.md")


def parse_envelope(text):
    rows = parse_table(text, ENVELOPE_COLS, "ENVELOPE.md")
    for r in rows:
        for c in ENVELOPE_INTS:
            r[c] = _int(r[c] or "0", f"ENVELOPE.md {r['runner']} {c}")
    return rows


def write_envelope(rows):
    return write_table(ENVELOPE_COLS, rows)


def parse_progress(text):
    rows = parse_tsv(text, PROGRESS_COLS, "gate/progress.tsv")
    for r in rows:
        if r["state"] not in PROGRESS_STATES:
            raise XtError(f"gate/progress.tsv {r['draft']}: bad state {r['state']!r}")
    return rows


def write_progress(rows):
    return write_tsv(PROGRESS_COLS, rows)


def parse_outcomes(text):
    """`outcomes.tsv` (no header row, 7 columns) -> list of dicts."""
    rows = []
    for ln in filter(str.strip, text.splitlines()):
        cells = ln.split("\t")
        if len(cells) != len(OUTCOME_COLS):
            raise XtError(
                f"outcomes.tsv: {len(cells)} columns, want {len(OUTCOME_COLS)}: {ln!r}"
            )
        r = dict(zip(OUTCOME_COLS, cells))
        if r["outcome"] not in OUTCOMES:
            raise XtError(f"outcomes.tsv {r['test']}: bad outcome {r['outcome']!r}")
        rows.append(r)
    return rows


def split_test(test):
    """`<lane>/<name>` -> (lane, name), the join key of outcomes, ledger and coverage."""
    lane, sep, name = test.partition("/")
    if not sep or not lane or not name:
        raise XtError(f"test {test!r}: want <lane>/<name>")
    return lane, name


def draft_matches(draft, name):
    """True when the outcome test `name` (without its lane) belongs to the draft `draft`.

    A draft is either the gtest suite `<draft>` (outcome names `<draft>.<Case>`, any number of
    cases, including the listing failure `<draft>.listing`) or the pytest function
    `test_<draft>` (outcome names `test_<draft>`, `test_<draft>[<id>]`, and the collection
    failure `test_<draft>.collect`). `build`, the row of a lane that failed to build, belongs to
    every draft of the lane. A name that only shares the prefix (`<draft>2.x`, `test_<draft>x`)
    does not match. Probe names (`probe:<name>` cells) are not drafts and join by equality.
    """
    return (
        name == "build"
        or name.startswith(draft + ".")
        or name in ("test_" + draft, f"test_{draft}.collect")
        or name.startswith("test_" + draft + "[")
    )


def parse_runner_list(text):
    """A runner's `list` (or `submit`) output, `<job> [<state> [<name>]]` per line -> [(job, state)]."""
    out = []
    for ln in filter(str.strip, text.splitlines()):
        job, _, rest = ln.strip().partition(" ")
        if "/" in job or job.startswith("."):
            raise XtError(f"runner printed no usable job id: {ln.strip()!r}")
        out.append((job, rest.split()[0] if rest.strip() else ""))
    return out


# Lane brief
class LaneBrief(NamedTuple):
    frontmatter: dict
    sections: list


def _split_list(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += 1 if ch in "{[" else -1 if ch in "}]" else 0
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return [p.strip().strip("'\"") for p in parts + [cur] if p.strip()]


def _frontmatter(text, path):
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise XtError(f"{path}: no frontmatter")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise XtError(f"{path}: unterminated frontmatter") from None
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
            raise XtError(f"{path}: bad frontmatter line {ln!r}")
        key, val = m.group(1), m.group(2)
        if val == "":
            fm[key] = []
        elif val.startswith("[") and val.endswith("]"):
            fm[key] = _split_list(val[1:-1])
        else:
            fm[key] = val.strip("'\"")
    return fm, "\n".join(lines[end + 1 :])


def _property_ids(path):
    ids = []
    for ln in read_text(path, "property checklist").splitlines():
        m = re.fullmatch(r"###\s+(.*\S)\s*", ln)
        if m:
            tok = m.group(1).strip("`").strip()
            ids.append(slug(tok) if re.search(r"\s", tok) else tok)
    if not ids:
        raise XtError(f"{path}: no `###` property headings")
    return ids


def _matrix_engines(path):
    lines = read_text(path, "provider page").splitlines()
    start = next(
        (
            i
            for i, ln in enumerate(lines)
            if re.fullmatch(r"##\s+Condensed matrix\s*", ln)
        ),
        None,
    )
    if start is None:
        raise XtError(f"{path}: no `## Condensed matrix` section")
    table = []
    for ln in lines[start + 1 :]:
        if ln.lstrip().startswith("|"):
            table.append(_split_row(ln))
        elif table:
            break
    table = [r for r in table if not all(re.fullmatch(r":?-+:?", c) for c in r if c)]
    if len(table) < 1:
        raise XtError(f"{path}: no table under `## Condensed matrix`")
    if table[0][0].strip("`* ").lower() == "property":
        cells = table[0][1:]
    else:
        cells = [r[0] for r in table[1:]]
    engines = []
    for c in cells:
        s = slug(c.replace("`", ""))
        if s and s not in engines:
            engines.append(s)
    if not engines:
        raise XtError(f"{path}: no engines in the condensed matrix")
    return engines


def _plugin_bullets(path, provider):
    """Second-level bullets under the `### Available Plugins` entry linking `dnn-providers/<provider>/`."""
    inside, current, indent, texts = False, False, None, []
    for ln in read_text(path, "OperationSupport").splitlines():
        if re.match(r"#{1,3}\s+Available Plugins\s*$", ln):
            inside = True
        elif inside and re.match(r"#{1,6}\s", ln):
            break
        elif inside and re.match(r"[-*]\s", ln):
            indent = None
            current = any(
                f"dnn-providers/{provider}/" in t
                for t in re.findall(r"\]\(([^)]*)\)", ln)
            )
        elif inside and current and (m := re.match(r"(\s+)[-*]\s+(.*\S)", ln)):
            indent = len(m.group(1)) if indent is None else indent
            if len(m.group(1)) == indent:
                texts.append(m.group(2))
    return texts


def parse_lane_brief(path, hazard_dir=None, operation_support=None):
    """Read `lanes/<id>.md` -> LaneBrief(frontmatter, section ids).

    `brief` lanes list their sections as `### <id>.<n> <title>` headings under
    `## Checklist`. `hazard-knowledge` lanes take them from `hazard_dir`
    (`<id>.<property-id>.<engine-slug>`, one per property x engine) or, when it is None,
    from `operation_support` (`<id>.<slug of the bullet text>`).
    """
    fm, body = _frontmatter(read_text(path, "lane brief"), path)
    for key in ("id", "kind", "risk", "paths", "start", "checklist-source"):
        if key not in fm or fm[key] in ("", []):
            raise XtError(f"{path}: frontmatter lacks `{key}`")
    if "surface" not in fm and "area" not in fm:
        raise XtError(f"{path}: frontmatter needs `surface` or `area`")
    if fm["kind"] not in BRIEF_KINDS:
        raise XtError(f"{path}: kind {fm['kind']!r} not in {BRIEF_KINDS}")
    fm["risk"] = _int(fm["risk"], f"{path}: risk")
    for key in ("paths", "start"):
        if not isinstance(fm[key], list):
            fm[key] = [fm[key]]
    lane = fm["id"]
    src = fm["checklist-source"]
    if src == "brief":
        m = re.search(r"^##\s+Checklist\s*$(.*?)(?=^##\s|\Z)", body, re.M | re.S)
        heads = re.findall(r"^###\s+(\S+)\s+\S.*$", m.group(1), re.M) if m else []
        if not heads:
            raise XtError(
                f"{path}: no `### {lane}.<n> <title>` sections under `## Checklist`"
            )
        bad = [h for h in heads if not re.fullmatch(re.escape(lane) + r"\.\d+", h)]
        if bad or len(set(heads)) != len(heads):
            raise XtError(
                f"{path}: checklist ids must be unique `{lane}.<n>`: {bad or heads}"
            )
        return LaneBrief(fm, heads)
    if src != "hazard-knowledge":
        raise XtError(f"{path}: checklist-source {src!r} is not brief|hazard-knowledge")
    provider = fm.get("provider", "")
    if not provider:
        raise XtError(f"{path}: hazard-knowledge lane lacks `provider`")
    if hazard_dir is not None:
        hd = Path(hazard_dir)
        engines = _matrix_engines(hd / "providers" / f"{provider}.md")
        sections = [
            f"{lane}.{p}.{e}"
            for p in _property_ids(hd / "property-checklist.md")
            for e in engines
        ]
    elif operation_support is not None:
        sections = []
        for t in _plugin_bullets(operation_support, provider):
            s = slug(re.split(r"[:(]", t, 1)[0])
            if s and f"{lane}.{s}" not in sections:
                sections.append(f"{lane}.{s}")
    else:
        raise XtError(
            f"{path}: hazard-knowledge lane needs a hazard directory or OperationSupport.md"
        )
    if not sections:
        raise XtError(f"{path}: no checklist sections found for provider {provider!r}")
    return LaneBrief(fm, sections)


# resume

ACTION_NAMES = {"awaiting-user": "ask-user", "closed": "none"}  # phase -> action
ACTIONS = {
    "host-check": "verify the host provides subagents and agent cancel; stop the run if not",
    "pin": "pin head, create the run files, copy harness-common and SMOKE, then set STATUS to cycle 0 awaiting-envelope",
    "install": "build or verify the install at head, then set STATUS to cycle 0 prepare",
    "prepare": "run `prepare` on each runner, then set STATUS to smoke",
    "smoke": "run the smoke lane on each runner; a failure stops the run",
    "scope": "run xt_scope.py when since is set, scouts write scope/focus-<group>.md, merge them with xt_scope.py merge-focus, seed-focus; then STATUS regress",
    "regress": "re-run carried probe tests and ledger tests per runner, then STATUS cycle 1 testing wave 1",
    "triage": "run triage for newly confirmed findings; then set STATUS to testing wave {wave} (waves count across the run) or awaiting-user",
    "ask-user": "present c<N>/REPORT.md; the user chooses continue, expand or stop",
    "none": "run is closed",
    "request-envelope": "ask the user to approve c{cyc} envelope for: {missing}",
    "advance": "envelope in place; set STATUS to cycle {cyc} {nxt}",
    "handle-overrun": "cancel each lane's agent if live, reset the lane to its checkpoint, mark it idle; then repeat this phase",
    "continue-gate": "{open} gate rows not reconciled; resume them, then reconcile list vs jobs/",
    "finish-gate": "reconcile runner lists, rewrite known-blackbox.md, set STATUS to triage",
    "spawn-testers": "wave {wave} is allocated; spawn testers for {lanes} and record each with xt_allocate.py lane-state",
    "wait-testers": "testers are live within their deadline",
    "begin-gate": "wave {wave} is worked; set STATUS to gating wave {wave}",
    "allocate": "run xt_allocate.py wave --wave {wave}, then spawn testers",
}


def _read_optional(path, parse):
    return parse(read_text(path)) if Path(path).exists() else None


def _needs_envelope(pin):
    described = describe_map(pin)
    return [
        n
        for n in (parse_runner(r).name for r in pin.get("runners", []))
        if described.get(n, {}).get("approval", "per-cycle") == "per-cycle"
    ]


def _overruns(rows, phase, live, now, grace):
    """`<lane> <reason>` for each lane the orchestrator must reset."""
    out = []
    for r in rows:
        if r["state"] == "overrun":
            reason = "marked"
        elif r["state"] != "testing":
            continue
        elif not r["agent"]:
            reason = "no-agent" if phase == "gating" else ""
        elif r["agent"] not in live:
            reason = "agent-not-live"
        elif r["deadline"] and now > parse_time(r["deadline"]) + grace:
            reason = "past-deadline"
        else:
            reason = ""
        if reason:
            out.append(f"{r['lane']} {reason}")
    return out


def _act(out, action, **kw):
    out["action"], out["detail"] = action, ACTIONS[action].format(**kw)


def resume(run_dir, live=(), now=None):
    """Next action for the run in `run_dir`; `live` are the agent ids the host reports live.

    Returns a dict: run, status, action, detail, overrun (list of "lane reason"),
    queue_open, gate_open. A `testing` lane without an agent id is allocated but not yet
    recorded (`spawn-testers`). Waves count across the whole run.
    """
    d = Path(run_dir)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    st = parse_status(read_text(d / "STATUS", "STATUS"))
    pin = (
        parse_pin(read_text(d / "PIN.md", "PIN.md")) if (d / "PIN.md").exists() else {}
    )
    cyc = max(st.cycle, 1)
    queue = _read_optional(d / "DEVICE-QUEUE.md", parse_queue) or []
    gate = _read_optional(d / f"c{cyc}" / "gate" / "progress.tsv", parse_progress) or []
    state = _read_optional(d / "STATE.tsv", parse_state)
    rows = state.rows if state else []
    last_wave = max((r["last_wave"] for r in rows), default=0)
    out = {
        "run": d.name,
        "status": format_status(st).strip(),
        "queue_open": sum(1 for q in queue if q["status"] != "done"),
        "gate_open": sum(1 for g in gate if g["state"] != "reconciled"),
        "overrun": [],
    }
    if st.phase in ("testing", "gating"):
        if state is None:
            raise XtError(f"STATE.tsv missing in phase {st.phase}")
        grace = parse_duration(pin.get("grace", "15 min"))
        out["overrun"] = _overruns(rows, st.phase, set(live), now, grace)
    if st.phase == "awaiting-envelope":
        env = _read_optional(d / f"c{cyc}" / "ENVELOPE.md", parse_envelope) or []
        missing = [
            n for n in _needs_envelope(pin) if n not in {e["runner"] for e in env}
        ]
        nxt = f"prepare if expand added runners, else testing wave {last_wave + 1}"
        if missing:
            _act(out, "request-envelope", cyc=cyc, missing=" ".join(missing))
        else:
            _act(out, "advance", cyc=st.cycle, nxt="install" if st.cycle == 0 else nxt)
    elif st.phase in ("testing", "gating"):
        lanes = " ".join(
            r["lane"] for r in rows if r["state"] == "testing" and not r["agent"]
        )
        if out["overrun"]:
            _act(out, "handle-overrun")
        elif st.phase == "gating" and out["gate_open"]:
            _act(out, "continue-gate", open=out["gate_open"])
        elif st.phase == "gating":
            _act(out, "finish-gate")
        elif lanes:
            _act(out, "spawn-testers", wave=st.wave, lanes=lanes)
        elif any(r["state"] == "testing" for r in rows):
            _act(out, "wait-testers")
        elif last_wave >= st.wave:
            _act(out, "begin-gate", wave=st.wave)
        else:
            _act(out, "allocate", wave=st.wave)
    else:
        _act(out, ACTION_NAMES.get(st.phase, st.phase), wave=st.wave + 1)
    return out


# Command line
def cmd_carryover(a):
    """Write the next run's starting coverage from an earlier COVERAGE.md."""
    cov = parse_coverage(read_text(a.coverage, "coverage"))
    ledger = _read_optional(a.ledger, parse_ledger) if a.ledger else None
    decisions = _read_optional(a.decisions, parse_decisions) if a.decisions else None
    text = write_coverage(carry_over(cov, ledger or [], decisions or []))
    if a.out:
        atomic_write(a.out, text)
        print(f"carryover: wrote {a.out}")
    else:
        sys.stdout.write(text)


def cmd_seed_focus(a):
    """Seed one lane's focus rows from scope/focus.md into its COVERAGE.md."""
    focus = parse_focus(read_text(a.focus, "focus file"))
    if a.lane not in focus:
        raise XtError(f"no `## {a.lane}` section in {a.focus}")
    path = Path(a.coverage)
    cov = _read_optional(path, parse_coverage) or Coverage("partial")
    arches = list(a.arch)
    if not arches:
        arches = [x for r in cov.rows for c in r.cells() for x in c]
        arches = list(dict.fromkeys(arches))
    if not arches and focus[a.lane].items:
        raise XtError(
            "no arches known: pass --arch or seed a coverage file that has rows"
        )
    reopened, added = seed_focus(cov, focus[a.lane].items, arches)
    atomic_write(a.out or path, write_coverage(cov))
    print(f"seed-focus {a.lane}: reopened {reopened}, added {added}")


def cmd_resume(a):
    """Print the next action for a run directory."""
    now = parse_time(a.now) if a.now else None
    r = resume(a.run_dir, a.live, now)
    for k in ("run", "status", "action", "detail", "queue_open", "gate_open"):
        print(f"{k}: {r[k]}")
    for o in r["overrun"]:
        print(f"overrun: {o}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("carryover", help=cmd_carryover.__doc__)
    s.add_argument("coverage")
    s.add_argument("--ledger")
    s.add_argument("--decisions")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_carryover)
    s = sub.add_parser("seed-focus", help=cmd_seed_focus.__doc__)
    s.add_argument("coverage")
    s.add_argument("focus")
    s.add_argument("lane")
    s.add_argument("--arch", action="append", default=[])
    s.add_argument("--out")
    s.set_defaults(fn=cmd_seed_focus)
    s = sub.add_parser("resume", help=cmd_resume.__doc__)
    s.add_argument("run_dir")
    s.add_argument("--live", action="append", default=[], metavar="AGENT_ID")
    s.add_argument(
        "--now", default=os.environ.get("XT_NOW"), help="UTC time override (or XT_NOW)"
    )
    s.set_defaults(fn=cmd_resume)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except XtError as e:
        print(f"{SCRIPT} {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
