#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare a bundle run and a model runner run of one engine, per setting value.

Bundle side: the gtest XML of hipdnn_integration_tests. A passed test is accepted, a failed
test is failed, and a skipped test is declined (its skip message is kept). The script reads
setting values for a bundle test from the PoC case table (--levels) when the test name ends
with a PoC case key, and else from the tokens of the test name. Settings that it cannot read
for a test are listed as such.

Model runner side: records.jsonl. Causes accepted and unclaimed_support count as accepted,
declined and late_decline as declined; every FAIL counts as failed; SKIPPED and
NOT_CHECKED_SIZE count as other. A bundle
test that the harness skips as unverifiable counts as other.

With --model, the report also lists the values that differ from the plain base of the model,
and for each value accepted by the bundles only, the fewest settings that a runner case
holding the value changes from the plain base.

Output: a Markdown report. Exit code 0 means success, 2 a usage or read error.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

KEY_RE = re.compile(r"([0-9a-f]{16})$")
OUTCOMES = ("accepted", "declined", "failed", "other")

# Test-name tokens of the bundles that do not come from the PoC case table.
NAME_TOKENS = {
    "bhsd": ("dim_order_q", "bhsd"),
    "bshd": ("dim_order_q", "bshd"),
    "bf16": ("dtype_q", "bf16"),
    "fp16": ("dtype_q", "fp16"),
    "fp32": ("dtype_q", "fp32"),
    "causal": ("causal_mask", "present"),
    "nomask": ("causal_mask", "absent"),
    "stats": ("stats_output", "requested"),
    "batch": ("batch_packing", "padded"),
    "group": ("batch_packing", "ragged"),
    "alibi": ("alibi", "present"),
    "gqa": ("k_head_sharing", "gqa"),
    "mqa": ("k_head_sharing", "mqa"),
}
HEAD_DIM_RE = re.compile(r"^hd(\d+)$")


def runner_outcome(record):
    cause = record.get("cause", "")
    if record.get("verdict") == "FAIL":
        return "failed"
    if cause in ("accepted", "unclaimed_support"):
        return "accepted"
    if cause in ("declined", "late_decline"):
        return "declined"
    return "other"


def load_records(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            values = dict(
                pair.split("=", 1)
                for pair in record.get("values", "").split(",")
                if pair
            )
            out.append((record, values, runner_outcome(record)))
    return out


def load_levels(path, keys):
    """Map case key to {axis: value} for the keys asked for."""
    table = {}
    if not path:
        return table
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("case_key", "")
            if key in keys:
                table[key] = {k: v for k, v in row.items() if v not in ("", "-")}
    return table


FILE_LINE_RE = re.compile(r"^\S+:\d+$")
QUOTED_RE = re.compile(r'"[^"]*"')


def skip_message(text):
    """The first line after gtest's file:line line, with quoted paths replaced."""
    lines = text.strip().splitlines()
    if lines and FILE_LINE_RE.match(lines[0]):
        lines = lines[1:]
    return QUOTED_RE.sub('"<path>"', lines[0]) if lines else ""


def bundle_outcome(testcase):
    if testcase.find("failure") is not None or testcase.find("error") is not None:
        return "failed", ""
    skipped = testcase.find("skipped")
    if skipped is not None or testcase.get("result") == "skipped":
        message = skip_message(
            (skipped.get("message", "") if skipped is not None else "") or ""
        )
        if message.startswith("Unverifiable"):
            return "other", message
        return "declined", message
    if testcase.get("status") == "notrun":
        return "other", "not run"
    return "accepted", ""


def load_bundle_tests(path):
    root = ET.parse(path).getroot()
    tests = []
    for testcase in root.iter("testcase"):
        name = f"{testcase.get('classname', '')}.{testcase.get('name', '')}"
        outcome, message = bundle_outcome(testcase)
        tests.append((name, outcome, message, float(testcase.get("time", "0") or 0)))
    return tests


def values_from_name(name):
    values = {}
    for token in re.split(r"[._/]+", name):
        low = token.lower()
        if low in NAME_TOKENS:
            axis, value = NAME_TOKENS[low]
            values.setdefault(axis, value)
        match = HEAD_DIM_RE.match(low)
        if match:
            values.setdefault("head_dim_qk", "d" + match.group(1))
            values.setdefault("head_dim_v", "d" + match.group(1))
    return values


def tally(rows, axes):
    """rows: (values, outcome). Return {axis: {value: {outcome: n}}} and unread counts."""
    table = {axis: defaultdict(lambda: defaultdict(int)) for axis in axes}
    unread = defaultdict(int)
    for values, outcome in rows:
        for axis in axes:
            if axis in values:
                table[axis][values[axis]][outcome] += 1
            else:
                unread[axis] += 1
    return table, unread


AXIS_RE = re.compile(r"^\s*- id: (\S+)\s*$")
BASE_RE = re.compile(r"^\s+base: (\S+)\s*$")


def plain_base(path):
    """{axis: base value} from the axes list of a model.yaml."""
    base = {}
    axis = None
    in_axes = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if re.match(r"^\S", line):
                in_axes = line.startswith("axes:")
                axis = None
                continue
            if not in_axes:
                continue
            m = AXIS_RE.match(line)
            if m:
                axis = m.group(1)
                continue
            m = BASE_RE.match(line)
            if m and axis is not None and axis not in base:
                base[axis] = m.group(1)
    return base


def changes_from_base(values, base):
    return sum(
        1 for axis, value in values.items() if axis in base and base[axis] != value
    )


def tree_bytes(paths):
    total = 0
    files = 0
    for path in paths:
        p = Path(path)
        items = [p] if p.is_file() else [q for q in p.rglob("*") if q.is_file()]
        for q in items:
            total += q.stat().st_size
            files += 1
    return total, files


def fmt(counts):
    return "/".join(str(counts.get(o, 0)) for o in OUTCOMES[:3])


def report(args):
    records = load_records(args.records)
    tests = load_bundle_tests(args.bundle_xml)
    keys = {m.group(1) for name, *_ in tests if (m := KEY_RE.search(name))}
    levels = load_levels(args.levels, keys)

    axes = []
    for _, values, _ in records:
        for axis in values:
            if axis not in axes:
                axes.append(axis)

    runner_rows = [(values, outcome) for _, values, outcome in records]
    bundle_rows = []
    from_table = 0
    for name, outcome, _, _ in tests:
        match = KEY_RE.search(name)
        if match and match.group(1) in levels:
            bundle_rows.append((levels[match.group(1)], outcome))
            from_table += 1
        else:
            bundle_rows.append((values_from_name(name), outcome))

    runner_table, _ = tally(runner_rows, axes)
    bundle_table, bundle_unread = tally(bundle_rows, axes)

    def totals(rows):
        counts = defaultdict(int)
        for _, outcome in rows:
            counts[outcome] += 1
        return counts

    rt, bt = totals(runner_rows), totals(bundle_rows)
    lines = [
        "# Model runner vs bundles: per setting value",
        "",
        f"Engine `{args.engine}`, GPU `{args.gpu}`, tier quick.",
        "",
        "Counts are accepted/declined/failed. Bundle side: passed = accepted, skipped = "
        "declined, failed = failed. Runner side: the record cause.",
        "",
        "## Totals",
        "",
        "| Side | Cases | Accepted | Declined | Failed | Other | Wall s | Repository bytes (files) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    bundle_bytes = tree_bytes(args.bundle_paths) if args.bundle_paths else (0, 0)
    model_bytes = tree_bytes(args.model_paths) if args.model_paths else (0, 0)
    lines.append(
        f"| bundles | {len(bundle_rows)} | {bt['accepted']} | {bt['declined']} | {bt['failed']} "
        f"| {bt['other']} | {args.bundle_seconds} | {bundle_bytes[0]} ({bundle_bytes[1]}) |"
    )
    lines.append(
        f"| model runner | {len(runner_rows)} | {rt['accepted']} | {rt['declined']} | "
        f"{rt['failed']} | {rt['other']} | {args.runner_seconds} | {model_bytes[0]} "
        f"({model_bytes[1]}) |"
    )
    lines += [
        "",
        f"Bundle tests with values from the PoC case table: {from_table} of {len(tests)}; "
        "the others give only the settings in their names.",
        "",
        "## Per setting value",
        "",
        "| Setting | Value | Runner a/d/f | Bundles a/d/f | Accepted on one side only |",
        "|---|---|---|---|---|",
    ]
    for axis in axes:
        values = list(runner_table[axis].keys())
        for value in bundle_table[axis]:
            if value not in values:
                values.append(value)
        for value in values:
            r = runner_table[axis].get(value, {})
            b = bundle_table[axis].get(value, {})
            ra, ba = r.get("accepted", 0), b.get("accepted", 0)
            note = ""
            if ra and not ba:
                note = "runner"
            elif ba and not ra:
                note = "bundles"
            lines.append(f"| {axis} | {value} | {fmt(r)} | {fmt(b)} | {note} |")
    lines += [
        "",
        "## Settings not read from the bundle side",
        "",
        "| Setting | Bundle tests without a value |",
        "|---|---|",
    ]
    for axis in axes:
        if bundle_unread.get(axis):
            lines.append(f"| {axis} | {bundle_unread[axis]} of {len(tests)} |")
    declines = defaultdict(int)
    for _, outcome, message, _ in tests:
        if outcome == "declined":
            declines[message[:100]] += 1
    lines += ["", "## Bundle skip messages", "", "| Count | Message |", "|---|---|"]
    for message, n in sorted(declines.items(), key=lambda x: -x[1]):
        lines.append(f"| {n} | {message.replace('|', '/')} |")
    if args.model:
        base = plain_base(args.model)
        both = 0
        one_side = []
        for axis in axes:
            values = set(runner_table[axis]) | set(bundle_table[axis])
            for value in sorted(values):
                if base.get(axis) == value:
                    continue
                ra = runner_table[axis].get(value, {}).get("accepted", 0)
                ba = bundle_table[axis].get(value, {}).get("accepted", 0)
                if ra and ba:
                    both += 1
                elif ba:
                    held = [v for v, _ in runner_rows if v.get(axis) == value]
                    fewest = min(
                        (changes_from_base(v, base) for v in held), default=None
                    )
                    one_side.append((axis, value, len(held), fewest))
        lines += [
            "",
            "## Values that differ from the plain base",
            "",
            f"Accepted on both sides: {both}. Accepted by the bundles only: {len(one_side)}.",
            "",
            "| Setting | Value | Runner cases holding it | Fewest settings changed from the base |",
            "|---|---|---|---|",
        ]
        for axis, value, held, fewest in one_side:
            lines.append(
                f"| {axis} | {value} | {held} | {'-' if fewest is None else fewest} |"
            )
    failed = [name for name, outcome, _, _ in tests if outcome == "failed"]
    if failed:
        lines += ["", "## Failed bundle tests", ""] + [f"- `{n}`" for n in failed]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-xml", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument(
        "--levels", help="PoC case table (test-plans/sdpa-fwd/levels.csv)"
    )
    parser.add_argument("--model", help="model.yaml, for the plain-base table")
    parser.add_argument("--bundle-paths", nargs="*", default=[])
    parser.add_argument("--model-paths", nargs="*", default=[])
    parser.add_argument("--bundle-seconds", default="?")
    parser.add_argument("--runner-seconds", default="?")
    parser.add_argument("--engine", default="?")
    parser.add_argument("--gpu", default="?")
    parser.add_argument("--output", help="write the report here instead of stdout")
    args = parser.parse_args(argv)
    try:
        text = report(args)
    except (OSError, ValueError, ET.ParseError) as e:
        print(f"compare_bundles: {e}", file=sys.stderr)
        return 2
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
