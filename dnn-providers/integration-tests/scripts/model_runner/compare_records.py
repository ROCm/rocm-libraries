#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare two hipdnn_model_runner_tests run-record files (JSON lines).

The records match when both files hold the same records in the same order. With
--ignore-times, the timing fields are not compared. Exit code 0 means a match, 1 a
difference, 2 a usage or read error.

An argument may also be a report directory, or the records.jsonl path in it, of a sharded
run. The runner then wrote records.<k>of<N>.jsonl files; they are read together and ordered
by position, so the run compares like an unsharded one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TIME_FIELDS = ("wall_ms",)
SHARD_FILE = re.compile(r"records\.(\d+)of(\d+)\.jsonl")


def load_records(path, ignore_times):
    records = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{number}: not JSON: {e}") from e
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: not a JSON object")
            if ignore_times:
                for field in TIME_FIELDS:
                    record.pop(field, None)
            records.append(record)
    return records


def shard_files(directory):
    """Return the records.<k>of<N>.jsonl files of `directory` ordered by k, checked complete."""
    parts = {}
    totals = set()
    for entry in directory.iterdir():
        match = SHARD_FILE.fullmatch(entry.name)
        if match:
            parts[int(match.group(1))] = entry
            totals.add(int(match.group(2)))
    if not parts:
        return []
    if len(totals) != 1:
        raise ValueError(
            f"{directory}: shard files disagree on the shard count: {sorted(totals)}"
        )
    total = totals.pop()
    missing = [k for k in range(total) if k not in parts]
    extra = sorted(k for k in parts if k >= total)
    if missing or extra:
        raise ValueError(
            f"{directory}: expected shards 0 to {total - 1}; "
            f"missing {missing}, out of range {extra}"
        )
    return [parts[k] for k in range(total)]


def load_run(argument, ignore_times):
    """Read a records file, or the shard files of a report directory, in position order."""
    path = Path(argument)
    if path.is_dir():
        directory = path
        single = path / "records.jsonl"
    elif not path.exists() and path.name == "records.jsonl" and path.parent.is_dir():
        directory = path.parent
        single = path
    else:
        return load_records(argument, ignore_times)
    if single.exists():
        return load_records(single, ignore_times)
    files = shard_files(directory)
    if not files:
        return load_records(single, ignore_times)
    records = []
    for file in files:
        records.extend(load_records(file, ignore_times))
    for record in records:
        if "i" not in record:
            raise ValueError(f"{directory}: sharded fuzz records are not merged")
    return sorted(records, key=lambda record: record["i"])


def compare(left, right):
    """Return a list of difference messages; empty when the records match."""
    differences = []
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            fields = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            differences.append(
                f"record {index} ({a.get('name', '?')}): fields differ: {', '.join(fields)}"
            )
    if len(left) != len(right):
        differences.append(f"record counts differ: {len(left)} vs {len(right)}")
    return differences


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument(
        "--ignore-times", action="store_true", help="do not compare timing fields"
    )
    args = parser.parse_args(argv)
    try:
        left = load_run(args.left, args.ignore_times)
        right = load_run(args.right, args.ignore_times)
    except (OSError, ValueError) as e:
        print(f"compare_records: {e}", file=sys.stderr)
        return 2
    differences = compare(left, right)
    for message in differences:
        print(message)
    if differences:
        print(f"DIFFERENT: {len(differences)} difference(s)")
        return 1
    print(f"MATCH: {len(left)} record(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
