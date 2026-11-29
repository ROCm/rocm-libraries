#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare two hipdnn_model_runner_tests run-record files (JSON lines).

The records match when both files hold the same records in the same order. With
--ignore-times, the timing fields are not compared. Exit code 0 means a match, 1 a
difference, 2 a usage or read error.
"""

from __future__ import annotations

import argparse
import json
import sys

TIME_FIELDS = ("wall_ms",)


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
        left = load_records(args.left, args.ignore_times)
        right = load_records(args.right, args.ignore_times)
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
