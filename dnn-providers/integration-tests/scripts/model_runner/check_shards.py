#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check the shards of one hipdnn_model_runner_tests run from their MR log lines.

Give one log file per shard and the number of positions in the run. The check passes
when no position is in two shards, the shards together hold every position from 0 to
count - 1, and the shard sizes differ by at most 1. Exit code 0 means pass, 1 fail,
2 a usage or read error.
"""

from __future__ import annotations

import argparse
import re
import sys

MR_POSITION = re.compile(r"^MR .*\bi=(\d+)\b")


def read_positions(path):
    positions = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            match = MR_POSITION.match(line.strip())
            if match:
                positions.append(int(match.group(1)))
    return positions


def check(shards, expected_count):
    """Return a list of failure messages; `shards` is a list of position lists."""
    failures = []
    owner = {}
    for index, positions in enumerate(shards):
        for position in positions:
            if position in owner:
                failures.append(
                    f"position {position} is in shard {owner[position]} and shard {index}"
                )
            else:
                owner[position] = index
    missing = sorted(set(range(expected_count)) - set(owner))
    extra = sorted(set(owner) - set(range(expected_count)))
    if missing:
        failures.append(f"{len(missing)} position(s) in no shard, first {missing[:5]}")
    if extra:
        failures.append(f"{len(extra)} position(s) outside the run, first {extra[:5]}")
    sizes = [len(positions) for positions in shards]
    if sizes and max(sizes) - min(sizes) > 1:
        failures.append(f"shard sizes differ by more than 1: {sizes}")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="one log file per shard")
    parser.add_argument(
        "--expected-count",
        type=int,
        required=True,
        help="number of positions in the run",
    )
    args = parser.parse_args(argv)
    try:
        shards = [read_positions(path) for path in args.logs]
    except OSError as e:
        print(f"check_shards: {e}", file=sys.stderr)
        return 2
    failures = check(shards, args.expected_count)
    for message in failures:
        print(message)
    sizes = [len(positions) for positions in shards]
    if failures:
        print(f"FAIL: shard sizes {sizes}")
        return 1
    print(f"PASS: {len(shards)} shard(s), sizes {sizes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
