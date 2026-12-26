#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks that JITKC_TARGETS (cmake/Jitkc.cmake) lists exactly the targets of the TARGETS table in
src/desc/descriptor.cpp, in the same order.

  check_targets_sync.py <descriptor.cpp> <comma-separated JITKC_TARGETS>
"""
import re
import sys


def table_targets(path):
    text = open(path, encoding="utf-8").read()
    start = text.index("constexpr auto TARGETS = std::to_array<TargetInfo>({")
    end = text.index("});", start)
    return re.findall(r'^\s*\{\.name="([^"]+)"\s*,', text[start:end], re.MULTILINE)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    table = table_targets(sys.argv[1])
    listed = [t for t in sys.argv[2].split(",") if t]
    if not table:
        print("FAIL: no targets found in the TARGETS table of " + sys.argv[1])
        return 1
    if table != listed:
        print("FAIL: JITKC_TARGETS differs from the TARGETS table")
        print(
            "  only in the table:   " + ", ".join(t for t in table if t not in listed)
        )
        print(
            "  only in JITKC_TARGETS: " + ", ".join(t for t in listed if t not in table)
        )
        print("  table order:         " + ", ".join(table))
        return 1
    print("PASS: %d targets" % len(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
