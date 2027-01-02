# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reading `UHD_PROGRESS` lines back from captured stderr, as a consumer reads them."""
import re

from uhd_gen import progress

#: How a consumer parses the line, anchored at its end. The line's fields are fixed (README
#: "Progress output"): this pattern never changes; a new format gets a new prefix instead.
PATTERN = re.compile(
    r"UHD_PROGRESS\s+stage=(?P<stage>[A-Za-z][\w-]*)\s+done=(?P<done>\d+)\s+"
    r"total=(?P<total>\d+|\?)\s+unit=(?P<unit>[A-Za-z][\w-]*)(?:\s+ts=(?P<ts>\d+))?\s*$"
)


def readings(text: str) -> list[dict]:
    """Every progress line of `text`, parsed; a line the pattern rejects fails the test."""
    parsed = []
    for line in text.splitlines():
        if line.startswith(progress.PREFIX):
            match = PATTERN.match(line)
            assert match, line
            parsed.append(match.groupdict())
    return parsed


def stage_lines(text: str, stage: str) -> list[tuple[int, str, str]]:
    """(done, total, unit) of every line of `stage` in `text`, in order."""
    return [
        (int(r["done"]), r["total"], r["unit"])
        for r in readings(text)
        if r["stage"] == stage
    ]
