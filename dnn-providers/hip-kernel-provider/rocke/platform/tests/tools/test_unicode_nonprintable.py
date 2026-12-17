# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ engine escapes ``repr()`` with a table of the code points
``str.isprintable()`` is false for (cpp/include/rocke/unicode_nonprintable.inc).

The table is one Unicode version's. When the running Python's database
differs, the engine's unknown-arch text would differ from Python's for the
code points that changed, so this test compares the table with the running
Python's over EVERY code point and fails with the command that regenerates it
(it never passes silently).
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

_PLATFORM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PLATFORM / "tools"))

import gen_unicode_nonprintable as gen  # noqa: E402


def _table() -> list[tuple[int, int]]:
    text = gen.OUT.read_text(encoding="utf-8")
    return [
        (int(lo, 16), int(hi, 16))
        for lo, hi in re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\},", text)
    ]


def test_the_table_is_what_this_python_computes():
    table = _table()
    want = gen.ranges()
    assert table == want, (
        f"cpp/include/rocke/unicode_nonprintable.inc differs from this Python's "
        f"(Unicode {unicodedata.unidata_version}, CPython {sys.version.split()[0]}) "
        f"isprintable(); regenerate it: python3 platform/tools/"
        f"gen_unicode_nonprintable.py, rebuild, and run the bridge tests"
    )


def test_every_code_point_is_covered_exactly():
    covered = bytearray(0x110000)
    for lo, hi in _table():
        for cp in range(lo, hi + 1):
            covered[cp] = 1
    bad = [cp for cp in range(0x110000) if bool(covered[cp]) == chr(cp).isprintable()]
    assert not bad, f"{len(bad)} code points disagree, first U+{bad[0]:04X}"


def test_a_table_missing_a_range_does_not_compare_equal():
    # negative control: a table missing a range must not compare equal
    table = _table()
    assert table[1:] != gen.ranges()
