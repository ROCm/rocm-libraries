# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/copies.py, the tree check `copies`: copies of a changed file that the PR leaves with the lines it changes,
and functions it adds that repeat one the tree has. Made-up repositories (tests/tree_repo.py).
"""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tree_repo import K, Repo  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import copies, tree_checks  # noqa: E402

TOOL = f"{K}/cmake/ToolCheck.cmake"
SHARED = "cmake/modules/ToolCheck.cmake"
TOOL_TEXT = (
    "# Checks the version of a tool.\n"
    "function(tool_check name)\n"
    "  set(TOOL_MIN_VERSION 20)\n"
    "  find_program(TOOL_PATH ${name})\n"
    '  message(STATUS "tool found: ${TOOL_PATH}")\n'
    "endfunction()\n"
)
LOADER = (
    "def load_rows(path):\n"
    "    with open(path) as handle:\n"
    "        rows = [line.split(',') for line in handle]\n"
    "    rows = [row for row in rows if row]\n"
    "    return sorted(rows, key=lambda row: row[0])\n"
    "\n\ndef count_rows(path):\n"
    "    return len(load_rows(path))\n"
)
GATE = (
    "def check_extent(rows, cols, pad):\n"
    "    if rows <= 0 or cols <= 0:\n"
    '        raise ValueError("the extent must be positive")\n'
    "    if pad < 0 or pad > rows:\n"
    '        raise ValueError("the padding is out of range")\n'
    "    total = rows * cols + pad\n"
    "    if total > 1 << 31:\n"
    '        raise ValueError("the extent does not fit in 32 bits")\n'
    "    return total\n"
)


def check(base: dict, pr: dict) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        return copies.check(Repo(d, base, pr).trees(), {})


class TestCopiesLeft(unittest.TestCase):
    BASE = {TOOL: TOOL_TEXT, SHARED: TOOL_TEXT}

    def test_a_same_text_copy_that_keeps_the_changed_line(self):
        items = check(self.BASE, {TOOL: TOOL_TEXT.replace("VERSION 20", "VERSION 23")})
        self.assertEqual(
            [(x["at"], x["what"], x.get("lead"), x.get("more")) for x in items],
            [
                (
                    f"{TOOL}:3",
                    "the PR changes `set(TOOL_MIN_VERSION 20)` here, but the file's copies with the same text at the "
                    "merge base, which it leaves as they were, still have it",
                    None,
                    f"(`{SHARED}`)",
                )
            ],
        )

    def test_a_near_copy_with_the_same_name_is_a_lead(self):
        a, b = f"{K}/a/loader.py", f"{K}/b/loader.py"
        base = {a: LOADER, b: LOADER.replace("return len(", "return 0 + len(")}
        items = check(
            base,
            {
                a: LOADER.replace(
                    "return sorted(rows, key=lambda row: row[0])", "return rows"
                )
            },
        )
        self.assertEqual([(x["at"], x.get("lead")) for x in items], [(f"{a}:5", True)])
        self.assertIn(
            f"`{b}` (86% of the smaller file's lines shared, line 5)", items[0]["what"]
        )

    def test_a_grown_copy_is_a_near_copy_and_a_file_twice_the_size_is_not(self):
        grown, big = f"{K}/a/ToolCheck.cmake", f"{K}/b/ToolCheck.cmake"
        more = "".join(f'  message(STATUS "tool note {i}")\n' for i in range(7))
        base = {TOOL: TOOL_TEXT, grown: TOOL_TEXT + more[:90], big: TOOL_TEXT + more}
        items = check(base, {TOOL: TOOL_TEXT.replace("VERSION 20", "VERSION 23")})
        self.assertEqual(
            [(x["at"], x.get("lead")) for x in items], [(f"{TOOL}:3", True)]
        )
        self.assertIn(
            f"`{grown}` (100% of the smaller file's lines shared, line 3)",
            items[0]["what"],
        )
        self.assertNotIn(big, items[0]["what"])

    def test_no_item_when_the_copies_change_too_or_lack_the_line_or_it_moves(self):
        both = {
            TOOL: TOOL_TEXT.replace("VERSION 20", "VERSION 23"),
            SHARED: TOOL_TEXT.replace("VERSION 20", "VERSION 23"),
        }
        other = dict(
            self.BASE, **{SHARED: TOOL_TEXT.replace("VERSION 20", "VERSION 19")}
        )
        moved = TOOL_TEXT.replace(
            '  message(STATUS "tool found: ${TOOL_PATH}")\n', ""
        ).replace(
            "function(tool_check name)\n",
            'function(tool_check name)\n  message(STATUS "tool found: ${TOOL_PATH}")\n',
        )
        self.assertEqual(check(self.BASE, both), [])
        self.assertEqual(
            check(other, {TOOL: TOOL_TEXT.replace("VERSION 20", "VERSION 23")}), []
        )
        self.assertEqual(check(self.BASE, {TOOL: moved}), [])

    def test_prose_is_no_change_and_a_stub_has_no_copies(self):
        reworded = TOOL_TEXT.replace(
            "# Checks the version of a tool.", "# Checks a tool's version."
        ).replace("VERSION 20)", "VERSION 20)  # the oldest one tested")
        self.assertEqual(check(self.BASE, {TOOL: reworded}), [])
        a, b = f"{K}/a/rows.py", f"{K}/b/rows.py"
        rows = '"""The rows of a kit."""\n' + LOADER
        self.assertEqual(
            check({a: rows, b: rows}, {a: rows.replace("of a kit", "of one kit")}), []
        )
        stub = '{\n  "claims": {},\n  "version": 1\n}\n'
        a, b = f"{K}/a/support.json", f"{K}/b/support.json"
        self.assertEqual(
            check({a: stub, b: stub}, {a: stub.replace("{},", '{"kit": true},')}), []
        )

    def test_the_head_line_of_a_removed_line(self):
        # merge base: 1 a, 2 b, 3 c, 4 d; head: 1 a, 2 x, 3 b, 4 d (x added, c removed)
        self.assertEqual(copies.head_line([3], [2], 3), 4)
        # c replaced by y: the head's line 3
        self.assertEqual(copies.head_line([3], [3], 3), 3)


class TestSecondImplementations(unittest.TestCase):
    LIB = f"{K}/lib/gates.py"

    def test_an_added_function_that_repeats_one_nearby(self):
        conv = f"{K}/lib/conv.py"
        again = GATE.replace("check_extent", "conv_extent_gate").replace(
            "must be positive", "must be > 0"
        )
        items = check({self.LIB: GATE}, {conv: "import math\n\n\n" + again})
        self.assertEqual(
            [(x["at"], x.get("lead")) for x in items], [(f"{conv}:4", True)]
        )
        self.assertIn(
            f"`conv_extent_gate`, which is nearly the same code (", items[0]["what"]
        )
        self.assertIn(
            f"as `check_extent` the tree already has ({self.LIB}:1)", items[0]["what"]
        )

    def test_two_functions_the_pr_adds_alike_are_one_lead_at_the_later(self):
        conv, pool = f"{K}/lib/conv.py", f"{K}/lib/pool.py"
        pr = {
            conv: GATE.replace("check_extent", "conv_extent_gate"),
            pool: GATE.replace("check_extent", "pool_extent_gate").replace(
                "rows", "height"
            ),
        }
        items = check({self.LIB: "X = 1\n"}, pr)
        self.assertEqual(
            [(x["at"], x.get("lead")) for x in items], [(f"{pool}:1", True)]
        )
        self.assertIn(
            f"as `conv_extent_gate` it also adds ({conv}:1): two implementations",
            items[0]["what"],
        )

    def test_functions_alike_ones_of_one_other_file_are_one_item(self):
        window = GATE.replace("check_extent", "check_window").replace(
            "the extent", "the window"
        )
        conv = f"{K}/lib/conv.py"
        pr = {
            conv: GATE.replace("check_extent", "conv_extent_gate")
            + "\n\n"
            + window.replace("check_window", "conv_window_gate")
        }
        items = check({self.LIB: GATE + "\n\n" + window}, pr)
        self.assertEqual(
            [(x["at"], x.get("lead")) for x in items], [(f"{conv}:1", True)]
        )
        self.assertIn(
            f"as `check_extent` the tree already has ({self.LIB}:1): a second implementation that a fix to one "
            "would miss; it adds more here that repeat functions there: `conv_window_gate`",
            items[0]["what"],
        )

    def test_a_function_the_pr_adds_in_two_folders_under_one_name(self):
        a, b = f"{K}/lib/gates.py", f"{K}/tools/kit/gates_copy.py"
        base = {f"{K}/lib/other.py": "X = 1\n"}
        items = check(base, {a: GATE, b: "import math\n\n\n" + GATE})
        self.assertEqual([(x["at"], x.get("lead")) for x in items], [(f"{b}:4", True)])
        self.assertIn(
            f"as `check_extent` it also adds ({a}:1): two implementations",
            items[0]["what"],
        )
        renamed = {a: GATE, b: GATE.replace("check_extent", "tool_extent")}
        self.assertEqual(check(base, renamed), [])

    def test_a_function_alike_one_of_its_own_file_or_in_tests_is_no_item(self):
        again = GATE.replace("check_extent", "conv_extent_gate")
        self.assertEqual(check({self.LIB: GATE}, {self.LIB: GATE + "\n\n" + again}), [])
        conv, pool = f"{K}/lib/tests/test_conv.py", f"{K}/lib/tests/test_pool.py"
        pr = {
            conv: GATE.replace("check_extent", "test_conv_extent"),
            pool: GATE.replace("check_extent", "test_pool_extent"),
        }
        self.assertEqual(check({self.LIB: "X = 1\n"}, pr), [])

    def test_a_different_or_short_function_is_no_item(self):
        other = f"{K}/lib/other.py"
        different = "def area(w, h):\n    return w * h\n"
        self.assertEqual(check({self.LIB: GATE}, {other: different}), [])

    def test_registered_as_a_tree_check(self):
        self.assertEqual(tree_checks.CHECKS["copies"][:2], ("COPIES", "copies"))
        self.assertIs(tree_checks.LINE_CHECKS["copies"][0].__wrapped__, copies.check)


if __name__ == "__main__":
    unittest.main()
