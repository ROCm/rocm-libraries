# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/untested.py, the tree check `untested`: a refusal the PR adds that no test holds, tests the PR deletes
that were the last to name a symbol the product code keeps, and a family whose recorded expectations the PR changes
that no numeric test names. Made-up repositories (tests/tree_repo.py)."""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tree_repo import K, Repo  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import tree_checks, untested  # noqa: E402

LIB = f"{K}/lib/tiles.py"
TEST = f"{K}/tests/test_tiles.py"
BASE = {
    LIB: "def plan(n):\n    return n\n\n\ndef pack_rows(rows):\n    return rows\n",
    TEST: "from lib.tiles import plan\n\n\ndef test_plan():\n    assert plan(2) == 2\n",
    f"{K}/tests/test_pack.py": (
        "from lib.tiles import pack_rows\n\n\ndef test_pack_rows():\n    assert pack_rows([1]) == [1]\n\n\n"
        "def test_other():\n    assert True\n"
    ),
}
REFUSAL = (
    "def plan(n):\n    if n > 64:\n        raise ValueError(\n"
    '            f"a tile of {n} rows exceeds the shared memory budget"\n        )\n    return n\n'
    "\n\ndef pack_rows(rows):\n    return rows\n"
)


def check(base: dict, pr: dict, data: dict | None = None) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        return untested.check(Repo(d, base, pr).trees(), data or {})


class TestRefusals(unittest.TestCase):
    def test_a_refusal_no_test_holds_is_a_lead(self):
        items = check(BASE, {LIB: REFUSAL})
        self.assertEqual(
            [(x["at"], x.get("lead")) for x in items], [(f"{LIB}:3", True)]
        )
        self.assertIn(
            'the PR adds the refusal ValueError("a tile of {n} rows exceeds',
            items[0]["what"],
        )
        self.assertIn("no test holds its message", items[0]["what"])

    def test_a_file_s_several_refusals_are_one_item_after_the_other_forms(self):
        two = REFUSAL.replace(
            "    return n\n\n\ndef pack_rows",
            '    if n < 0:\n        raise ValueError("a negative tile row count is refused")\n    return n\n\n\ndef pack_rows',
        )
        pr = {
            LIB: two,
            f"{K}/tests/test_pack.py": "def test_other():\n    assert True\n",
        }
        items = check(BASE, pr)
        self.assertEqual(
            [x["at"] for x in items], [f"{K}/tests/test_pack.py:4", f"{LIB}:3"]
        )
        self.assertTrue(
            items[1]["what"].startswith(
                'the PR adds 2 refusals whose messages no test holds (lines 3, 7; the first ValueError("a tile of'
            ),
            items[1]["what"],
        )
        self.assertEqual([x.get("lead") for x in items], [None, True])

    def test_only_the_project_roots_are_read(self):
        other = "elsewhere/tool.py"
        pr = {
            other: 'def run():\n    raise RuntimeError("the elsewhere tool refuses this input")\n'
        }
        self.assertEqual(check(BASE, pr), [])
        self.assertEqual(len(check(BASE, pr, {"project_roots": [K, "elsewhere"]})), 1)

    def test_a_test_that_holds_the_message_or_matches_it_names_it(self):
        held = dict(
            {LIB: REFUSAL},
            **{
                TEST: BASE[TEST]
                + '\n\ndef test_big():\n    "rows exceeds the shared memory budget"\n'
            },
        )
        matched = dict(
            {LIB: REFUSAL},
            **{
                TEST: BASE[TEST]
                + '\n\ndef test_big():\n    with pytest.raises(ValueError, match=r"rows exceeds the sha.*"):\n'
                "        plan(65)\n"
            },
        )
        self.assertEqual(check(BASE, held), [])
        self.assertEqual(check(BASE, matched), [])

    def test_cxx_throws_count_and_short_messages_are_not_read(self):
        cxx = f"{K}/src/plan.cpp"
        base = dict(BASE, **{cxx: "int plan(int n) {\n  return n;\n}\n"})
        thrown = 'int plan(int n) {\n  if (n > 64)\n    throw std::invalid_argument("tile rows over the budget");\n  return n;\n}\n'
        self.assertEqual([x["at"] for x in check(base, {cxx: thrown})], [f"{cxx}:3"])
        short = REFUSAL.replace(
            "a tile of {n} rows exceeds the shared memory budget", "bad {n}"
        )
        self.assertEqual(check(BASE, {LIB: short}), [])

    def test_a_refusal_in_a_test_file_is_not_product_code(self):
        self.assertEqual(
            check(
                BASE,
                {
                    TEST: BASE[TEST]
                    + '\n\ndef helper():\n    raise ValueError("a helper that refuses all")\n'
                },
            ),
            [],
        )


class TestDeletedTests(unittest.TestCase):
    def test_the_last_test_of_a_symbol_the_product_keeps(self):
        pr = {f"{K}/tests/test_pack.py": "def test_other():\n    assert True\n"}
        items = check(BASE, pr)
        self.assertEqual(len(items), 1, items)
        self.assertEqual(items[0]["at"], f"{K}/tests/test_pack.py:4")
        self.assertIn(
            "deletes test_pack_rows, the last tests naming `pack_rows`",
            items[0]["what"],
        )
        self.assertIn(f"({LIB})", items[0]["what"])

    def test_a_deleted_test_file_counts_too(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, BASE, {f"{K}/tests/test_pack.py": None})
            items = untested.check(repo.trees(), {})
        self.assertEqual([x["at"] for x in items], [f"{K}/tests/test_pack.py:4"])

    def test_symbols_are_read_through_the_test_file_s_imports(self):
        base = dict(
            BASE,
            **{
                f"{K}/lib/shapes.py": "def area(w, h):\n    return w * h\n",
                f"{K}/tests/helpers/ref.py": "def pack_rows(rows):\n    return rows\n",
                f"{K}/tests/test_shapes.py": (
                    "import lib.shapes as shp\nfrom tests.helpers.ref import pack_rows\n\n\n"
                    "def test_area():\n    assert shp.area(2, 3) == pack_rows(6)\n"
                ),
            },
        )
        items = check(base, {f"{K}/tests/test_shapes.py": None})
        self.assertEqual(len(items), 1, items)
        self.assertIn("the last tests naming `area`", items[0]["what"])
        self.assertIn(f"({K}/lib/shapes.py)", items[0]["what"])
        # a name the product code defines elsewhere is not the one the test imported
        self.assertNotIn("pack_rows", items[0]["what"])

    def test_a_test_of_code_the_pr_removes_goes_with_it(self):
        base = dict(
            BASE,
            **{
                f"{K}/tests/test_both.py": (
                    "from lib.tiles import pack_rows, plan\n\n\n"
                    "def test_plan_packs():\n    assert plan(pack_rows([1])) == [1]\n"
                )
            },
        )
        pr = {
            f"{K}/tests/test_both.py": None,
            f"{K}/tests/test_pack.py": "def test_other():\n    assert True\n",
            TEST: "def test_none():\n    assert True\n",
            LIB: "def pack_rows(rows):\n    return rows\n",
        }
        # pack_rows stays and no test names it any more, but the deleted tests read plan, which the PR removes
        self.assertEqual(
            [x["at"] for x in check(base, pr)], [f"{K}/tests/test_pack.py:4"]
        )

    def test_no_item_while_a_test_names_it_it_moved_or_the_symbol_is_gone(self):
        kept = {
            f"{K}/tests/test_pack.py": "def test_other():\n    assert True\n",
            TEST: BASE[TEST] + "\n\ndef test_rows():\n    assert pack_rows([]) == []\n",
        }
        moved = {
            f"{K}/tests/test_pack.py": "def test_other():\n    assert True\n",
            f"{K}/tests/test_moved.py": "def test_pack_rows():\n    assert True\n",
        }
        gone = {
            f"{K}/tests/test_pack.py": "def test_other():\n    assert True\n",
            LIB: "def plan(n):\n    return n\n",
        }
        for pr in (kept, moved, gone):
            self.assertEqual(check(BASE, pr), [], pr)


class TestChangedFamilies(unittest.TestCase):
    GOLDEN = f"{K}/golden/hashes.json"
    DATA = {
        "golden_files": [f"{K}/golden/*.json"],
        "numeric_tests": [f"{K}/tests/*numeric*.py"],
        "golden_family": r"^cases/([A-Za-z0-9_]+)/",
    }
    BASE = dict(
        BASE,
        **{
            f"{K}/golden/hashes.json": '{"cases": {"gemm_a": {"h": "1"}, "conv_b": {"h": "2"}, "norm_c": {"h": "3"}}}\n',
            f"{K}/tests/test_numeric_gemm.py": 'CASES = ["gemm_a"]\n\n\ndef test_cases():\n    pass\n',
        },
    )
    PR = {
        GOLDEN: '{"cases": {"gemm_a": {"h": "9"}, "conv_b": {"h": "8"}, "norm_c": {"h": "3"}}}\n'
    }

    def test_the_families_no_numeric_test_names_are_one_lead(self):
        items = check(self.BASE, self.PR, self.DATA)
        self.assertEqual(
            [(x["at"], x["what"], x["lead"]) for x in items],
            [
                (
                    f"{self.GOLDEN}:1",
                    "the PR changes the recorded expectations of 1 family that no numeric test names, so their "
                    "numbers are not checked: `conv_b` (1 entry)",
                    True,
                )
            ],
        )

    def test_a_family_belongs_to_the_one_its_name_starts(self):
        self.assertTrue(untested.named("gemm_a_stress", "CASES = ['gemm_a']"))
        self.assertTrue(
            untested.named("attn_bwd_band", "lib/tests/test_attn_bwd_numeric.py\n")
        )
        self.assertFalse(untested.named("grouped_gemm", "CASES = ['gemm']"))
        self.assertFalse(
            untested.named("gemm_stress", "CASES = ['gemm']")
        )  # one part is no family

    def test_off_until_all_three_values_are_set(self):
        for name in self.DATA:
            data = dict(self.DATA, **{name: "" if name == "golden_family" else []})
            self.assertEqual(check(self.BASE, self.PR, data), [], name)


class TestPieces(unittest.TestCase):
    def test_statement_fragment_and_match_pieces(self):
        lines = REFUSAL.split("\n")
        self.assertEqual(untested.statement(lines, 3).count("\n"), 2)
        self.assertEqual(
            untested.fragment(["a tile of {n} rows exceeds the budget"]),
            "rows exceeds the budget",
        )
        self.assertEqual(untested.fragment(["bad {n}"]), "")
        self.assertEqual(
            untested.match_pieces(
                'pytest.raises(E, match=r"rows exceeds the shared (memory|smem) budget")'
            ),
            {"rows exceeds the shared"},
        )

    def test_registered_as_a_tree_check(self):
        self.assertEqual(tree_checks.CHECKS["untested"][:2], ("UNTESTED", "untested"))
        self.assertIs(
            tree_checks.LINE_CHECKS["untested"][0].__wrapped__, untested.check
        )


if __name__ == "__main__":
    unittest.main()
