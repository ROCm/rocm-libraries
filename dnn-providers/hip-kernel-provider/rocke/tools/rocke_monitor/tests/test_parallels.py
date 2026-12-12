# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/parallels.py, the tree check `parallels`: cases recorded for one sibling and not its counterpart, parallel
files the PR's tests name only some of, and constants two languages mirror that differ. Made-up repositories
(tests/tree_repo.py)."""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tree_repo import K, Repo  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import parallels, tree_checks  # noqa: E402

GOLDEN = f"{K}/golden/cases.json"
DATA = {
    "golden_files": [f"{K}/golden/*.json"],
    "sibling_groups": [["arch_a", "arch_b"]],
}


def check(base: dict, pr: dict, data: dict | None = None) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        return parallels.check(Repo(d, base, pr).trees(), data or {})


def golden(cases: dict) -> str:
    """A golden file of one family `attn`, one line for each case: {arch: [case, ...]}."""
    rows = []
    for arch, names in cases.items():
        inner = ",\n".join(f'      "{n}": {{"h": "{i}"}}' for i, n in enumerate(names))
        rows.append(f'    "{arch}": {{\n{inner}\n    }}')
    return '{"cases": {"attn": {\n' + ",\n".join(rows) + "\n}}}\n"


class TestSiblingCases(unittest.TestCase):
    BASE = {GOLDEN: golden({"arch_a": ["plain"], "arch_b": ["plain"]})}

    def test_a_case_one_sibling_records_and_the_other_lacks(self):
        pr = {
            GOLDEN: golden(
                {
                    "arch_a": ["plain", "paged"],
                    "arch_b": ["plain", "paged", "paged_wide"],
                }
            )
        }
        items = check(self.BASE, pr, DATA)
        self.assertEqual(
            [(x["at"], x["what"], x["lead"]) for x in items],
            [
                (
                    f"{GOLDEN}:9",
                    "the PR records 1 case for `arch_b` that `arch_a`, which has cases of the same kind, has no "
                    "counterpart of: `paged_wide`",
                    True,
                )
            ],
        )

    def test_no_item_for_a_kind_the_sibling_has_no_cases_of_or_without_the_data(self):
        text = self.BASE[GOLDEN].replace(
            '"attn": {', '"norm": {"arch_b": {"x": {"h": "1"}}}, "attn": {'
        )
        self.assertEqual(check(self.BASE, {GOLDEN: text}, DATA), [])
        pr = {GOLDEN: golden({"arch_a": ["plain"], "arch_b": ["plain", "paged"]})}
        self.assertEqual(
            check(self.BASE, pr, {"golden_files": DATA["golden_files"]}), []
        )


class TestChangesTestedForSome(unittest.TestCase):
    PACKS = {n: f"{K}/packs/{n}_pack.cpp" for n in ("alpha", "beta", "gamma")}
    BASE = dict(
        {p: f"int {n}_args(void) {{\n  return 1;\n}}\n" for n, p in PACKS.items()},
        **{
            f"{K}/tests/test_beta.py": 'PACK = "packs/beta_pack.cpp"\n\n\ndef test_beta():\n    assert PACK\n'
        },
    )

    def test_parallel_files_the_pr_s_tests_name_only_some_of(self):
        pr = {
            p: f"int {n}_args(void) {{\n  return 2;\n}}\n"
            for n, p in self.PACKS.items()
        }
        pr[f"{K}/tests/test_alpha.py"] = (
            'PACK = "packs/alpha_pack.cpp"\n\n\ndef test_alpha():\n    assert PACK\n'
        )
        items = check(self.BASE, pr)
        self.assertEqual(
            [(x["at"], x["what"], x["lead"]) for x in items],
            [
                (
                    f"{self.PACKS['gamma']}:2",
                    f"the PR changes 3 files of `{K}/packs/`; the tests it adds or changes name `alpha_pack.cpp`, but "
                    "no test names `gamma_pack.cpp`: what it changes there runs in no test",
                    True,
                )
            ],
        )

    def test_no_item_when_the_pr_s_tests_name_none_of_them(self):
        pr = {
            p: f"int {n}_args(void) {{\n  return 2;\n}}\n"
            for n, p in self.PACKS.items()
        }
        pr[f"{K}/tests/test_other.py"] = "def test_other():\n    assert True\n"
        self.assertEqual(check(self.BASE, pr), [])


class TestMirroredConstants(unittest.TestCase):
    PY = f"{K}/lib/tiles.py"
    H = f"{K}/include/kit_tiles.h"
    BASE = {
        PY: "TILE_K_RUN = 8\nTILE_ROWS = 16\n\n\ndef rows():\n    return TILE_ROWS\n",
        H: "#define KIT_TILE_K_RUN 8\n#define KIT_TILE_ROWS 16\n#define KIT_TILE_MAX_UNITS 256\n",
    }

    def test_a_value_that_differs_and_a_limit_one_side_lacks(self):
        pr = {
            self.PY: "TILE_K_RUN = 8\nTILE_ROWS = 32\nTILE_PAD = 4\n\n\ndef rows():\n    return TILE_ROWS\n"
        }
        items = check(self.BASE, pr)
        self.assertEqual(
            [(x["at"], x["what"], x.get("lead")) for x in items],
            [
                (
                    f"{self.PY}:2",
                    f"`TILE_ROWS` is 32 here, but its mirror `KIT_TILE_ROWS` in {self.H}:2 is 16",
                    None,
                ),
                (
                    f"{self.PY}:2",
                    f"this file and {self.H} mirror each other's constants (1 the same), but their limits differ: "
                    f"{self.H} defines `KIT_TILE_MAX_UNITS = 256`, which this file does not: the two may refuse at "
                    "different sizes",
                    True,
                ),
            ],
        )

    def test_files_mirror_by_the_same_names_not_by_names_that_end_alike(self):
        py, h = f"{K}/lib/grouped.py", f"{K}/include/pack.h"
        header = "#define MAX_WAVES 8\n#define MAX_ROWS 4\n#define MAX_VGPRS 224\n"
        pr = {h: header.replace("MAX_WAVES 8", "MAX_WAVES 16")}
        alike = "KIT_A_MAX_WAVES = 8\nKIT_A_MAX_ROWS = 4\nKIT_A_MAX_VGPRS = 224\n"
        self.assertEqual(check({py: alike, h: header}, pr), [])
        same = "MAX_WAVES = 8\nMAX_ROWS = 4\nMAX_VGPRS = 224\n"
        self.assertEqual(
            [(x["at"], x["what"]) for x in check({py: same, h: header}, pr)],
            [
                (
                    f"{h}:1",
                    f"`MAX_WAVES` is 16 here, but its mirror `MAX_WAVES` in {py}:1 is 8",
                )
            ],
        )

    def test_no_item_when_the_pr_leaves_the_constants(self):
        pr = {
            self.PY: self.BASE[self.PY].replace(
                "return TILE_ROWS", "return TILE_ROWS + 0"
            )
        }
        self.assertEqual(check(self.BASE, pr), [])

    def test_names_and_constants(self):
        self.assertEqual(parallels.canon("kMaxUnits"), "MAX_UNITS")
        self.assertEqual(parallels.canon("tileRows"), "TILE_ROWS")
        self.assertTrue(parallels.mirrored("KIT_TILE_K_RUN", "TILE_K_RUN"))
        self.assertFalse(parallels.mirrored("KIT_RUN", "RUN"))
        self.assertEqual(
            parallels.constants(
                "a.hpp",
                "#define A_B 0x10\nconstexpr int kTileRows = 4; // rows\nint c_d = 3;\n",
            ),
            {"A_B": ("A_B", 16, 1), "TILE_ROWS": ("kTileRows", 4, 2)},
        )

    def test_registered_as_a_tree_check(self):
        self.assertEqual(
            tree_checks.CHECKS["parallels"][:2], ("PARALLELS", "parallels")
        )
        self.assertIs(
            tree_checks.LINE_CHECKS["parallels"][0].__wrapped__, parallels.check
        )


if __name__ == "__main__":
    unittest.main()
