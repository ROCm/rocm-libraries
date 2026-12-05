# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/references.py, the tree check `references`: citations in prose that resolve to nothing (added, broken by
the PR, stale) where something says they point into the repository, and removal notes naming what the product code
still has. Made-up repositories (tests/tree_repo.py)."""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tree_repo import K, Repo, commit, g  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import references, tree_checks  # noqa: E402

LIB = f"{K}/lib/tiles.py"
GUIDE = f"{K}/docs/guide.md"
BASE = {
    LIB: "def plan(n):\n    return n\n",
    f"{K}/tests/test_tiles.py": "from lib.tiles import plan\n\n\ndef test_plan():\n    assert plan(2) == 2\n",
    GUIDE: "# Guide\n\nThe tiles live in `lib/tiles.py`.\n",
}


def check(base: dict, pr: dict) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        return references.check(Repo(d, base, pr).trees(), {})


def check_after(first: dict, base: dict, pr: dict) -> list[dict]:
    """The check on a repository whose base branch has the commits FIRST, then BASE, before the PR's commit PR."""
    with tempfile.TemporaryDirectory() as d:
        g(d, "init", "-q", "-b", "develop")
        commit(d, first, "first")
        commit(d, base, "base")
        g(d, "checkout", "-q", "-b", "pr")
        head = commit(d, pr, "pr")
        return references.check(
            tree_checks.Trees(d, head, "develop", K, None, None), {}
        )


def whats(items: list[dict]) -> list[tuple]:
    """Each item's place, text and lead mark, then its "more" when it has one (shown, not compared by the carry)."""
    return [
        (x["at"], x["what"], x.get("lead")) + ((x["more"],) if x.get("more") else ())
        for x in items
    ]


class TestCites(unittest.TestCase):
    def test_the_forms_a_line_cites(self):
        cases = {
            "# see docs/setup.md and tests/test_tiles.py::test_plan": [
                ("path", "docs/setup.md"),
                ("path", "tests/test_tiles.py"),
                ("test", "test_plan"),
            ],
            "See :doc:`/design/TILE_PLAN` for more": [("doc", "design/TILE_PLAN")],
            "the folder `lib/kernels/` and the `lib/gen_*.py` scripts": [
                ("folder", "lib/kernels/"),
                ("glob", "lib/gen_*.py"),
            ],
            "pinned by test_plan_limits. In TILE_NOTES, notes.md": [
                ("test", "test_plan_limits"),
                ("name", "TILE_NOTES"),
                ("file", "notes.md"),
            ],
            "the lib.gen.make_* modules, docs/TILE_PLAN": [
                ("glob", "lib/gen/make_*.py"),
                ("doc", "docs/TILE_PLAN"),
            ],
            "see <lib/tiles.py> and **docs/plan.md**": [
                ("path", "lib/tiles.py"),
                ("path", "docs/plan.md"),
            ],
            "see tests/.../packs/x.hpp, T/NUM_WARPS and notes/DESIGN_NOTES": [
                ("path", "tests/.../packs/x.hpp"),
                ("doc", "notes/DESIGN_NOTES"),
            ],
        }
        for line, want in cases.items():
            self.assertEqual(references.cites(line), want, line)

    def test_urls_absolute_home_and_templated_paths_and_plain_slashes_are_not_read(
        self,
    ):
        line = "https://example.com/a/b.md ~/x/y.py /opt/z.py <arch>/x.py {name}/y.md <op>_emit.c and/or fp16/bf16 1/2"
        self.assertEqual(references.cites(line), [])

    def test_a_links_target_not_its_label_and_a_possessive_ends_a_citation(self):
        line = "[L/a.py](../lib/tiles.py), [`x.md`](https://example.com/x.md) and lib/gen/make.py's/run.py's rows"
        self.assertEqual(
            references.cites(line),
            [("path", "../lib/tiles.py"), ("path", "lib/gen/make.py")],
        )


class TestAdded(unittest.TestCase):
    def test_an_added_citation_that_resolves_to_nothing(self):
        pr = {
            LIB: "def plan(n):\n    # pinned by test_plan_limit (see docs/missing.md)\n"
            "    # and by tests/test_tiles.py::test_plan, as docs/guide.md says\n    return n\n"
        }
        self.assertEqual(
            whats(check(BASE, pr)),
            [
                (
                    f"{LIB}:2",
                    "cites the test `test_plan_limit`, which the tree does not have",
                    None,
                ),
                (
                    f"{LIB}:2",
                    "cites the path `docs/missing.md`, which the tree does not have",
                    None,
                ),
            ],
        )

    def test_paths_resolve_from_the_file_from_the_root_or_as_a_tail(self):
        pr = {
            GUIDE: BASE[GUIDE]
            + "See ../lib/tiles.py, prov/kit/lib/tiles.py and myrepo/prov/kit/lib/tiles.py.\n"
        }
        self.assertEqual(check(BASE, pr), [])

    def test_an_elided_path_stands_for_any_folders_or_none(self):
        pr = {
            GUIDE: BASE[GUIDE]
            + "See prov/.../docs/guide.md, docs/.../guide.md and prov/.../other.md.\n"
        }
        self.assertEqual(
            whats(check(BASE, pr)),
            [
                (
                    f"{GUIDE}:4",
                    "cites the path `prov/.../other.md`, which the tree does not have",
                    None,
                )
            ],
        )

    def test_a_citation_the_removed_lines_had_is_a_lead(self):
        base = dict(
            BASE, **{GUIDE: BASE[GUIDE] + "See docs/missing.md for the plan.\n"}
        )
        pr = {GUIDE: BASE[GUIDE] + "See docs/missing.md for the whole plan.\n"}
        items = check(base, pr)
        self.assertEqual([x.get("lead") for x in items], [True])
        self.assertTrue(
            items[0]["what"].endswith("(the PR's removed lines cite it too)")
        )


class TestPointers(unittest.TestCase):
    def test_citations_that_point_nowhere_in_the_repository_are_no_items(self):
        pr = {
            GUIDE: BASE[GUIDE]
            + "Ported from csrc/ops/fp8.cuh; the build writes CTestTestfile.cmake and keeps its runs "
            "in `workloads/my_run/`. The *fewer/cheaper* loads reach PEAK_RATE.\n"
        }
        self.assertEqual(check(BASE, pr), [])

    def test_a_path_whose_file_the_tree_has_elsewhere_and_what_a_commit_deleted(self):
        base = dict(
            BASE,
            **{f"{K}/lib/old_plan.py": "X = 1\n", f"{K}/lib/old/run.py": "Y = 2\n"},
        )
        pr = {
            f"{K}/lib/old_plan.py": None,
            f"{K}/lib/old/run.py": None,
            GUIDE: BASE[GUIDE]
            + "The plan is in docs/tiles.py; old_plan.py and `lib/old/` held the first one.\n",
        }
        self.assertEqual(
            whats(check(base, pr)),
            [
                (
                    f"{GUIDE}:4",
                    "cites the path `docs/tiles.py`, which the tree does not have (a file of that name is in the "
                    "tree)",
                    None,
                    f"(at {LIB})",
                ),
                (
                    f"{GUIDE}:4",
                    "cites the file `old_plan.py`, which the tree does not have (a commit deleted it)",
                    None,
                ),
                (
                    f"{GUIDE}:4",
                    "cites the folder `lib/old/`, which the tree does not have (a commit deleted it)",
                    None,
                ),
            ],
        )

    def test_a_file_of_the_name_in_another_case(self):
        pr = {GUIDE: BASE[GUIDE] + "The plan is in lib/Tiles.py.\n"}
        self.assertEqual(
            whats(check(BASE, pr)),
            [
                (
                    f"{GUIDE}:4",
                    "cites the path `lib/Tiles.py`, which the tree does not have (a file of that name in another case "
                    "is in the tree)",
                    None,
                    f"(at {LIB})",
                )
            ],
        )

    def test_files_outside_the_project_roots_and_a_tests_made_up_sources_are_not_read(
        self,
    ):
        test = f"{K}/tests/test_gen.py"
        pr = {
            "ci/notes.md": "See docs/missing.md.\n",
            test: 'SRC = """\n# see docs/nowhere.md\ndef test_inner():\n    pass\n"""\n\n\n'
            "def test_gen():\n    # test_inner runs in the made-up file\n    assert SRC\n",
        }
        self.assertEqual(check(BASE, pr), [])

    def test_planned_generated_and_other_projects_text_is_not_read(self):
        pr = {
            GUIDE: BASE[GUIDE]
            + "Pending: test_plan_cap will pin the cap (docs/later.md).\n"
            + "As OtherLib's test_big_values does,\nsee docs/other.md.\n"
            + "KiT's test_plan_cap pins it.\n",
            f"{K}/docs/table.md": "<!-- Generated by tools/table.py. Do not edit. -->\nSee docs/missing.md.\n",
        }
        self.assertEqual(
            whats(check(BASE, pr)),
            [
                (
                    f"{GUIDE}:7",
                    "cites the test `test_plan_cap`, which the tree does not have",
                    None,
                )
            ],
        )

    def test_digit_x_folders_tests_anywhere_in_the_repository_and_one_item_a_citation(
        self,
    ):
        base = dict(
            BASE,
            **{
                f"{K}/lib/arch42/plan.py": "X = 1\n",
                "other/tests/test_far.py": "def test_far_away():\n    pass\n",
            },
        )
        pr = {
            GUIDE: BASE[GUIDE]
            + "See lib/arch4x/plan.py and lib/arch3x/plan.py; test_far_away and test_nowhere (test_nowhere).\n"
        }
        self.assertEqual(
            whats(check(base, pr)),
            [
                (
                    f"{GUIDE}:4",
                    "cites the path `lib/arch3x/plan.py`, which the tree does not have (a file of that name is in "
                    "the tree)",
                    None,
                    f"(at {K}/lib/arch42/plan.py)",
                ),
                (
                    f"{GUIDE}:4",
                    "cites the test `test_nowhere`, which the tree does not have",
                    None,
                ),
            ],
        )


class TestBrokenAndStale(unittest.TestCase):
    BASE = dict(
        BASE,
        **{
            f"{K}/lib/gen/make_a.py": "def make_a():\n    return 1\n",
            f"{K}/tests/test_gen.py": "def test_make_a():\n    pass\n\n\ndef test_other():\n    pass\n",
            f"{K}/docs/notes.md": "The `lib/gen/` folder holds the makers.\nRun test_make_a to check them.\n",
        },
    )

    def test_a_folder_the_pr_empties_and_a_test_it_deletes(self):
        pr = {
            f"{K}/lib/gen/make_a.py": None,
            f"{K}/tools/make_a.py": "def make_a():\n    return 1\n",
            f"{K}/tests/test_gen.py": "def test_other():\n    pass\n",
        }
        self.assertEqual(
            [(x["at"], x["what"]) for x in check(self.BASE, pr)],
            [
                (
                    f"{K}/docs/notes.md:1",
                    "cites the folder `lib/gen/`, which the PR removes",
                ),
                (
                    f"{K}/docs/notes.md:2",
                    "cites the test `test_make_a`, which the PR removes",
                ),
            ],
        )

    def test_a_stale_citation_in_a_file_the_pr_changes_is_a_lead(self):
        base = dict(BASE, **{GUIDE: BASE[GUIDE] + "See `docs/never.md`.\n"})
        self.assertEqual(
            whats(check(base, {GUIDE: base[GUIDE] + "More words.\n"})),
            [
                (
                    f"{GUIDE}:4",
                    "cites the path `docs/never.md`, which the tree does not have, nor did its base",
                    True,
                )
            ],
        )

    def test_a_stale_citation_far_from_the_lines_the_pr_adds_is_no_item(self):
        base = dict(
            BASE, **{GUIDE: BASE[GUIDE] + "See `docs/never.md`.\n" + "Line.\n" * 5}
        )
        self.assertEqual(check(base, {GUIDE: base[GUIDE] + "More words.\n"}), [])

    def test_a_stale_citation_of_what_an_earlier_commit_deleted(self):
        first = dict(BASE, **{f"{K}/lib/legacy.py": "Z = 3\n"})
        base = {
            f"{K}/lib/legacy.py": None,
            GUIDE: BASE[GUIDE] + "See lib/legacy.py, not lib/never.py.\n",
        }
        self.assertEqual(
            whats(check_after(first, base, {GUIDE: base[GUIDE] + "More words.\n"})),
            [
                (
                    f"{GUIDE}:4",
                    "cites the path `lib/legacy.py`, which the tree does not have, nor did its base (a commit deleted "
                    "it)",
                    True,
                )
            ],
        )


class TestLeftBehind(unittest.TestCase):
    NOTES = f"{K}/docs/notes.md"
    BASE = dict(
        BASE,
        **{
            GUIDE: BASE[GUIDE] + "See docs/OLD_PLAN.md.\n",
            f"{K}/docs/notes.md": "The plan was in OLD_PLAN.md.\n",
            LIB: "def plan(n):\n    # as OLD_PLAN says\n    return n\n",
        },
    )

    def test_a_citation_to_nothing_the_pr_drops_and_leaves_elsewhere(self):
        why = f"(the PR removes a citation of it from {GUIDE})"
        self.assertEqual(
            whats(check(self.BASE, {GUIDE: BASE[GUIDE]})),
            [
                (
                    f"{self.NOTES}:1",
                    f"cites the file `OLD_PLAN.md`, which the tree does not have {why}",
                    None,
                ),
                (
                    f"{LIB}:2",
                    f"cites the name `OLD_PLAN`, which the tree does not have {why}",
                    None,
                ),
            ],
        )

    def test_a_citation_the_pr_rewords_is_not_dropped(self):
        pr = {GUIDE: BASE[GUIDE] + "The old plan is docs/OLD_PLAN.md.\n"}
        self.assertEqual(
            whats(check(self.BASE, pr)),
            [
                (
                    f"{GUIDE}:4",
                    "cites the path `docs/OLD_PLAN.md`, which the tree does not have (the PR's removed lines cite it "
                    "too)",
                    True,
                )
            ],
        )

    def test_a_comment_the_pr_removes_with_its_code_fixes_no_pointer(self):
        extra = f"{K}/lib/extra.py"
        code = "def keep():\n    return 1\n"
        base = dict(
            self.BASE,
            **{
                GUIDE: BASE[GUIDE],
                extra: "def plan_b(n):\n    # see docs/OLD_PLAN.md\n    return n\n\n\n"
                + code,
            },
        )
        self.assertEqual(check(base, {extra: code}), [])

    def test_a_citation_of_a_document_the_pr_deletes_is_the_broken_form(self):
        base = dict(self.BASE, **{f"{K}/docs/OLD_PLAN.md": "# Old plan\n"})
        pr = {GUIDE: BASE[GUIDE], f"{K}/docs/OLD_PLAN.md": None}
        self.assertEqual(
            whats(check(base, pr)),
            [(f"{LIB}:2", "cites the name `OLD_PLAN`, which the PR removes", None)],
        )


class TestRemovalNotes(unittest.TestCase):
    API = f"{K}/lib/api.h"
    BASE = dict(
        BASE,
        **{
            f"{K}/lib/api.h": "int kit_open_fast(void);\nint kit_open_slow(void);\nint kit_reset(void);\nint kit_reopen(void);\n"
        },
    )

    def test_a_note_naming_what_the_code_still_has(self):
        pr = {
            self.API: "/* kit_open_* and kit_reset are removed. */\n/* kit_reopen_all is removed (kit_reopen "
            "replaces it). */\nint kit_open_fast(void);\nint kit_reopen(void);\n"
        }
        self.assertEqual(
            [(x["at"], x["what"], x["more"]) for x in check(self.BASE, pr)],
            [
                (
                    f"{self.API}:1",
                    "the note says `kit_open_*` is removed, but the product code still has it",
                    f"({self.API}:3, `kit_open_fast`)",
                )
            ],
        )

    def test_the_names_a_note_says_are_removed(self):
        cases = {
            "Removed the kit_flush helper from kit_store": ["kit_flush"],
            "The kit_store_* hooks are dropped": ["kit_store_*"],
            "Removes the kit_flush helper from kit_store": [],
            "the store drops kit_flush_rows on a reset": [],
            "rows of kit_tile_h are dropped by the validator": [],
            "configs (an odd kit_tile_h) are dropped": [],
            "Pending: kit_flush_all is removed": [],
            "Removed: kit_flush, kit_drain (kit_reopen stays)": [
                "kit_flush",
                "kit_drain",
            ],
            "The header and its functions (kit_open_x, kit_close_*) are removed": [
                "kit_open_x",
                "kit_close_*",
            ],
            "it reads kit_open_x, and `kit_close_all` is removed": ["kit_close_all"],
            "kit_store keeps its rows": [],
            "the uses of kit_open_x are still being removed": [],
            "kit_open_x feeds the cache, so the exception is deleted with the port": [],
            "kit_slot_removed: removed": [],
        }
        for clause, want in cases.items():
            self.assertEqual(references.note_names(clause), want, clause)


class TestWiring(unittest.TestCase):
    def test_registered_as_a_tree_check(self):
        self.assertEqual(
            tree_checks.CHECKS["references"][:2], ("REFERENCES", "references")
        )
        self.assertIs(
            tree_checks.LINE_CHECKS["references"][0].__wrapped__, references.check
        )

    def test_a_pr_without_citations_has_no_items(self):
        self.assertEqual(check(BASE, {LIB: "def plan(n):\n    return n + 0\n"}), [])


if __name__ == "__main__":
    unittest.main()
