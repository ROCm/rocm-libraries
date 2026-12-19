# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/surface.py, the tree check `surface`: changes to the product's surface (removed public names, changed
signatures, exception types, new refusals, versions and install rules) that the PR's title and body do not name.
Made-up repositories (tests/tree_repo.py)."""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tree_repo import K, Repo, reads  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import prtree, surface, tree_checks  # noqa: E402

PY = f"{K}/lib/shapes.py"
H = f"{K}/include/kit/api.h"
CMAKE = f"{K}/CMakeLists.txt"
SHAPES = """MAX_SIDE = 64


def area(w, h, scale=1):
    if w < 0:
        raise ValueError("width must not be negative here")
    return w * h * scale


def perimeter(w, h):
    return 2 * (w + h)


def check_side(n):
    return n <= MAX_SIDE
"""
API = """#ifndef KIT_API_H
#define KIT_API_H
#define KIT_ABI_VERSION 3
typedef struct {
  int w;
} kit_box_t;
int kit_area(const kit_box_t* box);
int kit_perimeter(const kit_box_t* box);
enum kit_status { KIT_OK = 0, KIT_ERR_VALUE = 1 };
#endif
"""
BASE = {
    f"{K}/lib/__init__.py": "from .shapes import area\n",
    PY: SHAPES,
    H: API,
    CMAKE: "add_library(kit kit.c)\ninstall(TARGETS kit DESTINATION lib)\n",
}


def meta(title: str, body: str = "") -> str:
    return f"# PR #1: {title}\n- Author: @dev-a\n\n## Description\n{body}\n"


def check(
    base: dict, pr: dict, title: str = "fix(kit): a fix", body: str = ""
) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        return surface.check(Repo(d, base, pr).trees(meta=meta(title, body)), {})


def whats(items: list[dict]) -> list[tuple]:
    return [(x["at"], x["what"], x.get("lead")) for x in items]


class TestRemovedNames(unittest.TestCase):
    def test_a_public_name_the_head_defines_nowhere(self):
        pr = {
            PY: SHAPES.replace(
                "def perimeter(w, h):\n    return 2 * (w + h)\n\n\n", ""
            ),
            H: API.replace("int kit_perimeter(const kit_box_t* box);\n", "").replace(
                ", KIT_ERR_VALUE = 1", ""
            ),
        }
        self.assertEqual(
            whats(check(BASE, pr)),
            [
                (
                    f"{PY}:10",
                    "the PR removes the public names `perimeter`, which its title and body do not name",
                    True,
                ),
                (
                    f"{H}:8",
                    "the PR removes the public names `kit_perimeter`, `KIT_ERR_VALUE`, which its title and body do "
                    "not name",
                    True,
                ),
            ],
        )

    def test_a_moved_name_a_private_module_and_an_internal_header_are_no_items(self):
        base = dict(BASE, **{f"{K}/lib/_impl.py": "def helper():\n    return 1\n"})
        base[f"{K}/include/kit/api_internal.h"] = "int kit_secret(void);\n"
        pr = {
            PY: SHAPES.replace(
                "def perimeter(w, h):\n    return 2 * (w + h)\n\n\n", ""
            ),
            f"{K}/lib/edges.py": "def perimeter(w, h):\n    return 2 * (w + h)\n",
            f"{K}/lib/_impl.py": "X = 1\n",
            f"{K}/include/kit/api_internal.h": "int kit_other(void);\n",
            H: API.replace("int kit_perimeter(const kit_box_t* box);\n", ""),
            f"{K}/include/kit/edges.h": "int kit_perimeter(const kit_box_t* box);\n",
        }
        self.assertEqual(check(base, pr), [])


class TestSignaturesExceptionsRefusals(unittest.TestCase):
    def test_each_form_once(self):
        text = SHAPES.replace("scale=1", "scale=2").replace(
            "raise ValueError", "raise RuntimeError"
        )
        text = text.replace(
            "    return n <= MAX_SIDE\n",
            '    if n > MAX_SIDE:\n        raise ValueError("side exceeds the largest supported side")\n'
            "    return True\n",
        )
        self.assertEqual(
            whats(check(BASE, {PY: text})),
            [
                (
                    f"{PY}:4",
                    "the PR changes the signatures of `area` (`scale` defaults to `2`, not `1`), which its title and "
                    "body do not name",
                    True,
                ),
                (
                    f"{PY}:6",
                    "the PR changes exception types: `ValueError` -> `RuntimeError` in `area`, which its title and "
                    "body do not name",
                    True,
                ),
                (
                    f"{PY}:16",
                    "the PR adds refusals to the existing functions `check_side`, which its title and body do not "
                    "name",
                    True,
                ),
            ],
        )

    def test_a_parameter_lost_and_one_needed(self):
        text = SHAPES.replace("def perimeter(w, h):", "def perimeter(w, depth):")
        self.assertEqual(
            [x["what"] for x in check(BASE, {PY: text})],
            [
                "the PR changes the signatures of `perimeter` (loses `h`; needs `depth`), which its title and body "
                "do not name"
            ],
        )


class TestVersionsAndInstalls(unittest.TestCase):
    def test_a_version_and_an_install_rule(self):
        pr = {
            H: API.replace("KIT_ABI_VERSION 3", "KIT_ABI_VERSION 4"),
            CMAKE: BASE[CMAKE]
            + "install(FILES include/kit/api.h DESTINATION include/kit)\n",
        }
        self.assertEqual(
            whats(check(BASE, pr)),
            [
                (
                    f"{H}:3",
                    "the PR changes versions: `KIT_ABI_VERSION` 3 -> 4, which its title and body do not name",
                    True,
                ),
                (
                    f"{CMAKE}:3",
                    "the PR changes install rules: +`install(FILES include/kit/api.h DESTINATION include/kit)`, which "
                    "its title and body do not name",
                    True,
                ),
            ],
        )

    def test_an_install_rule_for_tests_is_no_change_of_the_surface(self):
        rule = 'install(FILES tools/probe.py DESTINATION "${KIT_TEST_INSTALL_DIR}/support")\n'
        pr = {CMAKE: BASE[CMAKE] + rule}
        self.assertEqual(check(BASE, pr, title="test(kit): stage the probe"), [])
        self.assertTrue(
            surface.installs_tests(["FILES", "a.py", "DESTINATION", "share/kit/tests"])
        )
        self.assertFalse(
            surface.installs_tests(
                [
                    "TARGETS",
                    "kit",
                    "RUNTIME",
                    "DESTINATION",
                    "bin",
                    "LIBRARY",
                    "DESTINATION",
                    "tests/lib",
                ]
            )
        )
        self.assertFalse(
            surface.installs_tests(["FILES", "latest.h", "DESTINATION", "include"])
        )


class TestReads(unittest.TestCase):
    def test_the_forms_read_the_pr_s_files_in_one_batch_for_each_tree(self):
        pr = {
            H: API.replace("KIT_ABI_VERSION 3", "KIT_ABI_VERSION 4"),
            PY: SHAPES.replace(
                "    return 2 * (w + h)",
                '    if w < 0:\n        raise ValueError("no negative widths")\n    return 2 * (w + h)',
            ),
            CMAKE: BASE[CMAKE]
            + "install(FILES include/kit/api.h DESTINATION include/kit)\n",
        }
        with tempfile.TemporaryDirectory() as d:
            trees = Repo(d, BASE, pr).trees(meta=meta("fix(kit): a fix"))
            got = reads(trees)
            self.assertTrue(surface.check(trees, {}))
        self.assertEqual(
            [(rev, sorted(paths)) for rev, paths in got],
            [(trees.mb, sorted([CMAKE, H, PY])), (trees.head, sorted([CMAKE, H, PY]))],
        )


class TestDescription(unittest.TestCase):
    PR = {
        H: API.replace("KIT_ABI_VERSION 3", "KIT_ABI_VERSION 4"),
        PY: SHAPES.replace("def perimeter(w, h):\n    return 2 * (w + h)\n\n\n", ""),
    }

    def test_changes_the_body_names_are_no_items(self):
        body = "Bumps the ABI and drops the perimeter helper."
        self.assertEqual(check(BASE, self.PR, body=body), [])

    def test_a_title_that_promises_no_product_change_is_a_flag(self):
        items = check(
            BASE, self.PR, title="test(kit): cover the shapes", body="Bumps the ABI."
        )
        self.assertEqual(
            whats(items),
            [
                (
                    f"{PY}:10",
                    "the title's type `test` says the PR leaves the product as it is, but it changes the product's "
                    "surface: removed public names (1), changed versions (1)",
                    None,
                ),
                (
                    f"{PY}:10",
                    "the PR removes the public names `perimeter`, which its title and body do not name",
                    True,
                ),
            ],
        )

    def test_without_the_title_and_body_the_check_is_not_run(self):
        with tempfile.TemporaryDirectory() as d:
            trees = Repo(d, BASE, self.PR).trees()
            with self.assertRaises(prtree.NotRun):
                surface.check(trees, {})

    def test_reading_the_description(self):
        self.assertEqual(
            surface.pr_text(meta("feat: x", "body\ntext")), ("feat: x", "body\ntext\n")
        )
        self.assertEqual(surface.title_type("refactor(kit)!: y"), "refactor")
        self.assertEqual(
            surface.name_words("kitRow2tileABI_value"),
            ["kit", "row2tile", "abi", "value"],
        )
        d = surface.Description("fix: a", "Drops the box area check, see `KIT_OK`.")
        self.assertTrue(d.names(["kit_ok"]))
        self.assertTrue(d.names(["box_area"]))
        self.assertTrue(d.names(["area check"]))
        self.assertFalse(d.names(["box_areas", "kit"]))


class TestReaders(unittest.TestCase):
    def test_declarations(self):
        text = (
            '#ifndef A_H\n#define A_H\n#define A_LIMIT 4\nextern "C" {\nstruct a_box;\n'
            "typedef struct a_pair { int x; } a_pair_t;\nusing a_size = int;\n"
            "static inline int a_twice(int x) { return x * 2; }\n"
            "int a_make(struct a_box* out, int n); // int a_old(void);\nenum a_mode { A_FAST, A_SAFE = 2 };\n"
            "class a_tool {\n public:\n  a_tool();\n  int run(int n) const;\n};\n}\n#endif\n"
        )
        self.assertEqual(
            surface.declarations(text),
            {
                "A_LIMIT": 3,
                "a_box": 5,
                "a_pair": 6,
                "a_pair_t": 6,
                "a_size": 7,
                "a_twice": 8,
                "a_make": 9,
                "a_mode": 10,
                "A_FAST": 10,
                "A_SAFE": 10,
                "a_tool": 11,
                "run": 14,
            },
        )

    def test_public_headers_and_modules(self):
        self.assertTrue(surface.public_header("p/include/kit/api.h"))
        self.assertFalse(surface.public_header("p/include/kit/api_internal.h"))
        self.assertFalse(surface.public_header("p/include/kit/detail/x.hpp"))
        self.assertFalse(surface.public_header("p/src/api.h"))
        listing = {"p/lib/__init__.py", "p/lib/a.py", "p/tools/b.py"}
        self.assertTrue(surface.public_module("p/lib/a.py", listing))
        self.assertFalse(surface.public_module("p/tools/b.py", listing))
        self.assertFalse(
            surface.public_module("p/lib/_c.py", listing | {"p/lib/_c.py"})
        )

    def test_registered_as_a_tree_check(self):
        self.assertEqual(tree_checks.CHECKS["surface"][:2], ("SURFACE", "surface"))
        self.assertIs(tree_checks.LINE_CHECKS["surface"][0].__wrapped__, surface.check)


if __name__ == "__main__":
    unittest.main()
