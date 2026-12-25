# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_CTEST_DIR = _TESTS_DIR.parent

sys.path.insert(0, str(_CTEST_DIR))
import parse_ctest_categories as pcc  # noqa: E402

# The status TestCategories.cmake turns into a configure error. Written as a literal on
# purpose: comparing with the parser's own constant would pass if both drifted from CMake.
_INVALID_CONFIG_STATUS = 2

# `.*` is the shape that needs exclude_tests: every test is a candidate and one
# entry must be left out. The other categories show that skipping is per category.
CATEGORIES = {
    "quick": {"test_patterns": [".*"]},
    "ffm-quick": {
        "test_patterns": [".*"],
        "exclude_tests": ["plain_binary"],
        "labels": ["ffm-full"],
    },
    "unit": {"test_patterns": ["plain_binary", "other_binary"]},
}


class TestExcludeTestsInstallLabels(unittest.TestCase):
    def test_skipped_test_keeps_every_other_category_label(self):
        labels = pcc._compute_install_labels(
            CATEGORIES, {}, ["plain_binary", "other_binary"]
        )

        self.assertEqual(
            labels["plain_binary"],
            ["quick", "standard", "comprehensive", "full", "unit"],
        )
        self.assertEqual(
            labels["other_binary"],
            [
                "quick",
                "standard",
                "comprehensive",
                "full",
                "ffm-quick",
                "ffm-full",
                "unit",
            ],
        )

    def test_regex_entry_skips_every_match(self):
        categories = {
            "ffm-quick": {
                "test_patterns": [".*"],
                "exclude_tests": ["skipped_.*"],
            }
        }

        labels = pcc._compute_install_labels(
            categories, {}, ["skipped_one", "skipped_two", "kept"]
        )

        self.assertEqual(labels["skipped_one"], [])
        self.assertEqual(labels["skipped_two"], [])
        self.assertEqual(labels["kept"], ["ffm-quick"])


class TestExcludeTestsBuildTreeLabels(unittest.TestCase):
    def test_skipped_test_is_unlabelled_in_the_build_tree(self):
        cmake = shutil.which("cmake")
        ctest = shutil.which("ctest")
        if not cmake or not ctest:
            self.skipTest("CMake and CTest are required for category integration")

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            build = source / "build"
            (source / "categories.yaml").write_text(
                "test_categories:\n"
                "  ffm-quick:\n"
                "    test_patterns:\n"
                "      - '.*'\n"
                "    exclude_tests:\n"
                "      - 'plain_binary'\n",
                encoding="utf-8",
            )
            module = (_CTEST_DIR / "TestCategories.cmake").as_posix()
            # No EXPLICIT_TESTS: this is the get_property(DIRECTORY ... TESTS) loop,
            # whose regex match is evaluated by CMake rather than Python.
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.20)
project(ExcludeTests NONE)
enable_testing()
include("{module}")
foreach(name plain_binary other_binary)
    add_test(NAME ${{name}} COMMAND "${{CMAKE_COMMAND}}" -E true)
endforeach()
apply_ctest_category_labels("${{CMAKE_CURRENT_SOURCE_DIR}}/categories.yaml")
""",
                encoding="utf-8",
            )
            configured = subprocess.run(
                [
                    cmake,
                    "-S",
                    str(source),
                    "-B",
                    str(build),
                    f"-DPython3_EXECUTABLE={sys.executable}",
                    f"-DROCM_LIBRARIES_ROOT={_CTEST_DIR.parent.parent}",
                ],
                capture_output=True,
                cwd=source,
                text=True,
                check=False,
            )
            self.assertEqual(
                configured.returncode, 0, configured.stdout + configured.stderr
            )
            # A multi-config generator (Visual Studio) lists no tests without -C.
            selected = subprocess.run(
                [
                    ctest,
                    "--test-dir",
                    str(build),
                    "-C",
                    "Debug",
                    "--show-only=json-v1",
                    "-L",
                    "^ffm-quick$",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(selected.returncode, 0, selected.stderr)
            self.assertEqual(
                {test["name"] for test in json.loads(selected.stdout)["tests"]},
                {"other_binary"},
            )


class TestInvalidConfigExitStatus(unittest.TestCase):
    def _run(self, yaml_text, *extra_args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_categories.yaml"
            path.write_text(yaml_text, encoding="utf-8")
            return subprocess.run(
                [
                    sys.executable,
                    str(_CTEST_DIR / "parse_ctest_categories.py"),
                    str(path),
                    *extra_args,
                ],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_yaml_syntax_error(self):
        result = self._run("quick: [unterminated\n")
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("Invalid YAML syntax", result.stderr)

    def test_top_level_that_is_not_a_mapping(self):
        for name, text in (
            ("empty", ""),
            ("only comments", "# nothing here\n"),
            ("list", "- quick\n- standard\n"),
        ):
            with self.subTest(name=name):
                result = self._run(text)
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn("must contain a mapping", result.stderr)

    def test_value_that_is_not_a_list(self):
        # A string would be read one character at a time and a number crashes the parser
        # with status 1, which only warns.
        for name, text, expected in (
            ("pattern string", "quick:\n  test_patterns: '.*'\n", "test_patterns"),
            ("pattern number", "quick:\n  test_patterns: 5\n", "test_patterns"),
            (
                "labels string",
                "quick:\n  test_patterns: ['a']\n  labels: quick\n",
                "labels",
            ),
            (
                "exclude_tests string",
                "quick:\n  test_patterns: ['.*']\n  exclude_tests: a\n",
                "exclude_tests",
            ),
            (
                "general_exclude labels",
                "quick:\n  test_patterns: ['a']\ngeneral_exclude:\n  linux:\n    labels: x\n",
                "labels",
            ),
        ):
            with self.subTest(name=name):
                result = self._run(text)
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn(f"{expected}: must be a list", result.stderr)

    def test_shorthand_or_reserved_mapping_of_the_wrong_type(self):
        # Each of these used to be normalized into something valid: `quick: 0` into an empty
        # list, `test_categories: [a]` into a category named test_categories, and a
        # general_exclude section that is not a mapping into an empty one.
        for name, text, expected in (
            ("shorthand number", "quick: 0\n", "category 'quick': must be a mapping"),
            (
                "shorthand false",
                "quick: false\n",
                "category 'quick': must be a mapping",
            ),
            (
                "shorthand string",
                "quick: plain_binary\n",
                "category 'quick': must be a mapping",
            ),
            (
                "test_categories list",
                "test_categories: [a]\n",
                "test_categories: must be a mapping",
            ),
            (
                "test_categories null",
                "test_categories:\n",
                "test_categories: must be a mapping",
            ),
            (
                "general_exclude list",
                "quick: [a]\ngeneral_exclude: [exclude_windows]\n",
                "general_exclude: must be a mapping",
            ),
            (
                "general_exclude section string",
                "quick: [a]\ngeneral_exclude:\n  exclude_windows: quick\n",
                "general_exclude 'exclude_windows': must be a mapping",
            ),
            (
                "general_exclude section null",
                "quick: [a]\ngeneral_exclude:\n  exclude_windows:\n",
                "general_exclude 'exclude_windows': must be a mapping",
            ),
        ):
            with self.subTest(name=name):
                result = self._run(text)
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn(expected, result.stderr)

    def test_valid_shorthand_and_empty_reserved_mappings_exit_zero(self):
        for name, text, expected in (
            ("list", "quick: [a, b]\n", "quick"),
            ("empty list", "quick: []\n", "quick"),
            ("null", "quick:\n", "quick"),
            ("empty string", "quick: ''\n", "quick"),
            ("nested test_categories", "test_categories:\n  quick: [a]\n", "quick"),
            ("empty test_categories", "test_categories: {}\n", ""),
            (
                "empty general_exclude",
                "quick: [a]\ngeneral_exclude: {}\n",
                "quick",
            ),
        ):
            with self.subTest(name=name):
                result = self._run(text, "--print-categories")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)

    def test_empty_string_and_null_list_values_exit_zero(self):
        for key in (
            "test_patterns",
            "test_labels",
            "exclude",
            "labels",
            "exclude_tests",
        ):
            for value in ('""', "null"):
                with self.subTest(key=key, value=value):
                    fields = {"test_patterns": "['a']"}
                    fields[key] = value
                    body = "".join(f"  {k}: {v}\n" for k, v in fields.items())
                    result = self._run(f"quick:\n{body}")
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_flat_form_with_general_exclude_is_not_read_as_a_category(self):
        result = self._run(
            "quick:\n  test_patterns: ['a']\ngeneral_exclude:\n  linux:\n    labels: [x]\n",
            "--print-categories",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "quick")

    def test_invalid_regular_expression_when_expanded_against_known_tests(self):
        result = self._run(
            "quick:\n  test_patterns: ['(unclosed.*']\n", "--explicit-tests", "a;b"
        )
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("invalid regular expression", result.stderr)

    def test_missing_yaml_file_is_not_an_invalid_config(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    str(_CTEST_DIR / "parse_ctest_categories.py"),
                    str(Path(directory) / "absent.yaml"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("not found", result.stderr)

    def test_valid_yaml_exits_zero(self):
        result = self._run("quick:\n  test_patterns: ['plain_binary']\n")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
