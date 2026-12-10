# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_CTEST_DIR = Path(__file__).resolve().parent.parent
_PARSER = _CTEST_DIR / "parse_catch2_categories.py"

sys.path.insert(0, str(_CTEST_DIR))
import parse_catch2_categories as pcc  # noqa: E402

# The status TestCategories.cmake turns into a configure error. Written as a literal on
# purpose: comparing with the parser's own constant would pass if both drifted from CMake.
_INVALID_CONFIG_STATUS = 2


class TestValidateCategories(unittest.TestCase):
    def test_os_specific_exclude_tags_are_checked_for_every_host(self):
        for key in ("exclude_tags", "exclude_tags_windows", "exclude_tags_linux"):
            with self.subTest(key=key):
                errors = pcc.validate_categories(
                    {"quick": {"test_tags": ["[smoke]"], key: ["not a tag"]}}
                )
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(f"{key}: Invalid tag syntax", errors[0])


class TestInvalidConfigExitStatus(unittest.TestCase):
    def _run(self, yaml_text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_categories.yaml"
            path.write_text(yaml_text, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(_PARSER), str(path), "catch2-target", directory],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_invalid_tag(self):
        result = self._run("test_categories:\n  quick:\n    test_tags: ['not a tag']\n")
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("validation error", result.stderr)

    def test_invalid_os_specific_exclude_tag(self):
        # One of the two lists names the other OS; both have to be rejected on any host.
        for key in ("exclude_tags_windows", "exclude_tags_linux"):
            with self.subTest(key=key):
                result = self._run(
                    "test_categories:\n  quick:\n    test_tags: ['[smoke]']\n"
                    f"    {key}: ['not a tag']\n"
                )
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn(f"{key}: Invalid tag syntax", result.stderr)

    def test_value_that_is_not_a_list(self):
        # A string would be read one character at a time (labels `q;u;i;c;k`) and a
        # number crashes the parser with status 1, which only warns.
        for key, value in (
            ("test_tags", "'[smoke]'"),
            ("test_tags", "5"),
            ("exclude_tags", "'~[slow]'"),
            ("exclude_tags_windows", "5"),
            ("exclude_tags_linux", "'~[slow]'"),
            ("labels", "quick"),
        ):
            with self.subTest(key=key, value=value):
                fields = {"test_tags": "['[smoke]']", "labels": "[quick]"}
                fields[key] = value
                body = "".join(f"    {k}: {v}\n" for k, v in fields.items())
                result = self._run(f"test_categories:\n  quick:\n{body}")
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn(f"{key}: must be a list", result.stderr)

    def test_empty_string_and_null_list_values_exit_zero(self):
        for key in ("test_tags", "exclude_tags", "exclude_tags_windows", "labels"):
            for value in ('""', "null"):
                with self.subTest(key=key, value=value):
                    fields = {"test_tags": "['[smoke]']", "labels": "[quick]"}
                    fields[key] = value
                    body = "".join(f"    {k}: {v}\n" for k, v in fields.items())
                    result = self._run(f"test_categories:\n  quick:\n{body}")
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_yaml_syntax_error(self):
        result = self._run("test_categories: [unterminated\n")
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("Invalid YAML syntax", result.stderr)

    def test_top_level_that_is_not_a_mapping(self):
        for name, text in (
            ("empty", ""),
            ("only comments", "# nothing here\n"),
            ("list", "- quick\n"),
        ):
            with self.subTest(name=name):
                result = self._run(text)
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn("must contain a mapping", result.stderr)

    def test_missing_yaml_file_is_not_an_invalid_config(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    str(_PARSER),
                    str(Path(directory) / "absent.yaml"),
                    "t",
                    directory,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("YAML file not found", result.stderr)

    def test_valid_yaml_exits_zero(self):
        result = self._run("test_categories:\n  quick:\n    test_tags: ['[smoke]']\n")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
