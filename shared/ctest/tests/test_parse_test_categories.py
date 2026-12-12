# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import platform

_TESTS_DIR = Path(__file__).resolve().parent
_CTEST_DIR = _TESTS_DIR.parent
_PARSER = _CTEST_DIR / "parse_test_categories.py"
_CATCH2_PARSER = _CTEST_DIR / "parse_catch2_categories.py"

sys.path.insert(0, str(_CTEST_DIR))
import parse_test_categories as ptc  # noqa: E402

# The status TestCategories.cmake turns into a configure error. Written as a literal on
# purpose: comparing with the parser's own constant would pass if both drifted from CMake.
_INVALID_CONFIG_STATUS = 2

MINIMAL_YAML = """
test_categories:
  quick:
    test_yaml: smoke.yaml
    test_patterns:
      - "*quick*"
    exclude:
      - "*known_bug*"
    labels:
      - quick
execution_settings:
  category_timeouts:
    quick: 60
"""

PATTERNS_ONLY_YAML = """
test_categories:
  quick:
    test_patterns:
      - "*quick*"
    labels:
      - quick
execution_settings:
  category_timeouts:
    quick: 60
  environment:
    OMP_NUM_THREADS: "4"
"""

# Excludes every test on one arch. The parser cannot express this as a gtest
# filter, so it must emit the suite DISABLED. See
# https://github.com/ROCm/rocm-libraries/issues/11163.
EXCLUDE_GPU_ALL_YAML = """
test_categories:
  quick:
    test_patterns:
      - "*quick*"
    exclude:
      - "*DISABLED*"
    labels:
      - quick
  standard:
    test_patterns:
      - "*std*"
    labels:
      - standard
  nightly:
    test_patterns:
      - "*night*"
    labels:
      - nightly
exclude_gpu:
  exclude_gpu_gfx110X:
    test_patterns:
      - "*"
    labels:
      - quick
      - standard
      - nightly
      - ex_gpu_gfx110X
execution_settings:
  category_timeouts:
    quick: 60
    standard: 60
    nightly: 60
"""

# Two keys matching one arch: a match-everything pattern labelled only for
# `quick`, and a narrower pattern labelled only for `standard`. Exclusion
# patterns are unioned across matching keys, so this pins that the DISABLED
# decision is made per category rather than from the union.
EXCLUDE_GPU_MIXED_YAML = """
test_categories:
  quick:
    test_patterns:
      - "*qk*"
    labels:
      - quick
  standard:
    test_patterns:
      - "*std*"
    labels:
      - standard
exclude_gpu:
  exclude_gpu_gfx11X:
    test_patterns:
      - "*"
    labels:
      - quick
      - ex_gpu_gfx1100
  exclude_gpu_gfx1100:
    test_patterns:
      - "*Flaky*"
    labels:
      - standard
      - ex_gpu_gfx1100
execution_settings:
  category_timeouts:
    quick: 60
    standard: 60
"""

CATCH2_YAML = """
test_categories:
  quick:
    test_tags:
      - "[kernel-graph]"
    labels:
      - quick
execution_settings:
  category_timeouts:
    quick: 60
"""

# Partial exclusion: some tests still run, so the suite must stay enabled.
EXCLUDE_GPU_PARTIAL_YAML = """
test_categories:
  quick:
    test_patterns:
      - "*quick*"
    labels:
      - quick
exclude_gpu:
  exclude_gpu_gfx110X:
    test_patterns:
      - "*Integration*"
    labels:
      - quick
      - ex_gpu_gfx110X
execution_settings:
  category_timeouts:
    quick: 60
"""


class TestDevelopHelperFunctions(unittest.TestCase):
    def test_cmake_quote_simple(self):
        self.assertEqual(ptc._cmake_quote("foo"), "[[foo]]")
        self.assertEqual(ptc._cmake_quote("../mylib-test"), "[[../mylib-test]]")

    def test_cmake_quote_escapes_brackets(self):
        self.assertEqual(ptc._cmake_quote("a]]b"), "[=[a]]b]=]")

    def test_cmake_quote_value_ending_in_bracket(self):
        # [[--range=[0,4]]] would end at the first "]]", inside the value.
        self.assertEqual(ptc._cmake_quote("--range=[0,4]"), "[=[--range=[0,4]]=]")

    def test_format_cmake_args_empty(self):
        self.assertEqual(ptc._format_cmake_args([]), "")

    def test_format_cmake_args_multiple(self):
        out = ptc._format_cmake_args(["--test-article", "my.article"])
        self.assertEqual(out, " [[--test-article]] [[my.article]]")

    def test_dedupe_preserve_order(self):
        self.assertEqual(
            ptc._dedupe_preserve_order(["quick", "ci", "quick", "extra"]),
            ["quick", "ci", "extra"],
        )

    def test_format_gtest_command_tail_with_command_args(self):
        tail = ptc._format_gtest_command_tail(
            "mylib-test",
            "*quick*",
            "",
            command_args_string=" [[--test-article]] [[article1]]",
        )
        self.assertEqual(
            tail,
            "mylib-test [[--test-article]] [[article1]] --gtest_filter=*quick*",
        )

    def test_format_install_add_test_line_custom_executable_and_args(self):
        line = ptc._format_install_add_test_line(
            False,
            "prefix",
            "quick",
            "mylib-test",
            "*quick*",
            "",
            "/usr/bin/python3",
            install_executable="../custom/binary",
            install_command_args_string=" [[--test-config]] [[cfg.json]]",
        )
        self.assertIn("add_test(prefix_quick_suite [[../custom/binary]]", line)
        self.assertIn("[[--test-config]] [[cfg.json]]", line)
        self.assertIn("--gtest_filter=*quick*", line)


class TestHelperFunctions(unittest.TestCase):
    def test_format_extra_args_empty(self):
        self.assertEqual(ptc._format_extra_args([]), "")
        self.assertEqual(ptc._format_extra_args(None), "")

    def test_format_extra_args_quotes_spaces(self):
        # CMake does not treat single quotes as quoting, so a shell-quoted
        # 'value with spaces' would reach the test as three arguments.
        out = ptc._format_extra_args(["--flag", "value with spaces"])
        self.assertEqual(out, " --flag [[value with spaces]]")

    def test_format_extra_args_leaves_simple_args_bare(self):
        out = ptc._format_extra_args(["--test_prob", "0.02", "--gtest_repeat=2"])
        self.assertEqual(out, " --test_prob 0.02 --gtest_repeat=2")

    def test_format_extra_args_quotes_trailing_newline(self):
        # A YAML block scalar ends in a newline, which CMake would drop from a
        # bare argument.
        out = ptc._format_extra_args(["value\n"])
        self.assertEqual(out, " [[value\n]]")

    def test_rtest_script_basename(self):
        self.assertEqual(ptc._rtest_script_basename("rocblas-test"), "rocblas_rtest.py")
        self.assertEqual(ptc._rtest_script_basename("hipblas-test"), "hipblas_rtest.py")
        self.assertEqual(ptc._rtest_script_basename("my-lib-test"), "my-lib_rtest.py")
        self.assertEqual(
            ptc._rtest_script_basename("custom_gtest"), "custom_gtest_rtest.py"
        )

    def test_ctest_python_command_platform(self):
        self.assertEqual(ptc._ctest_python_command(False), "python3")
        self.assertEqual(ptc._ctest_python_command(True), "python")

    def test_format_gtest_command_tail_yaml_and_filter(self):
        tail = ptc._format_gtest_command_tail(
            "rocblas-test",
            "*quick*-*known_bug*",
            "",
            test_yaml="rocblas_smoke.yaml",
        )
        self.assertEqual(
            tail,
            "rocblas-test --yaml rocblas_smoke.yaml --gtest_filter=*quick*-*known_bug*",
        )

    def test_format_gtest_command_tail_yaml_only(self):
        tail = ptc._format_gtest_command_tail(
            "rocblas-test", "", "", test_yaml="rocblas_smoke.yaml"
        )
        self.assertEqual(tail, "rocblas-test --yaml rocblas_smoke.yaml")

    def test_format_category_command_rtest_driver(self):
        cmd = ptc._format_category_command(
            True,
            "rocblas-test",
            "rocblas-test",
            "*quick*",
            "",
            "quick",
        )
        self.assertEqual(cmd, "python3 rocblas_rtest.py -t ctest_quick")

    def test_format_category_command_rtest_driver_windows(self):
        cmd = ptc._format_category_command(
            True,
            "rocblas-test",
            "rocblas-test",
            "*quick*",
            "",
            "quick",
            is_windows=True,
        )
        self.assertEqual(cmd, "python rocblas_rtest.py -t ctest_quick")

    def test_format_install_add_test_line_rtest_windows(self):
        line = ptc._format_install_add_test_line(
            True,
            "rocblas-test",
            "quick",
            "rocblas-test",
            "*quick*",
            "",
            None,
            is_windows=True,
        )
        self.assertIn(
            'add_test(rocblas-test_quick_suite python "../rocblas_rtest.py"', line
        )

    def test_format_category_command_direct_gtest(self):
        cmd = ptc._format_category_command(
            False,
            "rocblas-test",
            "rocblas-test",
            "*quick*-*known_bug*",
            " --iterations 2",
            "quick",
            test_yaml="smoke.yaml",
        )
        self.assertIn("--yaml smoke.yaml", cmd)
        self.assertIn("--gtest_filter=*quick*-*known_bug*", cmd)
        self.assertIn(" --iterations 2", cmd)

    def test_format_install_add_test_line_direct(self):
        line = ptc._format_install_add_test_line(
            False,
            "rocblas-test",
            "quick",
            "rocblas-test",
            "*quick*",
            "",
            "/usr/bin/python3",
            test_yaml="smoke.yaml",
        )
        self.assertIn("add_test(rocblas-test_quick_suite [[../rocblas-test]]", line)
        self.assertIn("--yaml smoke.yaml", line)


class TestValidation(unittest.TestCase):
    def test_validate_identifier_rejects_unsafe(self):
        self.assertIsNotNone(ptc.validate_identifier("bad;name"))

    def test_validate_gtest_pattern_accepts_wildcards(self):
        self.assertIsNone(ptc.validate_gtest_pattern("*quick*"))
        self.assertIsNone(ptc.validate_gtest_pattern("*pre_checkin*"))

    def test_validate_config_requires_patterns_or_yaml(self):
        errors = ptc.validate_config({"quick": {"labels": ["quick"]}}, None)
        self.assertTrue(any("test_patterns and/or test_yaml" in e for e in errors))

    def test_validate_config_accepts_test_yaml_only(self):
        errors = ptc.validate_config(
            {"quick": {"test_yaml": "smoke.yaml", "labels": ["quick"]}}, None
        )
        self.assertEqual(errors, [])

    def test_validate_config_checks_os_specific_excludes_for_every_host(self):
        for key in ("exclude", "exclude_windows", "exclude_linux"):
            with self.subTest(key=key):
                errors = ptc.validate_config(
                    {"quick": {"test_patterns": ["*quick*"], key: ["Bad?Pattern"]}},
                    None,
                )
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(f"{key}: Invalid gtest pattern", errors[0])

    def test_validate_config_requires_lists_for_list_valued_keys(self):
        for key in (
            "test_patterns",
            "exclude",
            "exclude_windows",
            "exclude_linux",
            "labels",
        ):
            with self.subTest(key=key):
                # test_yaml keeps the category valid when test_patterns is the bad key.
                category = {
                    "test_patterns": ["*quick*"],
                    "test_yaml": "smoke.yaml",
                    key: "*quick*",
                }
                errors = ptc.validate_config({"quick": category}, None)
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(f"{key}: must be a list", errors[0])

    def test_validate_config_reads_empty_string_and_null_as_empty_lists(self):
        # `labels: ""` and `labels:` (null) were accepted before the list check existed.
        for value in ("", None):
            for key in ("exclude", "exclude_windows", "exclude_linux", "labels"):
                with self.subTest(key=key, value=value):
                    category = {"test_patterns": ["*quick*"], key: value}
                    self.assertEqual(ptc.validate_config({"quick": category}, None), [])
            with self.subTest(key="test_patterns", value=value):
                category = {"test_patterns": value, "test_yaml": "smoke.yaml"}
                self.assertEqual(ptc.validate_config({"quick": category}, None), [])
            with self.subTest(key="exclude_gpu", value=value):
                gpu = {"gfx942": {"test_patterns": value, "labels": value}}
                self.assertEqual(
                    ptc.validate_config({"quick": {"test_patterns": ["*q*"]}}, gpu), []
                )

    def test_validate_config_requires_lists_in_exclude_gpu(self):
        for key in ("test_patterns", "labels"):
            with self.subTest(key=key):
                errors = ptc.validate_config(
                    {"quick": {"test_patterns": ["*quick*"]}},
                    {
                        "gfx942": {
                            "test_patterns": ["*Slow*"],
                            "labels": ["quick"],
                            key: "x",
                        }
                    },
                )
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(f"{key}: must be a list", errors[0])

    def test_parse_exclude_gpu_key(self):
        self.assertEqual(
            ptc.parse_exclude_gpu_key("exclude_gpu_gfx942"), ("gfx942", None)
        )
        self.assertEqual(
            ptc.parse_exclude_gpu_key("exclude_gpu_gfx942_linux"), ("gfx942", "linux")
        )
        self.assertEqual(ptc.parse_exclude_gpu_key("invalid"), (None, None))

    def test_exclude_gpu_key_applies(self):
        self.assertTrue(ptc.exclude_gpu_key_applies(None, False, True))
        self.assertTrue(ptc.exclude_gpu_key_applies("linux", False, True))
        self.assertFalse(ptc.exclude_gpu_key_applies("windows", False, True))

    def test_gpu_arch_matches(self):
        self.assertTrue(ptc.gpu_arch_matches("gfx1150", "gfx1150"))
        self.assertTrue(ptc.gpu_arch_matches("gfx1150", "gfx115X"))
        self.assertFalse(ptc.gpu_arch_matches("gfx1150", "gfx942"))


class TestCliIntegration(unittest.TestCase):
    def _run_parser(self, yaml_text, *extra_args, install_file=None):
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "test_categories.yaml"
            yaml_path.write_text(yaml_text, encoding="utf-8")
            install_path = None
            cmd = [
                sys.executable,
                str(_PARSER),
                str(yaml_path),
                "rocblas-test",
                tmp,
            ]
            if install_file is not None:
                install_path = Path(tmp) / install_file
                cmd.append(str(install_path))
            cmd.extend(extra_args)
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            install_contents = (
                install_path.read_text(encoding="utf-8") if install_path else None
            )
            return result, install_contents

    def test_cli_direct_gtest_emits_yaml_and_filter(self):
        result, _ = self._run_parser(MINIMAL_YAML)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn(
            "COMMAND rocblas-test --yaml smoke.yaml --gtest_filter=*quick*-*known_bug*",
            result.stdout,
        )
        self.assertIn('LABELS "quick"', result.stdout)

    def test_cli_rtest_driver_emits_rtest_command(self):
        result, _ = self._run_parser(MINIMAL_YAML, "--use-rtest-driver")
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        expected_py = ptc._ctest_python_command(platform.system() == "Windows")
        self.assertIn(
            f"COMMAND {expected_py} rocblas_rtest.py -t ctest_quick",
            result.stdout,
        )

    def test_cli_command_arg_injected_before_filter(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML,
            "--command-arg=--test-article",
            "--command-arg=article1",
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn(
            "COMMAND rocblas-test [[--test-article]] [[article1]] --gtest_filter=*quick*",
            result.stdout,
        )

    def test_cli_test_name_prefix(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML, "--test-name-prefix", "provider_gtest"
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("NAME provider_gtest_quick_suite", result.stdout)

    def test_cli_additional_label_merged_and_deduped(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML,
            "--additional-label",
            "ci",
            "--additional-label",
            "quick",
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn('LABELS "quick;ci"', result.stdout)

    def test_cli_environment_override(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML, "--environment", "OMP_NUM_THREADS=24"
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn('ENVIRONMENT "OMP_NUM_THREADS=24"', result.stdout)

    def test_cli_environment_modification_emitted(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML,
            "--environment-modification",
            "PATH=path_list_prepend:/opt/rocm/bin",
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn(
            'ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:/opt/rocm/bin"',
            result.stdout,
        )

    def test_cli_fixtures_required_emitted(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML, "--fixtures-required", "my_setup_fixture"
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn('FIXTURES_REQUIRED "my_setup_fixture"', result.stdout)

    def test_cli_install_command_arg_and_executable(self):
        result, install_contents = self._run_parser(
            PATTERNS_ONLY_YAML,
            "--install-command-arg=--test-config",
            "--install-command-arg=config.json",
            "--install-executable",
            "../provider_gtest",
            install_file="install_CTestTestfile.cmake",
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIsNotNone(install_contents)
        self.assertIn(
            "add_test(rocblas-test_quick_suite [[../provider_gtest]]", install_contents
        )
        self.assertIn("[[--test-config]] [[config.json]]", install_contents)
        self.assertIn("--gtest_filter=*quick*", install_contents)

    def _install_timeouts(self, install_contents, **env):
        """Evaluate an install-tree test file with ctest; return {test: TIMEOUT}."""
        ctest = shutil.which("ctest")
        if ctest is None:
            self.skipTest("ctest not found")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "CTestTestfile.cmake").write_text(
                install_contents, encoding="utf-8"
            )
            run_env = {
                k: v for k, v in os.environ.items() if k != ptc.TIMEOUT_MULTIPLIER_ENV
            }
            run_env.update(env)
            result = subprocess.run(
                [ctest, "--show-only=json-v1"],
                cwd=tmp,
                env=run_env,
                capture_output=True,
                text=True,
                check=True,
            )
        timeouts = {}
        for test in json.loads(result.stdout)["tests"]:
            for prop in test.get("properties", []):
                if prop["name"] == "TIMEOUT":
                    timeouts[test["name"]] = prop["value"]
        return timeouts

    # Values that must leave the timeout unchanged: not a 1 to 4 digit positive
    # integer, or the name of a CMake variable or if() keyword, which ctest 3.x
    # would otherwise expand.
    _INVALID_MULTIPLIERS = (
        "0",
        "-2",
        "01",
        "1.5",
        "fast",
        "",
        "12345",
        "200000000000000000",
        "_rocm_test_timeout",
        "UNIX",
        "MATCHES",
    )

    def _run_catch2_parser(self, yaml_text):
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "test_categories_catch2.yaml"
            yaml_path.write_text(yaml_text, encoding="utf-8")
            install_path = Path(tmp) / "install_CTestTestfile.cmake"
            cmd = [
                sys.executable,
                str(_CATCH2_PARSER),
                str(yaml_path),
                "rocroller-tests-catch",
                tmp,
                str(install_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            return result, install_path.read_text(encoding="utf-8")

    def _assert_install_timeouts_scale(self, install_contents, suites):
        """Check every suite's installed timeout under each multiplier value."""
        base = {suite: 60 for suite in suites}
        self.assertEqual(self._install_timeouts(install_contents), base)
        multiplied = {ptc.TIMEOUT_MULTIPLIER_ENV: "20"}
        self.assertEqual(
            self._install_timeouts(install_contents, **multiplied),
            {suite: 1200 for suite in suites},
        )
        for invalid in self._INVALID_MULTIPLIERS:
            with self.subTest(invalid=invalid):
                env = {ptc.TIMEOUT_MULTIPLIER_ENV: invalid}
                self.assertEqual(self._install_timeouts(install_contents, **env), base)

    def test_install_timeout_honours_runtime_multiplier(self):
        """ctest scales the installed timeout by the variable when the tests run."""
        result, install_contents = self._run_parser(
            PATTERNS_ONLY_YAML, install_file="install_CTestTestfile.cmake"
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("TIMEOUT 60", result.stdout)
        self._assert_install_timeouts_scale(
            install_contents, ["rocblas-test_quick_suite"]
        )

    def test_install_timeout_multiplier_covers_gpu_exclusion_suites(self):
        result, install_contents = self._run_parser(
            EXCLUDE_GPU_PARTIAL_YAML, install_file="install_CTestTestfile.cmake"
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertNotIn("_rocm_test_timeout", result.stdout)
        self._assert_install_timeouts_scale(
            install_contents,
            ["rocblas-test_quick_suite", "rocblas-test_quick_gfx110X_suite"],
        )

    def test_install_timeout_multiplier_covers_catch2_suites(self):
        result, install_contents = self._run_catch2_parser(CATCH2_YAML)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertNotIn("_rocm_test_timeout", result.stdout)
        self._assert_install_timeouts_scale(
            install_contents, ["rocroller-tests-catch_quick_suite"]
        )

    def test_catch2_parser_runs_with_safe_path(self):
        """The Catch2 generator finds its sibling module under PYTHONSAFEPATH."""
        result = subprocess.run(
            [sys.executable, str(_CATCH2_PARSER), "--help"],
            env={**os.environ, "PYTHONSAFEPATH": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_cli_invalid_yaml_exits_with_invalid_config_status(self):
        result, _ = self._run_parser("test_categories:\n  bad:\n    labels: [quick]\n")
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("validation error", result.stderr)

    def test_cli_invalid_gtest_pattern_exits_with_invalid_config_status(self):
        result, _ = self._run_parser(
            "test_categories:\n  quick:\n    test_patterns: ['Suite?.Test']\n"
        )
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("Invalid gtest pattern", result.stderr)

    def test_cli_invalid_os_specific_exclude_exits_with_invalid_config_status(self):
        # One of the two lists names the other OS; both have to be rejected on any host.
        for key in ("exclude_windows", "exclude_linux"):
            with self.subTest(key=key):
                result, _ = self._run_parser(
                    "test_categories:\n  quick:\n    test_patterns: ['*quick*']\n"
                    f"    {key}: ['Bad?Pattern']\n"
                )
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn(f"{key}: Invalid gtest pattern", result.stderr)

    def test_cli_value_that_is_not_a_list_exits_with_invalid_config_status(self):
        # A string would be read one character at a time (`*:q:u:i:c:k:*` matches every
        # test) and a number crashes the parser with status 1, which only warns.
        for key, value in (
            ("test_patterns", '"*quick*"'),
            ("test_patterns", "5"),
            ("exclude", "7"),
            ("labels", "quick"),
        ):
            with self.subTest(key=key, value=value):
                fields = {"test_patterns": "['*quick*']", "labels": "[quick]"}
                fields[key] = value
                body = "".join(f"    {k}: {v}\n" for k, v in fields.items())
                result, _ = self._run_parser(f"test_categories:\n  quick:\n{body}")
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn(f"{key}: must be a list", result.stderr)

    def test_cli_empty_string_and_null_list_values_exit_zero(self):
        for key in ("exclude", "exclude_windows", "exclude_linux", "labels"):
            for value in ('""', "null"):
                with self.subTest(key=key, value=value):
                    fields = {"test_patterns": "['*quick*']", key: value}
                    body = "".join(f"    {k}: {v}\n" for k, v in fields.items())
                    result, _ = self._run_parser(f"test_categories:\n  quick:\n{body}")
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_null_exclude_gpu_is_no_exclusions(self):
        result, _ = self._run_parser(
            "test_categories:\n  quick:\n    test_patterns: ['*quick*']\nexclude_gpu:\n"
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_yaml_syntax_error_exits_with_invalid_config_status(self):
        result, _ = self._run_parser("test_categories: [unterminated\n")
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("Invalid YAML syntax", result.stderr)

    def test_cli_top_level_that_is_not_a_mapping_exits_with_invalid_config_status(
        self,
    ):
        for name, text in (
            ("empty", ""),
            ("only comments", "# nothing here\n"),
            ("list", "- quick\n"),
        ):
            with self.subTest(name=name):
                result, _ = self._run_parser(text)
                self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
                self.assertIn("must contain a mapping", result.stderr)

    def test_cli_missing_yaml_file_is_not_an_invalid_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [
                    sys.executable,
                    str(_PARSER),
                    str(Path(tmp) / "absent.yaml"),
                    "t",
                    tmp,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("YAML file not found", result.stderr)

    def test_cli_invalid_environment_exits_with_invalid_config_status(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML, "--environment", "not-a-kv-pair"
        )
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("invalid --environment value", result.stderr)

    def test_cli_invalid_additional_label_exits_with_invalid_config_status(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML, "--additional-label", "bad;label"
        )
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("invalid --additional-label value", result.stderr)

    def test_cli_invalid_test_name_prefix_exits_with_invalid_config_status(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML, "--test-name-prefix", "bad;prefix"
        )
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("invalid --test-name-prefix value", result.stderr)

    def test_cli_invalid_resource_group_exits_with_invalid_config_status(self):
        result, _ = self._run_parser(
            PATTERNS_ONLY_YAML, "--resource-group", "bad;group"
        )
        self.assertEqual(result.returncode, _INVALID_CONFIG_STATUS)
        self.assertIn("invalid --resource-group value", result.stderr)

    @staticmethod
    def _suite_properties(text, suite):
        """Parse `set_tests_properties(<suite> PROPERTIES ...)` into a dict.

        Asserting on parsed tokens rather than a substring: `assertIn("DISABLED
        TRUE", ...)` also passes when the text is folded into the LABELS value
        or concatenated onto the previous property (`TIMEOUT 60DISABLED TRUE`),
        neither of which CTest honours.
        """
        marker = f"set_tests_properties({suite} PROPERTIES"
        _, _, rest = text.partition(marker)
        if not rest:
            return None
        body = rest.split(")")[0]

        props = {}
        tokens = shlex.split(body)
        index = 0
        while index < len(tokens) - 1:
            props[tokens[index]] = tokens[index + 1]
            index += 2
        return props

    def _assert_gpu_suites(self, text, suffix, expected_disabled):
        """Check the DISABLED state of every emitted `*_<suffix>_suite`."""
        names = re.findall(rf"NAME (\S+_{re.escape(suffix)}_suite)", text)
        self.assertEqual(sorted(names), sorted(expected_disabled))
        for name in names:
            props = self._suite_properties(text, name)
            self.assertIsNotNone(props, msg=f"no properties for {name}")
            self.assertEqual(
                props.get("DISABLED"),
                expected_disabled[name],
                msg=f"{name} DISABLED={props.get('DISABLED')!r}",
            )
        return names

    def test_cli_exclude_gpu_all_marks_suite_disabled(self):
        """A match-everything exclusion means the suite does not run there.

        It cannot be expressed as a gtest filter -- the emitted
        "<positive>-<excludes>:*" selects nothing, so the binary runs and
        reports zero tests. The suite must be DISABLED instead.
        """
        result, install_contents = self._run_parser(
            EXCLUDE_GPU_ALL_YAML, install_file="install_CTestTestfile.cmake"
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

        # Every category the key labels is disabled, not just the first.
        suites = self._assert_gpu_suites(
            result.stdout,
            "gfx110X",
            {
                "rocblas-test_quick_gfx110X_suite": "TRUE",
                "rocblas-test_standard_gfx110X_suite": "TRUE",
                "rocblas-test_nightly_gfx110X_suite": "TRUE",
            },
        )

        for suite in suites:
            props = self._suite_properties(result.stdout, suite)
            # The ex_gpu label must survive as a real label: arch discovery
            # greps `ctest --print-labels` for it. Folding the DISABLED text
            # into LABELS would corrupt the label and break that selection.
            self.assertIn("ex_gpu_gfx110X", props["LABELS"].split(";"))

            install_props = self._suite_properties(install_contents, suite)
            self.assertEqual(install_props.get("DISABLED"), "TRUE")
            self.assertIn("ex_gpu_gfx110X", install_props["LABELS"].split(";"))

    def test_cli_exclude_gpu_all_alternate_spellings(self):
        """`**` and `*.*` also match every test, so they disable too.

        `*` matches any substring, so a pattern of only `*` is match-all; and
        every gtest name is `Suite.Test`, so `*.*` matches all of them. Missing
        these reintroduces the empty-filter bug under a different spelling.
        """
        for pattern in ("**", "*.*", "*"):
            with self.subTest(pattern=pattern):
                result, _ = self._run_parser(
                    EXCLUDE_GPU_ALL_YAML.replace('- "*"', f'- "{pattern}"')
                )
                self.assertEqual(result.returncode, 0, msg=result.stderr)
                props = self._suite_properties(
                    result.stdout, "rocblas-test_quick_gfx110X_suite"
                )
                self.assertEqual(props.get("DISABLED"), "TRUE")

    def test_cli_exclude_gpu_all_applies_only_to_labelled_categories(self):
        """A key's match-everything pattern disables only ITS categories.

        Patterns from every key matching an arch are unioned, so without
        per-category scoping a `"*"` meant for `quick` would also disable a
        `standard` suite that a narrower key labelled -- silently dropping
        coverage that was supposed to keep running.
        """
        result, _ = self._run_parser(EXCLUDE_GPU_MIXED_YAML)
        self.assertEqual(result.returncode, 0, msg=result.stderr)

        self._assert_gpu_suites(
            result.stdout,
            "gfx1100",
            {
                "rocblas-test_quick_gfx1100_suite": "TRUE",
                "rocblas-test_standard_gfx1100_suite": None,
            },
        )
        # The still-enabled suite keeps a working filter with both keys'
        # patterns, since exclusion patterns are unioned across matching keys.
        self.assertIn("--gtest_filter=*std*-*:*Flaky*", result.stdout)

    def test_cli_exclude_gpu_partial_keeps_suite_enabled(self):
        """A partial exclusion still runs tests, so it must NOT be disabled."""
        result, install_contents = self._run_parser(
            EXCLUDE_GPU_PARTIAL_YAML, install_file="install_CTestTestfile.cmake"
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn(
            "--gtest_filter=*quick*-*Integration*",
            result.stdout,
        )
        self._assert_gpu_suites(
            result.stdout, "gfx110X", {"rocblas-test_quick_gfx110X_suite": None}
        )
        self.assertNotIn("DISABLED", install_contents)


class TestCmakeIntegration(unittest.TestCase):
    def test_explicit_test_names_remain_one_parser_argument(self):
        cmake = shutil.which("cmake")
        ctest = shutil.which("ctest")
        if not cmake or not ctest:
            self.skipTest("CMake and CTest are required for category integration")

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            build = source / "build"
            (source / "categories.yaml").write_text(
                "test_categories:\n  quick:\n    test_patterns:\n      - 'validator_.*'\n",
                encoding="utf-8",
            )
            module = (_CTEST_DIR / "TestCategories.cmake").as_posix()
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.20)
project(CategoryIntegration NONE)
enable_testing()
include("{module}")
foreach(name validator_one validator_two validator_unlisted)
    add_test(NAME ${{name}} COMMAND "${{CMAKE_COMMAND}}" -E true)
endforeach()
apply_ctest_category_labels(
    "${{CMAKE_CURRENT_SOURCE_DIR}}/categories.yaml"
    EXPLICIT_TESTS validator_one validator_two
)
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
                    "quick",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(selected.returncode, 0, selected.stderr)
            self.assertEqual(
                {test["name"] for test in json.loads(selected.stdout)["tests"]},
                {"validator_one", "validator_two"},
            )

    def test_extra_args_reach_ctest_as_single_arguments(self):
        """A launcher string with spaces and a value ending in "]" stay one argument each."""
        cmake = shutil.which("cmake")
        ctest = shutil.which("ctest")
        if not cmake or not ctest:
            self.skipTest("CMake and CTest are required for category integration")

        launcher = "mpirun --np 4 ../worker"
        bracketed = "--range=[0,4]"
        yaml_text = (
            "test_categories:\n  mpi:\n    test_patterns:\n      - '*multi_gpu*'\n"
            f"    extra_args:\n      - '--mp_launch'\n      - '{launcher}'\n"
            f"      - '{bracketed}'\n    labels:\n      - mpi_comprehensive\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            install_dir = root / "install"
            install_dir.mkdir()
            (root / "categories.yaml").write_text(yaml_text, encoding="utf-8")
            # CTest reports a test's command only if it finds the executable. The
            # build tree runs it from root, the install tree as ../<name>.
            executable = "mylib-test" + (".exe" if os.name == "nt" else "")
            (root / executable).write_text("", encoding="utf-8")
            (root / executable).chmod(0o755)
            build_rules = subprocess.run(
                [
                    sys.executable,
                    str(_PARSER),
                    str(root / "categories.yaml"),
                    executable,
                    str(root),
                    str(install_dir / "CTestTestfile.cmake"),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            (root / "tests.cmake").write_text(build_rules, encoding="utf-8")
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\n"
                "project(ExtraArgs NONE)\n"
                "enable_testing()\n"
                "include(tests.cmake)\n",
                encoding="utf-8",
            )
            configured = subprocess.run(
                [cmake, "-S", str(root), "-B", str(root / "build")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                configured.returncode, 0, configured.stdout + configured.stderr
            )
            for test_dir in (root / "build", install_dir):
                with self.subTest(test_dir=test_dir.name):
                    listed = subprocess.run(
                        [
                            ctest,
                            "--test-dir",
                            str(test_dir),
                            "-C",
                            "Debug",
                            "--show-only=json-v1",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(listed.returncode, 0, listed.stderr)
                    tests = json.loads(listed.stdout)["tests"]
                    self.assertEqual(len(tests), 1)
                    self.assertIn(launcher, tests[0]["command"])
                    self.assertIn(bracketed, tests[0]["command"])


if __name__ == "__main__":
    unittest.main()
