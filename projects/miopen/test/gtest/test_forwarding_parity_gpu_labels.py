#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the ex_gpu_* label derivation behind the forwarding parity harness.

Each mirrored parity entry carries one of these labels, and the runner selects by
label, so a label that is missing or misspelled leaves ctest selecting nothing and
reporting success -- coverage that looks present and never ran. That failure is
silent, hence these tests.

The module under test is driven with `cmake -P` against fixture YAML rather than
through a configure, which needs a GPU toolchain and minutes per case.

Written against the standard library's unittest rather than pytest: this runs as a
ctest entry in a wrapper-enabled build, and nothing provisions pytest for a machine
that builds MIOpen.

    python3 -m unittest test_forwarding_parity_gpu_labels
"""

import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE / "ForwardingParityGpuLabels.cmake"
FALLBACKS_MODULE = HERE / "WrapperParityFallbacks.cmake"
PARSER = HERE.parents[3] / "shared" / "ctest" / "parse_test_categories.py"

HOST_OS = "windows" if platform.system() == "Windows" else "linux"
OTHER_OS = "linux" if HOST_OS == "windows" else "windows"

# The parser registers an exclusion set's tests only for the categories its labels
# name, so every fixture needs at least one category.
CATEGORIES = (
    "test_categories:\n"
    "  quick:\n"
    "    test_patterns:\n"
    '      - "*"\n'
    "    labels:\n"
    '      - "quick"\n'
    "\n"
)


def block(key, label, pattern="*Foo*"):
    return (
        f"  {key}:\n"
        "    test_patterns:\n"
        f'      - "{pattern}"\n'
        "    labels:\n"
        '      - "quick"\n'
        f'      - "{label}"\n'
        "\n"
    )


class GpuLabelDerivationTest(unittest.TestCase):
    def setUp(self):
        # Fail rather than skip: a skip reads as a pass, and what these guard against
        # is itself a silent pass. Every environment meant to run them has cmake.
        if shutil.which("cmake") is None:
            self.fail("cmake is not on PATH; these tests drive it with cmake -P")

        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp_path = Path(holder.name)

    def derive(self, yaml_text):
        """Return the labels the module derives from `yaml_text`."""
        yaml = self.tmp_path / "test_categories.yaml"
        yaml.write_text(yaml_text)
        return self.derive_from_path(yaml)

    def derive_from_path(self, yaml):
        """Return the labels the module derives from `yaml`, which need not exist."""
        out = self.run_module(yaml)
        out.check_returncode()
        line = next(
            l for l in (out.stdout + out.stderr).splitlines() if l.startswith("LABELS=")
        )
        return [label for label in line[len("LABELS=") :].split(";") if label]

    def run_module(self, yaml):
        """Run the module on `yaml` and return the finished process, whatever its exit code."""
        # A driver rather than running the module directly, so the module stays free of
        # anything that exists only for this test.
        driver = self.tmp_path / "driver.cmake"
        driver.write_text(
            f'include("{MODULE.as_posix()}")\n'
            'message("LABELS=${MIOPEN_FORWARDING_PARITY_GPU_LABELS}")\n'
        )
        return subprocess.run(
            [
                "cmake",
                f"-DMIOPEN_TEST_CATEGORIES_YAML={yaml.as_posix()}",
                f"-DMIOPEN_TEST_CATEGORIES_PARSER={PARSER.as_posix()}",
                f"-DPython3_EXECUTABLE={Path(sys.executable).as_posix()}",
                "-P",
                str(driver),
            ],
            capture_output=True,
            text=True,
        )

    def test_plain_key_yields_its_label(self):
        self.assertEqual(
            self.derive(
                CATEGORIES
                + "exclude_gpu:\n"
                + block("exclude_gpu_gfx950", "ex_gpu_gfx950")
            ),
            ["ex_gpu_gfx950"],
        )

    def test_host_os_key_yields_the_unsuffixed_label(self):
        """The label the runner selects by has no OS suffix even when the key does."""
        labels = self.derive(
            CATEGORIES
            + "exclude_gpu:\n"
            + block(f"exclude_gpu_gfx110X_{HOST_OS}", "ex_gpu_gfx110X"),
        )
        self.assertEqual(labels, ["ex_gpu_gfx110X"])

    def test_other_os_key_yields_nothing(self):
        """The parser skips it here, so a parity entry would be the only test with that label."""
        labels = self.derive(
            CATEGORIES
            + "exclude_gpu:\n"
            + block("exclude_gpu_gfx950", "ex_gpu_gfx950")
            + block(f"exclude_gpu_gfx1201_{OTHER_OS}", "ex_gpu_gfx1201"),
        )
        self.assertEqual(labels, ["ex_gpu_gfx950"])

    def test_both_os_variants_of_one_arch_collapse_to_one_label(self):
        """Two entries under one name is a hard ctest error, so this must dedupe."""
        labels = self.derive(
            CATEGORIES
            + "exclude_gpu:\n"
            + block("exclude_gpu_gfx110X_windows", "ex_gpu_gfx110X")
            + block("exclude_gpu_gfx110X_linux", "ex_gpu_gfx110X"),
        )
        self.assertEqual(labels, ["ex_gpu_gfx110X"])

    def test_label_mentioned_in_a_comment_is_not_derived(self):
        labels = self.derive(
            CATEGORIES + "exclude_gpu:\n"
            '  # superseded by ex_gpu_gfx110X, see "ex_gpu_gfx9999"\n'
            + block("exclude_gpu_gfx950", "ex_gpu_gfx950"),
        )
        self.assertEqual(labels, ["ex_gpu_gfx950"])

    def test_label_outside_exclude_gpu_is_not_derived(self):
        labels = self.derive(
            "notes:\n"
            '  - "ex_gpu_gfx9999"\n'
            + CATEGORIES
            + "exclude_gpu:\n"
            + block("exclude_gpu_gfx950", "ex_gpu_gfx950"),
        )
        self.assertEqual(labels, ["ex_gpu_gfx950"])

    def test_unquoted_and_flow_style_labels_are_derived(self):
        """Both are valid YAML, and neither may make the file go quiet."""
        for labels_yaml in (
            "    labels:\n      - quick\n      - ex_gpu_gfx950\n",
            "    labels: [quick, ex_gpu_gfx950]\n",
        ):
            with self.subTest(labels_yaml=labels_yaml):
                labels = self.derive(
                    CATEGORIES + "exclude_gpu:\n"
                    "  exclude_gpu_gfx950:\n"
                    '    test_patterns: ["*Foo*"]\n' + labels_yaml
                )
                self.assertEqual(labels, ["ex_gpu_gfx950"])

    def test_set_with_no_patterns_yields_nothing(self):
        """The parser registers no test for it, so there is nothing for the runner to select."""
        labels = self.derive(
            CATEGORIES + "exclude_gpu:\n"
            "  exclude_gpu_gfx950:\n"
            "    labels:\n"
            '      - "quick"\n'
            '      - "ex_gpu_gfx950"\n'
        )
        self.assertEqual(labels, [])

    def test_set_excluding_everything_yields_nothing(self):
        """The parser disables that suite, so the parity entry must not run there either."""
        labels = self.derive(
            CATEGORIES
            + "exclude_gpu:\n"
            + block("exclude_gpu_gfx950", "ex_gpu_gfx950", pattern="*")
        )
        self.assertEqual(labels, [])

    def test_unparseable_yaml_fails_the_configure(self):
        """An empty list here would drop every per-arch entry silently."""
        yaml = self.tmp_path / "test_categories.yaml"
        yaml.write_text(CATEGORIES + "exclude_gpu: [unclosed\n")
        out = self.run_module(yaml)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("Could not read the ex_gpu_* labels", out.stderr)
        self.assertIn(yaml.as_posix(), out.stderr)

    def test_missing_yaml_yields_no_labels_rather_than_failing(self):
        """No test_categories.yaml is supported, so it must not fail the configure."""
        self.assertEqual(self.derive_from_path(self.tmp_path / "absent.yaml"), [])

    def test_shipped_yaml_declares_a_label_for_every_exclusion_set(self):
        """Guards the real file: an exclusion set with no label is unreachable coverage."""
        yaml = HERE / "test_categories.yaml"
        keys = [
            line.strip().rstrip(":")
            for line in yaml.read_text().splitlines()
            if line.startswith("  exclude_gpu_") and line.rstrip().endswith(":")
        ]
        self.assertTrue(keys, "no exclusion sets found -- the scrape above is wrong")
        derived = self.derive(yaml.read_text())
        for key in keys:
            arch = key[len("exclude_gpu_") :]
            if arch.endswith(f"_{OTHER_OS}"):
                continue
            arch = arch.removesuffix(f"_{HOST_OS}")
            self.assertIn(f"ex_gpu_{arch}", derived)


class ParityFallbackGenerationTest(unittest.TestCase):
    """Verify --emit-fallbacks fills in unaffected tiers for partial-tier exclude_gpu."""

    def test_standard_only_gpu_exclusion_gets_fallback_parity_for_other_tiers(self):
        import check_wrapper_registration as registration
        import forwarding_parity_gpu_labels as gpu_labels_mod

        yaml_text = """\
test_categories:
  quick:
    test_patterns: ["Quick*/*HipdnnShim*"]
    labels: ["quick", "smoke", "wrapper"]
    timeout: 1800
  standard:
    test_patterns: ["Quick*/*HipdnnShim*", "Standard*/*HipdnnShim*", "GPU_HipdnnShim*"]
    labels: ["standard", "pr", "wrapper"]
    timeout: 2400
  comprehensive:
    test_patterns: ["Quick*/*HipdnnShim*", "Standard*/*HipdnnShim*", "Comprehensive*/*HipdnnShim*", "GPU_HipdnnShim*"]
    exclude: ["*DISABLED*"]
    labels: ["comprehensive", "nightly", "wrapper"]
    timeout: 3600
  full:
    test_patterns: ["*HipdnnShim*"]
    exclude: ["*DISABLED*"]
    labels: ["full", "weekly", "all", "wrapper"]
    timeout: 3600
exclude_gpu:
  exclude_gpu_gfx110X:
    test_patterns: ["*BrokenOnGfx110X*"]
    labels: ["standard", "ex_gpu_gfx110X"]
"""
        with tempfile.TemporaryDirectory() as holder:
            tmp = Path(holder)
            yaml_path = tmp / "wrapper_test_categories.yaml"
            yaml_path.write_text(yaml_text, encoding="utf-8")
            install_file = tmp / "install_wrapper_CTestTestfile.cmake"
            install_file.write_text("# header\n", encoding="utf-8")
            build_in = tmp / "test_categories.cmake"
            build_out = tmp / "wrapper_parity_fallbacks.cmake"

            parsed = subprocess.run(
                [
                    sys.executable,
                    str(PARSER),
                    "--test-name-prefix",
                    "miopen_wrapper_gtest_forwarding_parity",
                    "--install-executable",
                    "python3",
                    "--install-command-arg=../miopen_wrapper_tests/run_forwarding_parity.py",
                    "--install-command-arg=--gtest",
                    "--install-command-arg=../miopen_wrapper_gtest",
                    "--environment",
                    "MIOPEN_INVOKED_FROM_CTEST=1",
                    str(yaml_path),
                    "Python3::Interpreter",
                    str(tmp),
                    str(install_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            build_in.write_text(parsed.stdout, encoding="utf-8")
            labels = gpu_labels_mod.enabled_ex_gpu_labels(parsed.stdout)
            self.assertEqual(labels, ["ex_gpu_gfx110X"])

            # Before fallback generation, only standard_gfx110X_suite exists.
            pre_install = install_file.read_text(encoding="utf-8")
            self.assertIn(
                "add_test(miopen_wrapper_gtest_forwarding_parity_standard_gfx110X_suite",
                pre_install,
            )
            self.assertNotIn(
                "add_test(miopen_wrapper_gtest_forwarding_parity_quick_gfx110X_suite",
                pre_install,
            )

            rc = gpu_labels_mod.main(
                [
                    "forwarding_parity_gpu_labels.py",
                    "--emit-fallbacks",
                    "--prefix",
                    "miopen_wrapper_gtest_forwarding_parity",
                    "--labels",
                    ";".join(labels),
                    "--install-file",
                    str(install_file),
                    "--build-in",
                    str(build_in),
                    "--build-out",
                    str(build_out),
                ]
            )
            self.assertEqual(rc, 0)

            # Build fallbacks contain quick, comprehensive, full (not standard, which parser emitted).
            build_fb = build_out.read_text(encoding="utf-8")
            for tier in ("quick", "comprehensive", "full"):
                self.assertIn(
                    f"NAME miopen_wrapper_gtest_forwarding_parity_{tier}_gfx110X_suite",
                    build_fb,
                )
            self.assertNotIn(
                "NAME miopen_wrapper_gtest_forwarding_parity_standard_gfx110X_suite",
                build_fb,
            )

            # Append bare full_suite forwarding_parity label + 5 fast checks (bare + ex_gpu_gfx110X),
            # matching CMakeLists.txt, and confirm check_wrapper_registration passes with 0 errors.
            post_install = install_file.read_text(encoding="utf-8")
            post_install += (
                "set_tests_properties(miopen_wrapper_gtest_forwarding_parity_full_suite "
                'PROPERTIES LABELS "full;weekly;all;wrapper;forwarding_parity")\n'
            )
            for check in registration.CHECKS:
                if check in registration.EXPECTED_CHECK_FILTERS:
                    filt = registration.EXPECTED_CHECK_FILTERS[check]
                    cmd = f'"../miopen_wrapper_gtest" "--gtest_filter={filt}"'
                else:
                    cmd = "python3 x.py"
                post_install += (
                    f"add_test({check} {cmd})\n"
                    f'set_tests_properties({check} PROPERTIES LABELS "quick;standard;comprehensive;full;wrapper")\n'
                    f"add_test({check}_ex_gpu_gfx110X {cmd})\n"
                    f'set_tests_properties({check}_ex_gpu_gfx110X PROPERTIES LABELS "quick;standard;comprehensive;full;wrapper;ex_gpu_gfx110X")\n'
                )
            entries = registration.entries_from_packaged(post_install)
            commands = registration.commands_from_packaged(post_install)
            self.assertEqual(
                registration.wrapper_problems(
                    entries, labels, "wrapper packaged list", commands=commands
                ),
                [],
            )
            self.assertEqual(registration.repeated_entries(post_install), [])

    def test_two_architecture_cmake_configure_passes_labels_as_one_argument(self):
        """Regression test: two exclude_gpu architectures (e.g. gfx942 + gfx950) must
        not have their semicolon-delimited --labels list split by CMake list expansion.
        """
        import check_wrapper_registration as registration

        if shutil.which("cmake") is None or shutil.which("ctest") is None:
            self.fail("cmake and ctest must be on PATH for the configure test")

        yaml_text = """\
test_categories:
  quick:
    test_patterns: ["Quick*/*HipdnnShim*"]
    labels: ["quick", "smoke", "wrapper"]
    timeout: 600
  standard:
    test_patterns: ["Quick*/*HipdnnShim*", "Standard*/*HipdnnShim*", "GPU_HipdnnShim*"]
    labels: ["standard", "pr", "wrapper"]
    timeout: 1800
  comprehensive:
    test_patterns: ["Quick*/*HipdnnShim*", "Standard*/*HipdnnShim*", "Comprehensive*/*HipdnnShim*", "GPU_HipdnnShim*"]
    exclude: ["*DISABLED*"]
    labels: ["comprehensive", "nightly", "wrapper"]
    timeout: 3600
  full:
    test_patterns: ["*HipdnnShim*"]
    exclude: ["*DISABLED*"]
    labels: ["full", "weekly", "all", "wrapper"]
    timeout: 3600
exclude_gpu:
  exclude_gpu_gfx942:
    test_patterns: ["*BrokenOnGfx942*"]
    labels: ["standard", "ex_gpu_gfx942"]
  exclude_gpu_gfx950:
    test_patterns: ["*BrokenOnGfx950*"]
    labels: ["quick", "full", "ex_gpu_gfx950"]
"""
        with tempfile.TemporaryDirectory() as holder:
            tmp = Path(holder)
            src = tmp / "src"
            bld = tmp / "bld"
            src.mkdir()
            yaml_path = src / "wrapper_test_categories.yaml"
            yaml_path.write_text(yaml_text, encoding="utf-8")

            cmakelists = f"""\
cmake_minimum_required(VERSION 3.20)
project(wrapper_fallbacks_configure_test NONE)
enable_testing()

set(Python3_EXECUTABLE "{Path(sys.executable).as_posix()}")
set(MIOPEN_TEST_CATEGORIES_PARSER "{PARSER.as_posix()}")
set(MIOPEN_TEST_CATEGORIES_YAML "{yaml_path.as_posix()}")
include("{MODULE.as_posix()}")
set(MIOPEN_WRAPPER_GPU_LABELS "${{MIOPEN_FORWARDING_PARITY_GPU_LABELS}}")

set(INSTALL_WRAPPER_TEST_FILE "${{CMAKE_CURRENT_BINARY_DIR}}/install_wrapper_CTestTestfile.cmake")
file(WRITE "${{INSTALL_WRAPPER_TEST_FILE}}" "# generated\\n")

execute_process(
  COMMAND "${{Python3_EXECUTABLE}}" "${{MIOPEN_TEST_CATEGORIES_PARSER}}"
    --test-name-prefix miopen_wrapper_gtest_forwarding_parity
    --install-executable python3
    --command-arg=/fake/run_forwarding_parity.py
    --command-arg=--gtest
    --command-arg=/fake/miopen_wrapper_gtest
    --install-command-arg=../miopen_wrapper_tests/run_forwarding_parity.py
    --install-command-arg=--gtest
    --install-command-arg=../miopen_wrapper_gtest
    --environment MIOPEN_INVOKED_FROM_CTEST=1
    "${{MIOPEN_TEST_CATEGORIES_YAML}}"
    "${{Python3_EXECUTABLE}}"
    "${{CMAKE_CURRENT_BINARY_DIR}}"
    "${{INSTALL_WRAPPER_TEST_FILE}}"
  OUTPUT_FILE "${{CMAKE_CURRENT_BINARY_DIR}}/test_categories.cmake"
  RESULT_VARIABLE _parse_rc
)
if(NOT _parse_rc EQUAL 0)
  message(FATAL_ERROR "parse_test_categories failed")
endif()
include("${{CMAKE_CURRENT_BINARY_DIR}}/test_categories.cmake")

add_test(NAME miopen_wrapper_gtest_forwarding_parity
  COMMAND "${{Python3_EXECUTABLE}}" /fake/run_forwarding_parity.py
    --gtest /fake/miopen_wrapper_gtest --filter "*HipdnnShim*")

set(MIOPEN_NO_GPU OFF)
set(MIOPEN_WRAPPER_PARITY_PREFIX "miopen_wrapper_gtest_forwarding_parity")
set(MIOPEN_WRAPPER_FALLBACK_BUILD_IN "${{CMAKE_CURRENT_BINARY_DIR}}/test_categories.cmake")
set(MIOPEN_WRAPPER_FALLBACK_BUILD_OUT "${{CMAKE_CURRENT_BINARY_DIR}}/wrapper_parity_fallbacks.cmake")
include("{FALLBACKS_MODULE.as_posix()}")
include("${{MIOPEN_WRAPPER_FALLBACK_BUILD_OUT}}")

set_tests_properties(miopen_wrapper_gtest_forwarding_parity_full_suite PROPERTIES
  LABELS "full;weekly;all;wrapper;forwarding_parity")
file(APPEND "${{INSTALL_WRAPPER_TEST_FILE}}"
  "set_tests_properties(miopen_wrapper_gtest_forwarding_parity_full_suite PROPERTIES LABELS \\"full;weekly;all;wrapper;forwarding_parity\\")\\n")

foreach(_label "" ${{MIOPEN_WRAPPER_GPU_LABELS}})
  set(_suffix "")
  set(_labels "quick;standard;comprehensive;full;wrapper")
  if(_label)
    set(_suffix "_${{_label}}")
    list(APPEND _labels "${{_label}}")
  endif()
  add_test(NAME wrapper_unit_tests${{_suffix}}
    COMMAND /fake/miopen_wrapper_gtest "--gtest_filter=Quick/CPU_*:-*WrapperRoutingReentryMacro*")
  set_tests_properties(wrapper_unit_tests${{_suffix}} PROPERTIES LABELS "${{_labels}}")
  file(APPEND "${{INSTALL_WRAPPER_TEST_FILE}}"
    "add_test(wrapper_unit_tests${{_suffix}} \\"../miopen_wrapper_gtest\\" \\"--gtest_filter=Quick/CPU_*:-*WrapperRoutingReentryMacro*\\")\\n"
    "set_tests_properties(wrapper_unit_tests${{_suffix}} PROPERTIES LABELS \\"${{_labels}}\\")\\n")

  add_test(NAME wrapper_reentry_macro${{_suffix}}
    COMMAND /fake/miopen_wrapper_gtest "--gtest_filter=Quick/CPU_WrapperRoutingReentryMacro_NONE.*")
  set_tests_properties(wrapper_reentry_macro${{_suffix}} PROPERTIES LABELS "${{_labels}}")
  file(APPEND "${{INSTALL_WRAPPER_TEST_FILE}}"
    "add_test(wrapper_reentry_macro${{_suffix}} \\"../miopen_wrapper_gtest\\" \\"--gtest_filter=Quick/CPU_WrapperRoutingReentryMacro_NONE.*\\")\\n"
    "set_tests_properties(wrapper_reentry_macro${{_suffix}} PROPERTIES LABELS \\"${{_labels}}\\")\\n")

  foreach(_chk wrapper_abi_check wrapper_bare_link_check forwarding_failure_modes)
    add_test(NAME ${{_chk}}${{_suffix}} COMMAND "${{Python3_EXECUTABLE}}" /fake/${{_chk}}.py)
    set_tests_properties(${{_chk}}${{_suffix}} PROPERTIES LABELS "${{_labels}}")
    file(APPEND "${{INSTALL_WRAPPER_TEST_FILE}}"
      "add_test(${{_chk}}${{_suffix}} python3 \\"../miopen_wrapper_tests/${{_chk}}.py\\")\\n"
      "set_tests_properties(${{_chk}}${{_suffix}} PROPERTIES LABELS \\"${{_labels}}\\")\\n")
  endforeach()
endforeach()
"""
            (src / "CMakeLists.txt").write_text(cmakelists, encoding="utf-8")

            configured = subprocess.run(
                ["cmake", "-S", str(src), "-B", str(bld)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                configured.returncode,
                0,
                f"cmake configure failed:\n{configured.stdout}\n{configured.stderr}",
            )

            install_file = bld / "install_wrapper_CTestTestfile.cmake"
            rc = registration.main(
                [
                    "--wrapper-labels",
                    "ex_gpu_gfx942;ex_gpu_gfx950",
                    "--ctest-dir",
                    str(bld),
                    "--wrapper-packaged",
                    str(install_file),
                ]
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
