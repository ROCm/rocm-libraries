#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for check_wrapper_registration.py.

Dropping the per-architecture entries of the wrapper checks (wrapper_abi_check,
wrapper_bare_link_check, forwarding_failure_modes) leaves every other test passing
while TheRock's GPU jobs stop selecting the checks.
These tests feed the check registrations built the way CMake writes them, so it fails
here if it stops noticing a missing or mislabelled entry.

Written against the standard library's unittest rather than pytest: this runs as a
ctest entry in a wrapper-enabled build, and nothing provisions pytest for a machine
that builds MIOpen.

    python3 -m unittest test_check_wrapper_registration
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import check_wrapper_registration as registration

TIERS = ["quick", "standard", "comprehensive", "full"]
GPU_LABELS = ["ex_gpu_gfx110X", "ex_gpu_gfx950"]
CHECKS = (
    "wrapper_unit_tests",
    "wrapper_abi_check",
    "wrapper_bare_link_check",
    "forwarding_failure_modes",
    "wrapper_reentry_macro",
)


def wrapper_registered(drop=(), relabel=None, gpu_labels=(), include_check_entry=False):
    """Return {entry name: labels} for the dedicated bin/MIOpenWrapper/ registration."""
    wrapper = registration.WRAPPER_LABEL
    entries = {
        f"{registration.WRAPPER_PARITY_PREFIX}_quick_suite": {
            "quick",
            "smoke",
            wrapper,
        },
        f"{registration.WRAPPER_PARITY_PREFIX}_standard_suite": {
            "standard",
            "pr",
            wrapper,
        },
        f"{registration.WRAPPER_PARITY_PREFIX}_comprehensive_suite": {
            "comprehensive",
            "nightly",
            wrapper,
        },
        f"{registration.WRAPPER_PARITY_PREFIX}_full_suite": {
            "full",
            "weekly",
            "all",
            wrapper,
            registration.PARITY_ONLY_LABEL,
        },
    }
    if include_check_entry:
        entries[registration.WRAPPER_PARITY_PREFIX] = set()
    for check in CHECKS:
        entries[check] = set(TIERS) | {wrapper}
        for label in gpu_labels:
            entries[f"{check}_{label}"] = set(TIERS) | {wrapper, label}
    for name in drop:
        del entries[name]
    entries.update(relabel or {})
    return entries


def registered(drop=(), relabel=None, tiers=TIERS):
    """Return {entry name: labels} for a legacy bridge registration, then damaged."""
    entries = {registration.PARITY: {registration.PARITY_ONLY_LABEL, *tiers}}
    for label in GPU_LABELS:
        entries[f"{registration.PARITY}_{label}"] = {*tiers, label}
    for check in CHECKS:
        entries[check] = set(tiers)
        for label in GPU_LABELS:
            entries[f"{check}_{label}"] = {*tiers, label}
    for name in drop:
        del entries[name]
    entries.update(relabel or {})
    return entries


def default_command(name):
    """Return a valid command argv for `name` matching CMakeLists.txt / parse_test_categories.py."""
    prefix = registration.WRAPPER_PARITY_PREFIX
    if name.startswith(f"{prefix}_") and name.endswith("_suite"):
        tier = name[len(f"{prefix}_") :].split("_", 1)[0]
        pos = ":".join(registration.EXPECTED_TIER_POSITIVE_FILTERS[tier])
        neg = sorted(registration.EXPECTED_TIER_REQUIRED_EXCLUDES.get(tier, ()))
        gtest_filter = f"{pos}-{':'.join(neg)}" if neg else pos
        return [
            "python3",
            "../miopen_wrapper_tests/run_forwarding_parity.py",
            "--gtest",
            "../miopen_wrapper_gtest",
            f"--gtest_filter={gtest_filter}",
        ]
    if (
        name == prefix
        or name == registration.PARITY
        or name.startswith(f"{registration.PARITY}_")
    ):
        return [
            "python3",
            "../miopen_wrapper_tests/run_forwarding_parity.py",
            "--gtest",
            "../miopen_wrapper_gtest",
            "--filter",
            "*HipdnnShim*",
        ]
    for check, gtest_filter in registration.EXPECTED_CHECK_FILTERS.items():
        if name == check or name.startswith(f"{check}_"):
            return ["../miopen_wrapper_gtest", f"--gtest_filter={gtest_filter}"]
    return ["python3", "../miopen_wrapper_tests/x.py"]


def as_ctest_json(entries, commands=None):
    overrides = commands or {}
    return json.dumps(
        {
            "tests": [
                {
                    "name": name,
                    "command": list(overrides.get(name, default_command(name))),
                    "properties": [{"name": "LABELS", "value": sorted(labels)}],
                }
                for name, labels in entries.items()
            ]
        }
    )


def _format_packaged_add_test(name, argv):
    """Format an add_test() line using bracket quoting for *_suite and double quotes otherwise."""
    if name.endswith("_suite"):
        formatted = [
            arg if arg.startswith("--gtest_filter=") else f"[[{arg}]]" for arg in argv
        ]
    else:
        formatted = [f'"{arg}"' for arg in argv]
    return f"add_test({name} {' '.join(formatted)})"


def as_packaged_list(entries, unlabelled=(), not_added=(), commands=None):
    """The text miopen_append_installed_wrapper_check and the parity entry write."""
    overrides = commands or {}
    lines = []
    for name, labels in entries.items():
        if name not in not_added:
            argv = list(overrides.get(name, default_command(name)))
            lines.append(_format_packaged_add_test(name, argv))
        if name not in unlabelled:
            lines.append(
                f'set_tests_properties({name} PROPERTIES TIMEOUT 300 LABELS "{";".join(sorted(labels))}")'
            )
    return "\n".join(lines) + "\n"


class ProblemsTest(unittest.TestCase):
    def problems(self, entries, labels=GPU_LABELS):
        return registration.problems(entries, labels, "build tree")

    def test_a_complete_registration_has_no_problems(self):
        self.assertEqual(self.problems(registered()), [])

    def test_a_missing_per_arch_entry_is_named(self):
        found = self.problems(registered(drop=["wrapper_abi_check_ex_gpu_gfx950"]))
        self.assertEqual(
            found, ["build tree: wrapper_abi_check_ex_gpu_gfx950 is not registered"]
        )

    def test_every_check_is_required_on_every_architecture(self):
        entries = registered(
            drop=[f"{check}_{label}" for check in CHECKS for label in GPU_LABELS]
        )
        self.assertEqual(len(self.problems(entries)), len(CHECKS) * len(GPU_LABELS))

    def test_a_missing_bare_link_check_is_named(self):
        found = self.problems(registered(drop=["wrapper_bare_link_check"]))
        self.assertEqual(
            found, ["build tree: wrapper_bare_link_check is not registered"]
        )

    def test_a_missing_bare_entry_is_named(self):
        found = self.problems(registered(drop=["forwarding_failure_modes"]))
        self.assertEqual(
            found, ["build tree: forwarding_failure_modes is not registered"]
        )

    def test_a_per_arch_entry_without_its_arch_label_is_reported(self):
        found = self.problems(
            registered(relabel={"wrapper_abi_check_ex_gpu_gfx110X": set(TIERS)})
        )
        self.assertEqual(len(found), 1)
        self.assertIn("wrapper_abi_check_ex_gpu_gfx110X has labels", found[0])

    def test_a_check_that_lost_a_tier_label_is_reported(self):
        found = self.problems(
            registered(relabel={"wrapper_abi_check": {"quick", "standard", "full"}})
        )
        self.assertEqual(len(found), 1)
        self.assertIn("wrapper_abi_check has labels", found[0])

    def test_tier_labels_come_from_the_parity_entry_not_from_the_checks(self):
        """Both checks losing a tier together must still be noticed."""
        entries = registered()
        for name in entries:
            if name != registration.PARITY:
                entries[name] = entries[name] - {"comprehensive"}
        self.assertTrue(self.problems(entries))

    def test_no_expected_labels_is_a_problem_rather_than_a_pass(self):
        """An emptied label list would otherwise make every registration look right."""
        found = self.problems(registered(drop=["wrapper_abi_check_ex_gpu_gfx950"]), [])
        self.assertEqual(len(found), 1)
        self.assertIn("no ex_gpu_* labels", found[0])

    def test_a_missing_parity_entry_is_a_problem(self):
        found = self.problems(registered(drop=[registration.PARITY]))
        self.assertEqual(len(found), 1)
        self.assertIn(registration.PARITY, found[0])

    def test_legacy_per_arch_parity_entries_are_verified(self):
        parity_arch = f"{registration.PARITY}_ex_gpu_gfx950"
        found_missing = self.problems(registered(drop=[parity_arch]))
        self.assertEqual(
            found_missing, [f"build tree: {parity_arch} is not registered"]
        )

        found_bad = self.problems(
            registered(
                relabel={
                    parity_arch: {
                        *TIERS,
                        "ex_gpu_gfx950",
                        registration.PARITY_ONLY_LABEL,
                    }
                }
            )
        )
        self.assertEqual(len(found_bad), 1)
        self.assertIn(f"{parity_arch} has labels", found_bad[0])

        extra = registered()
        extra[f"{registration.PARITY}_ex_gpu_gfx1201"] = {*TIERS, "ex_gpu_gfx1201"}
        found_extra = self.problems(extra)
        self.assertEqual(
            found_extra,
            [
                f"build tree: {registration.PARITY}_ex_gpu_gfx1201 is registered "
                "but no given label asks for it"
            ],
        )

    def test_a_missing_parity_entry_says_which_configure_registers_it(self):
        found = self.problems(registered(drop=[registration.PARITY]))
        self.assertIn("MIOPEN_TEST_DISCRETE=OFF", found[0])

    def test_an_arch_label_on_a_bare_entry_is_reported(self):
        found = self.problems(
            registered(relabel={"wrapper_abi_check": {*TIERS, "ex_gpu_gfx950"}})
        )
        self.assertEqual(len(found), 1)
        self.assertIn("wrapper_abi_check has labels", found[0])

    def test_a_second_arch_label_on_a_per_arch_entry_is_reported(self):
        both = {*TIERS, "ex_gpu_gfx110X", "ex_gpu_gfx950"}
        found = self.problems(
            registered(relabel={"forwarding_failure_modes_ex_gpu_gfx110X": both})
        )
        self.assertEqual(len(found), 1)
        self.assertIn("forwarding_failure_modes_ex_gpu_gfx110X has labels", found[0])

    def test_the_tiers_are_whatever_the_parity_entry_has(self):
        self.assertEqual(self.problems(registered(tiers=["quick", "standard"])), [])

    def test_an_entry_no_given_label_asks_for_is_reported(self):
        entries = registered()
        entries["wrapper_abi_check_ex_gpu_gfx90a"] = {*TIERS, "ex_gpu_gfx90a"}
        self.assertEqual(
            self.problems(entries),
            [
                "build tree: wrapper_abi_check_ex_gpu_gfx90a is registered "
                "but no given label asks for it"
            ],
        )


class LoadersTest(unittest.TestCase):
    def test_ctest_json_labels_are_read_per_entry(self):
        entries = registered()
        self.assertEqual(
            registration.entries_from_ctest_json(as_ctest_json(entries)), entries
        )

    def test_the_packaged_list_is_read_per_entry(self):
        entries = registered()
        self.assertEqual(
            registration.entries_from_packaged(as_packaged_list(entries)), entries
        )

    def test_a_packaged_entry_without_labels_does_not_count(self):
        text = as_packaged_list(
            registered(), unlabelled=["forwarding_failure_modes_ex_gpu_gfx950"]
        )
        found = registration.problems(
            registration.entries_from_packaged(text), GPU_LABELS, "packaged list"
        )
        self.assertEqual(
            found,
            ["packaged list: forwarding_failure_modes_ex_gpu_gfx950 is not registered"],
        )

    def test_a_packaged_entry_with_labels_but_no_add_test_does_not_count(self):
        text = as_packaged_list(
            registered(), not_added=["wrapper_abi_check_ex_gpu_gfx950"]
        )
        found = registration.problems(
            registration.entries_from_packaged(text), GPU_LABELS, "packaged list"
        )
        self.assertEqual(
            found, ["packaged list: wrapper_abi_check_ex_gpu_gfx950 is not registered"]
        )

    def test_labels_of_a_property_line_with_other_properties_are_found(self):
        """The parity entry puts RUN_SERIAL and ENVIRONMENT around its labels."""
        text = (
            "add_test(miopen_gtest_forwarding_parity python3 x.py)\n"
            "set_tests_properties(miopen_gtest_forwarding_parity PROPERTIES RUN_SERIAL TRUE "
            'TIMEOUT 3600 LABELS "forwarding_parity;quick" ENVIRONMENT "A=B")\n'
        )
        self.assertEqual(
            registration.entries_from_packaged(text),
            {"miopen_gtest_forwarding_parity": {"forwarding_parity", "quick"}},
        )

    def test_a_check_entry_added_twice_is_reported(self):
        text = as_packaged_list(registered())
        text += (
            "add_test(wrapper_abi_check_ex_gpu_gfx950 python3 x.py)\n"
            f"add_test({registration.PARITY}_ex_gpu_gfx950 python3 dup.py)\n"
        )
        self.assertEqual(
            registration.repeated_entries(text),
            [f"{registration.PARITY}_ex_gpu_gfx950", "wrapper_abi_check_ex_gpu_gfx950"],
        )

    def test_a_mislabelled_copy_ahead_of_the_right_entry_is_not_hidden(self):
        """The later entry replaces the earlier one when read, so only a count shows it."""
        wrong = (
            "add_test(forwarding_failure_modes python3 x.py)\n"
            "set_tests_properties(forwarding_failure_modes PROPERTIES "
            'TIMEOUT 300 LABELS "quick")\n'
        )
        text = wrong + as_packaged_list(registered())
        found = registration.problems(
            registration.entries_from_packaged(text), GPU_LABELS, "packaged list"
        )
        self.assertEqual(found, [])
        self.assertEqual(
            registration.repeated_entries(text), ["forwarding_failure_modes"]
        )

    def test_other_entries_added_twice_are_not_this_checks_concern(self):
        text = as_packaged_list(registered())
        text += (
            "add_test(miopen_gtest_quick_suite python3 x.py)\n"
            "add_test(miopen_gtest_quick_suite python3 y.py)\n"
        )
        self.assertEqual(registration.repeated_entries(text), [])


class MainTest(unittest.TestCase):
    def run_main(self, packaged_text, labels=";".join(GPU_LABELS)):
        with tempfile.TemporaryDirectory() as holder:
            packaged = Path(holder) / "install_CTestTestfile.cmake"
            packaged.write_text(packaged_text)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(
                    ["--labels", labels, "--packaged", str(packaged)]
                )
        return code, output.getvalue()

    def test_a_complete_packaged_list_exits_zero(self):
        code, output = self.run_main(as_packaged_list(registered()))
        self.assertEqual(code, 0, output)

    def test_a_damaged_packaged_list_exits_non_zero_and_says_why(self):
        text = as_packaged_list(registered(drop=["wrapper_abi_check_ex_gpu_gfx110X"]))
        code, output = self.run_main(text)
        self.assertEqual(code, 1)
        self.assertIn("wrapper_abi_check_ex_gpu_gfx110X is not registered", output)

    def test_a_repeated_packaged_entry_exits_non_zero_and_says_so(self):
        text = (
            as_packaged_list(registered())
            + "add_test(wrapper_abi_check python3 x.py)\n"
        )
        code, output = self.run_main(text)
        self.assertEqual(code, 1)
        self.assertIn("wrapper_abi_check is added more than once", output)


class WrapperProblemsTest(unittest.TestCase):
    def test_complete_wrapper_registration_with_no_gpu_exclusions_passes(self):
        self.assertEqual(
            registration.wrapper_problems(wrapper_registered(), [], "wrapper"),
            [],
        )

    def test_missing_tier_parity_suite_is_reported(self):
        name = f"{registration.WRAPPER_PARITY_PREFIX}_quick_suite"
        found = registration.wrapper_problems(
            wrapper_registered(drop=[name]), [], "wrapper"
        )
        self.assertEqual(len(found), 1)
        self.assertIn(name, found[0])

    def test_non_full_parity_suite_must_not_carry_forwarding_parity_label(self):
        name = f"{registration.WRAPPER_PARITY_PREFIX}_quick_suite"
        found = registration.wrapper_problems(
            wrapper_registered(
                relabel={
                    name: {
                        "quick",
                        registration.WRAPPER_LABEL,
                        registration.PARITY_ONLY_LABEL,
                    }
                }
            ),
            [],
            "wrapper",
        )
        self.assertEqual(len(found), 1)
        self.assertIn("must not carry", found[0])

    def test_full_parity_suite_must_carry_forwarding_parity_label(self):
        name = f"{registration.WRAPPER_PARITY_PREFIX}_full_suite"
        found = registration.wrapper_problems(
            wrapper_registered(relabel={name: {"full", registration.WRAPPER_LABEL}}),
            [],
            "wrapper",
        )
        self.assertEqual(len(found), 1)
        self.assertIn("missing 'forwarding_parity'", found[0])

    def test_unexpected_per_arch_check_entry_is_reported_when_no_wrapper_gpu_labels(
        self,
    ):
        entries = wrapper_registered()
        entries["wrapper_abi_check_ex_gpu_gfx110X"] = {*TIERS, "ex_gpu_gfx110X"}
        found = registration.wrapper_problems(entries, [], "wrapper")
        self.assertEqual(
            found,
            [
                "wrapper: wrapper_abi_check_ex_gpu_gfx110X is registered "
                "but no given label asks for it"
            ],
        )

    def test_cross_tier_label_pollution_on_parity_suite_is_reported(self):
        name = f"{registration.WRAPPER_PARITY_PREFIX}_quick_suite"
        found = registration.wrapper_problems(
            wrapper_registered(
                relabel={name: {"quick", "standard", registration.WRAPPER_LABEL}}
            ),
            [],
            "wrapper",
        )
        self.assertEqual(len(found), 1)
        self.assertIn("has tier labels", found[0])

    def test_missing_wrapper_label_on_parity_suite_is_reported(self):
        name = f"{registration.WRAPPER_PARITY_PREFIX}_quick_suite"
        found = registration.wrapper_problems(
            wrapper_registered(relabel={name: {"quick", "smoke"}}), [], "wrapper"
        )
        self.assertEqual(len(found), 1)
        self.assertIn("is missing 'wrapper' label", found[0])

    def test_per_arch_parity_suites_are_checked_and_cannot_carry_forwarding_parity(
        self,
    ):
        entries = wrapper_registered(gpu_labels=("ex_gpu_gfx110X",))
        for tier in TIERS:
            entries[f"{registration.WRAPPER_PARITY_PREFIX}_{tier}_gfx110X_suite"] = {
                tier,
                registration.WRAPPER_LABEL,
                "ex_gpu_gfx110X",
            }
        self.assertEqual(
            registration.wrapper_problems(entries, ["ex_gpu_gfx110X"], "wrapper"),
            [],
        )
        # Missing one per-arch parity suite is reported.
        del entries[f"{registration.WRAPPER_PARITY_PREFIX}_quick_gfx110X_suite"]
        found = registration.wrapper_problems(entries, ["ex_gpu_gfx110X"], "wrapper")
        self.assertEqual(len(found), 1)
        self.assertIn("quick_gfx110X_suite is not registered", found[0])

        # Carrying forwarding_parity on a per-arch full suite is rejected.
        entries[f"{registration.WRAPPER_PARITY_PREFIX}_quick_gfx110X_suite"] = {
            "quick",
            registration.WRAPPER_LABEL,
            "ex_gpu_gfx110X",
        }
        entries[f"{registration.WRAPPER_PARITY_PREFIX}_full_gfx110X_suite"].add(
            registration.PARITY_ONLY_LABEL
        )
        found = registration.wrapper_problems(entries, ["ex_gpu_gfx110X"], "wrapper")
        self.assertEqual(len(found), 1)
        self.assertIn("must not carry 'forwarding_parity'", found[0])

    def test_wrapper_packaged_cli_passes_catches_duplicates_and_unlabelled_check_entry(
        self,
    ):
        with tempfile.TemporaryDirectory() as holder:
            packaged = Path(holder) / "install_wrapper_CTestTestfile.cmake"
            packaged.write_text(as_packaged_list(wrapper_registered()))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(["--wrapper-packaged", str(packaged)])
            self.assertEqual(code, 0, output.getvalue())

            # Unlabelled build-tree-only entry must be caught even without LABELS.
            packaged.write_text(
                as_packaged_list(wrapper_registered())
                + f"add_test({registration.WRAPPER_PARITY_PREFIX} python3 x.py)\n"
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(["--wrapper-packaged", str(packaged)])
            self.assertEqual(code, 1)
            self.assertIn("build-tree-only for miopen-check", output.getvalue())

            packaged.write_text(
                as_packaged_list(wrapper_registered())
                + f"add_test({registration.WRAPPER_PARITY_PREFIX}_quick_suite python3 x.py)\n"
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(["--wrapper-packaged", str(packaged)])
            self.assertEqual(code, 1)
            self.assertIn("added more than once", output.getvalue())

    def test_packaged_wrapper_suite_pointing_at_miopen_gtest_is_rejected(self):
        suite = f"{registration.WRAPPER_PARITY_PREFIX}_standard_suite"
        wrong_cmd = [
            "python3",
            "../miopen_wrapper_tests/run_forwarding_parity.py",
            "--gtest",
            "../miopen_gtest",
            "--gtest_filter=Quick*/*HipdnnShim*:Standard*/*HipdnnShim*:GPU_HipdnnShim*",
        ]
        with tempfile.TemporaryDirectory() as holder:
            packaged = Path(holder) / "install_wrapper_CTestTestfile.cmake"
            packaged.write_text(
                as_packaged_list(wrapper_registered(), commands={suite: wrong_cmd})
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(["--wrapper-packaged", str(packaged)])
        self.assertEqual(code, 1)
        self.assertIn("targets binary '../miopen_gtest'", output.getvalue())
        self.assertIn("expected 'miopen_wrapper_gtest'", output.getvalue())

    def test_packaged_wrapper_suite_with_wrong_filter_is_rejected(self):
        suite = f"{registration.WRAPPER_PARITY_PREFIX}_quick_suite"
        wrong_filter = [
            "python3",
            "../miopen_wrapper_tests/run_forwarding_parity.py",
            "--gtest",
            "../miopen_wrapper_gtest",
            "--gtest_filter=*HipdnnShim*",
        ]
        full_suite = f"{registration.WRAPPER_PARITY_PREFIX}_full_suite"
        missing_disabled_exclude = [
            "python3",
            "../miopen_wrapper_tests/run_forwarding_parity.py",
            "--gtest",
            "../miopen_wrapper_gtest",
            "--gtest_filter=*HipdnnShim*",
        ]
        with tempfile.TemporaryDirectory() as holder:
            packaged = Path(holder) / "install_wrapper_CTestTestfile.cmake"
            packaged.write_text(
                as_packaged_list(
                    wrapper_registered(),
                    commands={
                        suite: wrong_filter,
                        full_suite: missing_disabled_exclude,
                    },
                )
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(["--wrapper-packaged", str(packaged)])
        self.assertEqual(code, 1)
        self.assertIn(f"{suite} has positive filter", output.getvalue())
        self.assertIn(f"{full_suite} filter", output.getvalue())
        self.assertIn("*DISABLED*", output.getvalue())

    def test_packaged_check_pointing_at_wrong_binary_or_filter_is_rejected(self):
        with tempfile.TemporaryDirectory() as holder:
            packaged = Path(holder) / "install_wrapper_CTestTestfile.cmake"
            packaged.write_text(
                as_packaged_list(
                    wrapper_registered(),
                    commands={
                        "wrapper_unit_tests": [
                            "../miopen_gtest",
                            "--gtest_filter=Quick/CPU_*:-*WrapperRoutingReentryMacro*",
                        ],
                        "wrapper_reentry_macro": [
                            "../miopen_wrapper_gtest",
                            "--gtest_filter=Quick/CPU_*",
                        ],
                    },
                )
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(["--wrapper-packaged", str(packaged)])
        self.assertEqual(code, 1)
        self.assertIn(
            "wrapper_unit_tests runs executable '../miopen_gtest'", output.getvalue()
        )
        self.assertIn("wrapper_reentry_macro has --gtest_filter", output.getvalue())

    def test_legacy_bridge_wrong_binary_and_filter_are_rejected(self):
        arch_parity = f"{registration.PARITY}_ex_gpu_gfx950"
        with tempfile.TemporaryDirectory() as holder:
            packaged = Path(holder) / "install_CTestTestfile.cmake"
            packaged.write_text(
                as_packaged_list(
                    registered(),
                    commands={
                        registration.PARITY: [
                            "python3",
                            "../miopen_wrapper_tests/run_forwarding_parity.py",
                            "--gtest",
                            "../miopen_gtest",
                            "--filter",
                            "*HipdnnShim*",
                        ],
                        arch_parity: [
                            "python3",
                            "../miopen_wrapper_tests/run_forwarding_parity.py",
                            "--gtest",
                            "../miopen_wrapper_gtest.exe",
                            "--filter",
                            "*",
                        ],
                        "wrapper_reentry_macro_ex_gpu_gfx110X": [
                            "../miopen_gtest.exe",
                            "--gtest_filter=Quick/CPU_WrapperRoutingReentryMacro_NONE.*",
                        ],
                    },
                )
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(
                    ["--labels", ";".join(GPU_LABELS), "--packaged", str(packaged)]
                )
        self.assertEqual(code, 1)
        self.assertIn(
            f"{registration.PARITY} targets binary '../miopen_gtest'", output.getvalue()
        )
        self.assertIn(f"{arch_parity} has unexpected filter '*'", output.getvalue())
        self.assertIn(
            "wrapper_reentry_macro_ex_gpu_gfx110X runs executable '../miopen_gtest.exe'",
            output.getvalue(),
        )


class BuildTreeMainTest(unittest.TestCase):
    """The --ctest-dir half of main, with `ctest` replaced by its recorded output."""

    def run_main(
        self, entries, wrapper_labels=(), returncode=0, stderr="", commands=None
    ):
        completed = mock.Mock(
            returncode=returncode,
            stdout=as_ctest_json(entries, commands=commands),
            stderr=stderr,
        )
        output, errors = io.StringIO(), io.StringIO()
        argv = ["--ctest-dir", "some/build"]
        if wrapper_labels:
            argv += ["--wrapper-labels", ";".join(wrapper_labels)]
        with mock.patch.object(
            registration.subprocess, "run", return_value=completed
        ) as run:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = registration.main(argv)
        return code, output.getvalue(), errors.getvalue(), run

    def test_a_complete_build_tree_exits_zero_and_asks_ctest_for_that_tree(self):
        code, output, _, run = self.run_main(
            wrapper_registered(include_check_entry=True)
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(
            run.call_args.args[0],
            ["ctest", "--test-dir", "some/build", "--show-only=json-v1"],
        )

    def test_build_tree_missing_miopen_check_parity_entry_is_reported(self):
        code, output, _, _ = self.run_main(
            wrapper_registered(include_check_entry=False)
        )
        self.assertEqual(code, 1)
        self.assertIn(
            f"build tree: {registration.WRAPPER_PARITY_PREFIX} is not registered",
            output,
        )

    def test_build_tree_miopen_check_entry_must_not_carry_tier_labels(self):
        code, output, _, _ = self.run_main(
            wrapper_registered(
                include_check_entry=True,
                relabel={registration.WRAPPER_PARITY_PREFIX: {"quick"}},
            )
        )
        self.assertEqual(code, 1)
        self.assertIn(
            "must not carry tier, wrapper, or forwarding_parity labels", output
        )

    def test_a_damaged_build_tree_exits_non_zero_and_says_why(self):
        code, output, _, _ = self.run_main(
            wrapper_registered(
                include_check_entry=True, drop=["forwarding_failure_modes"]
            )
        )
        self.assertEqual(code, 1)
        self.assertIn(
            "build tree: forwarding_failure_modes is not registered",
            output,
        )

    def test_build_tree_wrong_binary_on_suite_is_rejected(self):
        suite = f"{registration.WRAPPER_PARITY_PREFIX}_full_suite"
        code, output, _, _ = self.run_main(
            wrapper_registered(include_check_entry=True),
            commands={
                suite: [
                    "/usr/bin/python3",
                    "/src/projects/miopen/script/run_forwarding_parity.py",
                    "--gtest",
                    "/build/bin/miopen_gtest",
                    "--gtest_filter=*HipdnnShim*-*DISABLED*",
                ],
                registration.WRAPPER_PARITY_PREFIX: [
                    "/usr/bin/python3",
                    "/src/projects/miopen/script/run_forwarding_parity.py",
                    "--gtest",
                    r"D:\build\bin\miopen_wrapper_gtest.exe",
                    "--filter",
                    "*HipdnnShim*",
                ],
            },
        )
        self.assertEqual(code, 1)
        self.assertIn(f"{suite} targets binary '/build/bin/miopen_gtest'", output)
        self.assertNotIn(f"{registration.WRAPPER_PARITY_PREFIX} targets", output)

    def test_build_tree_unbuilt_target_falls_back_to_ctest_testfile(self):
        """Configure-only trees omit `command` in ctest JSON for unbuilt targets;
        the check still validates the executable from CTestTestfile.cmake."""
        entries = wrapper_registered(include_check_entry=True)
        raw_json = json.loads(as_ctest_json(entries))
        for test in raw_json["tests"]:
            if test["name"] == "wrapper_unit_tests":
                test.pop("command", None)
        with tempfile.TemporaryDirectory() as holder:
            bld = Path(holder)
            sub = bld / "test" / "gtest"
            sub.mkdir(parents=True)
            (bld / "CTestTestfile.cmake").write_text('subdirs("test/gtest")\n')
            (sub / "CTestTestfile.cmake").write_text(
                'add_test([=[wrapper_unit_tests]=] "/build/bin/miopen_gtest" '
                '"--gtest_filter=Quick/CPU_*:-*WrapperRoutingReentryMacro*")\n'
            )
            completed = mock.Mock(returncode=0, stdout=json.dumps(raw_json), stderr="")
            output = io.StringIO()
            with mock.patch.object(
                registration.subprocess, "run", return_value=completed
            ), contextlib.redirect_stdout(output):
                code = registration.main(["--ctest-dir", str(bld)])
        self.assertEqual(code, 1)
        self.assertIn(
            "wrapper_unit_tests runs executable '/build/bin/miopen_gtest'",
            output.getvalue(),
        )

    def test_a_ctest_failure_is_passed_on_with_its_message(self):
        code, _, errors, _ = self.run_main(
            wrapper_registered(include_check_entry=True),
            returncode=8,
            stderr="no such dir",
        )
        self.assertEqual(code, 8)
        self.assertIn("no such dir", errors)


if __name__ == "__main__":
    unittest.main()
