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


def as_ctest_json(entries):
    return json.dumps(
        {
            "tests": [
                {
                    "name": name,
                    "properties": [{"name": "LABELS", "value": sorted(labels)}],
                }
                for name, labels in entries.items()
            ]
        }
    )


def as_packaged_list(entries, unlabelled=(), not_added=()):
    """The text miopen_append_installed_wrapper_check and the parity entry write."""
    lines = []
    for name, labels in entries.items():
        if name not in not_added:
            lines.append(f"add_test({name} python3 ../miopen_wrapper_tests/x.py)")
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


class BuildTreeMainTest(unittest.TestCase):
    """The --ctest-dir half of main, with `ctest` replaced by its recorded output."""

    def run_main(self, entries, wrapper_labels=(), returncode=0, stderr=""):
        completed = mock.Mock(
            returncode=returncode, stdout=as_ctest_json(entries), stderr=stderr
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
