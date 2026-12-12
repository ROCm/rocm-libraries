#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for check_wrapper_registration.py.

Written against the standard library's unittest rather than pytest: this runs as
a ctest entry in a wrapper-enabled build, and nothing provisions pytest for a
machine that builds MIOpen.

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

CHECK_TIERS = ["quick", "standard", "comprehensive", "full"]
PARITY_TIERS = ["standard", "comprehensive", "full"]
GPU_LABELS = ["ex_gpu_gfx110X", "ex_gpu_gfx950"]
CHECKS = (
    "wrapper_abi_check",
    "wrapper_bare_link_check",
    "forwarding_failure_modes",
    "wrapper_reentry_macro",
)

SAMPLE_GTEST_LIST = """\
Quick/GPU_HipdnnShimConvTranslation_FP32.
  MatchesCpuReference/Ncdhw  # GetParam() = Ncdhw
  DISABLED_SkippedTranslationCase
DISABLED_GPU_HipdnnShimDisabledSuite_FP32.
  NeverExecuted
Quick/DISABLED_GPU_HipdnnShimParamDisabled_FP32.
  NeverExecutedEither
GPU_HipdnnShimConvFwdApi_FP32.
  FindAndForwardMatchCpuReference
Full/GPU_HipdnnShimBNFwdTrain_FP32.
  MatchesCpuReference/0
Quick/CPU_NonShimTest_NONE.
  PlainCase
"""

SAMPLE_CATEGORIES_YAML = """\
test_categories:
  quick:
    test_patterns:
      - "Quick*/*"
    exclude:
      - "*HipdnnShim*"
  standard:
    test_patterns:
      - "Quick*/*"
      - "Standard*/*"
    exclude:
      - "*HipdnnShim*"
  comprehensive:
    test_patterns:
      - "Quick*/*"
      - "Standard*/*"
      - "Comprehensive*/*"
    exclude:
      - "*HipdnnShim*"
  full:
    test_patterns:
      - "Quick*/*"
      - "Standard*/*"
      - "Comprehensive*/*"
      - "Full*/*"
    exclude:
      - "*HipdnnShim*"
"""


def parity_entry(
    labels,
    gtest_filter="*HipdnnShim*",
    environment=("MIOPEN_INVOKED_FROM_CTEST=1",),
    skip_return_code=77,
):
    return registration.TestEntry(
        labels=set(labels),
        command=(
            "python3",
            "../miopen_wrapper_tests/run_forwarding_parity.py",
            "--gtest",
            "../miopen_gtest",
            "--filter",
            gtest_filter,
        ),
        environment=tuple(environment),
        skip_return_code=skip_return_code,
    )


def check_entry(
    labels,
    wrapped=True,
    environment=(),
    skip_return_code=77,
):
    cmd = (
        (
            "python3",
            "../miopen_wrapper_tests/run_on_first_shard.py",
            "--",
            "python3",
            "../miopen_wrapper_tests/x.py",
        )
        if wrapped
        else ("python3", "../miopen_wrapper_tests/x.py")
    )
    return registration.TestEntry(
        labels=set(labels),
        command=cmd,
        environment=tuple(environment),
        skip_return_code=skip_return_code,
    )


def registered(
    drop=(),
    relabel=None,
    replace=None,
    parity_tiers=PARITY_TIERS,
    include_quick_parity=True,
    full_filter="*HipdnnShim*",
    quick_filter="Quick*/*HipdnnShim*",
):
    """Return {entry name: TestEntry} as a correct registration, then damaged."""
    entries = {
        registration.PARITY: parity_entry(
            {registration.PARITY_ONLY_LABEL, *parity_tiers},
            gtest_filter=full_filter,
        )
    }
    for label in GPU_LABELS:
        entries[f"{registration.PARITY}_{label}"] = parity_entry(
            {*parity_tiers, label}, gtest_filter=full_filter
        )

    if include_quick_parity:
        entries[registration.PARITY_QUICK] = parity_entry(
            {"quick"}, gtest_filter=quick_filter
        )
        for label in GPU_LABELS:
            entries[f"{registration.PARITY_QUICK}_{label}"] = parity_entry(
                {"quick", label}, gtest_filter=quick_filter
            )

    for check in CHECKS:
        entries[check] = check_entry(CHECK_TIERS)
        for label in GPU_LABELS:
            entries[f"{check}_{label}"] = check_entry({*CHECK_TIERS, label})

    for name in drop:
        del entries[name]
    for name, labels in (relabel or {}).items():
        entries[name] = entries[name]._replace(labels=set(labels))
    entries.update(replace or {})
    return entries


def as_ctest_json(entries):
    tests = []
    for name, entry in entries.items():
        props = [{"name": "LABELS", "value": sorted(entry.labels)}]
        if entry.environment:
            props.append({"name": "ENVIRONMENT", "value": list(entry.environment)})
        if entry.skip_return_code is not None:
            props.append({"name": "SKIP_RETURN_CODE", "value": entry.skip_return_code})
        tests.append(
            {"name": name, "command": list(entry.command), "properties": props}
        )
    return json.dumps({"tests": tests})


def as_packaged_list(entries, unlabelled=(), not_added=()):
    """The text CMake writes into install_CTestTestfile.cmake."""
    lines = []
    for name, entry in entries.items():
        if name not in not_added:
            args = " ".join(
                f'"{a}"' if " " in a or "*" in a else a for a in entry.command
            )
            lines.append(f"add_test({name} {args})")
        if name not in unlabelled:
            parts = ["TIMEOUT 300"]
            if entry.skip_return_code is not None:
                parts.append(f"SKIP_RETURN_CODE {entry.skip_return_code}")
            parts.append(f'LABELS "{";".join(sorted(entry.labels))}"')
            if entry.environment:
                parts.append(f'ENVIRONMENT "{";".join(entry.environment)}"')
            lines.append(f"set_tests_properties({name} PROPERTIES {' '.join(parts)})")
    return "\n".join(lines) + "\n"


class ProblemsTest(unittest.TestCase):
    def problems(self, entries, labels=GPU_LABELS, gtest_list_text=None):
        return registration.problems(
            entries, labels, "build tree", gtest_list_text=gtest_list_text
        )

    def test_a_complete_registration_has_no_problems(self):
        self.assertEqual(self.problems(registered()), [])

    def test_a_complete_registration_without_quick_parity_passes(self):
        entries = registered(include_quick_parity=False)
        self.assertEqual(self.problems(entries), [])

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

    def test_a_missing_per_arch_parity_entry_is_named(self):
        found = self.problems(
            registered(drop=[f"{registration.PARITY}_ex_gpu_gfx110X"])
        )
        self.assertEqual(
            found,
            [f"build tree: {registration.PARITY}_ex_gpu_gfx110X is not registered"],
        )

    def test_a_missing_per_arch_quick_parity_entry_is_named(self):
        found = self.problems(
            registered(drop=[f"{registration.PARITY_QUICK}_ex_gpu_gfx950"])
        )
        self.assertEqual(
            found,
            [
                f"build tree: {registration.PARITY_QUICK}_ex_gpu_gfx950 is not registered"
            ],
        )

    def test_a_check_that_lost_a_tier_label_is_reported(self):
        found = self.problems(
            registered(relabel={"wrapper_abi_check": {"quick", "standard", "full"}})
        )
        self.assertEqual(len(found), 1)
        self.assertIn("wrapper_abi_check has labels", found[0])

    def test_host_checks_must_keep_quick_even_though_full_parity_moved_to_standard(
        self,
    ):
        entries = registered(relabel={name: set(PARITY_TIERS) for name in CHECKS})
        found = self.problems(entries)
        self.assertEqual(len(found), len(CHECKS))

    def test_full_parity_without_standard_tier_is_rejected(self):
        entries = registered(parity_tiers=["comprehensive", "full"])
        found = self.problems(entries)
        self.assertTrue(any("must include the 'standard' tier" in p for p in found))

    def test_full_parity_carrying_quick_while_quick_parity_exists_is_rejected(self):
        entries = registered(
            parity_tiers=["quick", "standard", "comprehensive", "full"],
            include_quick_parity=True,
        )
        found = self.problems(entries)
        self.assertTrue(any("run parity twice in the quick tier" in p for p in found))

    def test_parity_pinning_gtest_shards_is_rejected(self):
        entries = registered(
            replace={
                registration.PARITY: parity_entry(
                    {registration.PARITY_ONLY_LABEL, *PARITY_TIERS},
                    environment=(
                        "MIOPEN_INVOKED_FROM_CTEST=1",
                        "GTEST_TOTAL_SHARDS=1",
                        "GTEST_SHARD_INDEX=0",
                    ),
                )
            }
        )
        found = self.problems(entries)
        self.assertTrue(
            any("GTEST_SHARD_INDEX" in p and "GTEST_TOTAL_SHARDS" in p for p in found)
        )

    def test_cheap_check_without_first_shard_wrapper_is_rejected(self):
        entries = registered(
            replace={"wrapper_abi_check": check_entry(CHECK_TIERS, wrapped=False)}
        )
        found = self.problems(entries)
        self.assertTrue(any("run_on_first_shard.py" in p for p in found))

    def test_cheap_check_without_skip_return_code_77_is_rejected(self):
        entries = registered(
            replace={
                "forwarding_failure_modes": check_entry(
                    CHECK_TIERS, skip_return_code=None
                )
            }
        )
        found = self.problems(entries)
        self.assertTrue(any("SKIP_RETURN_CODE" in p for p in found))

    def test_no_expected_labels_is_a_problem_rather_than_a_pass(self):
        found = self.problems(registered(drop=["wrapper_abi_check_ex_gpu_gfx950"]), [])
        self.assertEqual(len(found), 1)
        self.assertIn("no ex_gpu_* labels", found[0])

    def test_a_missing_parity_entry_names_discrete_off(self):
        found = self.problems(registered(drop=[registration.PARITY]))
        self.assertEqual(len(found), 1)
        self.assertIn("MIOPEN_TEST_DISCRETE=OFF", found[0])

    def test_an_unexpected_per_arch_entry_is_reported(self):
        entries = registered()
        entries["wrapper_abi_check_ex_gpu_gfx90a"] = check_entry(
            {*CHECK_TIERS, "ex_gpu_gfx90a"}
        )
        self.assertEqual(
            self.problems(entries),
            [
                "build tree: wrapper_abi_check_ex_gpu_gfx90a is registered "
                "but no given label asks for it"
            ],
        )

    def test_narrow_standard_filter_fails_static_and_gtest_list_coverage(self):
        entries = registered(full_filter="*HipdnnShimConv*")
        static_found = self.problems(entries)
        self.assertTrue(
            any("do not cover every '*HipdnnShim*' test" in p for p in static_found)
        )
        list_found = self.problems(entries, gtest_list_text=SAMPLE_GTEST_LIST)
        self.assertTrue(
            any(
                "Full/GPU_HipdnnShimBNFwdTrain_FP32.MatchesCpuReference/0" in p
                for p in list_found
            )
        )

    def test_gtest_list_passes_when_all_shim_tests_covered(self):
        self.assertEqual(
            self.problems(registered(), gtest_list_text=SAMPLE_GTEST_LIST), []
        )

    def test_quick_filter_matching_zero_shim_tests_fails_gtest_list_check(self):
        entries = registered(quick_filter="Quick*/*NoSuchSuite*")
        found = self.problems(entries, gtest_list_text=SAMPLE_GTEST_LIST)
        self.assertTrue(any("matches 0 '*HipdnnShim*' tests" in p for p in found))

    def test_test_categories_yaml_exclusion_check(self):
        self.assertEqual(
            registration.test_categories_problems(SAMPLE_CATEGORIES_YAML), []
        )
        missing_quick = SAMPLE_CATEGORIES_YAML.replace(
            '    exclude:\n      - "*HipdnnShim*"\n', "", 1
        )
        found = registration.test_categories_problems(missing_quick)
        self.assertEqual(len(found), 1)
        self.assertIn("tier 'quick' does not exclude '*HipdnnShim*'", found[0])
        flow_yaml = SAMPLE_CATEGORIES_YAML.replace(
            '    exclude:\n      - "*HipdnnShim*"\n',
            '    exclude: ["*HipdnnShim*"]\n',
            1,
        )
        self.assertEqual(registration.test_categories_problems(flow_yaml), [])

    def test_parse_gtest_list_skips_disabled_suites_and_cases(self):
        parsed = registration.parse_gtest_list(SAMPLE_GTEST_LIST)
        self.assertEqual(
            parsed,
            [
                "Quick/GPU_HipdnnShimConvTranslation_FP32.MatchesCpuReference/Ncdhw",
                "GPU_HipdnnShimConvFwdApi_FP32.FindAndForwardMatchCpuReference",
                "Full/GPU_HipdnnShimBNFwdTrain_FP32.MatchesCpuReference/0",
                "Quick/CPU_NonShimTest_NONE.PlainCase",
            ],
        )


class LoadersTest(unittest.TestCase):
    def test_ctest_json_is_read_per_entry(self):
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

    def test_repeated_check_or_parity_entry_is_reported(self):
        text = as_packaged_list(registered())
        text += "add_test(wrapper_abi_check_ex_gpu_gfx950 python3 x.py)\n"
        text += f"add_test({registration.PARITY} python3 x.py)\n"
        self.assertEqual(
            registration.repeated_entries(text),
            [registration.PARITY, "wrapper_abi_check_ex_gpu_gfx950"],
        )


class MainTest(unittest.TestCase):
    def run_main(
        self,
        packaged_text,
        labels=";".join(GPU_LABELS),
        gtest_list=None,
        categories_yaml=None,
    ):
        with tempfile.TemporaryDirectory() as holder:
            packaged = Path(holder) / "install_CTestTestfile.cmake"
            packaged.write_text(packaged_text, encoding="utf-8")
            argv = ["--labels", labels, "--packaged", str(packaged)]
            if gtest_list is not None:
                glist = Path(holder) / "test_list"
                glist.write_text(gtest_list, encoding="utf-8")
                argv += ["--gtest-list", str(glist)]
            if categories_yaml is not None:
                cat = Path(holder) / "test_categories.yaml"
                cat.write_text(categories_yaml, encoding="utf-8")
                argv += ["--test-categories", str(cat)]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = registration.main(argv)
        return code, output.getvalue()

    def test_a_complete_packaged_list_exits_zero(self):
        code, output = self.run_main(
            as_packaged_list(registered()),
            gtest_list=SAMPLE_GTEST_LIST,
            categories_yaml=SAMPLE_CATEGORIES_YAML,
        )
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


class BuildTreeMainTest(unittest.TestCase):
    """The --ctest-dir half of main, with `ctest` replaced by its recorded output."""

    def run_main(self, entries, returncode=0, stderr=""):
        completed = mock.Mock(
            returncode=returncode, stdout=as_ctest_json(entries), stderr=stderr
        )
        output, errors = io.StringIO(), io.StringIO()
        with mock.patch.object(
            registration.subprocess, "run", return_value=completed
        ) as run:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = registration.main(
                    ["--labels", ";".join(GPU_LABELS), "--ctest-dir", "some/build"]
                )
        return code, output.getvalue(), errors.getvalue(), run

    def test_a_complete_build_tree_exits_zero_and_asks_ctest_for_that_tree(self):
        code, output, _, run = self.run_main(registered())
        self.assertEqual(code, 0, output)
        self.assertEqual(
            run.call_args.args[0],
            ["ctest", "--test-dir", "some/build", "--show-only=json-v1"],
        )

    def test_a_damaged_build_tree_exits_non_zero_and_says_why(self):
        code, output, _, _ = self.run_main(
            registered(drop=["forwarding_failure_modes_ex_gpu_gfx950"])
        )
        self.assertEqual(code, 1)
        self.assertIn(
            "build tree: forwarding_failure_modes_ex_gpu_gfx950 is not registered",
            output,
        )

    def test_a_ctest_failure_is_passed_on_with_its_message(self):
        code, _, errors, _ = self.run_main(
            registered(), returncode=8, stderr="no such dir"
        )
        self.assertEqual(code, 8)
        self.assertIn("no such dir", errors)


if __name__ == "__main__":
    unittest.main()
