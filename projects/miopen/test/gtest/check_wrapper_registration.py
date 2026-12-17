#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check hipDNN wrapper test and parity registration in build and packaged CTest lists.

    check_wrapper_registration.py [--wrapper-labels "<ex_gpu_a;...>"] \\
        [--ctest-dir <build dir>] \\
        [--wrapper-packaged <install_wrapper_CTestTestfile.cmake>] \\
        [--labels "<ex_gpu_a;ex_gpu_b>" --packaged <install_CTestTestfile.cmake>]

Validates both:
- Dedicated wrapper registration (`--ctest-dir` build tree and `--wrapper-packaged`
  `bin/MIOpenWrapper/CTestTestfile.cmake`): the four tiered parity suites
  (`miopen_wrapper_gtest_forwarding_parity_{quick,standard,comprehensive,full}_suite`),
  per-architecture `ex_gpu_<arch>` parity suites for `--wrapper-labels`, the build-tree-only
  unlabelled `miopen_wrapper_gtest_forwarding_parity` entry for `miopen-check`, and all five
  fast wrapper checks (`wrapper_unit_tests`, `wrapper_abi_check`, `wrapper_bare_link_check`,
  `forwarding_failure_modes`, `wrapper_reentry_macro`) bare plus per `--wrapper-labels`.
- Temporary legacy bridge (`--packaged` `bin/MIOpen/CTestTestfile.cmake` with `--labels`
  from `test_categories.yaml`): `miopen_gtest_forwarding_parity` and all five fast checks
  bare plus per `--labels`.

Also reported: unexpected check or parity entries, cross-tier or misplaced `forwarding_parity`
labels, and packaged entries added more than once.
"""

import argparse
import json
import re
import subprocess
import sys

CHECKS = (
    "wrapper_unit_tests",
    "wrapper_abi_check",
    "wrapper_bare_link_check",
    "forwarding_failure_modes",
    "wrapper_reentry_macro",
)
LEGACY_PARITY = "miopen_gtest_forwarding_parity"
PARITY = LEGACY_PARITY

WRAPPER_PARITY_PREFIX = "miopen_wrapper_gtest_forwarding_parity"
TIERS = ("quick", "standard", "comprehensive", "full")

# The harness's own label, on the full/bare parity entry only.
PARITY_ONLY_LABEL = "forwarding_parity"
# Label on every dedicated wrapper suite and fast check so build-tree runs can
# select the wrapper surface with `-L '^<tier>$' -L '^wrapper$'`.
WRAPPER_LABEL = "wrapper"


def entries_from_ctest_json(text):
    """Return {entry name: set of labels} from `ctest --show-only=json-v1` output."""
    entries = {}
    for test in json.loads(text).get("tests", []):
        labels = set()
        for prop in test.get("properties", []):
            if prop.get("name") == "LABELS":
                labels = set(prop.get("value", []))
        entries[test["name"]] = labels
    return entries


# The packaged list writes each entry's properties on one line.
ADD_TEST = re.compile(r"^add_test\((\S+) ", re.MULTILINE)
PROPERTIES = re.compile(
    r'^set_tests_properties\((\S+) PROPERTIES .*?\bLABELS "([^"]*)"', re.MULTILINE
)


def entries_from_packaged(text):
    """Return {entry name: set of labels} for entries of a packaged test list that
    are both added and given labels."""
    added = set(ADD_TEST.findall(text))
    return {
        name: {label for label in labels.split(";") if label}
        for name, labels in PROPERTIES.findall(text)
        if name in added
    }


def repeated_entries(text):
    """Return the wrapper check or parity entries that a packaged list adds more than once."""
    counts = {}
    for name in ADD_TEST.findall(text):
        if (
            name == PARITY
            or name.startswith(f"{PARITY}_")
            or name == WRAPPER_PARITY_PREFIX
            or name.startswith(f"{WRAPPER_PARITY_PREFIX}_")
            or any(name == check or name.startswith(f"{check}_") for check in CHECKS)
        ):
            counts[name] = counts.get(name, 0) + 1
    return sorted(name for name, count in counts.items() if count > 1)


def _check_entries_problems(entries, gpu_labels, tiers, where):
    """Check that every fast wrapper check is registered bare and per label in `gpu_labels`."""
    found = []
    for check in CHECKS:
        for gpu_label in ("", *gpu_labels):
            name = f"{check}_{gpu_label}" if gpu_label else check
            expected = tiers | {gpu_label} if gpu_label else tiers
            if name not in entries:
                found.append(f"{where}: {name} is not registered")
            elif entries[name] != expected:
                found.append(
                    f"{where}: {name} has labels {sorted(entries[name])}, "
                    f"expected {sorted(expected)}"
                )
    expected_names = {
        f"{check}_{gpu_label}" if gpu_label else check
        for check in CHECKS
        for gpu_label in ("", *gpu_labels)
    }
    for name in sorted(entries):
        if name not in expected_names and any(
            name.startswith(f"{check}_") for check in CHECKS
        ):
            found.append(
                f"{where}: {name} is registered but no given label asks for it"
            )
    return found


def wrapper_problems(
    entries,
    wrapper_gpu_labels,
    where,
    require_check_entry=False,
    added_names=None,
):
    """Return what is wrong with the dedicated wrapper registration (build tree or bin/MIOpenWrapper/)."""
    found = []
    present_names = set(entries) | set(added_names or ())
    if require_check_entry:
        if WRAPPER_PARITY_PREFIX not in entries:
            found.append(
                f"{where}: {WRAPPER_PARITY_PREFIX} is not registered "
                "(needed by miopen-check, which excludes .*_suite)"
            )
        else:
            disallowed = entries[WRAPPER_PARITY_PREFIX] & {
                *TIERS,
                PARITY_ONLY_LABEL,
                WRAPPER_LABEL,
            }
            if disallowed:
                found.append(
                    f"{where}: {WRAPPER_PARITY_PREFIX} must not carry tier, wrapper, or "
                    f"forwarding_parity labels (has {sorted(disallowed)})"
                )
    elif WRAPPER_PARITY_PREFIX in present_names:
        found.append(
            f"{where}: {WRAPPER_PARITY_PREFIX} is build-tree-only for miopen-check "
            "and must not appear in the packaged wrapper list"
        )

    expected_parity_suites = set()
    for tier in TIERS:
        suite_name = f"{WRAPPER_PARITY_PREFIX}_{tier}_suite"
        expected_parity_suites.add(suite_name)
        if suite_name not in entries:
            found.append(
                f"{where}: {suite_name} is not registered (requires MIOPEN_TEST_DISCRETE=OFF "
                "and, in a build tree, a GPU or MIOPEN_TEST_GFX* option)"
            )
            continue
        labels = entries[suite_name]
        tier_labels = labels & set(TIERS)
        if tier_labels != {tier}:
            found.append(
                f"{where}: {suite_name} has tier labels {sorted(tier_labels)}, "
                f"expected [{tier!r}]"
            )
        if WRAPPER_LABEL not in labels:
            found.append(
                f"{where}: {suite_name} is missing {WRAPPER_LABEL!r} label "
                f"(has {sorted(labels)})"
            )
        if tier == "full" and PARITY_ONLY_LABEL not in labels:
            found.append(
                f"{where}: {suite_name} is missing {PARITY_ONLY_LABEL!r} label "
                f"(has {sorted(labels)})"
            )
        if tier != "full" and PARITY_ONLY_LABEL in labels:
            found.append(
                f"{where}: {suite_name} must not carry {PARITY_ONLY_LABEL!r} "
                "(only the bare full parity suite carries it)"
            )
        if any(label.startswith("ex_gpu_") for label in labels):
            found.append(
                f"{where}: {suite_name} must not carry an ex_gpu_* label "
                f"(has {sorted(labels)})"
            )

    for gpu_label in wrapper_gpu_labels:
        arch = gpu_label.removeprefix("ex_gpu_")
        for tier in TIERS:
            suite_name = f"{WRAPPER_PARITY_PREFIX}_{tier}_{arch}_suite"
            expected_parity_suites.add(suite_name)
            if suite_name not in entries:
                found.append(f"{where}: {suite_name} is not registered")
                continue
            labels = entries[suite_name]
            tier_labels = labels & set(TIERS)
            if tier_labels != {tier}:
                found.append(
                    f"{where}: {suite_name} has tier labels {sorted(tier_labels)}, "
                    f"expected [{tier!r}]"
                )
            if WRAPPER_LABEL not in labels:
                found.append(
                    f"{where}: {suite_name} is missing {WRAPPER_LABEL!r} label "
                    f"(has {sorted(labels)})"
                )
            gpu_on_suite = {label for label in labels if label.startswith("ex_gpu_")}
            if gpu_on_suite != {gpu_label}:
                found.append(
                    f"{where}: {suite_name} has ex_gpu labels {sorted(gpu_on_suite)}, "
                    f"expected [{gpu_label!r}]"
                )
            if PARITY_ONLY_LABEL in labels:
                found.append(
                    f"{where}: {suite_name} must not carry {PARITY_ONLY_LABEL!r} "
                    "(only the bare full parity suite carries it)"
                )

    for name in sorted(present_names):
        if (
            name.startswith(f"{WRAPPER_PARITY_PREFIX}_")
            and name not in expected_parity_suites
        ):
            found.append(
                f"{where}: {name} is registered but no given label asks for it"
            )

    found += _check_entries_problems(
        entries, wrapper_gpu_labels, set(TIERS) | {WRAPPER_LABEL}, where
    )
    return found


def problems(entries, gpu_labels, where):
    """Return what is wrong with the temporary legacy bridge in bin/MIOpen/CTestTestfile.cmake."""
    if not gpu_labels:
        return [
            f"{where}: no ex_gpu_* labels were given, so there is nothing to check "
            "the per-architecture entries against"
        ]
    if PARITY not in entries:
        return [
            f"{where}: the bare parity entry {PARITY} is not registered. The tier labels "
            "are read from it, so the tree must come from a MIOPEN_TEST_DISCRETE=OFF "
            "configure, and a build tree also needs a GPU or a MIOPEN_TEST_GFX* option "
            "for the configure to register it"
        ]
    found = []
    if PARITY_ONLY_LABEL not in entries[PARITY]:
        found.append(
            f"{where}: {PARITY} is missing {PARITY_ONLY_LABEL!r} label "
            f"(has {sorted(entries[PARITY])})"
        )
    if any(label.startswith("ex_gpu_") for label in entries[PARITY]):
        found.append(
            f"{where}: {PARITY} must not carry an ex_gpu_* label "
            f"(has {sorted(entries[PARITY])})"
        )
    tiers = entries[PARITY] - {PARITY_ONLY_LABEL}
    expected_arch_parity = set()
    for label in gpu_labels:
        name = f"{PARITY}_{label}"
        expected_arch_parity.add(name)
        expected_labels = {*tiers, label}
        if name not in entries:
            found.append(f"{where}: {name} is not registered")
        elif entries[name] != expected_labels:
            found.append(
                f"{where}: {name} has labels {sorted(entries[name])}, "
                f"expected {sorted(expected_labels)}"
            )
    for name in sorted(entries):
        if name.startswith(f"{PARITY}_") and name not in expected_arch_parity:
            found.append(
                f"{where}: {name} is registered but no given label asks for it"
            )
    found += _check_entries_problems(entries, gpu_labels, tiers, where)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        default="",
        help="the ex_gpu_* labels from test_categories.yaml as a ;-separated list "
        "(required with --packaged for the temporary legacy bridge)",
    )
    parser.add_argument(
        "--wrapper-labels",
        default="",
        help="the ex_gpu_* labels from wrapper_test_categories.yaml as a ;-separated "
        "list (may be empty when wrapper_test_categories.yaml has no GPU exclusions)",
    )
    parser.add_argument("--ctest-dir", help="a configured build tree")
    parser.add_argument(
        "--wrapper-packaged",
        help="the packaged bin/MIOpenWrapper/CTestTestfile.cmake (install_wrapper_CTestTestfile.cmake)",
    )
    parser.add_argument(
        "--packaged",
        help="the legacy packaged bin/MIOpen/CTestTestfile.cmake (install_CTestTestfile.cmake)",
    )
    args = parser.parse_args(argv)
    if not (args.ctest_dir or args.wrapper_packaged or args.packaged):
        parser.error("give at least one of --ctest-dir, --wrapper-packaged, --packaged")

    gpu_labels = [label for label in args.labels.split(";") if label]
    wrapper_gpu_labels = [label for label in args.wrapper_labels.split(";") if label]
    found = []
    if args.ctest_dir:
        listing = subprocess.run(
            ["ctest", "--test-dir", args.ctest_dir, "--show-only=json-v1"],
            capture_output=True,
            text=True,
        )
        if listing.returncode != 0:
            sys.stderr.write(listing.stderr)
            return listing.returncode
        found += wrapper_problems(
            entries_from_ctest_json(listing.stdout),
            wrapper_gpu_labels,
            "build tree",
            require_check_entry=True,
        )
    if args.wrapper_packaged:
        with open(args.wrapper_packaged, encoding="utf-8") as packaged:
            text = packaged.read()
        found += wrapper_problems(
            entries_from_packaged(text),
            wrapper_gpu_labels,
            "wrapper packaged list",
            added_names=set(ADD_TEST.findall(text)),
        )
        found += [
            f"wrapper packaged list: {name} is added more than once"
            for name in repeated_entries(text)
        ]
    if args.packaged:
        with open(args.packaged, encoding="utf-8") as packaged:
            text = packaged.read()
        found += problems(entries_from_packaged(text), gpu_labels, "packaged list")
        found += [
            f"packaged list: {name} is added more than once"
            for name in repeated_entries(text)
        ]

    for line in found:
        print(line)
    if not found:
        print(
            f"wrapper registration OK (wrapper ex_gpu labels: "
            f"{', '.join(wrapper_gpu_labels) or 'none'}; "
            f"legacy bridge ex_gpu labels: {', '.join(gpu_labels) or 'none'})"
        )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
