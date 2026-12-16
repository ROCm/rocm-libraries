#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check the wrapper checks are registered for every architecture with an enabled suite.

    check_wrapper_registration.py --labels "<ex_gpu_a;ex_gpu_b>" \\
        [--ctest-dir <build dir>] [--packaged <install_CTestTestfile.cmake>]

wrapper_abi_check, wrapper_bare_link_check, forwarding_failure_modes and wrapper_reentry_macro
are registered once bare and once per ex_gpu_<arch> label, each with the tier labels plus the
arch label, because TheRock's GPU jobs select tests with `-L ^<tier>$ -L ^ex_gpu_<arch>$`.
If the per-arch entries are dropped, no other test fails, so this check is the only thing
that notices.

--labels is what forwarding_parity_gpu_labels.py prints for test_categories.yaml: the
architectures that have an enabled suite, the list CMake registers from. A label whose
suites are all DISABLED is in neither, so it is not checked. It is passed in rather than
read from the parity entries, so emptying the list in CMake cannot shrink what is expected.

The tier labels come from the bare parity entry (miopen_gtest_forwarding_parity), which
separate CMake registers, so a check that loses them is caught too. That entry exists only
in a MIOPEN_TEST_DISCRETE=OFF configure, and in a build tree only if the configure finds a
GPU or gets a MIOPEN_TEST_GFX* option, so the check cannot run on a tree configured
otherwise. --ctest-dir reads the build tree through `ctest --show-only=json-v1`;
--packaged reads the shipped test list. Give either or both.

Also reported: an entry no given label asks for, and a packaged entry added more than once
(the repeat would run the check again, and a mislabelled copy before the right one would be
hidden).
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
        name: set(labels.split(";"))
        for name, labels in PROPERTIES.findall(text)
        if name in added
    }


def repeated_entries(text):
    """Return the wrapper check or parity entries that a packaged list adds more than once."""
    counts = {}
    for name in ADD_TEST.findall(text):
        if name.startswith(f"{WRAPPER_PARITY_PREFIX}_") or any(
            name == check or name.startswith(f"{check}_") for check in CHECKS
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


def wrapper_problems(entries, wrapper_gpu_labels, where, require_check_entry=False):
    """Return what is wrong with the dedicated wrapper registration (build tree or bin/MIOpenWrapper/)."""
    found = []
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
            }
            if disallowed:
                found.append(
                    f"{where}: {WRAPPER_PARITY_PREFIX} must not carry tier or "
                    f"forwarding_parity labels (has {sorted(disallowed)})"
                )
    elif WRAPPER_PARITY_PREFIX in entries:
        found.append(
            f"{where}: {WRAPPER_PARITY_PREFIX} is build-tree-only for miopen-check "
            "and must not appear in the packaged wrapper list"
        )
    for tier in TIERS:
        suite_name = f"{WRAPPER_PARITY_PREFIX}_{tier}_suite"
        if suite_name not in entries:
            found.append(
                f"{where}: {suite_name} is not registered (requires MIOPEN_TEST_DISCRETE=OFF "
                "and, in a build tree, a GPU or MIOPEN_TEST_GFX* option)"
            )
            continue
        labels = entries[suite_name]
        if tier not in labels:
            found.append(
                f"{where}: {suite_name} is missing tier label {tier!r} "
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
                "(only the full parity suite carries it)"
            )
        if any(label.startswith("ex_gpu_") for label in labels):
            found.append(
                f"{where}: {suite_name} must not carry an ex_gpu_* label "
                f"(has {sorted(labels)})"
            )
    found += _check_entries_problems(entries, wrapper_gpu_labels, set(TIERS), where)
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
    tiers = entries[PARITY] - {PARITY_ONLY_LABEL}
    return _check_entries_problems(entries, gpu_labels, tiers, where)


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
            entries_from_packaged(text), wrapper_gpu_labels, "wrapper packaged list"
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
