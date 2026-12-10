#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check wrapper check and forwarding parity CTest registrations.

    check_wrapper_registration.py --labels "<ex_gpu_a;ex_gpu_b>" \\
        [--ctest-dir <build dir>] [--packaged <install_CTestTestfile.cmake>] \\
        [--gtest-list <miopen_gtest_list.txt>] [--test-categories <test_categories.yaml>]

Verifies both the build tree (`ctest --show-only=json-v1`) and the packaged
test list (`install_CTestTestfile.cmake`):

- Fast wrapper checks (`wrapper_abi_check`, `wrapper_bare_link_check`,
  `forwarding_failure_modes`, `wrapper_reentry_macro`) are registered bare and
  once per `ex_gpu_<arch>` label with `quick;standard;comprehensive;full`, run
  through `run_on_first_shard.py`, and set `SKIP_RETURN_CODE 77` so sharded CI
  jobs run each check once per architecture instead of repeating it on every
  shard.
- Full GPU forwarding parity (`miopen_gtest_forwarding_parity`) is registered
  bare (with `forwarding_parity`) and once per `ex_gpu_<arch>` label, always
  covers `standard`, sets `SKIP_RETURN_CODE 77`, does NOT pin
  `GTEST_TOTAL_SHARDS` or `GTEST_SHARD_INDEX` in `ENVIRONMENT`, and covers all
  `*HipdnnShim*` tests in `standard`.
- Quick GPU forwarding parity (`miopen_gtest_forwarding_parity_quick`), when
  registered, is registered bare and per `ex_gpu_<arch>` with `quick` only (not
  `standard`/`comprehensive`/`full`, not `forwarding_parity`), sets
  `SKIP_RETURN_CODE 77`, and does not pin gtest shard variables.
- No unexpected per-arch entries or duplicate `add_test()` registrations exist
  for any wrapper check or parity entry.
- When `--gtest-list` is supplied (`miopen_gtest --gtest_list_tests`), every
  enabled `*HipdnnShim*` test is matched by exactly one `standard` parity entry,
  and any `quick` parity entry matches at least one `*HipdnnShim*` test.
- When `--test-categories` is supplied (`test_categories.yaml`), every tier
  (`quick`, `standard`, `comprehensive`, `full`) excludes `*HipdnnShim*` so no
  shim test runs a third time in `miopen_gtest_<tier>_suite`.
"""

import argparse
import collections
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess
import sys

CHECKS = (
    "wrapper_abi_check",
    "wrapper_bare_link_check",
    "forwarding_failure_modes",
    "wrapper_reentry_macro",
)
CHECK_TIERS = frozenset({"quick", "standard", "comprehensive", "full"})

PARITY = "miopen_gtest_forwarding_parity"
PARITY_QUICK = "miopen_gtest_forwarding_parity_quick"
PARITY_REQUIRED_TIER = "standard"

# The harness's own label, on the bare full parity entry only.
PARITY_ONLY_LABEL = "forwarding_parity"

FIRST_SHARD_SCRIPT = "run_on_first_shard.py"
REQUIRED_SKIP_RETURN_CODE = 77
FORBIDDEN_PARITY_ENV_KEYS = ("GTEST_TOTAL_SHARDS", "GTEST_SHARD_INDEX")

TestEntry = collections.namedtuple(
    "TestEntry",
    ("labels", "command", "environment", "skip_return_code"),
    defaults=(frozenset(), (), (), None),
)


def entries_from_ctest_json(text):
    """Return {entry name: TestEntry} from `ctest --show-only=json-v1` output."""
    entries = {}
    for test in json.loads(text).get("tests", []):
        labels = set()
        environment = ()
        skip_return_code = None
        for prop in test.get("properties", []):
            prop_name = prop.get("name")
            if prop_name == "LABELS":
                labels = set(prop.get("value", []))
            elif prop_name == "ENVIRONMENT":
                environment = tuple(prop.get("value", []))
            elif prop_name == "SKIP_RETURN_CODE":
                try:
                    skip_return_code = int(prop.get("value"))
                except (TypeError, ValueError):
                    skip_return_code = None
        entries[test["name"]] = TestEntry(
            labels=labels,
            command=tuple(test.get("command", [])),
            environment=environment,
            skip_return_code=skip_return_code,
        )
    return entries


# The packaged list writes each entry's add_test and set_tests_properties on one line.
ADD_TEST_LINE = re.compile(r"^add_test\((\S+)\s+(.+)\)$", re.MULTILINE)
PROPERTIES_LINE = re.compile(
    r"^set_tests_properties\((\S+)\s+PROPERTIES\s+(.+)\)$", re.MULTILINE
)
LABELS_PROP = re.compile(r'\bLABELS\s+"([^"]*)"')
ENV_PROP = re.compile(r'\bENVIRONMENT\s+"([^"]*)"')
SKIP_PROP = re.compile(r"\bSKIP_RETURN_CODE\s+(\d+)\b")


def entries_from_packaged(text):
    """Return {entry name: TestEntry} for entries of a packaged test list that
    are both added and given labels."""
    commands = {}
    for name, raw_args in ADD_TEST_LINE.findall(text):
        try:
            commands[name] = tuple(shlex.split(raw_args, posix=True))
        except ValueError:
            commands[name] = tuple(raw_args.split())

    entries = {}
    for name, props in PROPERTIES_LINE.findall(text):
        if name not in commands:
            continue
        labels_match = LABELS_PROP.search(props)
        if not labels_match:
            continue
        labels = set(l for l in labels_match.group(1).split(";") if l)
        env_match = ENV_PROP.search(props)
        environment = (
            tuple(item for item in env_match.group(1).split(";") if item)
            if env_match
            else ()
        )
        skip_match = SKIP_PROP.search(props)
        skip_return_code = int(skip_match.group(1)) if skip_match else None
        entries[name] = TestEntry(
            labels=labels,
            command=commands[name],
            environment=environment,
            skip_return_code=skip_return_code,
        )
    return entries


def _is_managed_entry(name):
    prefixes = (*CHECKS, PARITY)
    return any(name == p or name.startswith(f"{p}_") for p in prefixes)


def repeated_entries(text):
    """Return wrapper check or parity entries that a packaged test list adds more than once."""
    counts = {}
    for name, _ in ADD_TEST_LINE.findall(text):
        if _is_managed_entry(name):
            counts[name] = counts.get(name, 0) + 1
    return sorted(name for name, count in counts.items() if count > 1)


def extract_filter(command):
    """Extract the `--filter` argument from a parity entry's command argv."""
    for idx, arg in enumerate(command):
        if arg == "--filter" and idx + 1 < len(command):
            return command[idx + 1]
        if arg.startswith("--filter="):
            return arg.split("=", 1)[1]
    return None


def has_first_shard_wrapper(command):
    """Return True when `command` invokes `run_on_first_shard.py`."""
    return any(
        PurePosixPath(arg.replace("\\", "/")).name == FIRST_SHARD_SCRIPT
        for arg in command
    )


def pinned_shard_vars(environment):
    """Return sorted forbidden gtest shard keys set in an entry's ENVIRONMENT."""
    found = []
    for item in environment:
        key = item.split("=", 1)[0]
        if key in FORBIDDEN_PARITY_ENV_KEYS:
            found.append(key)
    return sorted(set(found))


def _gtest_wildcard_to_regex(pattern):
    parts = []
    for ch in pattern:
        if ch == "*":
            parts.append(".*")
        elif ch == "?":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    return re.compile("^" + "".join(parts) + "$")


def split_gtest_filter(gtest_filter):
    """Return (positive_patterns, negative_patterns) from a GoogleTest filter string."""
    if "-" in gtest_filter:
        pos_raw, neg_raw = gtest_filter.split("-", 1)
    else:
        pos_raw, neg_raw = gtest_filter, ""
    positives = [p for p in pos_raw.split(":") if p]
    negatives = [n for n in neg_raw.split(":") if n]
    return positives, negatives


def matches_gtest_filter(test_name, gtest_filter):
    """Return True if GoogleTest's `--gtest_filter` matches `test_name`."""
    positives, negatives = split_gtest_filter(gtest_filter)
    if positives:
        if not any(_gtest_wildcard_to_regex(p).match(test_name) for p in positives):
            return False
    if any(_gtest_wildcard_to_regex(n).match(test_name) for n in negatives):
        return False
    return True


def parse_gtest_list(text):
    """Return enabled full test names (`Suite.Test`) from `--gtest_list_tests` output."""
    tests = []
    current_suite = None
    suite_disabled = False
    for raw_line in text.splitlines():
        body = raw_line.split("#", 1)[0].rstrip()
        if not body.strip():
            continue
        if not raw_line[0].isspace():
            token = body.strip()
            if token.endswith(".") and " " not in token:
                current_suite = token[:-1]
                suite_disabled = (
                    current_suite.startswith("DISABLED_")
                    or "/DISABLED_" in current_suite
                )
            else:
                current_suite = None
                suite_disabled = False
        elif current_suite is not None:
            test_name = body.strip()
            if not suite_disabled and not test_name.startswith("DISABLED_"):
                tests.append(f"{current_suite}.{test_name}")
    return tests


def category_excludes_from_yaml(text):
    """Parse `test_categories.<tier>.exclude` lists from `test_categories.yaml`."""
    excludes = {}
    in_categories = False
    current_tier = None
    in_exclude = False
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.strip()
        if indent == 0:
            in_categories = content == "test_categories:"
            current_tier = None
            in_exclude = False
            continue
        if not in_categories:
            continue
        if indent == 2 and content.endswith(":"):
            current_tier = content[:-1]
            excludes.setdefault(current_tier, [])
            in_exclude = False
            continue
        if current_tier is None:
            continue
        if indent == 4:
            if content == "exclude:":
                in_exclude = True
            elif content.startswith("exclude:"):
                in_exclude = False
            else:
                in_exclude = False
            continue
        if in_exclude and indent >= 6 and content.startswith("- "):
            item = content[2:].strip()
            if len(item) >= 2 and item[0] == item[-1] and item[0] in ("'", '"'):
                item = item[1:-1]
            excludes[current_tier].append(item)
    return excludes


def test_categories_problems(yaml_text, where="test_categories.yaml"):
    """Verify every cumulative tier excludes `*HipdnnShim*`."""
    excludes = category_excludes_from_yaml(yaml_text)
    found = []
    for tier in sorted(CHECK_TIERS):
        if tier not in excludes:
            found.append(f"{where}: missing tier '{tier}'")
        elif "*HipdnnShim*" not in excludes[tier]:
            found.append(
                f"{where}: tier '{tier}' does not exclude '*HipdnnShim*', so shim "
                f"tests with a {tier.capitalize()}/ prefix would run a third time"
            )
    return found


def _standard_filters_cover_all_shim_statically(standard_filters):
    """Verify every possible `*HipdnnShim*` name is covered by `standard_filters`."""
    positive_union = set()
    catch_all_negatives = []
    for f in standard_filters:
        positives, negatives = split_gtest_filter(f)
        positive_union.update(positives)
        if "*HipdnnShim*" in positives:
            if not negatives:
                return True
            catch_all_negatives.append(negatives)
    # Accept a split where a catch-all `*HipdnnShim*:-X` is complemented by `X`.
    for negatives in catch_all_negatives:
        if all(neg in positive_union for neg in negatives):
            return True
    return False


def _check_parity_entry(entries, name, expected_labels, expected_filter, where, found):
    if name not in entries:
        found.append(f"{where}: {name} is not registered")
        return
    entry = entries[name]
    if entry.labels != expected_labels:
        found.append(
            f"{where}: {name} has labels {sorted(entry.labels)}, "
            f"expected {sorted(expected_labels)}"
        )
    pinned = pinned_shard_vars(entry.environment)
    if pinned:
        found.append(
            f"{where}: {name} pins {', '.join(pinned)} in ENVIRONMENT, which "
            "duplicates parity work across shards"
        )
    if entry.skip_return_code != REQUIRED_SKIP_RETURN_CODE:
        found.append(
            f"{where}: {name} has SKIP_RETURN_CODE {entry.skip_return_code}, "
            f"expected {REQUIRED_SKIP_RETURN_CODE}"
        )
    actual_filter = extract_filter(entry.command)
    if actual_filter is None:
        found.append(f"{where}: {name} command is missing --filter")
    elif expected_filter is not None and actual_filter != expected_filter:
        found.append(
            f"{where}: {name} has --filter {actual_filter!r}, "
            f"expected {expected_filter!r}"
        )


def problems(entries, gpu_labels, where, gtest_list_text=None):
    """Return what is wrong with how wrapper checks and parity are registered."""
    if not gpu_labels:
        return [
            f"{where}: no ex_gpu_* labels were given, so there is nothing to check "
            "the per-architecture entries against"
        ]
    if PARITY not in entries:
        return [
            f"{where}: the bare parity entry {PARITY} is not registered. The tree "
            "must come from a MIOPEN_TEST_DISCRETE=OFF configure, and a build tree "
            "also needs a GPU or a MIOPEN_TEST_GFX* option for the configure to "
            "register it"
        ]

    found = []
    bare_parity = entries[PARITY]
    if PARITY_ONLY_LABEL not in bare_parity.labels:
        found.append(f"{where}: {PARITY} is missing the '{PARITY_ONLY_LABEL}' label")
    parity_tiers = bare_parity.labels - {PARITY_ONLY_LABEL}
    if PARITY_REQUIRED_TIER not in parity_tiers:
        found.append(
            f"{where}: {PARITY} must include the '{PARITY_REQUIRED_TIER}' tier "
            f"(got {sorted(parity_tiers)})"
        )
    extra_arch_on_bare = sorted(l for l in parity_tiers if l.startswith("ex_gpu_"))
    if extra_arch_on_bare:
        found.append(
            f"{where}: {PARITY} must not carry architecture labels "
            f"{extra_arch_on_bare}"
        )
    invalid_tiers = sorted(
        l for l in parity_tiers if not l.startswith("ex_gpu_") and l not in CHECK_TIERS
    )
    if invalid_tiers:
        found.append(f"{where}: {PARITY} carries unexpected labels {invalid_tiers}")

    has_quick_parity = any(
        name == PARITY_QUICK or name.startswith(f"{PARITY_QUICK}_") for name in entries
    )
    if has_quick_parity and "quick" in parity_tiers:
        found.append(
            f"{where}: {PARITY} carries 'quick' while {PARITY_QUICK} is also "
            "registered, which would run parity twice in the quick tier"
        )

    full_filter = extract_filter(bare_parity.command)
    _check_parity_entry(
        entries, PARITY, parity_tiers | {PARITY_ONLY_LABEL}, full_filter, where, found
    )
    for gpu_label in gpu_labels:
        _check_parity_entry(
            entries,
            f"{PARITY}_{gpu_label}",
            parity_tiers | {gpu_label},
            full_filter,
            where,
            found,
        )

    quick_filter = None
    if has_quick_parity:
        quick_entry = entries.get(PARITY_QUICK)
        quick_filter = extract_filter(quick_entry.command) if quick_entry else None
        _check_parity_entry(
            entries, PARITY_QUICK, {"quick"}, quick_filter, where, found
        )
        for gpu_label in gpu_labels:
            _check_parity_entry(
                entries,
                f"{PARITY_QUICK}_{gpu_label}",
                {"quick", gpu_label},
                quick_filter,
                where,
                found,
            )

    # Fast host/reentry checks stay in all four tiers and run on shard 0 only.
    for check in CHECKS:
        for gpu_label in ("", *gpu_labels):
            name = f"{check}_{gpu_label}" if gpu_label else check
            expected = set(CHECK_TIERS) | ({gpu_label} if gpu_label else set())
            if name not in entries:
                found.append(f"{where}: {name} is not registered")
                continue
            entry = entries[name]
            if entry.labels != expected:
                found.append(
                    f"{where}: {name} has labels {sorted(entry.labels)}, "
                    f"expected {sorted(expected)}"
                )
            if not has_first_shard_wrapper(entry.command):
                found.append(
                    f"{where}: {name} is not wrapped by {FIRST_SHARD_SCRIPT}, "
                    "so it would repeat on every CI shard"
                )
            if entry.skip_return_code != REQUIRED_SKIP_RETURN_CODE:
                found.append(
                    f"{where}: {name} has SKIP_RETURN_CODE {entry.skip_return_code}, "
                    f"expected {REQUIRED_SKIP_RETURN_CODE}"
                )

    expected_names = {
        f"{check}_{gpu_label}" if gpu_label else check
        for check in CHECKS
        for gpu_label in ("", *gpu_labels)
    }
    expected_names |= {PARITY, *(f"{PARITY}_{g}" for g in gpu_labels)}
    if has_quick_parity:
        expected_names |= {PARITY_QUICK, *(f"{PARITY_QUICK}_{g}" for g in gpu_labels)}

    for name in sorted(entries):
        if name not in expected_names and _is_managed_entry(name):
            found.append(
                f"{where}: {name} is registered but no given label asks for it"
            )

    # Filter coverage checks for standard (and quick, if registered).
    bare_standard_parity = [
        (name, extract_filter(entries[name].command))
        for name in (PARITY, PARITY_QUICK)
        if name in entries and PARITY_REQUIRED_TIER in entries[name].labels
    ]
    standard_filters = [f for _, f in bare_standard_parity if f is not None]
    if standard_filters and not _standard_filters_cover_all_shim_statically(
        standard_filters
    ):
        found.append(
            f"{where}: standard parity filter(s) {standard_filters} do not cover "
            "every '*HipdnnShim*' test by default"
        )

    if gtest_list_text is not None:
        all_tests = parse_gtest_list(gtest_list_text)
        shim_tests = [t for t in all_tests if "HipdnnShim" in t]
        if not shim_tests:
            found.append(
                f"{where}: --gtest-list contains no enabled '*HipdnnShim*' tests"
            )
        else:
            uncovered = []
            duplicated = []
            for test_name in shim_tests:
                matched = [
                    name
                    for name, f in bare_standard_parity
                    if f is not None and matches_gtest_filter(test_name, f)
                ]
                if not matched:
                    uncovered.append(test_name)
                elif len(matched) > 1:
                    duplicated.append((test_name, matched))
            if uncovered:
                sample = ", ".join(uncovered[:5])
                more = f" (+{len(uncovered) - 5} more)" if len(uncovered) > 5 else ""
                found.append(
                    f"{where}: {len(uncovered)} '*HipdnnShim*' test(s) are not "
                    f"covered by standard parity: {sample}{more}"
                )
            if duplicated:
                sample = ", ".join(f"{t} ({m})" for t, m in duplicated[:5])
                found.append(
                    f"{where}: {len(duplicated)} '*HipdnnShim*' test(s) are matched "
                    f"by multiple standard parity entries: {sample}"
                )
            if has_quick_parity and quick_filter is not None:
                quick_matches = [
                    t for t in shim_tests if matches_gtest_filter(t, quick_filter)
                ]
                if not quick_matches:
                    found.append(
                        f"{where}: {PARITY_QUICK} filter {quick_filter!r} matches "
                        "0 '*HipdnnShim*' tests in --gtest-list"
                    )

    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        required=True,
        help="the ex_gpu_* labels as a ;-separated list, as "
        "forwarding_parity_gpu_labels.py prints them",
    )
    parser.add_argument("--ctest-dir", help="a configured build tree")
    parser.add_argument("--packaged", help="the packaged install_CTestTestfile.cmake")
    parser.add_argument(
        "--gtest-list",
        help="path to `miopen_gtest --gtest_list_tests` output to verify every "
        "*HipdnnShim* test is covered by registered parity entries",
    )
    parser.add_argument(
        "--test-categories",
        help="path to test_categories.yaml to verify every tier excludes *HipdnnShim*",
    )
    args = parser.parse_args(argv)
    if not (args.ctest_dir or args.packaged):
        parser.error("give --ctest-dir, --packaged or both")

    gtest_list_text = None
    if args.gtest_list:
        with open(args.gtest_list, encoding="utf-8") as handle:
            gtest_list_text = handle.read()

    gpu_labels = [label.strip() for label in args.labels.split(";") if label.strip()]
    found = []
    if args.test_categories:
        with open(args.test_categories, encoding="utf-8") as handle:
            found += test_categories_problems(handle.read(), args.test_categories)
    if args.ctest_dir:
        listing = subprocess.run(
            ["ctest", "--test-dir", args.ctest_dir, "--show-only=json-v1"],
            capture_output=True,
            text=True,
        )
        if listing.returncode != 0:
            sys.stderr.write(listing.stderr)
            return listing.returncode
        found += problems(
            entries_from_ctest_json(listing.stdout),
            gpu_labels,
            "build tree",
            gtest_list_text=gtest_list_text,
        )
    if args.packaged:
        with open(args.packaged, encoding="utf-8") as packaged:
            text = packaged.read()
        found += problems(
            entries_from_packaged(text),
            gpu_labels,
            "packaged list",
            gtest_list_text=gtest_list_text,
        )
        found += [
            f"packaged list: {name} is added more than once"
            for name in repeated_entries(text)
        ]

    for line in found:
        print(line)
    if not found:
        print(
            f"wrapper checks and parity registered for {len(gpu_labels)} architecture "
            f"labels and bare: {', '.join(gpu_labels)}"
        )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
