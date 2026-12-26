#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare two gtest JUnit XML runs that differ only in MIOPEN_HIPDNN_FORWARDING.

Exits non-zero if the set of tests differs, or if any test's outcome differs
between the two runs. Timing is ignored; pass/fail/skip status is compared, along
with any parity_* property a test recorded about which path it took -- so a test
that computed a result and one that was declined the problem do not both count as
a plain pass.

Divergences listed in --known-divergences are tolerated and printed rather than
failed, but only on the devices each line names. A listed divergence that no
longer matches what this device produced fails the comparison, so the list
cannot go stale. The exception is a line marked optional, for a divergence that
also depends on how MIOpen was built: it is tolerated when it occurs and only
reported when the two modes agree.

"Parity" here means no regression under tolerance, not bit-identical output. The two
runs' numbers are never compared with each other: each test checks its own result
against a CPU reference within a tolerance. This script checks that no test passes in
one run and fails, is skipped, or takes a different path in the other.

Both runs use the same binary from the same build, so a difference not listed in
--known-divergences comes from forwarding. known_forwarding_divergences.txt holds the
accepted ones, such as a call that forwarding serves and MIOpen declines, or the reverse.
"""

import argparse
import collections
import os
import re
import sys
import xml.etree.ElementTree as ET

# A test says more about itself than pass/fail by recording a property under this prefix.
# Matched by prefix rather than by ignoring the attributes gtest writes itself: time and
# timestamp differ between any two runs, and a list of those would need revising whenever gtest
# adds another. Both shapes gtest has written properties in are read -- attributes on the
# testcase element, and property children of it -- so changing the bundled gtest cannot silently
# drop them and leave two runs looking like they agreed.
PROPERTY_PREFIX = "parity_"

DEVICE_PROPERTY = "forwarding_parity_device"

# Matches miopen_wrapper_libs.SKIP_RETURN_CODE and CTest SKIP_RETURN_CODE 77.
SKIP_RETURN_CODE = 77

ALL_ARCHS = "all"
OPTIONAL = "optional"
ARCH_NAME = re.compile(r"gfx[0-9a-z]+")

KnownDivergence = collections.namedtuple(
    "KnownDivergence", "name archs disabled enabled reason optional", defaults=(False,)
)


class UnreadableRun(Exception):
    """An XML that cannot be turned into a set of outcomes at all."""


def parse_report(path):
    """Return the root element of one replay's JUnit XML."""
    try:
        return ET.parse(path).getroot()
    except ET.ParseError as exc:
        # What a crashed or killed replay leaves behind. Say so, rather than
        # letting the traceback stand in for a diagnostic.
        raise UnreadableRun(
            "{} is not well-formed XML ({}) -- the replay that writes it "
            "most likely crashed partway through".format(path, exc)
        )
    except OSError as exc:
        raise UnreadableRun("{} could not be read ({})".format(path, exc))


def device(root):
    """The device the replay ran on, or None if the report does not name one.

    gtest versions differ in where they write a run-level property, so both
    places are checked.
    """
    if root.get(DEVICE_PROPERTY):
        return root.get(DEVICE_PROPERTY)
    for prop in root.findall("properties/property"):
        if prop.get("name") == DEVICE_PROPERTY:
            return prop.get("value")
    return None


def outcomes(root):
    """Map each test name to the statuses recorded for it, in document order.

    A name maps to a list rather than a single status because a JUnit file can
    carry the same fully-qualified name more than once, and collapsing those
    into one entry would hide a divergence between them.
    """
    result = {}
    for case in root.iter("testcase"):
        name = "{}.{}".format(case.get("classname"), case.get("name"))
        if case.find("failure") is not None or case.find("error") is not None:
            status = "failed"
        elif (
            case.get("status") == "notrun"
            or case.get("result") in ("suppressed", "skipped")
            or case.find("skipped") is not None
        ):
            status = "skipped"
        else:
            status = "passed"
        recorded = list(case.attrib.items()) + [
            (prop.get("name"), prop.get("value")) for prop in case.iter("property")
        ]
        detail = sorted(
            "{}={}".format(key, value)
            for key, value in recorded
            if key and key.startswith(PROPERTY_PREFIX)
        )
        if detail:
            status = "{}[{}]".format(status, ", ".join(detail))
        result.setdefault(name, []).append(status)
    return result


def load_known_divergences(path):
    """Read the list of divergences that are known and accepted.

    Five fields per line, the two outcomes pinned rather than the test name alone:
    a line keyed on the name would also silence a different divergence appearing
    later in the same test, which is the way an allowlist usually goes wrong.

    Devices are listed explicitly because where MIOpen itself cannot serve a
    case the two modes agree, which would otherwise look like a closed gap.

    A divergence that also depends on how MIOpen was built (for example whether
    the Composable Kernel plugin is loaded) cannot be pinned to a device. Add the
    token optional to its archs field (all,optional or gfx942,optional) and the
    line is not stale when the two modes agree.
    """
    try:
        with open(path) as handle:
            text = handle.read()
    except OSError as exc:
        raise UnreadableRun("{} could not be read ({})".format(path, exc))

    known = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split("|")]
        if len(fields) != 5 or not all(fields):
            # Rejected rather than skipped: a line that does not parse is one
            # someone meant to have an effect, and skipping it silently would
            # leave them believing it had one.
            raise UnreadableRun(
                "{} line {} is not <test name> | <archs> | <disabled outcome> | "
                "<enabled outcome> | <why it is accepted>: {}".format(
                    path, number, line
                )
            )
        name, archs, disabled, enabled, reason = fields
        tokens = tuple(token.strip() for token in archs.split(","))
        optional = OPTIONAL in tokens
        arch_list = tuple(token for token in tokens if token != OPTIONAL)
        if not arch_list or (
            arch_list != (ALL_ARCHS,)
            and not all(ARCH_NAME.fullmatch(arch) for arch in arch_list)
        ):
            raise UnreadableRun(
                "{} line {}: the archs field must be {} or a comma-separated list of "
                "gfx names, optionally with {}, not '{}'".format(
                    path, number, ALL_ARCHS, OPTIONAL, archs
                )
            )
        known.append(
            KnownDivergence(name, arch_list, disabled, enabled, reason, optional)
        )
    return known


def applies(entry, run_device):
    return entry.archs == (ALL_ARCHS,) or run_device in entry.archs


def counts(run):
    """Return (total entries, entries that ran) for one run's outcome map."""
    statuses = [status for entry in run.values() for status in entry]
    return len(statuses), sum(
        1 for status in statuses if not status.startswith("skipped")
    )


def runtime_skipped_cases(root):
    """Return Counter of active (non-suppressed) testcases skipped at runtime."""
    skipped = collections.Counter()
    for case in root.iter("testcase"):
        if case.get("status") == "notrun" or case.get("result") == "suppressed":
            continue
        if case.get("result") == "skipped" or case.find("skipped") is not None:
            skipped[f"{case.get('classname', '')}.{case.get('name', '')}"] += 1
    return skipped


def describe(statuses):
    """Render one name's statuses, keeping the count visible when it is > 1."""
    if len(statuses) == 1:
        return statuses[0]
    return "{} ({} entries)".format(", ".join(statuses), len(statuses))


def check_fresh(path, newer_than):
    """Reject an XML that is missing or left over from an earlier build.

    Two stale files compare just as cleanly as two fresh ones, so without this a
    run whose replays never executed is indistinguishable from one that agreed.
    """
    if not os.path.isfile(path):
        return "{} does not exist -- the replay that writes it did not run".format(path)
    if newer_than is None:
        return None
    if not os.path.isfile(newer_than):
        return "{} does not exist, so {} cannot be shown to be current".format(
            newer_than, path
        )
    if os.path.getmtime(path) < os.path.getmtime(newer_than):
        return "{} is older than {} -- it is left over from an earlier build".format(
            path, newer_than
        )
    return None


def main(
    disabled_xml,
    enabled_xml,
    newer_than=None,
    known_divergences=None,
    allow_all_skipped=False,
):
    stale = [
        problem
        for problem in (
            check_fresh(disabled_xml, newer_than),
            check_fresh(enabled_xml, newer_than),
        )
        if problem
    ]
    if stale:
        sys.stderr.write("forwarding parity cannot be checked:\n")
        for problem in stale:
            sys.stderr.write("  {}\n".format(problem))
        return 1

    try:
        disabled_root, enabled_root = parse_report(disabled_xml), parse_report(
            enabled_xml
        )
        known = load_known_divergences(known_divergences) if known_divergences else []
    except UnreadableRun as exc:
        sys.stderr.write("forwarding parity cannot be checked:\n  {}\n".format(exc))
        return 1
    a, b = outcomes(disabled_root), outcomes(enabled_root)

    run_device = device(disabled_root)
    setup_problem = None
    if run_device != device(enabled_root):
        setup_problem = (
            "the replays name different devices (disabled: {}, enabled: {}), so they "
            "are not two runs of the same thing".format(
                run_device, device(enabled_root)
            )
        )
    elif run_device is None and known:
        setup_problem = (
            "neither report names the device it ran on (the {} property), so the "
            "entries in {} cannot be matched to it".format(
                DEVICE_PROPERTY, known_divergences
            )
        )
    if setup_problem:
        sys.stderr.write(
            "forwarding parity cannot be checked:\n  {}\n".format(setup_problem)
        )
        return 1
    # Entries for other devices tolerate nothing, so a divergence on an unlisted
    # device fails as a new one.
    known_here = [entry for entry in known if applies(entry, run_device)]

    problems = []
    tolerated = []
    diverged = set()

    for name in sorted(set(a) - set(b)):
        problems.append("only in disabled run: {}".format(name))
    for name in sorted(set(b) - set(a)):
        problems.append("only in enabled run: {}".format(name))
    shared = set(a) & set(b)
    for name in sorted(shared):
        # Sorted, because the two runs agreeing on which outcomes occurred is the
        # claim; the order gtest happened to emit them in is not.
        if sorted(a[name]) == sorted(b[name]):
            continue
        diverged.add(name)
        left, right = describe(a[name]), describe(b[name])
        listed = [entry for entry in known_here if entry.name == name]
        match = next(
            (
                entry
                for entry in listed
                if entry.disabled == left and entry.enabled == right
            ),
            None,
        )
        if match:
            tolerated.append(match)
            continue
        problem = "{}: disabled={} enabled={}".format(name, left, right)
        for entry in listed:
            problem += (
                " -- {} lists disabled={} enabled={} for it on {}; update or delete "
                "that line".format(
                    known_divergences, entry.disabled, entry.enabled, run_device
                )
            )
        problems.append(problem)

    # Fail lines whose test now agrees, so the list cannot only grow, unless the
    # line is optional. A listed test missing from the run is skipped: several
    # binaries share the list.
    agreed_optional = []
    for entry in known_here:
        if entry.name in shared and entry.name not in diverged:
            if entry.optional:
                agreed_optional.append(entry)
                continue
            problems.append(
                "{} no longer diverges on {} (both runs report {}) -- update or delete "
                "its line in {}".format(
                    entry.name, run_device, describe(a[entry.name]), known_divergences
                )
            )

    # Two runs that skipped everything agree perfectly and prove nothing, exactly
    # like two runs that reported nothing at all. Unsharded runs reject both here.
    # Sharded runs (--allow-all-skipped) still reject 0-reported runs, but when
    # every test assigned to this shard was skipped identically in both modes (e.g.
    # a shard holding only multi-GPU tests on a 1-GPU host), exit SKIP_RETURN_CODE
    # so CTest marks the shard skipped rather than failing the whole job.
    total_a, ran_a = counts(a)
    total_b, ran_b = counts(b)
    runtime_skipped_a = runtime_skipped_cases(disabled_root)
    runtime_skipped_b = runtime_skipped_cases(enabled_root)
    if runtime_skipped_a != runtime_skipped_b:
        for name in sorted(set(runtime_skipped_a) | set(runtime_skipped_b)):
            if runtime_skipped_a[name] != runtime_skipped_b[name] and a.get(
                name
            ) == b.get(name):
                problems.append(
                    f"{name}: runtime-skipped {runtime_skipped_a[name]}x in disabled "
                    f"vs {runtime_skipped_b[name]}x in enabled "
                    "(suppressed vs runtime-skipped mismatch)"
                )
    all_skipped_shard = (
        allow_all_skipped
        and not problems
        and bool(runtime_skipped_a)
        and runtime_skipped_a == runtime_skipped_b
        and not ran_a
        and not ran_b
    )
    if not ran_a and not ran_b and not all_skipped_shard:
        problems.append(
            "neither run executed a test ({} reported by the disabled run, {} by the "
            "enabled run, all skipped) -- agreement between two runs that did nothing "
            "is not evidence of parity".format(total_a, total_b)
        )

    if problems:
        sys.stderr.write("forwarding parity failed:\n")
        for p in problems:
            sys.stderr.write("  {}\n".format(p))
        return 1

    if all_skipped_shard:
        print(
            "forwarding parity skipped: all {} active tests assigned to this shard "
            "were skipped identically under both modes".format(
                sum(runtime_skipped_a.values())
            )
        )
        return SKIP_RETURN_CODE

    # Said out loud, because a tolerated divergence is a gap that is still open. A run
    # carrying one that printed the ordinary success line would read as two modes that
    # agreed, which is the thing the list exists to stop being said.
    if tolerated:
        print(
            "forwarding parity: {} known divergence{} tolerated, listed in {}".format(
                len(tolerated), "" if len(tolerated) == 1 else "s", known_divergences
            )
        )
        for entry in tolerated:
            print(
                "  ! {}{}".format(entry.name, " [optional]" if entry.optional else "")
            )
            print("      disabled={} enabled={}".format(entry.disabled, entry.enabled))
            print("      {}".format(entry.reason))
        print(
            "  The modes do not agree here. Nothing above is being checked for parity."
        )

    # Not a failure, but said out loud: a bare "OK" would not show that a listed
    # gap is simply not open on this build.
    if agreed_optional:
        print(
            "forwarding parity: {} optional known divergence{} did not occur on {}, "
            "listed in {}".format(
                len(agreed_optional),
                "" if len(agreed_optional) == 1 else "s",
                run_device,
                known_divergences,
            )
        )
        for entry in agreed_optional:
            print("  ~ {}".format(entry.name))
            print("      both modes report {}".format(describe(a[entry.name])))
            print(
                "      optional line: it diverges only on some builds, so agreement is "
                "not an error. When it does diverge: {}".format(entry.reason)
            )
        print(
            "  These tests agree under both modes here, so they are checked for parity "
            "on this build."
        )
    optional_note = (
        "; {} optional known divergence{} did not occur".format(
            len(agreed_optional), "" if len(agreed_optional) == 1 else "s"
        )
        if agreed_optional
        else ""
    )

    if tolerated:
        print(
            "forwarding parity OK apart from {} known divergence{}: {} tests compared "
            "under both modes ({} executed, {} skipped){}".format(
                len(tolerated),
                "" if len(tolerated) == 1 else "s",
                total_a,
                ran_a,
                total_a - ran_a,
                optional_note,
            )
        )
        return 0

    print(
        "forwarding parity OK: {} tests identical under both modes "
        "({} executed, {} skipped){}".format(
            total_a, ran_a, total_a - ran_a, optional_note
        )
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disabled_xml", help="JUnit XML from the =disabled replay")
    parser.add_argument("enabled_xml", help="JUnit XML from the =enabled replay")
    parser.add_argument(
        "--newer-than",
        metavar="PATH",
        help="path to the test binary; both XML files must be newer than it, so "
        "that output left over from an earlier build cannot be compared instead",
    )
    parser.add_argument(
        "--known-divergences",
        metavar="PATH",
        help="list of divergences that are known and accepted; without it every "
        "divergence fails the comparison",
    )
    parser.add_argument(
        "--allow-all-skipped",
        action="store_true",
        help="exit 77 (CTest SKIP_RETURN_CODE) instead of failing when both runs "
        "report >=1 tests and skip all of them identically (for sharded parity)",
    )
    args = parser.parse_args()
    sys.exit(
        main(
            args.disabled_xml,
            args.enabled_xml,
            args.newer_than,
            args.known_divergences,
            allow_all_skipped=args.allow_all_skipped,
        )
    )
