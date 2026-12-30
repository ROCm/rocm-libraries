#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run the hipDNN forwarding parity harness.

Replays the shim surface with forwarding disabled and then enabled, and compares
the two runs test for test. See test/gtest/README.md for how it is registered.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from miopen_wrapper_libs import (
    ON_WINDOWS,
    SKIP_RETURN_CODE,
    default_lib_dirs,
    loader_path_variable,
    parse_gtest_list,
    parse_shard_env,
    resolve_pair,
)

SCRIPT_DIR = Path(__file__).resolve().parent


# Printed by the library when forwarding is enabled; the only outside sign of
# which mode a replay actually ran in.
ENABLED_BANNER = "[MIOpen] MIOPEN_HIPDNN_FORWARDING="

# Caller gtest variables that would alter disabled-test execution or write probe
# side effects to a caller-owned status path.
STRIPPED_GTEST_ENV = (
    "GTEST_ALSO_RUN_DISABLED_TESTS",
    "GTEST_SHARD_STATUS_FILE",
)


def report_test_counts(report_path):
    """Return (active_count, ran_count) for a gtest JUnit XML, or None if unreadable.

    `active_count` excludes disabled/suppressed cases (`status="notrun"` or
    `result="suppressed"`) so a shard whose XML only contains disabled cases still
    counts as 0 active tests and triggers the lazy `--gtest_list_tests` probe.
    `ran_count` counts active cases that were not runtime-skipped.
    """
    try:
        root = ET.parse(report_path).getroot()
    except (OSError, ET.ParseError):
        return None
    active = 0
    ran = 0
    for case in root.iter("testcase"):
        if case.get("status") == "notrun" or case.get("result") == "suppressed":
            continue
        active += 1
        if case.get("result") != "skipped" and case.find("skipped") is None:
            ran += 1
    return active, ran


def probe_matching_test_count(gtest, gtest_filter, env):
    """Return the number of enabled tests matching `gtest_filter` across all shards."""
    probe_env = dict(env, GTEST_TOTAL_SHARDS="1", GTEST_SHARD_INDEX="0")
    # Unset GTEST_OUTPUT and stripped gtest vars so `--gtest_list_tests` cannot
    # overwrite a caller's XML report or touch a caller's shard status file.
    probe_env.pop("GTEST_OUTPUT", None)
    for var in STRIPPED_GTEST_ENV:
        probe_env.pop(var, None)
    argv = [str(gtest), f"--gtest_filter={gtest_filter}", "--gtest_list_tests"]
    result = subprocess.run(
        argv,
        env=probe_env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if result.returncode != 0:
        if result.stdout:
            sys.stdout.write(result.stdout)
            sys.stdout.flush()
        if result.stderr:
            sys.stderr.write(result.stderr)
            sys.stderr.flush()
        print(
            f"FAIL: listing tests for filter '{gtest_filter}' exited {result.returncode}",
            flush=True,
        )
        return None
    return len(parse_gtest_list(result.stdout))


def run_code(argv, what, env=None, ok_codes=(0,)):
    print(f"+ {' '.join(str(a) for a in argv)}", flush=True)
    code = subprocess.run([str(a) for a in argv], env=env).returncode
    if code not in ok_codes:
        print(f"FAIL: {what} exited {code}", flush=True)
    return code


def replay(argv, mode, env, report=None, allow_unannounced_all_skipped=False):
    what = f"forwarding={mode} replay"
    print(f"+ {' '.join(str(a) for a in argv)}", flush=True)
    # Passed through line by line rather than after exit: if ctest's timeout kills
    # a hung replay, whatever it printed up to then is the only clue to why.
    announced = False
    with subprocess.Popen(
        [str(a) for a in argv],
        env=env,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    ) as proc:
        for line in proc.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()
            announced = announced or ENABLED_BANNER in line
    if proc.returncode != 0:
        print(f"FAIL: {what} exited {proc.returncode}", flush=True)
        return False

    if mode == "enabled" and not announced:
        # On a sharded run whose shard only holds tests that skip before calling the
        # wrapper (e.g. multi-GPU tests on a 1-GPU host), no wrapper entry point runs
        # so the banner is never emitted. Let the comparator decide: it exits 77 only
        # when both replays report the exact same skips, and fails on any divergence.
        counts = report_test_counts(report) if report is not None else None
        all_skipped_shard = (
            allow_unannounced_all_skipped
            and counts is not None
            and counts[0] > 0
            and counts[1] == 0
        )
        if not all_skipped_shard:
            print(
                f"FAIL: {what} never printed '{ENABLED_BANNER}...', so it ran with "
                "forwarding disabled.",
                flush=True,
            )
            return False
    if mode == "disabled" and announced:
        print(
            f"FAIL: {what} printed '{ENABLED_BANNER}...', so it ran with "
            "forwarding enabled.",
            flush=True,
        )
        return False
    return True


def main(argv=None, windows=ON_WINDOWS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtest", required=True, help="the test binary to replay")
    parser.add_argument(
        "--filter",
        "--gtest_filter",
        dest="filter",
        required=True,
        help="gtest filter selecting the shim surface",
    )
    parser.add_argument(
        "--output-dir",
        help="where the two replay XMLs are written; defaults to a temporary directory",
    )
    parser.add_argument(
        "--lib-dir",
        help="directory holding the MIOpen libraries; defaults to the install "
        "prefix's lib*/ on Linux and bin/ on Windows, found from this script's "
        "location",
    )
    parser.add_argument("--compare", default=SCRIPT_DIR / "compare_forwarding_runs.py")
    parser.add_argument(
        "--known-divergences", default=SCRIPT_DIR / "known_forwarding_divergences.txt"
    )
    args = parser.parse_args(argv)

    try:
        shard_index, total_shards = parse_shard_env(os.environ)
    except ValueError as exc:
        print(f"FAIL: {exc}", flush=True)
        return 1

    gtest = Path(args.gtest).resolve()
    # Windows starts "miopen_gtest" when only miopen_gtest.exe exists, so both
    # replays would pass and only the later comparison (which needs the exact file
    # for --newer-than) would fail.
    if not gtest.is_file():
        print(f"FAIL: test binary {gtest} does not exist", flush=True)
        return 1

    lib_dirs = (
        [Path(args.lib_dir)] if args.lib_dir else default_lib_dirs(SCRIPT_DIR, windows)
    )
    wrapper_lib, private_lib, problems = resolve_pair(lib_dirs, windows)
    if problems:
        # Both are built whenever this entry is registered, so a missing one is a
        # packaging regression, not something to skip.
        for problem in problems:
            print(f"FAIL: {problem}", flush=True)
        return 1
    print(f"libraries under test: {wrapper_lib}, {private_lib}", flush=True)

    # An installed test binary's RUNPATH names the ROCm library directory, so an
    # install to any other prefix would otherwise load some other MIOpen. Windows
    # has no RUNPATH; it looks beside the program first and then on PATH.
    path_variable = loader_path_variable(windows)
    search_path = os.pathsep.join(
        p for p in (str(private_lib.parent), os.environ.get(path_variable)) if p
    )

    shard_tag = f"_shard{shard_index}" if total_shards > 1 else ""

    # Not the working directory: ctest runs the installed entry inside the install
    # tree, which may be read-only. When --output-dir is given (e.g. a build tree's
    # test_results), each invocation gets its own subdirectory for XML reports and
    # per-mode find DBs so concurrent runs cannot overwrite each other, while still
    # sharing the fallback kernel_cache under output_dir. Kept after a failure.
    temporary = not args.output_dir
    if temporary:
        output_dir = Path(tempfile.mkdtemp(prefix="miopen_forwarding_parity_"))
        run_dir = output_dir
    else:
        output_dir = Path(args.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(
            tempfile.mkdtemp(prefix=f"{gtest.name}{shard_tag}_", dir=output_dir)
        )
    print(f"replay reports: {run_dir}", flush=True)

    if total_shards > 1:
        print(
            f"forwarding parity shard {shard_index}/{total_shards} "
            f"(filter: {args.filter})",
            flush=True,
        )

    # Preserve an inherited MIOPEN_CUSTOM_CACHE_DIR so a host/CI warmed kernel cache
    # stays warm across parity runs; otherwise share a cache under output_dir across
    # both modes and invocations. Always isolate MIOPEN_USER_DB_PATH per invocation
    # and mode so concurrent runs and the enabled replay stay isolated.
    existing_cache = os.environ.get("MIOPEN_CUSTOM_CACHE_DIR", "").strip()
    kernel_cache_dir = (
        existing_cache if existing_cache else str(output_dir / "kernel_cache")
    )

    reports = []
    for mode in ("disabled", "enabled"):
        report = run_dir / f"{gtest.name}{shard_tag}_forwarding_{mode}.xml"
        # A replay that dies before writing must not leave an old report behind.
        report.unlink(missing_ok=True)
        reports.append(report)
        env = dict(
            os.environ,
            MIOPEN_HIPDNN_FORWARDING=mode,
            MIOPEN_USER_DB_PATH=str(run_dir / f"{mode}{shard_tag}_db"),
            MIOPEN_CUSTOM_CACHE_DIR=kernel_cache_dir,
            GTEST_TOTAL_SHARDS=str(total_shards),
            GTEST_SHARD_INDEX=str(shard_index),
        )
        for var in STRIPPED_GTEST_ENV:
            env.pop(var, None)
        env[path_variable] = search_path
        ok = replay(
            [
                gtest,
                f"--gtest_filter={args.filter}",
                f"--gtest_output=xml:{report}",
            ],
            mode,
            env,
            report=report,
            allow_unannounced_all_skipped=(total_shards > 1),
        )
        if not ok:
            # Comparing a partial report would bury the failure that caused it.
            return 1

        # Lazy --gtest_list_tests probe: avoid launching the binary a third time on
        # normal shards. Only when a sharded disabled replay had 0 active (non-suppressed)
        # tests do we probe unsharded to distinguish an excess shard (skip 77) from a
        # broken filter (fail).
        disabled_counts = (
            report_test_counts(report)
            if mode == "disabled" and total_shards > 1
            else None
        )
        if disabled_counts is not None and disabled_counts[0] == 0:
            total_matching = probe_matching_test_count(gtest, args.filter, env)
            if total_matching is None:
                return 1
            if total_matching == 0:
                print(
                    f"FAIL: filter '{args.filter}' matched 0 enabled tests across "
                    f"all {total_shards} shards",
                    flush=True,
                )
                return 1
            if shard_index >= total_matching:
                print(
                    f"forwarding parity shard {shard_index}/{total_shards}: 0 of "
                    f"{total_matching} matching tests assigned to this shard "
                    f"(covered by shards 0..{total_matching - 1})",
                    flush=True,
                )
                if temporary:
                    shutil.rmtree(output_dir)
                return SKIP_RETURN_CODE
            print(
                f"FAIL: filter '{args.filter}' matched {total_matching} tests "
                f"unsharded, yet shard {shard_index}/{total_shards} reported 0 tests",
                flush=True,
            )
            return 1

    # --newer-than rejects stale reports from an earlier build. sys.executable rather
    # than the shebang, so a lost exec bit fails cleanly.
    compare_argv = [
        sys.executable,
        args.compare,
        *reports,
        "--newer-than",
        gtest,
        "--known-divergences",
        args.known_divergences,
    ]
    ok_codes = (0,)
    if total_shards > 1:
        compare_argv.append("--allow-all-skipped")
        ok_codes = (0, SKIP_RETURN_CODE)
    code = run_code(
        compare_argv,
        "forwarding parity comparison",
        ok_codes=ok_codes,
    )

    if code in ok_codes:
        if temporary:
            shutil.rmtree(output_dir)
        return code
    return 1


if __name__ == "__main__":
    sys.exit(main())
