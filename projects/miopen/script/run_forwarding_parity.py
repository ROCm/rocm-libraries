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
from pathlib import Path

from miopen_wrapper_libs import (
    ON_WINDOWS,
    SKIP_RETURN_CODE,
    default_lib_dirs,
    loader_path_variable,
    parse_shard_env,
    resolve_pair,
)

SCRIPT_DIR = Path(__file__).resolve().parent


# Printed by the library when forwarding is enabled; the only outside sign of
# which mode a replay actually ran in.
ENABLED_BANNER = "[MIOpen] MIOPEN_HIPDNN_FORWARDING="


def count_matching_enabled_tests(list_output):
    """Count enabled tests in `gtest --gtest_list_tests` output."""
    count = 0
    suite_disabled = False
    in_suite = False
    for raw_line in list_output.splitlines():
        body = raw_line.split("#", 1)[0].rstrip()
        if not body.strip():
            continue
        if not raw_line[0].isspace():
            token = body.strip()
            if token.endswith(".") and " " not in token:
                suite_name = token[:-1]
                suite_disabled = (
                    suite_name.startswith("DISABLED_") or "/DISABLED_" in suite_name
                )
                in_suite = True
            else:
                in_suite = False
        elif in_suite:
            test_name = body.strip()
            if not suite_disabled and not test_name.startswith("DISABLED_"):
                count += 1
    return count


def probe_matching_test_count(gtest, gtest_filter, env):
    """Return the number of enabled tests matching `gtest_filter` across all shards."""
    probe_env = dict(env, GTEST_TOTAL_SHARDS="1", GTEST_SHARD_INDEX="0")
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
    return count_matching_enabled_tests(result.stdout)


def run(argv, what, env=None):
    print(f"+ {' '.join(str(a) for a in argv)}", flush=True)
    code = subprocess.run([str(a) for a in argv], env=env).returncode
    if code != 0:
        print(f"FAIL: {what} exited {code}", flush=True)
    return code == 0


def replay(argv, mode, env):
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
        "--filter", required=True, help="gtest filter selecting the shim surface"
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

    if total_shards > 1:
        print(
            f"forwarding parity shard {shard_index}/{total_shards} "
            f"(filter: {args.filter})",
            flush=True,
        )
        probe_env = dict(os.environ)
        probe_env[path_variable] = search_path
        total_matching = probe_matching_test_count(gtest, args.filter, probe_env)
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
            return SKIP_RETURN_CODE

    # Not the working directory: ctest runs the installed entry inside the install
    # tree, which may be read-only. Kept after a failure for inspection.
    temporary = not args.output_dir
    if temporary:
        output_dir = Path(tempfile.mkdtemp(prefix="miopen_forwarding_parity_"))
    else:
        output_dir = Path(args.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
    print(f"replay reports: {output_dir}", flush=True)

    shard_tag = f"_shard{shard_index}" if total_shards > 1 else ""
    reports = []
    for mode in ("disabled", "enabled"):
        report = output_dir / f"{gtest.name}{shard_tag}_forwarding_{mode}.xml"
        # A replay that dies before writing must not leave an old report behind.
        report.unlink(missing_ok=True)
        reports.append(report)
        # A find database per mode, so the enabled replay cannot reuse what the
        # disabled one found. The kernel cache is keyed by source and build options,
        # so sharing it only saves compile time.
        env = dict(
            os.environ,
            MIOPEN_HIPDNN_FORWARDING=mode,
            MIOPEN_USER_DB_PATH=str(output_dir / f"{mode}{shard_tag}_db"),
            MIOPEN_CUSTOM_CACHE_DIR=str(output_dir / "kernel_cache"),
            GTEST_TOTAL_SHARDS=str(total_shards),
            GTEST_SHARD_INDEX=str(shard_index),
        )
        env[path_variable] = search_path
        ok = replay(
            [
                gtest,
                f"--gtest_filter={args.filter}",
                f"--gtest_output=xml:{report}",
            ],
            mode,
            env,
        )
        if not ok:
            # Comparing a partial report would bury the failure that caused it.
            return 1

    # --newer-than rejects stale reports from an earlier build. sys.executable rather
    # than the shebang, so a lost exec bit fails cleanly.
    ok = run(
        [
            sys.executable,
            args.compare,
            *reports,
            "--newer-than",
            gtest,
            "--known-divergences",
            args.known_divergences,
        ],
        "forwarding parity comparison",
    )

    if ok and temporary:
        shutil.rmtree(output_dir)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
