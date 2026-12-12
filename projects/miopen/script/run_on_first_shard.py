#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run a wrapper check on shard 0 only, skipping other shards cleanly.

When a CI job shards by gtest case (GTEST_TOTAL_SHARDS > 1) and runs every
CTest entry on every shard, non-sharded wrapper checks (ABI, bare link,
failure modes, re-entry macro) would otherwise repeat once per shard.

- On shard 0 (or when GTEST_SHARD_INDEX is unset): pins GTEST_TOTAL_SHARDS=1
  and GTEST_SHARD_INDEX=0 for the child process so GTest-based checks such as
  wrapper_reentry_macro execute their full filter, then returns the child's
  exit code.
- On shards > 0: prints a short note and exits 77 (matching CTest's
  SKIP_RETURN_CODE 77). The note deliberately avoids gtest's "[  SKIPPED ]"
  and "Running 0 tests" markers so wrapper_reentry_macro's
  FAIL_REGULAR_EXPRESSION only catches real gtest skips on shard 0.
"""

import os
import subprocess
import sys
from miopen_wrapper_libs import SKIP_RETURN_CODE, parse_shard_env


def main(argv=None, env=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        print(
            "FAIL: run_on_first_shard.py requires a command after '--'",
            file=sys.stderr,
            flush=True,
        )
        return 2

    current_env = os.environ if env is None else env
    try:
        shard_index, total_shards = parse_shard_env(current_env)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr, flush=True)
        return 2

    if shard_index != 0:
        print(
            f"[MIOpen] wrapper check deferred on shard {shard_index}/{total_shards} "
            "(covered by shard 0)",
            flush=True,
        )
        return SKIP_RETURN_CODE

    child_env = dict(current_env)
    child_env["GTEST_TOTAL_SHARDS"] = "1"
    child_env["GTEST_SHARD_INDEX"] = "0"
    return subprocess.run(args, env=child_env).returncode


if __name__ == "__main__":
    sys.exit(main())
