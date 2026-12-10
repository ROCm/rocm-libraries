#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for run_on_first_shard.py.

Written against the standard library's unittest rather than pytest: this runs as
a ctest entry in a wrapper-enabled build, and nothing provisions pytest for a
machine that builds MIOpen.

    python3 -m unittest test_run_on_first_shard
"""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import run_on_first_shard

# Mirrors wrapper_reentry_macro's FAIL_REGULAR_EXPRESSION in test/gtest/CMakeLists.txt.
REENTRY_FAIL_REGEX = re.compile(r"\[  SKIPPED \]|Running 0 tests")


class RunOnFirstShardTest(unittest.TestCase):
    def run_helper(self, cmd, env):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = run_on_first_shard.main(["--", *cmd], env=env)
        return code, out.getvalue(), err.getvalue()

    def test_unset_shard_runs_command_and_pins_single_shard(self):
        with tempfile.TemporaryDirectory() as holder:
            record = Path(holder) / "recorded.json"
            probe = (
                "import json, os, sys; "
                "open(sys.argv[1], 'w').write(json.dumps({"
                "'total': os.environ.get('GTEST_TOTAL_SHARDS'), "
                "'index': os.environ.get('GTEST_SHARD_INDEX')}))"
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("GTEST_TOTAL_SHARDS", "GTEST_SHARD_INDEX")
            }
            code, _, err = self.run_helper(
                [sys.executable, "-c", probe, str(record)], env
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(
                json.loads(record.read_text(encoding="utf-8")),
                {"total": "1", "index": "0"},
            )

    def test_shard_zero_runs_command_with_pinned_single_shard(self):
        with tempfile.TemporaryDirectory() as holder:
            record = Path(holder) / "recorded.json"
            probe = (
                "import json, os, sys; "
                "open(sys.argv[1], 'w').write(json.dumps({"
                "'total': os.environ.get('GTEST_TOTAL_SHARDS'), "
                "'index': os.environ.get('GTEST_SHARD_INDEX')}))"
            )
            env = dict(os.environ, GTEST_TOTAL_SHARDS="4", GTEST_SHARD_INDEX="0")
            code, _, err = self.run_helper(
                [sys.executable, "-c", probe, str(record)], env
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(
                json.loads(record.read_text(encoding="utf-8")),
                {"total": "1", "index": "0"},
            )

    def test_non_zero_shards_exit_77_without_running_command(self):
        with tempfile.TemporaryDirectory() as holder:
            marker = Path(holder) / "ran"
            probe = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ran')"
            for idx in ("1", "2", "3"):
                env = dict(os.environ, GTEST_TOTAL_SHARDS="4", GTEST_SHARD_INDEX=idx)
                code, out, err = self.run_helper(
                    [sys.executable, "-c", probe, str(marker)], env
                )
                self.assertEqual(code, run_on_first_shard.SKIP_RETURN_CODE, out + err)
                self.assertFalse(marker.exists())
                self.assertIn(f"shard {idx}/4", out)
                self.assertIsNone(
                    REENTRY_FAIL_REGEX.search(out + err),
                    f"skip message must not match wrapper_reentry_macro FAIL_REGULAR_EXPRESSION: {out!r}",
                )

    def test_child_exit_codes_are_preserved(self):
        env = dict(os.environ, GTEST_TOTAL_SHARDS="4", GTEST_SHARD_INDEX="0")
        for expected in (0, 1, 77):
            code, _, _ = self.run_helper(
                [sys.executable, "-c", f"import sys; sys.exit({expected})"], env
            )
            self.assertEqual(code, expected)

    def test_invalid_shard_environment_fails_non_77(self):
        for bad_env in (
            {"GTEST_TOTAL_SHARDS": "abc", "GTEST_SHARD_INDEX": "0"},
            {"GTEST_TOTAL_SHARDS": "0", "GTEST_SHARD_INDEX": "0"},
            {"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "4"},
            {"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "-1"},
        ):
            code, _, err = self.run_helper([sys.executable, "-c", "pass"], bad_env)
            self.assertNotEqual(code, 0)
            self.assertNotEqual(code, run_on_first_shard.SKIP_RETURN_CODE)
            self.assertIn("FAIL:", err)

    def test_missing_command_fails(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = run_on_first_shard.main(["--"], env={})
        self.assertEqual(code, 2)
        self.assertIn("FAIL:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
