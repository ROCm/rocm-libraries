#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the parts of run_forwarding_parity.py that do not need a GPU.

Where it puts its replay reports: ctest runs the installed entry from inside the
install tree, which on a shipping prefix is root-owned and read-only to whoever runs
the tests, so writing the reports beside the working directory fails the whole
harness on a permission error that has nothing to do with parity.

How it drives the comparison: which library pair it resolves and names, and that it
holds the comparison to this run's binary. That last one is the harness's side of the
guard against two leftover reports comparing cleanly, and it is invisible from the
comparator's own tests.

The replays are stood in for by a script that writes a well-formed report and prints
the library's banner when forwarding is enabled, the comparison by one that records
how it was called.

Written against the standard library's unittest rather than pytest: this runs as a
ctest entry in a wrapper-enabled build, and nothing provisions pytest for a machine
that builds MIOpen.

    python3 -m unittest test_run_forwarding_parity
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import run_forwarding_parity

HARNESS = Path(__file__).resolve().parent / "run_forwarding_parity.py"

FAKE_GTEST_TEMPLATE = """#!/usr/bin/env python3
import json, os, pathlib, sys, time
if "--gtest_list_tests" in sys.argv:
    sys.stdout.write("GPU_HipdnnShimFake_FP32.\\n  Case0\\n  Case1\\n")
    sys.exit(0)
mode = os.environ.get("MIOPEN_HIPDNN_FORWARDING")
pathlib.Path(__file__).with_name("env_%s.json" % mode).write_text(json.dumps({{
    "MIOPEN_HIPDNN_FORWARDING": mode,
    "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
    "PATH": os.environ.get("PATH"),
    "MIOPEN_USER_DB_PATH": os.environ.get("MIOPEN_USER_DB_PATH"),
    "MIOPEN_CUSTOM_CACHE_DIR": os.environ.get("MIOPEN_CUSTOM_CACHE_DIR"),
    "GTEST_TOTAL_SHARDS": os.environ.get("GTEST_TOTAL_SHARDS"),
    "GTEST_SHARD_INDEX": os.environ.get("GTEST_SHARD_INDEX"),
}}))
if {announce}:
    sys.stderr.write(
        "[MIOpen] MIOPEN_HIPDNN_FORWARDING=%s: entry points in the forwarding set "
        "are redirected to hipDNN\\n" % mode
    )
    sys.stderr.flush()
{hold}
out = [a.split("xml:", 1)[1] for a in sys.argv if a.startswith("--gtest_output=")][0]
open(out, "w").write(
    '<?xml version="1.0"?><testsuites tests="1" failures="0" disabled="0" errors="0">'
    '<testsuite name="S" tests="1"><testcase name="T" classname="S"/></testsuite>'
    "</testsuites>"
)
"""

FAKE_GTEST = FAKE_GTEST_TEMPLATE.format(announce='mode == "enabled"', hold="")

# A test binary that clears the variable before the library reads it.
LOSES_THE_SETTING = FAKE_GTEST_TEMPLATE.format(announce="False", hold="")

ALWAYS_FORWARDS = FAKE_GTEST_TEMPLATE.format(announce="True", hold="")

# Prints the banner, then stays running until the test creates a "release" file
# beside it, so the test can see whether the banner got out before the replay ended.
HANGS_AFTER_THE_BANNER = FAKE_GTEST_TEMPLATE.format(
    announce='mode == "enabled"',
    hold="""release = pathlib.Path(__file__).with_name("release")
while mode == "enabled" and not release.exists():
    time.sleep(0.05)""",
)

# Passes, and leaves behind what it was called with, so the harness's own wiring can
# be checked rather than assumed.
RECORDS_ARGV = """#!/usr/bin/env python3
import pathlib, sys
pathlib.Path(__file__).with_suffix(".argv").write_text("\\n".join(sys.argv[1:]))
"""

FAILS = """#!/usr/bin/env python3
import sys
sys.exit(1)
"""


# Checked before anything here touches os.geteuid(), which off POSIX would fail at
# import rather than skip. The stand-in test binaries are scripts started through
# their shebang line, which Windows cannot do; test_miopen_wrapper_libs covers the
# Windows library layout.
@unittest.skipUnless(os.name == "posix", "the stand-in binaries need a shebang")
class ParityRunnerTest(unittest.TestCase):
    def setUp(self):
        """A stand-in install tree: the libraries the harness resolves, plus its helpers."""
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tree = Path(holder.name)

        lib = self.tree / "lib"
        lib.mkdir()
        (lib / "libMIOpen.so.1.0").touch()
        (lib / "libMIOpen_private.so.1.0").touch()
        for name, body in (
            ("fake_gtest.py", FAKE_GTEST),
            ("loses_the_setting.py", LOSES_THE_SETTING),
            ("always_forwards.py", ALWAYS_FORWARDS),
            ("hangs_after_the_banner.py", HANGS_AFTER_THE_BANNER),
            ("fake_compare.py", RECORDS_ARGV),
            ("fails.py", FAILS),
        ):
            path = self.tree / name
            path.write_text(body)
            path.chmod(0o755)

        # Where the harness's default report directory lands, so a test can see
        # whether it was cleaned up.
        self.tmp = self.tree / "tmp"
        self.tmp.mkdir()

    def run_harness(self, cwd, *extra, gtest="fake_gtest.py", env=None):
        return subprocess.run(
            [
                sys.executable,
                str(HARNESS),
                "--gtest",
                str(self.tree / gtest),
                "--filter",
                "*",
                "--lib-dir",
                str(self.tree / "lib"),
                "--compare",
                str(self.tree / "fake_compare.py"),
                *extra,
            ],
            cwd=str(cwd),
            env=dict(os.environ, TMPDIR=str(self.tmp), **(env or {})),
            capture_output=True,
            text=True,
        )

    def test_each_replay_gets_its_mode_and_the_libraries_under_test(self):
        result = self.run_harness(self.tree, env={"LD_LIBRARY_PATH": "/already/set"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for mode in ("disabled", "enabled"):
            recorded = json.loads((self.tree / f"env_{mode}.json").read_text())
            self.assertEqual(recorded["MIOPEN_HIPDNN_FORWARDING"], mode)
            first, *rest = recorded["LD_LIBRARY_PATH"].split(os.pathsep)
            self.assertEqual(Path(first).resolve(), (self.tree / "lib").resolve())
            self.assertEqual(rest, ["/already/set"])

    def test_each_replay_gets_its_own_database_but_shares_the_kernel_cache(self):
        """A shared find database would let the enabled replay reuse the disabled one's
        find results."""
        shared = {
            "MIOPEN_USER_DB_PATH": "/shared",
            "MIOPEN_CUSTOM_CACHE_DIR": "/shared",
        }
        result = self.run_harness(self.tree, env=shared)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        recorded = [
            json.loads((self.tree / f"env_{mode}.json").read_text())
            for mode in ("disabled", "enabled")
        ]
        databases = [r["MIOPEN_USER_DB_PATH"] for r in recorded]
        self.assertNotIn("/shared", databases)
        self.assertEqual(len(set(databases)), 2)
        kernel_caches = [r["MIOPEN_CUSTOM_CACHE_DIR"] for r in recorded]
        self.assertNotIn("/shared", kernel_caches)
        self.assertNotIn(None, kernel_caches)
        self.assertEqual(len(set(kernel_caches)), 1)
        self.assertNotIn(kernel_caches[0], databases)

    def test_nothing_is_written_into_the_working_directory(self):
        workdir = self.tree / "bin" / "MIOpen"
        workdir.mkdir(parents=True)
        result = self.run_harness(workdir)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(list(workdir.iterdir()), [])

    @unittest.skipIf(
        os.name == "posix" and os.geteuid() == 0,
        "root writes through the mode bits, so the read-only case cannot be created",
    )
    def test_a_read_only_working_directory_still_passes(self):
        """The shipping case: an artifact the runner may not write to."""
        workdir = self.tree / "bin" / "MIOpen"
        workdir.mkdir(parents=True)
        workdir.chmod(0o555)
        try:
            result = self.run_harness(workdir)
        finally:
            workdir.chmod(0o755)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_reports_land_where_output_dir_names(self):
        """The build tree passes one explicitly and keeps its reports."""
        out = self.tree / "test_results"
        result = self.run_harness(self.tree, "--output-dir", str(out))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            sorted(p.name for p in out.iterdir()),
            [
                "fake_gtest.py_forwarding_disabled.xml",
                "fake_gtest.py_forwarding_enabled.xml",
            ],
        )

    def test_the_report_directory_is_reported(self):
        """A failing replay is only diagnosable if its reports can be found."""
        result = self.run_harness(self.tree)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("replay reports:", result.stdout)

    def test_the_temporary_report_directory_is_removed_after_a_pass(self):
        result = self.run_harness(self.tree)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_the_temporary_report_directory_is_kept_after_a_failure(self):
        result = self.run_harness(self.tree, "--compare", str(self.tree / "fails.py"))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        [kept] = self.tmp.iterdir()
        self.assertIn(f"replay reports: {kept}", result.stdout)
        self.assertEqual(
            sorted(p.name for p in kept.iterdir()),
            [
                "fake_gtest.py_forwarding_disabled.xml",
                "fake_gtest.py_forwarding_enabled.xml",
            ],
        )

    def test_the_comparison_is_held_to_this_run_s_binary(self):
        """--newer-than is what stops a leftover pair of reports comparing cleanly."""
        result = self.run_harness(self.tree)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        argv = (self.tree / "fake_compare.argv").read_text().splitlines()
        self.assertIn("--newer-than", argv)
        self.assertEqual(
            argv[argv.index("--newer-than") + 1], str(self.tree / "fake_gtest.py")
        )

    def test_a_missing_test_binary_fails_before_any_replay(self):
        """Windows starts "miopen_gtest" when only miopen_gtest.exe exists, so the
        replays would pass and the comparison, needing the exact file, would fail
        only once both had run."""
        result = self.run_harness(self.tree, gtest="no_such_gtest")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            f"FAIL: test binary {self.tree / 'no_such_gtest'} does not exist",
            result.stdout,
        )
        self.assertFalse((self.tree / "env_disabled.json").exists())

    def test_a_replay_that_exits_non_zero_fails(self):
        result = self.run_harness(self.tree, gtest="fails.py")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL: forwarding=disabled replay exited 1", result.stdout)
        self.assertFalse((self.tree / "fake_compare.argv").exists())

    def test_an_enabled_replay_that_never_forwarded_fails(self):
        result = self.run_harness(self.tree, gtest="loses_the_setting.py")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("forwarding=enabled replay never printed", result.stdout)
        self.assertFalse((self.tree / "fake_compare.argv").exists())

    def test_a_disabled_replay_that_forwarded_fails(self):
        result = self.run_harness(self.tree, gtest="always_forwards.py")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("forwarding=disabled replay printed", result.stdout)
        self.assertFalse((self.tree / "fake_compare.argv").exists())

    def test_the_replay_s_stderr_is_passed_through(self):
        result = self.run_harness(self.tree)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("MIOPEN_HIPDNN_FORWARDING=enabled:", result.stderr)

    def test_the_replay_s_stderr_is_passed_through_while_it_runs(self):
        """A replay killed by ctest's timeout must still have left its output behind."""
        release = self.tree / "release"
        # Frees the replay if the banner never arrives, so a regression fails
        # instead of hanging the suite.
        fallback = threading.Timer(30, release.touch)
        fallback.start()
        self.addCleanup(fallback.cancel)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(HARNESS),
                "--gtest",
                str(self.tree / "hangs_after_the_banner.py"),
                "--filter",
                "*",
                "--lib-dir",
                str(self.tree / "lib"),
                "--compare",
                str(self.tree / "fake_compare.py"),
            ],
            cwd=str(self.tree),
            env=dict(os.environ, TMPDIR=str(self.tmp)),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        with proc:
            for line in proc.stderr:
                if "MIOPEN_HIPDNN_FORWARDING=enabled:" in line:
                    break
            released_early = not release.exists()
            release.touch()
            proc.stderr.read()
        self.assertTrue(
            released_early, "the banner only arrived after the replay was freed"
        )
        self.assertEqual(proc.returncode, 0)

    def test_helpers_run_without_their_exec_bit(self):
        """They are launched through this interpreter, not their shebang lines."""
        (self.tree / "fake_compare.py").chmod(0o644)
        result = self.run_harness(self.tree)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_a_library_problem_fails_the_run(self):
        """Which files count is tested in test_miopen_wrapper_libs; this checks the
        harness stops on what it reports, using the default lib* search.

        Copied into bin/miopen_wrapper_tests/ so that search, two levels up, lands in
        this tree. miopen_wrapper_libs.py comes too: the harness imports it, and only
        its own directory is on sys.path.
        """
        (self.tree / "lib" / "libMIOpen_private.so.1.0").unlink()
        bindir = self.tree / "bin" / "miopen_wrapper_tests"
        bindir.mkdir(parents=True)
        harness = bindir / HARNESS.name
        shutil.copy(HARNESS, harness)
        shutil.copy(HARNESS.parent / "miopen_wrapper_libs.py", bindir)

        result = subprocess.run(
            [
                sys.executable,
                str(harness),
                "--gtest",
                str(self.tree / "fake_gtest.py"),
                "--filter",
                "*",
                "--compare",
                str(self.tree / "fake_compare.py"),
            ],
            cwd=str(self.tree),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            f"no libMIOpen_private.so.* found under {self.tree / 'lib'}", result.stdout
        )
        self.assertFalse((self.tree / "env_disabled.json").exists())

    def test_the_libraries_under_test_are_named(self):
        """A co-versioning failure downstream has to be tied back to concrete files."""
        result = self.run_harness(self.tree)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(self.tree / "lib" / "libMIOpen.so.1.0"), result.stdout)
        self.assertIn(
            str(self.tree / "lib" / "libMIOpen_private.so.1.0"), result.stdout
        )

    def test_sharded_run_passes_shard_env_and_skips_empty_shard(self):
        result = self.run_harness(
            self.tree,
            env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for mode in ("disabled", "enabled"):
            recorded = json.loads((self.tree / f"env_{mode}.json").read_text())
            self.assertEqual(recorded["GTEST_TOTAL_SHARDS"], "4")
            self.assertEqual(recorded["GTEST_SHARD_INDEX"], "1")
        # FAKE_GTEST lists 2 tests, so shard 2 of 4 has no assigned tests.
        empty = self.run_harness(
            self.tree,
            env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "2"},
        )
        self.assertEqual(
            empty.returncode,
            run_forwarding_parity.SKIP_RETURN_CODE,
            empty.stdout + empty.stderr,
        )
        self.assertIn("0 of 2 matching tests assigned to this shard", empty.stdout)


# Drives the Windows layout in-process by naming the platform, so it is covered on Linux.
# The stand-in binary is a shebang script, hence the same skip as above.
@unittest.skipUnless(os.name == "posix", "the stand-in binaries need a shebang")
class WindowsLayoutTest(unittest.TestCase):
    def setUp(self):
        """A stand-in Windows install: DLLs and the scripts' folder both under bin/."""
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tree = Path(holder.name)

        self.bin = self.tree / "bin"
        self.scripts = self.bin / "miopen_wrapper_tests"
        self.scripts.mkdir(parents=True)
        (self.bin / "MIOpen.dll").touch()
        (self.bin / "MIOpen_private.dll").touch()
        for name, body in (
            ("miopen_gtest.exe", FAKE_GTEST),
            ("fake_compare.py", RECORDS_ARGV),
        ):
            path = self.bin / name
            path.write_text(body)
            path.chmod(0o755)

    def run_main(self, *extra):
        argv = [
            "--gtest",
            str(self.bin / "miopen_gtest.exe"),
            "--filter",
            "*",
            "--compare",
            str(self.bin / "fake_compare.py"),
            "--output-dir",
            str(self.tree / "reports"),
            *extra,
        ]
        output = io.StringIO()
        with mock.patch.object(
            run_forwarding_parity, "SCRIPT_DIR", self.scripts
        ), contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = run_forwarding_parity.main(argv, windows=True)
        return code, output.getvalue()

    def test_the_dlls_are_found_beside_the_programs_and_put_on_path(self):
        code, output = self.run_main()
        self.assertEqual(code, 0, output)
        self.assertIn(str(self.bin / "MIOpen.dll"), output)
        self.assertIn(str(self.bin / "MIOpen_private.dll"), output)
        for mode in ("disabled", "enabled"):
            recorded = json.loads((self.bin / f"env_{mode}.json").read_text())
            first, *rest = recorded["PATH"].split(os.pathsep)
            self.assertEqual(Path(first), self.bin)
            self.assertEqual(os.pathsep.join(rest), os.environ["PATH"])
            self.assertEqual(
                recorded["LD_LIBRARY_PATH"], os.environ.get("LD_LIBRARY_PATH")
            )


class ShardHandlingTest(unittest.TestCase):
    """Cross-platform unit tests for gtest sharding in run_forwarding_parity.py."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tree = Path(holder.name)
        self.lib = self.tree / "lib"
        self.lib.mkdir()
        (self.lib / "libMIOpen.so.1.0").touch()
        (self.lib / "libMIOpen_private.so.1.0").touch()
        self.gtest = self.tree / "miopen_gtest"
        self.gtest.touch()
        self.compare = self.tree / "compare.py"
        self.compare.touch()

    def test_count_matching_enabled_tests_skips_disabled_and_comments(self):
        listing = (
            "Running main() from gtest_main.cc\n"
            "Quick/GPU_HipdnnShimConvTranslation_FP32.\n"
            "  MatchesCpuReference/Ncdhw  # GetParam() = Ncdhw\n"
            "  DISABLED_SkippedCase\n"
            "DISABLED_GPU_HipdnnShimSuite_FP32.\n"
            "  NeverCounted\n"
            "Quick/DISABLED_GPU_HipdnnShimParam_FP32.\n"
            "  NeverCountedEither\n"
            "GPU_HipdnnShimConvFwdApi_FP32.\n"
            "  FindAndForwardMatchCpuReference\n"
        )
        self.assertEqual(run_forwarding_parity.count_matching_enabled_tests(listing), 2)

    def _run_main_with_env(self, env_updates, list_stdout, list_rc=0):
        argv = [
            "--gtest",
            str(self.gtest),
            "--filter",
            "*HipdnnShim*",
            "--lib-dir",
            str(self.lib),
            "--compare",
            str(self.compare),
            "--output-dir",
            str(self.tree / "out"),
        ]
        replay_calls = []
        compare_calls = []

        def fake_replay(cmd, mode, env):
            replay_calls.append((cmd, mode, dict(env)))
            return True

        def fake_run(cmd, what, env=None):
            compare_calls.append((cmd, what))
            return True

        list_result = mock.Mock(returncode=list_rc, stdout=list_stdout, stderr="")
        output = io.StringIO()
        with mock.patch.dict(os.environ, env_updates, clear=False), mock.patch.object(
            run_forwarding_parity.subprocess, "run", return_value=list_result
        ) as probe_run, mock.patch.object(
            run_forwarding_parity, "replay", side_effect=fake_replay
        ), mock.patch.object(
            run_forwarding_parity, "run", side_effect=fake_run
        ), contextlib.redirect_stdout(
            output
        ):
            code = run_forwarding_parity.main(argv, windows=False)
        return code, output.getvalue(), probe_run, replay_calls, compare_calls

    def test_sharded_run_forwards_shard_env_and_isolates_report_names(self):
        listing = "GPU_HipdnnShim_FP32.\n" + "".join(f"  Case{i}\n" for i in range(6))
        code, out, probe_run, replays, compares = self._run_main_with_env(
            {"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "2"}, listing
        )
        self.assertEqual(code, 0, out)
        self.assertEqual(probe_run.call_count, 1)
        self.assertEqual(probe_run.call_args.kwargs["env"]["GTEST_TOTAL_SHARDS"], "1")
        self.assertEqual(probe_run.call_args.kwargs["env"]["GTEST_SHARD_INDEX"], "0")
        self.assertEqual(len(replays), 2)
        for cmd, mode, env in replays:
            self.assertEqual(env["GTEST_TOTAL_SHARDS"], "4")
            self.assertEqual(env["GTEST_SHARD_INDEX"], "2")
            self.assertTrue(env["MIOPEN_USER_DB_PATH"].endswith(f"{mode}_shard2_db"))
            self.assertTrue(
                any(
                    str(a).endswith(f"miopen_gtest_shard2_forwarding_{mode}.xml")
                    for a in cmd
                )
            )
        self.assertEqual(len(compares), 1)

    def test_empty_shard_with_matching_tests_exits_77_without_replaying(self):
        listing = "GPU_HipdnnShim_FP32.\n  Case0\n  Case1\n"
        code, out, _, replays, compares = self._run_main_with_env(
            {"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "3"}, listing
        )
        self.assertEqual(code, run_forwarding_parity.SKIP_RETURN_CODE, out)
        self.assertEqual(replays, [])
        self.assertEqual(compares, [])
        self.assertIn("0 of 2 matching tests assigned to this shard", out)

    def test_zero_matching_tests_across_all_shards_fails_not_skips(self):
        code, out, _, replays, compares = self._run_main_with_env(
            {"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "0"}, ""
        )
        self.assertEqual(code, 1, out)
        self.assertEqual(replays, [])
        self.assertEqual(compares, [])
        self.assertIn("matched 0 enabled tests", out)

    def test_invalid_shard_env_fails_before_replaying(self):
        code, out, probe_run, replays, compares = self._run_main_with_env(
            {"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "9"}, ""
        )
        self.assertEqual(code, 1, out)
        self.assertEqual(probe_run.call_count, 0)
        self.assertEqual(replays, [])
        self.assertEqual(compares, [])
        self.assertIn("out-of-range gtest shard environment", out)

    def test_probe_listing_failure_exits_1_not_77(self):
        code, out, probe_run, replays, compares = self._run_main_with_env(
            {"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "0"}, "", list_rc=1
        )
        self.assertEqual(code, 1, out)
        self.assertEqual(probe_run.call_count, 1)
        self.assertEqual(replays, [])
        self.assertEqual(compares, [])
        self.assertIn("listing tests for filter", out)


if __name__ == "__main__":
    unittest.main()
