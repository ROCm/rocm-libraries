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
mode = os.environ.get("MIOPEN_HIPDNN_FORWARDING")
pathlib.Path(__file__).with_name("env_%s.json" % mode).write_text(json.dumps({{
    "MIOPEN_HIPDNN_FORWARDING": mode,
    "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
    "PATH": os.environ.get("PATH"),
    "MIOPEN_USER_DB_PATH": os.environ.get("MIOPEN_USER_DB_PATH"),
    "MIOPEN_CUSTOM_CACHE_DIR": os.environ.get("MIOPEN_CUSTOM_CACHE_DIR"),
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
        find results; an inherited MIOPEN_CUSTOM_CACHE_DIR is preserved so warmed caches
        stay warm across runs."""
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
        self.assertEqual(kernel_caches, ["/shared", "/shared"])

    def test_unset_kernel_cache_falls_back_to_shared_output_cache(self):
        """Without MIOPEN_CUSTOM_CACHE_DIR, both replays share a cache under output_dir."""
        result = self.run_harness(
            self.tree,
            env={"MIOPEN_USER_DB_PATH": "/shared", "MIOPEN_CUSTOM_CACHE_DIR": ""},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        recorded = [
            json.loads((self.tree / f"env_{mode}.json").read_text())
            for mode in ("disabled", "enabled")
        ]
        databases = [r["MIOPEN_USER_DB_PATH"] for r in recorded]
        self.assertNotIn("/shared", databases)
        self.assertEqual(len(set(databases)), 2)
        kernel_caches = [r["MIOPEN_CUSTOM_CACHE_DIR"] for r in recorded]
        self.assertNotIn("", kernel_caches)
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
        """The build tree passes one explicitly and keeps per-invocation reports."""
        out = self.tree / "test_results"
        result = self.run_harness(self.tree, "--output-dir", str(out))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run_dirs = [p for p in out.iterdir() if p.is_dir()]
        self.assertEqual(len(run_dirs), 1)
        self.assertIn(f"replay reports: {run_dirs[0]}", result.stdout)
        self.assertEqual(
            sorted(p.name for p in run_dirs[0].iterdir()),
            [
                "fake_gtest.py_forwarding_disabled.xml",
                "fake_gtest.py_forwarding_enabled.xml",
            ],
        )

    def test_concurrent_invocations_sharing_output_dir_isolate_reports_and_dbs(self):
        """Two concurrent parity runs targeting the same --output-dir must not
        overwrite each other's reports or find DBs while sharing kernel_cache."""
        out = self.tree / "shared_results"
        release = self.tree / "release"
        fallback = threading.Timer(30, release.touch)
        fallback.start()
        self.addCleanup(fallback.cancel)

        base_env = {
            k: v for k, v in os.environ.items() if k != "MIOPEN_CUSTOM_CACHE_DIR"
        }
        base_env["TMPDIR"] = str(self.tmp)

        first = subprocess.Popen(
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
                "--output-dir",
                str(out),
            ],
            cwd=str(self.tree),
            env=base_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        with first:
            for line in first.stderr:
                if "MIOPEN_HIPDNN_FORWARDING=enabled:" in line:
                    break
            # Run a second invocation to completion while the first is still active.
            second = self.run_harness(
                self.tree,
                "--output-dir",
                str(out),
                env={"MIOPEN_CUSTOM_CACHE_DIR": ""},
            )
            release.touch()
            first_stdout, first_stderr = first.communicate(timeout=30)
        self.assertEqual(first.returncode, 0, first_stdout + first_stderr)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        run_dirs = sorted(p for p in out.iterdir() if p.is_dir())
        self.assertEqual(len(run_dirs), 2)
        for run_dir in run_dirs:
            xmls = sorted(p.name for p in run_dir.glob("*.xml"))
            self.assertEqual(len(xmls), 2)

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


class ShardingCacheAndFilterTest(unittest.TestCase):
    """Cross-platform tests for sharding, lazy probe, warmed cache, and --gtest_filter."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tree = Path(holder.name)
        self.bin = self.tree / "bin"
        self.bin.mkdir()
        (self.bin / "MIOpen.dll").touch()
        (self.bin / "MIOpen_private.dll").touch()
        self.gtest = self.bin / "miopen_wrapper_gtest.exe"
        self.gtest.touch()
        self.compare = self.bin / "compare_forwarding_runs.py"
        self.compare.touch()
        self.output_dir = self.tree / "reports"

    def _run_with_fakes(
        self,
        *,
        extra_env=None,
        filter_flag="--filter",
        disabled_xml='<testsuites><testsuite name="S"><testcase name="T"/></testsuite></testsuites>',
        enabled_xml='<testsuites><testsuite name="S"><testcase name="T"/></testsuite></testsuites>',
        enabled_banner=True,
        list_stdout="",
        list_returncode=0,
        compare_returncode=0,
    ):
        recorded_replays = []
        recorded_runs = []

        class FakePopen:
            def __init__(self, argv, env=None, **_kwargs):
                mode = env["MIOPEN_HIPDNN_FORWARDING"]
                recorded_replays.append((list(argv), dict(env)))
                out_arg = [a for a in argv if a.startswith("--gtest_output=xml:")][0]
                xml_path = Path(out_arg.split("xml:", 1)[1])
                xml_path.write_text(
                    disabled_xml if mode == "disabled" else enabled_xml,
                    encoding="utf-8",
                )
                self.stderr = (
                    io.StringIO(
                        "[MIOpen] MIOPEN_HIPDNN_FORWARDING=enabled: redirected\n"
                    )
                    if mode == "enabled" and enabled_banner
                    else io.StringIO("")
                )
                self.returncode = 0

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_run(argv, env=None, **_kwargs):
            recorded_runs.append((list(argv), dict(env or {})))
            if "--gtest_list_tests" in argv:
                return subprocess.CompletedProcess(
                    argv, list_returncode, stdout=list_stdout, stderr=""
                )
            return subprocess.CompletedProcess(argv, compare_returncode)

        base_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "GTEST_TOTAL_SHARDS",
                "GTEST_SHARD_INDEX",
                "MIOPEN_CUSTOM_CACHE_DIR",
            )
        }
        if extra_env:
            base_env.update(extra_env)

        argv = [
            "--gtest",
            str(self.gtest),
            filter_flag,
            "Quick*/*HipdnnShim*",
            "--lib-dir",
            str(self.bin),
            "--compare",
            str(self.compare),
            "--output-dir",
            str(self.output_dir),
        ]
        output = io.StringIO()
        with (
            mock.patch.dict(os.environ, base_env, clear=True),
            mock.patch.object(run_forwarding_parity.subprocess, "Popen", FakePopen),
            mock.patch.object(run_forwarding_parity.subprocess, "run", fake_run),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            code = run_forwarding_parity.main(argv, windows=True)
        return code, output.getvalue(), recorded_replays, recorded_runs

    def test_accepts_gtest_filter_alias_and_normal_shard_skips_list_probe(self):
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "1"},
            filter_flag="--gtest_filter",
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(len(replays), 2)
        # Lazy probe: --gtest_list_tests was NOT invoked when disabled ran >= 1 test.
        self.assertFalse(any("--gtest_list_tests" in argv for argv, _ in runs))
        self.assertEqual(len(runs), 1)
        self.assertIn("--allow-all-skipped", runs[0][0])

    def test_excess_shard_probes_lazily_and_skips_with_77(self):
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "3"},
            disabled_xml="<testsuites></testsuites>",
            list_stdout="Quick/GPU_HipdnnShimConv_FP32.\n  Case0\n  Case1\n",
        )
        self.assertEqual(code, run_forwarding_parity.SKIP_RETURN_CODE, output)
        # Only disabled ran; enabled and compare were skipped after the lazy probe.
        self.assertEqual(len(replays), 1)
        self.assertEqual(len(runs), 1)
        self.assertIn("--gtest_list_tests", runs[0][0])
        self.assertEqual(runs[0][1]["GTEST_TOTAL_SHARDS"], "1")
        self.assertEqual(runs[0][1]["GTEST_SHARD_INDEX"], "0")

    def test_zero_total_matching_tests_fails_after_lazy_probe(self):
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "0"},
            disabled_xml="<testsuites></testsuites>",
            list_stdout="",
        )
        self.assertEqual(code, 1, output)
        self.assertIn("matched 0 enabled tests", output)
        self.assertEqual(len(replays), 1)
        self.assertEqual(len(runs), 1)

    def test_all_skipped_shard_propagates_exit_77_from_comparator(self):
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "2"},
            compare_returncode=run_forwarding_parity.SKIP_RETURN_CODE,
        )
        self.assertEqual(code, run_forwarding_parity.SKIP_RETURN_CODE, output)
        self.assertEqual(len(replays), 2)
        self.assertIn("--allow-all-skipped", runs[0][0])

    def test_preserves_warmed_kernel_cache_while_isolating_user_db(self):
        warm_cache = str(self.tree / "prewarmed_cache")
        code, output, replays, _ = self._run_with_fakes(
            extra_env={"MIOPEN_CUSTOM_CACHE_DIR": warm_cache},
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(replays[0][1]["MIOPEN_CUSTOM_CACHE_DIR"], warm_cache)
        self.assertEqual(replays[1][1]["MIOPEN_CUSTOM_CACHE_DIR"], warm_cache)
        self.assertNotEqual(
            replays[0][1]["MIOPEN_USER_DB_PATH"],
            replays[1][1]["MIOPEN_USER_DB_PATH"],
        )

    def test_unset_kernel_cache_uses_shared_output_subdir(self):
        code, output, replays, _ = self._run_with_fakes()
        self.assertEqual(code, 0, output)
        cache_0 = replays[0][1]["MIOPEN_CUSTOM_CACHE_DIR"]
        cache_1 = replays[1][1]["MIOPEN_CUSTOM_CACHE_DIR"]
        self.assertEqual(cache_0, cache_1)
        self.assertEqual(cache_0, str(self.output_dir / "kernel_cache"))
        self.assertNotEqual(cache_0, replays[0][1]["MIOPEN_USER_DB_PATH"])
        self.assertNotEqual(cache_0, replays[1][1]["MIOPEN_USER_DB_PATH"])

    def test_multiple_invocations_isolate_reports_and_dbs_but_share_kernel_cache(self):
        code_a, out_a, replays_a, _ = self._run_with_fakes()
        code_b, out_b, replays_b, _ = self._run_with_fakes()
        self.assertEqual(code_a, 0, out_a)
        self.assertEqual(code_b, 0, out_b)

        def xml_paths(replays):
            return [
                Path(
                    [a for a in argv if a.startswith("--gtest_output=xml:")][0].split(
                        "xml:", 1
                    )[1]
                )
                for argv, _ in replays
            ]

        paths_a = xml_paths(replays_a)
        paths_b = xml_paths(replays_b)
        self.assertEqual(paths_a[0].parent, paths_a[1].parent)
        self.assertEqual(paths_b[0].parent, paths_b[1].parent)
        self.assertNotEqual(paths_a[0].parent, paths_b[0].parent)
        self.assertEqual(paths_a[0].parent.parent, self.output_dir)
        self.assertEqual(paths_b[0].parent.parent, self.output_dir)

        dbs = [env["MIOPEN_USER_DB_PATH"] for _, env in replays_a + replays_b]
        self.assertEqual(len(set(dbs)), 4)

        caches = {env["MIOPEN_CUSTOM_CACHE_DIR"] for _, env in replays_a + replays_b}
        self.assertEqual(caches, {str(self.output_dir / "kernel_cache")})

    def test_suppressed_only_disabled_xml_triggers_lazy_probe_and_unsets_gtest_output(
        self,
    ):
        suppressed_xml = (
            '<testsuites><testsuite name="S">'
            '<testcase name="DISABLED_Case" status="notrun" result="suppressed"/>'
            "</testsuite></testsuites>"
        )
        code, output, replays, runs = self._run_with_fakes(
            extra_env={
                "GTEST_TOTAL_SHARDS": "4",
                "GTEST_SHARD_INDEX": "3",
                "GTEST_OUTPUT": "xml:/caller/existing.xml",
                "GTEST_ALSO_RUN_DISABLED_TESTS": "1",
                "GTEST_SHARD_STATUS_FILE": "/caller/shard_status",
            },
            disabled_xml=suppressed_xml,
            list_stdout="Quick/GPU_HipdnnShimConv_FP32.\n  Case0\n  Case1\n",
        )
        self.assertEqual(code, run_forwarding_parity.SKIP_RETURN_CODE, output)
        self.assertEqual(len(replays), 1)
        self.assertNotIn("GTEST_ALSO_RUN_DISABLED_TESTS", replays[0][1])
        self.assertNotIn("GTEST_SHARD_STATUS_FILE", replays[0][1])
        self.assertEqual(len(runs), 1)
        self.assertIn("--gtest_list_tests", runs[0][0])
        self.assertNotIn("GTEST_OUTPUT", runs[0][1])
        self.assertNotIn("GTEST_ALSO_RUN_DISABLED_TESTS", runs[0][1])
        self.assertNotIn("GTEST_SHARD_STATUS_FILE", runs[0][1])

    def test_all_skipped_shard_without_banner_reaches_comparator_and_exits_77(self):
        skipped_xml = (
            '<testsuites><testsuite name="S">'
            '<testcase name="TwoGpuCase" status="run" result="skipped">'
            "<skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "2"},
            disabled_xml=skipped_xml,
            enabled_xml=skipped_xml,
            enabled_banner=False,
            compare_returncode=run_forwarding_parity.SKIP_RETURN_CODE,
        )
        self.assertEqual(code, run_forwarding_parity.SKIP_RETURN_CODE, output)
        self.assertEqual(len(replays), 2)
        self.assertEqual(len(runs), 1)
        self.assertIn("--allow-all-skipped", runs[0][0])

    def test_sharded_run_with_executed_test_still_requires_forwarding_banner(self):
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "1"},
            enabled_banner=False,
        )
        self.assertEqual(code, 1, output)
        self.assertIn("never printed", output)
        self.assertEqual(len(replays), 2)
        self.assertEqual(runs, [])

    def test_incomplete_shard_env_fails_before_running(self):
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "2"},
        )
        self.assertEqual(code, 1, output)
        self.assertIn("incomplete gtest shard environment", output)
        self.assertEqual(replays, [])
        self.assertEqual(runs, [])

    def test_invalid_shard_env_fails_before_running(self):
        code, output, replays, runs = self._run_with_fakes(
            extra_env={"GTEST_TOTAL_SHARDS": "4", "GTEST_SHARD_INDEX": "9"},
        )
        self.assertEqual(code, 1, output)
        self.assertIn("out-of-range gtest shard environment", output)
        self.assertEqual(replays, [])
        self.assertEqual(runs, [])


if __name__ == "__main__":
    unittest.main()
