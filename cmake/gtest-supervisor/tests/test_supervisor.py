# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FIXTURE = sys.argv.pop(1)


class SupervisorTests(unittest.TestCase):
    def run_fixture(
        self, test_filter, *args, gates=(), status=0, ignore_sigchld=False, **env
    ):
        # Keep configuration from the invoking shell out of this fixture.
        clean_env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GTEST_")
            and key not in ("ROCM_GTEST_SUPERVISED", "ROCM_TEST_TIMEOUT_MULTIPLIER")
        }
        clean_env.update(FIXTURE_TEST_TIMEOUT="1")
        clean_env.update(env)
        command = [FIXTURE, "--gtest_color=no"]
        if test_filter is not None:
            command.append(f"--gtest_filter={test_filter}")
        command.extend(args)

        def ignore_child_signal():
            signal.signal(signal.SIGCHLD, signal.SIG_IGN)

        stopped = []
        actions = iter(gates)
        with (
            subprocess.Popen(
                command,
                env=clean_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=ignore_child_signal if ignore_sigchld else None,
            ) as parent,
            selectors.DefaultSelector() as selector,
        ):
            selector.register(parent.stdout, selectors.EVENT_READ)
            lines = []
            pending = b""
            deadline = time.monotonic() + 10
            try:
                while True:
                    wait = max(0, deadline - time.monotonic())
                    self.assertTrue(
                        selector.select(wait), f"fixture stalled\n{self.log(lines)}"
                    )
                    chunk = os.read(parent.stdout.fileno(), 8192)
                    if not chunk:
                        break
                    pending += chunk
                    *complete, pending = pending.split(b"\n")
                    for line in complete:
                        lines.append(line)
                        if not line.startswith(b"GATE "):
                            continue
                        pid = int(line.split()[1])
                        if env.get("FIXTURE_TEST_TIMEOUT") == "0":
                            self.assertEqual(pid, parent.pid, self.log(lines))
                        else:
                            self.assertNotEqual(pid, parent.pid, self.log(lines))
                            self.assertEqual(os.getpgid(pid), pid)
                        action = next(actions, None)
                        if action == "release":
                            parent.stdin.write(b"\n")
                            parent.stdin.flush()
                        elif action == "stop":
                            os.kill(pid, signal.SIGSTOP)
                            stopped.append(pid)
                        elif action == "terminate":
                            os.kill(parent.pid, signal.SIGTERM)
                        else:
                            self.fail(f"unexpected gate\n{self.log(lines)}")
                self.assertIsNone(next(actions, None), self.log(lines))
                self.assertEqual(parent.wait(timeout=2), status, self.log(lines))
            finally:
                if parent.poll() is None:
                    os.killpg(parent.pid, signal.SIGKILL)
                for pid in stopped:
                    # Clean up a stopped fixture if a regression left it behind.
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        return self.log(lines + [pending])

    @staticmethod
    def log(lines):
        return b"\n".join(lines).decode(errors="replace")

    def test_pass_fail_and_skip(self):
        for name, status, summary in (
            ("Before", 0, "1 passed"),
            ("Fail", 1, "1 failed"),
            ("Skip", 0, "1 skipped"),
        ):
            with self.subTest(name=name):
                output = self.run_fixture(
                    f"Work.{name}", "--hang_retries=1", status=status
                )
                self.assertIn(summary, output)
                self.assertNotIn("[ PROCESS  ]", output)

    def test_zero_timeout_runs_in_one_process(self):
        self.run_fixture("Work.Gate", gates=("release",), FIXTURE_TEST_TIMEOUT="0")
        output = self.run_fixture(
            "Work.Before", "--hang_retries=1", status=1, FIXTURE_TEST_TIMEOUT="0"
        )
        self.assertIn("requires a nonzero test timeout", output)

    def test_timeout_without_retry(self):
        output = self.run_fixture("Work.Gate:Work.After", gates=("stop",), status=1)
        self.assertIn("[ TIMEOUT  ] Work.Gate", output)
        self.assertIn("[ NOT RUN  ] 1 tests", output)
        self.assertNotIn("[ RUN      ] Work.After", output)

    def test_resume_then_flaky_with_effective_flagfile_filter(self):
        with tempfile.TemporaryDirectory() as temp:
            flagfile = Path(temp, "selection")
            flagfile.write_text(
                "--gtest_filter=Work.*-Work.Fail:Work.Skip:Work.Crash:"
                "Work.ExitZero:Work.Relaunch:Work.RestartedDeath\n",
                encoding="utf-8",
            )
            output = self.run_fixture(
                "NoMatches.*",
                f"--gtest_flagfile={flagfile}",
                "--hang_retries=1",
                gates=("stop", "release"),
                CHECK_POSITIVE_FILTER="1",
                GTEST_FILTER="NorDoesThis.*",
                TMPDIR=temp,
            )
            self.assertEqual(list(Path(temp).iterdir()), [flagfile])
        self.assertEqual(output.count("[ RUN      ] Work.Before"), 1)
        self.assertEqual(output.count("[ RUN      ] Work.After"), 1)
        self.assertEqual(output.count("[ RUN      ] Work.Gate"), 2)
        self.assertLess(output.index("Work.After"), output.index("[  RETRY   ]"))
        self.assertIn("[  FLAKY   ] Work.Gate", output)
        self.assertIn("1 children killed", output)

    def test_restarted_selection_mismatch_fails(self):
        output = self.run_fixture(
            "Work.Gate:Work.After",
            "--hang_retries=1",
            gates=("stop",),
            status=1,
            CHANGE_RESTART_SELECTION="1",
        )
        self.assertIn("restarted child selected a different set of tests", output)
        self.assertIn("[ NOT RUN  ] 1 tests", output)
        self.assertNotIn("[  RETRY   ]", output)

    def test_failure_then_timeout_is_not_retried(self):
        output = self.run_fixture(
            "Work.Gate:Work.After",
            "--hang_retries=1",
            gates=("stop",),
            status=1,
            FAIL_BEFORE_GATE="1",
            RETRY_OUTCOME="pass",
        )
        self.assertIn("first assertion before timeout", output)
        self.assertIn("[ TIMEOUT  ] Work.Gate", output)
        self.assertIn("[ RUN      ] Work.After", output)
        self.assertIn("1 failed, 0 crashed, 0 hung", output)
        self.assertIn("[  FAILED  ] Work.Gate (timed out after a failure)", output)
        self.assertNotIn("[  RETRY   ]", output)

    def test_timeout_after_an_earlier_failure_is_retried(self):
        output = self.run_fixture(
            "Work.Fail:Work.Gate",
            "--hang_retries=1",
            gates=("stop",),
            status=1,
            RETRY_OUTCOME="pass",
        )
        self.assertLess(
            output.index("[  FAILED  ] Work.Fail"),
            output.index("[ RUN      ] Work.Gate"),
        )
        self.assertIn("[  FLAKY   ] Work.Gate", output)
        self.assertIn("1 flaky, 1 failed, 0 crashed, 0 hung", output)

    def test_long_progress_line(self):
        # Match read_progress's buffer in gtest_supervisor.cpp. The two-byte F prefix
        # and filter fill that buffer, so a full read leaves the newline for the next read.
        read_buffer_size = 8192
        prefix = "Work.Gate:Work.After-"
        test_filter = prefix.ljust(read_buffer_size - 2, "x")
        with tempfile.TemporaryDirectory() as temp:
            flagfile = Path(temp, "selection")
            flagfile.write_text(f"--gtest_filter={test_filter}\n", encoding="utf-8")
            output = self.run_fixture(
                None,
                f"--gtest_flagfile={flagfile}",
                "--hang_retries=1",
                gates=("stop", "release"),
            )
        self.assertIn("[ RUN      ] Work.After", output)
        self.assertIn("[  FLAKY   ] Work.Gate", output)

    def test_interrupt_during_timeout_reap(self):
        for args in ((), ("--hang_retries=1",)):
            with self.subTest(args=args):
                output = self.run_fixture(
                    "Work.Gate:Work.After",
                    *args,
                    gates=("stop",),
                    status=1,
                    INTERRUPT_ON_KILL="1",
                )
                self.assertIn("[ TIMEOUT  ] Work.Gate", output)
                self.assertIn("[ STOPPED  ] interrupted during Work.Gate", output)
                if args:
                    self.assertIn("[ HUNG     ] Work.Gate", output)
                self.assertIn("[ NOT RUN  ] 1 tests", output)
                self.assertNotIn("[  RESUME  ]", output)
                self.assertNotIn("[  RETRY   ]", output)

    def test_inherited_ignored_sigchld(self):
        for args in ((), ("--hang_retries=1",)):
            with self.subTest(args=args):
                output = self.run_fixture("Work.Before", *args, ignore_sigchld=True)
                self.assertIn("[       OK ] Work.Before", output)

    def test_stdout_before_timeout_is_visible(self):
        output = self.run_fixture(
            "Work.Gate", gates=("stop",), status=1, LOG_BEFORE_GATE="1"
        )
        before_gate = output.split("GATE ", 1)[0]
        self.assertIn("printf before stop", before_gate)
        self.assertIn("cout before stop", before_gate)

    def test_restart_exits_before_reporting_selection(self):
        output = self.run_fixture(
            "Work.Gate:Work.After",
            "--hang_retries=1",
            gates=("stop",),
            status=1,
            EXIT_BEFORE_RESTART_SELECTION="1",
        )
        self.assertIn("[ PROCESS  ] startup (exit code 0)", output)
        self.assertIn("[ NOT RUN  ] 1 tests", output)
        self.assertEqual(output.count("[  RESUME  ]"), 1)

    def test_exit_between_tests_resumes(self):
        output = self.run_fixture(
            "Work.Before:Work.After",
            "--hang_retries=1",
            status=1,
            GATE_PHASE="exit-between",
        )
        self.assertIn("[ PROCESS  ] after Work.Before (exit code 23)", output)
        self.assertIn("[  RESUME  ] 1 remaining tests", output)
        self.assertIn("2 passed", output)
        self.assertNotIn("[  RETRY   ]", output)

    def test_failed_retry_outcomes(self):
        for outcome, summary in (
            ("crash", "0 failed, 1 crashed, 0 hung"),
            ("fail", "1 failed, 0 crashed, 0 hung"),
            ("skip", "0 failed, 0 crashed, 1 hung"),
        ):
            with self.subTest(outcome=outcome):
                output = self.run_fixture(
                    "Work.Gate",
                    "--hang_retries=2",
                    gates=("stop",),
                    status=1,
                    RETRY_OUTCOME=outcome,
                )
                self.assertIn(summary, output)
                self.assertEqual(output.count("[  RETRY   ]"), 1)
                self.assertNotIn("[  FLAKY   ]", output)

    def test_timeout_limit_parsing(self):
        cases = (
            ("", "2", 2),
            ("", "", 1),
            ("invalid", "2", 2),
            ("invalid", "02", 1),
            ("", "1x", 1),
            ("1", "2", 1),
        )
        # Each probe has its own process group. Overlap the deadline waits.
        with ThreadPoolExecutor(max_workers=3) as pool:
            runs = [
                pool.submit(
                    self.run_fixture,
                    "Work.Gate",
                    gates=("stop",),
                    status=1,
                    FIXTURE_TEST_TIMEOUT=override,
                    ROCM_TEST_TIMEOUT_MULTIPLIER=multiplier,
                )
                for override, multiplier, _ in cases
            ]
            for (override, multiplier, seconds), run in zip(cases, runs):
                with self.subTest(override=override, multiplier=multiplier):
                    self.assertIn(
                        f"Work.Gate did not finish within {seconds} s", run.result()
                    )

    def test_threadsafe_death_test_after_restart(self):
        output = self.run_fixture(
            "Work.Gate:Work.RestartedDeath",
            "--hang_retries=1",
            "--gtest_death_test_style=threadsafe",
            gates=("stop",),
            RETRY_OUTCOME="pass",
        )
        self.assertIn("[  RESUME  ] 1 remaining tests", output)
        self.assertIn("[       OK ] Work.RestartedDeath", output)
        self.assertIn("[  FLAKY   ] Work.Gate", output)

    def test_persistent_timeout(self):
        output = self.run_fixture(
            "Work.Gate:Work.After",
            "--hang_retries=2",
            gates=("stop", "stop", "stop"),
            status=1,
        )
        self.assertEqual(output.count("[ TIMEOUT  ] Work.Gate"), 3)
        self.assertEqual(output.count("[ RUN      ] Work.After"), 1)
        self.assertIn("[ HUNG     ] Work.Gate", output)
        self.assertIn("3 children killed", output)

    def test_crash_and_exit_zero(self):
        output = self.run_fixture(
            "Work.Crash:Work.ExitZero", "--hang_retries=1", status=1
        )
        self.assertIn("[ CRASHED  ] Work.Crash (signal 9)", output)
        self.assertIn("[ CRASHED  ] Work.ExitZero (exit code 0)", output)
        self.assertIn("2 crashed", output)
        self.assertNotIn("[  RETRY   ]", output)
        output = self.run_fixture("Work.ExitZero", status=1)
        self.assertIn("[ CRASHED  ] Work.ExitZero (exit code 0)", output)

    def test_death_test_styles(self):
        for style in ("fast", "threadsafe"):
            with self.subTest(style=style):
                output = self.run_fixture(
                    "SupervisorDeathTest.*",
                    f"--gtest_death_test_style={style}",
                    "--hang_retries=1",
                )
                self.assertIn("1 passed", output)

    def test_relaunch_inherits_marker(self):
        self.run_fixture("Work.Relaunch", "--hang_retries=1")

    def test_parent_sigterm(self):
        for args in ((), ("--hang_retries=1",)):
            with self.subTest(args=args):
                output = self.run_fixture(
                    "Work.Gate:Work.After", *args, gates=("terminate",), status=1
                )
                self.assertIn("[ STOPPED  ] interrupted during Work.Gate", output)
                self.assertIn(f"[ NOT RUN  ] {2 if args else 1} tests", output)

    def test_startup_between_tests_and_exit_deadlines(self):
        for args in ((), ("--hang_retries=1",)):
            for phase, expected in (
                ("startup", "startup"),
                ("between", "after Work.Before"),
                ("exit", "exit"),
            ):
                with self.subTest(args=args, phase=phase):
                    output = self.run_fixture(
                        "Work.Before:Work.After",
                        *args,
                        gates=("stop",),
                        status=1,
                        GATE_PHASE=phase,
                    )
                    self.assertIn(f"[ TIMEOUT  ] {expected}", output)
                    self.assertEqual(
                        "[  RESUME  ]" in output, bool(args) and phase == "between"
                    )

    def test_exits_after_final_test(self):
        self.run_fixture("Work.Before", status=23, FAIL_EXIT="1")
        output = self.run_fixture(
            "Work.Before", "--hang_retries=1", status=1, FAIL_EXIT="1"
        )
        self.assertIn("[ PROCESS  ] exit (exit code 23)", output)

    def test_incompatible_flags(self):
        for arg, expected, env in (
            ("--gtest_shuffle", "--gtest_shuffle", {}),
            ("--gtest_repeat=0", "--gtest_repeat other than 1", {}),
            ("--gtest_output=xml", "--gtest_output", {}),
            ("--data", "--data -", {}),
            ("--gtest_color=no", "GTEST_TOTAL_SHARDS > 1", {"GTEST_TOTAL_SHARDS": "2"}),
        ):
            with self.subTest(arg=arg):
                args = [arg, "-"] if arg == "--data" else [arg]
                output = self.run_fixture(
                    "Work.Before", "--hang_retries=1", *args, status=1, **env
                )
                self.assertIn(f"cannot be used with {expected}", output)
                self.assertNotIn("[ RUN      ]", output)

    def test_fail_fast_stops_after_timeout(self):
        output = self.run_fixture(
            "Work.Gate:Work.After",
            "--hang_retries=1",
            "--gtest_fail_fast",
            gates=("stop",),
            status=1,
        )
        self.assertIn("[ HUNG     ] Work.Gate", output)
        self.assertIn("[ NOT RUN  ] 1 tests", output)
        self.assertNotIn("[  RESUME  ]", output)
        self.assertNotIn("[  RETRY   ]", output)

    def test_list_tests(self):
        output = self.run_fixture(
            "Work.Before", "--hang_retries=1", "--gtest_list_tests"
        )
        self.assertIn("  Before", output)
        self.assertNotIn("[ RUN      ]", output)


if __name__ == "__main__":
    unittest.main()
