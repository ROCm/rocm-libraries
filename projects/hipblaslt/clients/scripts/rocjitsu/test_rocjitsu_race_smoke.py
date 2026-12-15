# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import rocjitsu_race_smoke as smoke

# Lines in the format the rocjitsu race and logging plugins print.
DISPATCH = '[rocjitsu] Kernel dispatch: "Cijk_example" symbol="Cijk_example"\n'
MFMA = "[rocjitsu] mfma detected in dispatch 3\n"
RACE = (
    "RACE kernel=Cijk_example symbol=Cijk_example dispatch=3 type=RAW "
    "access=read reg=v12 wave=0\n"
)


class WorkloadFailuresTest(unittest.TestCase):
    def test_clean_run_passes(self):
        self.assertEqual(smoke.workload_failures(0, DISPATCH + MFMA), [])

    def test_reported_races_fail(self):
        # Console output interleaves workload and plugin output, so a race line
        # need not start at the beginning of a line.
        output = DISPATCH + RACE + "bench: " + RACE + MFMA
        self.assertEqual(
            smoke.workload_failures(0, output), ["race detector reported 2 race(s)"]
        )

    def test_run_without_detector_output_fails(self):
        # Without the race plugin a clean-looking run must not pass.
        self.assertEqual(
            smoke.workload_failures(0, MFMA),
            ["race detector recorded no kernel dispatch"],
        )

    def test_run_without_mfma_is_inconclusive(self):
        self.assertEqual(
            smoke.workload_failures(0, DISPATCH),
            ["no MFMA dispatch reached; the race check is inconclusive"],
        )

    def test_failed_or_timed_out_workload_fails(self):
        output = DISPATCH + MFMA
        self.assertEqual(smoke.workload_failures(3, output), ["exited with status 3"])
        self.assertEqual(smoke.workload_failures(None, output), ["timed out"])


class RunWithTimeoutTest(unittest.TestCase):
    def test_timeout_kills_processes_started_by_the_workload(self):
        # Killing only the direct child would leave the sleep running, holding
        # the output pipe open, so run_with_timeout would not return in time.
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            cmd = ["sh", "-c", f"sleep 30 & echo $! > {pid_file}; wait"]
            start = time.monotonic()
            returncode, _ = smoke.run_with_timeout(cmd, tmp, None, timeout=1)
            self.assertLess(time.monotonic() - start, 10)
            self.assertIsNone(returncode)
            child = Path("/proc") / pid_file.read_text().strip()
            deadline = time.monotonic() + 5
            while child.exists() and "State:\tZ" not in _status(child):
                self.assertLess(time.monotonic(), deadline, "child still running")
                time.sleep(0.05)


def _status(proc_dir):
    # The process can exit between the existence check and this read.
    try:
        return (proc_dir / "status").read_text()
    except OSError:
        return "State:\tZ"


class SelectTargetTest(unittest.TestCase):
    def test_families_map_to_targets(self):
        # TheRock passes family names such as gfx94X-dcgpu, not gfx942.
        self.assertEqual(smoke.select_target("gfx94X-dcgpu")[0], "gfx942")
        self.assertEqual(smoke.select_target("gfx950-dcgpu")[0], "gfx950")
        with self.assertRaises(SystemExit):
            smoke.select_target("gfx120X-all")


class InstalledTensileLiteTest(unittest.TestCase):
    def test_smoke_launches_tensilelite_from_installed_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            package_root = prefix / "share/hipblaslt/tensilelite"
            client = prefix / "libexec/hipblaslt/tensilelite/tensilelite-client"
            for path in (
                prefix / "bin/rocjitsu",
                prefix / "bin/hipblaslt-bench",
                prefix / "bin/amdclang++",
                prefix / "lib/llvm/lib/libomp.so",
                client,
                package_root / "tensilelite/__main__.py",
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            config = prefix / "share/rocjitsu/configs/gfx942_cdna3_kmd.json"
            config.parent.mkdir(parents=True)
            config.write_text("{}")

            argv = [
                "rocjitsu_race_smoke.py",
                "--rocm-path",
                tmp,
                "--amdgpu-families",
                "gfx94X-dcgpu",
                "--report-dir",
                str(prefix / "reports"),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(smoke.subprocess, "run"),
                patch.object(
                    smoke,
                    "run_with_timeout",
                    return_value=(0, DISPATCH + MFMA + ",PASSED,"),
                ) as run_workload,
            ):
                self.assertEqual(smoke.main(), 0)

            command, _, env, _ = run_workload.call_args.args
            python_command = command[command.index("--") + 1 :]
            self.assertEqual(
                python_command[:4], [sys.executable, "-m", "tensilelite", "run"]
            )
            self.assertEqual(
                python_command[python_command.index("--prebuilt-client") + 1],
                str(client),
            )
            self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(package_root))


if __name__ == "__main__":
    unittest.main()
