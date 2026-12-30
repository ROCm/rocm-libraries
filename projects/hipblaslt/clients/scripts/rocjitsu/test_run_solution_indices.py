# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path


DRIVER = Path(__file__).with_name("run_solution_indices.py")
EMULATOR = r"""#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path

suite = "Library/SolutionIndexTest"
mode = os.environ["SWEEP_TEST_MODE"]
if mode in ("startup-timeout", "discovery-timeout"):
    time.sleep(60)
if mode == "no-race":
    config = json.loads(Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
    if config["plugins"] != {"other": {}} or "RJ_SINK_DIR" in os.environ:
        sys.exit(2)
prefix = "--gtest_output=json:"
reports = [Path(arg[len(prefix):]) for arg in sys.argv if arg.startswith(prefix)]
if "--gtest_list_tests" in sys.argv:
    print(suite + ".")
    tests = [{"name": "matmul/idx1"}, {"name": "matmul/idx2"}]
    if mode == "missing-shard":
        tests = [{
            "name": "matmul/Setup",
            "value_param": "cannot load mapped metadata shard: missing.dat",
        }]
    # Additional output is not part of the inventory.
    print("  matmul/idx0")
    for test in tests:
        print(f"  {test['name']}  # {test.get('value_param', '')}")
    if reports:
        reports[0].write_text(json.dumps({"testsuites": [
            {"name": "UnrelatedSuite", "testsuite": []},
            {"name": suite, "testsuite": tests},
        ]}))
    sys.exit(0)

indices = Path(os.environ["HIPBLASLT_SOLUTION_INDEX_LIST"]).read_text().split()
if mode == "race-options":
    config = json.loads(Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
    expected = {"race": {"lds_waw": True, "lds_flush": True}}
    if config["plugins"] != expected or "RJ_SINK_DIR" not in os.environ:
        sys.exit(2)
report = reports[0]
brief = os.getenv("GTEST_BRIEF") == "1" and "--gtest_brief=0" not in sys.argv
fail_fast = os.getenv("GTEST_FAIL_FAST") == "1" and "--gtest_fail_fast=0" not in sys.argv
tests = []
for index in indices:
    if index == "2" and mode == "missing-index":
        continue
    name = f"matmul/idx{index}"
    param = f"solution index {index}, kernel example"
    if not brief:
        print(f"[ RUN      ] {suite}.{name}", flush=True)
    print(param, flush=True)
    if index == "3" and mode == "truncated-timeout":
        report.write_text('{"testsuites": [')
        time.sleep(60)
    failures = []
    if mode in ("race", "mixed") or (index == "2" and mode == "truncated-timeout"):
        failures.append({"failure": "rocjitsu reported races:"})
    if mode in ("numerical", "mixed"):
        failures.append({"failure": "Special value mismatch"})
    if failures and any(
        os.getenv(f"GTEST_{flag.upper()}") == "1" and f"--gtest_{flag}=0" not in sys.argv
        for flag in ("break_on_failure", "throw_on_failure")
    ):
        sys.exit(2)
    status = "[  FAILED  ]" if failures else "[       OK ]"
    comment = f", where GetParam() = {param}" if failures else ""
    if not brief or failures:
        print(f"{status} {suite}.{name}{comment}", flush=True)  # GTEST_PRINT_TIME=0
    entry = {"name": name, "result": "COMPLETED", "status": "RUN", "value_param": param}
    if failures:
        entry["failures"] = failures
    tests.append(entry)
    if fail_fast and failures:
        break
report.write_text(json.dumps({"testsuites": [{"name": suite, "testsuite": tests}]}))
sys.exit(2 if mode == "bad-exit" else int(any("failures" in test for test in tests)))
"""


class SolutionIndexDriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "out"
        self.emulator = self.root / "emulator"
        self.emulator.write_text(EMULATOR)
        self.emulator.chmod(0o755)
        self.config = self.root / "config.json"
        device = {
            "gfx_target_version": 90500,
            "device_id": 30115,
            "simd_count": 1024,
            "simd_per_cu": 4,
        }
        self.config.write_text(json.dumps({"vm": {"gpu": {"device": device}}}))

    def run_driver(self, mode, *options, env=None, devices=None):
        return subprocess.run(
            [
                sys.executable,
                str(DRIVER),
                "--rocjitsu",
                str(self.emulator),
                "--client",
                "stand-in",
                "--library",
                str(self.root),
                "--out",
                str(self.out),
                *(devices or ["--config", str(self.config)]),
                *options,
            ],
            env=dict(os.environ, SWEEP_TEST_MODE=mode, **(env or {})),
            capture_output=True,
            text=True,
            timeout=8,
        )

    def results(self):
        return json.loads((self.out / "results.json").read_text())

    def assert_outcomes(self, expected):
        self.assertEqual(
            {i: result["outcome"] for i, result in self.results().items()}, expected
        )

    def test_rerun_cannot_reuse_a_passing_attempt(self):
        first = self.run_driver("pass", "--range=1:3")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assert_outcomes({"1": "PASSED", "2": "PASSED"})
        self.assertTrue(self.results()["1"]["race_log_checked"])
        second = self.run_driver("startup-timeout", "--range=1:3", "--timeout=0.5")
        self.assertEqual(second.returncode, 1, second.stderr)
        self.assert_outcomes({"1": "NOT_RUN", "2": "NOT_RUN"})

    def test_invalid_batch_and_shard(self):
        for option in (
            "--batch-size=-1",
            "--batch-size=0",
            "--shard=-1/2",
            "--shard=2/2",
        ):
            with self.subTest(option=option):
                run = self.run_driver("pass", "--range=1:3", option)
                self.assertEqual(run.returncode, 2, run.stderr)

    def test_recovers_from_a_timeout_with_a_truncated_report(self):
        run = self.run_driver(
            "truncated-timeout",
            "--range=1:20",
            "--timeout=0.5",
            env={
                "GTEST_BRIEF": "1",
                "GTEST_FAIL_FAST": "1",
                "GTEST_BREAK_ON_FAILURE": "1",
                "GTEST_THROW_ON_FAILURE": "1",
            },
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        expected = dict.fromkeys(map(str, range(1, 20)), "PASSED")
        expected.update({"2": "FAILED", "3": "TIMEOUT"})
        self.assert_outcomes(expected)
        self.assertEqual(self.results()["3"]["kernel"], "example")

    def test_rejects_a_passing_report_followed_by_a_bad_exit(self):
        run = self.run_driver("bad-exit", "--range=1:3")
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("process exit 2 disagrees", run.stderr)
        self.assert_outcomes({"1": "PROCESS_ERROR", "2": "PROCESS_ERROR"})
        self.assertEqual(self.results()["1"]["reported_outcome"], "PASSED")

    def test_missing_index_cannot_pass(self):
        run = self.run_driver("missing-index", "--range=1:3")
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assert_outcomes({"1": "PASSED", "2": "MISSING"})

    def test_discovery_requires_a_complete_library(self):
        run = self.run_driver("pass", "--shard=1/2")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assert_outcomes({"2": "PASSED"})
        run = self.run_driver("missing-shard")
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("cannot load mapped metadata shard: missing.dat", run.stderr)
        self.assertFalse((self.out / "results.json").exists())

    def test_discovery_has_a_deadline(self):
        run = self.run_driver("discovery-timeout", "--discovery-timeout=0.5")
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("solution-index discovery ended (timeout)", run.stderr)

    def test_no_race_removes_only_race_from_custom_config(self):
        config = json.loads(self.config.read_text())
        config["plugins"] = {"race": {}, "other": {}}
        self.config.write_text(json.dumps(config))
        run = self.run_driver("no-race", "--no-race", env={"RJ_SINK_DIR": "old"})
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assert_outcomes({"1": "PASSED", "2": "PASSED"})
        self.assertIn("without race or dispatch checks", run.stdout)
        self.assertEqual(
            {result["race_log_checked"] for result in self.results().values()},
            {False},
        )
        self.assertEqual(json.loads(self.config.read_text()), config)

    def test_race_options_come_from_the_config_and_the_option(self):
        config = json.loads(self.config.read_text())
        config["plugins"] = {"race": {"lds_waw": True, "lds_flush": False}, "other": {}}
        self.config.write_text(json.dumps(config))
        run = self.run_driver("race-options", '--race-options={"lds_flush": true}')
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assert_outcomes({"1": "PASSED", "2": "PASSED"})
        for options in (
            ("--race-options=[]",),
            ("--race-options={",),
            ("--no-race", '--race-options={"lds_waw": true}'),
        ):
            with self.subTest(options=options):
                run = self.run_driver("pass", *options)
                self.assertEqual(run.returncode, 2, run.stderr)

    def test_gfx1250_devices_keep_whole_xcds(self):
        configs = self.root / "configs"
        configs.mkdir()
        device = {
            "gfx_target_version": 120500,
            "device_id": 30145,
            "simd_count": 1024,
            "simd_per_cu": 4,
        }

        def ranges(**ends):
            return [{"var_name": v, "start": 0, "end": end} for v, end in ends.items()]

        links = [
            {
                "pattern": "xcd[i].l2.req -> iod[i/4].msc.cpl_[i%4]",
                "for_ranges": ranges(i=8),
            },
            {"pattern": "xcd[i].se[j].cu[k].req", "for_ranges": ranges(i=8, j=2, k=16)},
            {
                "pattern": "iod[i].peer_req -> iod[j].peer_cpl",
                "for_ranges": ranges(i=2, j=2),
            },
        ]
        nodes = [{"name": "iod[0:2]"}, {"name": "xcd[0:8]", "children": []}]
        stock = {
            "vm": {"gpu": {"device": device}},
            "topology": {"root": {"name": "soc", "children": nodes}, "links": links},
        }
        (configs / "gfx1250_mi455x.json").write_text(json.dumps(stock))
        run = self.run_driver(
            "pass", devices=["--target", "gfx1250", "--configs", str(configs)]
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        (run_dir,) = self.out.glob("run-*")
        for number, xcds in enumerate((8, 6, 3)):
            with self.subTest(xcds=xcds):
                config = json.loads((run_dir / f"device-{number}.json").read_text())
                gpu = config["vm"]["gpu"]["device"]
                self.assertEqual(gpu["simd_count"] // gpu["simd_per_cu"], 32 * xcds)
                self.assertIn(f"{32 * xcds} CUs", gpu["marketing_name"])
                topology = config["topology"]
                self.assertEqual(
                    topology["root"]["children"][1]["name"], f"xcd[0:{xcds}]"
                )
                ends = [
                    [bounds["end"] for bounds in link["for_ranges"]]
                    for link in topology["links"]
                ]
                self.assertEqual(ends, [[xcds], [xcds, 2, 16], [2, 2]])

    def test_known_failure_matches_only_its_device_reason_and_review_window(self):
        path = self.root / "known.json"
        entry = {
            "gfx_target_version": 90500,
            "pci_id": 30115,
            "cus": 256,
            "kernel": "example",
            "reason": "race",
            "tracker": "AIHPBLAS-3605",
            "review_by": (date.today() + timedelta(days=1)).isoformat(),
        }
        for mode, changes, code in (
            ("race", {}, 0),
            ("numerical", {}, 1),
            ("mixed", {}, 1),
            ("race", {"pci_id": 30120}, 1),
            ("race", {"review_by": (date.today() - timedelta(days=1)).isoformat()}, 1),
        ):
            with self.subTest(mode=mode, changes=changes):
                path.write_text(json.dumps([{**entry, **changes}]))
                run = self.run_driver(
                    mode, "--range=1:2", "--known-failures", str(path)
                )
                self.assertEqual(run.returncode, code, run.stderr)
                self.assert_outcomes({"1": "FAILED"})
                self.assertEqual(self.results()["1"]["known"], code == 0)
