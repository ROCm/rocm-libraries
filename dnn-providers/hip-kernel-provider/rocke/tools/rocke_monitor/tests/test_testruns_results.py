# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/cases.py and results.py: JUnit read with its case and suite properties as they are, the failing
tests a rerun picks (also as the script runs cases.py alone), results read by kind, a flaky rerun's answer, `base`
from the last nightly, the baseline, the history and flake lines, comparisons (new, still failing, fixed, passed on
rerun), reproduce blocks and the failure stack.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib.store import Store  # noqa: E402
from rkmon_lib.testruns import cases, outcome, results, script  # noqa: E402

JUNIT = """<?xml version="1.0"?>
<testsuites>
  <testsuite name="calc">
    <properties><property name="seed" value="7"/></properties>
    <testcase classname="test_calc" name="adds"/>
    <testcase classname="test_calc" name="divides">
      <properties><property name="device" value="a"/><property name="note">text value</property></properties>
      <failure message="boom&#10;second line">trace</failure>
      <system-out>{out}</system-out>
    </testcase>
    <testcase classname="test_calc" name="errs"><error>bad state
more</error></testcase>
    <testcase classname="test_calc" name="later"><skipped message="needs two"/></testcase>
  </testsuite>
</testsuites>
"""


def tmpdir(case):
    d = tempfile.mkdtemp()
    case.addCleanup(subprocess.run, ["rm", "-rf", d])
    return d


def write(path, text):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(text)


class TestCases(unittest.TestCase):
    def setUp(self):
        self.out = tmpdir(self)
        out = "\n".join(f"line {k}" for k in range(1, 31))
        write(os.path.join(self.out, "junit", "a", "tests.xml"), JUNIT.format(out=out))

    def test_junit(self):
        got = cases.junit(self.out)
        self.assertEqual(
            [(t["test"], t["status"]) for t in got],
            [
                ("adds", "pass"),
                ("divides", "fail"),
                ("errs", "error"),
                ("later", "skip"),
            ],
        )
        divides = got[1]
        self.assertEqual((divides["module"], divides["reason"]), ("test_calc", "boom"))
        self.assertEqual(divides["tail"], [f"line {k}" for k in range(11, 31)])
        self.assertEqual(
            divides["properties"],
            [
                {"name": "seed", "value": "7"},
                {"name": "device", "value": "a"},
                {"name": "note", "value": "text value"},
            ],
        )
        self.assertEqual(got[0]["properties"], [{"name": "seed", "value": "7"}])
        self.assertEqual(
            (got[2]["reason"], got[3]["reason"]), ("bad state", "needs two")
        )

    def test_a_bare_suite_and_file_order(self):
        write(
            os.path.join(self.out, "junit", "b.xml"),
            '<testsuite name="s"><testcase classname="m" name="first"/></testsuite>',
        )
        got = cases.junit(self.out)  # a/tests.xml sorts before b.xml
        self.assertEqual((got[0]["test"], got[-1]["test"]), ("adds", "first"))
        self.assertEqual(got[-1]["module"], "m")

    def test_none_and_unreadable(self):
        self.assertIsNone(cases.junit(tmpdir(self)))
        write(os.path.join(self.out, "junit", "broken.xml"), "<testsuite>")
        with self.assertRaisesRegex(ValueError, "broken.xml"):
            cases.junit(self.out)

    def test_tests_by_kind_and_failing(self):
        self.assertEqual(len(cases.tests(self.out, "junit")), 4)
        self.assertIsNone(cases.tests(self.out, "exit"))
        self.assertIsNone(cases.tests(self.out, "json"))
        write(os.path.join(self.out, cases.RESULTS_FILE), "{")
        with self.assertRaises(ValueError):
            cases.tests(self.out, "json")
        found = [
            {"test": "a", "status": "fail"},
            {"test": "b", "status": "fail", "base": "fails"},
            {"test": "c", "status": "error"},
            {"test": "a", "status": "fail"},
            {"test": "d", "status": "pass"},
            {"module": "m1", "test": "a", "status": "fail"},
            {"module": "m2", "test": "a", "status": "error"},
        ]
        self.assertEqual(
            cases.failing(found), [("", "a"), ("", "c"), ("m1", "a"), ("m2", "a")]
        )
        self.assertEqual(cases.key({"test": "t"}), ("", "t"))
        self.assertEqual(cases.key({"module": "m", "test": 7}), ("m", "7"))

    def test_run_alone_it_writes_one_test_and_module_a_line(self):
        names = os.path.join(self.out, "names")
        doc = {
            "tests": [
                {"test": "x y", "status": "fail"},
                {"test": "two\nlines", "status": "fail"},
                {"test": "a\ttab", "status": "fail"},
                {"module": "m\tn", "test": "t", "status": "fail"},
                {"module": "m", "test": "x y", "status": "fail"},
            ]
        }
        write(os.path.join(self.out, cases.RESULTS_FILE), json.dumps(doc))
        alone = tmpdir(self)
        write(
            os.path.join(alone, "cases.py"),
            pathlib.Path(script.HANDED["cases.py"]).read_text(),
        )
        for how, want in (
            ("json", "x y\t\nx y\tm\n"),
            ("junit", "divides\ttest_calc\nerrs\ttest_calc\n"),
        ):
            done = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    os.path.join(alone, "cases.py"),
                    "failing",
                    "--output",
                    self.out,
                    "--results",
                    how,
                    "--out",
                    names,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(pathlib.Path(names).read_text(), want)


class TestRead(unittest.TestCase):
    def test_junit_results(self):
        out = tmpdir(self)
        self.assertEqual(
            results.read({"results": "junit"}, out), (None, "results missing")
        )
        write(os.path.join(out, "junit", "t.xml"), JUNIT.format(out="x"))
        doc, problem = results.read({"results": "junit"}, out)
        self.assertEqual(
            (doc["format"], doc["edition"], len(doc["tests"]), problem),
            ("testruns.results", 1, 4, ""),
        )
        write(os.path.join(out, "junit", "u.xml"), "<")
        self.assertTrue(
            results.read({"results": "junit"}, out)[1].startswith(
                "results unreadable: "
            )
        )
        self.assertEqual(
            results.read({"results": "hook"}, out),
            (None, "results of kind hook are not read here"),
        )

    def test_json_results_and_their_editions(self):
        """A results file of an edition the reader can't read is refused, the reason saying so; one of a later edition
        whose min_reader the reader meets is read."""
        out = tmpdir(self)
        path = os.path.join(out, results.RESULTS_FILE)
        doc = {"format": "testruns.results", "edition": 2, "tests": []}
        write(path, json.dumps(doc))
        self.assertEqual(
            results.read({"results": "json"}, out),
            (
                None,
                "results refused: edition: 2 is an edition the reader can't read (it reads 1)",
            ),
        )
        doc.update(min_reader=1, added="later")
        write(path, json.dumps(doc))
        self.assertEqual(results.read({"results": "json"}, out), (doc, ""))


class TestReruns(unittest.TestCase):
    def test_tests_rerun_alone(self):
        rec = tmpdir(self)
        a = os.path.join(rec, script.RERUN_FOLDER)
        self.assertEqual(results.reruns({"results": "json"}, rec), {})
        write(os.path.join(a, "tests"), "x\tm\ny\t\nx\tn\n")
        write(os.path.join(a, "1.rc"), "0\n")
        write(os.path.join(a, "2.rc"), "1\n")
        self.assertEqual(
            results.reruns({"results": "json"}, rec),
            {("m", "x"): "pass", ("", "y"): "fail", ("n", "x"): "fail"},
        )

    def test_the_whole_command_again(self):
        rec = tmpdir(self)
        a = os.path.join(rec, script.RERUN_FOLDER)
        write(os.path.join(a, "tests"), "x\t\ny\t\ntest_x\tmod_a\ntest_x\tmod_b\n")
        doc = {
            "tests": [
                {"test": "x", "status": "pass"},
                {"test": "y", "status": "fail"},
                {"module": "mod_a", "test": "test_x", "status": "fail"},
                {"module": "mod_b", "test": "test_x", "status": "pass"},
            ]
        }
        write(os.path.join(a, "output", cases.RESULTS_FILE), json.dumps(doc))
        self.assertEqual(
            results.reruns({"results": "json"}, rec),
            {
                ("", "x"): "pass",
                ("", "y"): "fail",
                ("mod_a", "test_x"): "fail",
                ("mod_b", "test_x"): "pass",
            },
        )


def line(run, test, status, reason="", context="nightly", rerun=None, **kw):
    return {
        "run": run,
        "job_run": "tests",
        "job": "tests",
        "context": context,
        "runner": "cpu",
        "accelerator": None,
        "tier": "",
        "module": "m",
        "test": test,
        "status": status,
        "reason": reason,
        "rerun": rerun,
        "outcome": outcome.RED,
        **kw,
    }


class TestHistory(unittest.TestCase):
    def test_base_from_the_last_nightly_with_the_same_reason(self):
        history = [
            line("n1", "a", "pass"),
            line("n2", "a", "fail", "boom"),
            line("n2", "b", "fail", "boom"),
            line("r1", "c", "fail", "boom", context="review"),
            line("n2", "d", "fail", "boom", runner="gpu"),
        ]
        found = [
            {"module": "m", "test": "a", "status": "fail", "reason": "boom"},
            {"module": "m", "test": "b", "status": "fail", "reason": "other"},
            {"module": "m", "test": "c", "status": "fail", "reason": "boom"},
            {"module": "m", "test": "d", "status": "fail", "reason": "boom"},
            {"module": "m", "test": "e", "status": "fail", "base": "passes"},
        ]
        results.fill_base(found, history, "cpu", None)
        self.assertEqual(
            [t.get("base") for t in found], ["fails", None, None, None, "passes"]
        )

    def test_the_baseline(self):
        history = [
            line("g1", "a", "pass", outcome=outcome.GREEN),
            line("g1", "b", "skip", outcome=outcome.GREEN),
            line("g2", "a", "pass", outcome=outcome.GREEN),
            line("g2", "b", "fail", outcome=outcome.GREEN),
            line("r1", "a", "fail"),
            line("r2", "a", "pass", context="review", outcome=outcome.GREEN),
        ]
        self.assertEqual(results.baseline_ran(history, "nightly", "tests", None, ""), 2)
        self.assertEqual(results.baseline_ran(history, "review", "tests", None, ""), 1)
        self.assertIsNone(results.baseline_ran(history, "nightly", "other", None, ""))

    def test_the_baseline_is_a_run_of_all_tests(self):
        """A GREEN run that ran a selection by change is no baseline; one that ran all its tests (`all` or
        `recorded`) is."""
        history = [
            line("g1", "a", "pass", outcome=outcome.GREEN, selection="all"),
            line("g1", "b", "pass", outcome=outcome.GREEN, selection="all"),
            line("g1", "c", "pass", outcome=outcome.GREEN, selection="all"),
            line("g2", "a", "pass", outcome=outcome.GREEN, selection="changed"),
        ]
        self.assertEqual(results.baseline_ran(history, "nightly", "tests", None, ""), 3)
        history += [
            line("g3", "a", "pass", outcome=outcome.GREEN, selection="recorded"),
            line("g3", "b", "pass", outcome=outcome.GREEN, selection="recorded"),
        ]
        self.assertEqual(results.baseline_ran(history, "nightly", "tests", None, ""), 2)

    def test_lines_record_and_read_back(self):
        store = Store(pathlib.Path(tmpdir(self)))
        run = {"id": "r9", "context": "review"}
        entry = {
            "run": "tests-1",
            "job": "tests",
            "runner": "cpu",
            "target": "t1",
            "tier": "standard",
            "selection": "recorded",
        }
        tests = [
            {"module": "m", "test": "a", "status": "fail", "reason": "boom"},
            {"module": "m", "test": "b", "status": "pass"},
        ]
        verdict = {"outcome": outcome.GREEN, "passed_on_rerun": ["a"]}
        lines = results.history_lines(
            run, entry, tests, verdict, {("m", "a"): "pass", ("n", "a"): "fail"}
        )
        self.assertEqual(
            lines[0],
            {
                "run": "r9",
                "job_run": "tests-1",
                "job": "tests",
                "selection": "recorded",
                "context": "review",
                "runner": "cpu",
                "accelerator": "t1",
                "tier": "standard",
                "module": "m",
                "test": "a",
                "status": "fail",
                "reason": "boom",
                "rerun": "pass",
                "outcome": outcome.GREEN,
            },
        )
        self.assertIsNone(lines[1]["rerun"])
        flakes = results.flake_lines(run, entry, tests, verdict)
        self.assertEqual([(f["test"], f["reason"]) for f in flakes], [("a", "boom")])
        results.record(store, results.HISTORY, lines)
        results.record(store, results.FLAKES, flakes)
        self.assertEqual(results.history(store), lines)
        self.assertEqual(store.read_jsonl(f"testruns/{results.FLAKES}"), flakes)

    def test_compare(self):
        earlier = [
            line("n1", "streak", "pass"),
            line("n2", "streak", "fail"),
            line("n3", "streak", "fail"),
            line("n3", "fresh", "pass"),
            line("n3", "mended", "fail"),
            line("n3", "flaky", "pass"),
            line("n3", "other-tier", "fail", tier="big"),
        ]
        current = [
            line("n4", "streak", "fail"),
            line("n4", "fresh", "fail"),
            line("n4", "unseen", "error"),
            line("n4", "mended", "pass"),
            line("n4", "flaky", "fail", rerun="pass"),
            line("n4", "steady", "pass"),
            line("n4", "other-tier", "pass"),
        ]
        self.assertEqual(
            [(c["test"], c["mark"]) for c in results.compare(current, earlier)],
            [
                ("streak", "still failing since n2"),
                ("fresh", "new"),
                ("unseen", "new"),
                ("mended", "fixed"),
                ("flaky", "passed on rerun"),
            ],
        )


class TestReproduceAndStack(unittest.TestCase):
    def run_record(self):
        failure = {
            "module": "test_calc",
            "test": "divides",
            "status": "fail",
            "reason": "boom",
            "tail": ["x", "y"],
        }
        verdict = outcome.plain(outcome.RED, "1 failed: divides")
        verdict["failures"] = [failure]
        green = outcome.plain(outcome.GREEN)
        green.update(passed_on_rerun=["adds"], also_fail_on_base=["waits"])
        entries = [
            {
                "run": "tests-2",
                "job": "tests",
                "runner": "acc-a",
                "target": "t1",
                "shard": 2,
                "shards": 4,
                "owner": "team-a",
                "tier": "standard",
                "state": "done",
                "verdict": verdict,
                "kind": "test",
                "blocking": True,
                "gate": "blocking",
                "check": "test runs",
                "audit": False,
            },
            {
                "run": "other",
                "job": "other",
                "runner": "acc-a",
                "target": "t1",
                "shard": None,
                "shards": 1,
                "owner": "team-b",
                "tier": "",
                "state": "done",
                "verdict": green,
                "kind": "test",
                "blocking": True,
                "gate": "blocking",
                "check": "test runs",
                "audit": False,
            },
            {
                "run": "late",
                "job": "late",
                "runner": "acc-a",
                "target": "t1",
                "shard": None,
                "shards": 1,
                "owner": "team-b",
                "tier": "",
                "state": "done",
                "kind": "check",
                "blocking": True,
                "gate": "blocking",
                "check": "test runs",
                "audit": False,
                "verdict": outcome.plain(
                    outcome.INCOMPLETE, "blocked by tests-2 (RED)"
                ),
            },
        ]
        run = {
            "id": "20260102T030405Z-cccccccc-pr12",
            "context": "review",
            "pr": 12,
            "draft": False,
            "bypass": None,
            "shas": {"head": "c" * 40, "base": "b" * 40, "merge": "d" * 40},
            "counted_runners": ["acc-a"],
            "checks": ["test runs"],
            "not_placed": [],
            "jobs": entries,
        }
        return run, failure

    def test_a_reproduce_block(self):
        run, failure = self.run_record()
        steps = [
            {"name": "configure", "command": ["cmake", "-S", "."]},
            {"name": "test"},
        ]
        block = results.reproduce(
            run,
            run["jobs"][0],
            failure,
            ["ctest", "-R", "^divides$"],
            {"host": "v1", "kit": "2"},
            steps,
        )
        self.assertEqual(
            block,
            [
                "runner:   acc-a          owner: team-a",
                "commits:  head cccccccc  base bbbbbbbb  merge dddddddd",
                "merge:    git checkout bbbbbbbb && git merge --no-ff cccccccc",
                "pins:     host v1 · kit 2",
                "target:   t1       shard: 2 of 4",
                "configure: cmake -S .",
                "test:     ctest -R ^divides$",
                "last lines of its output:",
                "  x",
                "  y",
                "rerun:    rk tests repro 20260102T030405Z-cccccccc-pr12 divides",
            ],
        )

    def test_the_stack(self):
        run, _ = self.run_record()
        self.assertEqual(
            results.stack(run),
            [
                "review · 20260102T030405Z-cccccccc-pr12 · RED · gate FAIL",
                "review · acc-a · standard · test_calc · divides · boom · team-a",
                "",
                "Passed on rerun (counted as passed)",
                "acc-a · no tier · adds",
                "",
                "Also fails on base (not blocking)",
                "acc-a · no tier · waits",
                "",
                "Not passed",
                "late · INCOMPLETE · blocked by tests-2 (RED) · team-b",
            ],
        )


if __name__ == "__main__":
    unittest.main()
