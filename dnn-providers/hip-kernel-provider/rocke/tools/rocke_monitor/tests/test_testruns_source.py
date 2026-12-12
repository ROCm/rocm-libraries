# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/source.py, test runs as a test results source: the newest run of a head against a base ref,
each check's gate, headline, counts and failure stack; nothing with the feature off or no run; and, beside a made-up
second source, a check moved from test runs to it by the setting `test_results` alone.
"""

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib import extensions, test_results  # noqa: E402
from rkmon_lib.store import Store  # noqa: E402
from rkmon_lib.test_results import Result  # noqa: E402
from rkmon_lib.testruns import outcome, plans, plugin, runs, source  # noqa: E402

HEAD, BASE = "c" * 40, "b" * 40


def entry(name, check, verdict, runner="cpu"):
    return {
        "run": name,
        "job": name,
        "runner": runner,
        "owner": "team-a",
        "tier": "",
        "state": "done",
        "kind": "test",
        "gate": "blocking",
        "check": check,
        "audit": False,
        "verdict": verdict,
    }


def verdict(found, counts, failures=()):
    v = outcome.plain(found)
    v["counts"] = counts
    v["failures"] = list(failures)
    return v


def run_record(rid, head=HEAD, base_branch="develop", red=True):
    tiles = (
        verdict(
            outcome.RED,
            {"pass": 3, "fail": 1, "error": 0, "skip": 0, "ran": 4},
            [{"module": "m", "test": "tiles_wide", "reason": "boom"}],
        )
        if red
        else verdict(
            outcome.GREEN, {"pass": 4, "fail": 0, "error": 0, "skip": 0, "ran": 4}
        )
    )
    return {
        "id": rid,
        "context": "review",
        "pr": 7,
        "shas": {"head": head, "base": BASE, "base_branch": base_branch},
        "started": "2026-01-02T03:04:05+00:00",
        "ended": "2026-01-02T03:14:05+00:00",
        "draft": False,
        "bypass": None,
        "counted_runners": ["cpu"],
        "checks": ["test runs", "tiles"],
        "not_placed": [],
        "plan": {"exit_codes": None, "jobs": []},
        "jobs": [
            entry(
                "unit",
                "test runs",
                verdict(
                    outcome.GREEN,
                    {"pass": 5, "fail": 0, "error": 0, "skip": 1, "ran": 5},
                ),
            ),
            entry(
                "more",
                "test runs",
                verdict(
                    outcome.GREEN,
                    {"pass": 2, "fail": 0, "error": 0, "skip": 0, "ran": 2},
                ),
            ),
            entry(
                "audit",
                "test runs",
                verdict(
                    outcome.GREEN,
                    {"pass": 9, "fail": 0, "error": 0, "skip": 0, "ran": 9},
                ),
                runner="elsewhere",
            ),
            entry("tiles", "tiles", tiles),
        ],
        "needs_you": [],
    }


ON = {"features": {"test_runs": {"enabled": True}}}


class Source(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(pathlib.Path(tmp.name))

    def save(self, *records):
        for r in records:
            runs.save(self.store, r)


class TestSource(Source):
    def test_the_name_and_the_plugin(self):
        self.assertEqual(plugin.SOURCE_NAME, "test_runs")
        added = extensions.entries("sources")[plugin.SOURCE_NAME]
        self.assertIs(added.results, plugin.results)
        self.save(run_record("r1"))
        self.assertEqual(
            plugin.results(ON, self.store, HEAD, "develop"),
            source.results(ON, self.store, HEAD, "develop"),
        )

    def test_head_of(self):
        self.assertEqual(source.head_of(run_record("r1")), HEAD)
        nightly = {"shas": {"base": BASE, "base_branch": "develop"}}
        self.assertEqual(source.head_of(nightly), BASE)
        self.assertEqual(source.head_of({}), "")

    def test_latest_is_the_newest_run_of_the_head_and_base_ref(self):
        self.assertIsNone(source.latest(self.store, HEAD, "develop"))
        self.save(
            run_record("r1"),
            run_record("r2", red=False),
            run_record("r3", head="d" * 40),
            run_record("r4", base_branch="release"),
        )
        self.assertEqual(source.latest(self.store, HEAD, "develop")["id"], "r2")
        self.assertEqual(source.latest(self.store, HEAD, "release")["id"], "r4")
        self.assertIsNone(source.latest(self.store, "e" * 40, "develop"))

    def test_counts_sum_the_counted_jobs(self):
        run = run_record("r1")
        self.assertEqual(
            source.counts(run, "test runs"),
            {"pass": 7, "fail": 0, "error": 0, "skip": 1, "ran": 7},
        )
        self.assertEqual(source.counts(run, "nothing"), {})

    def test_results_per_check(self):
        self.save(run_record("r1"))
        got = source.results(ON, self.store, HEAD, "develop")
        self.assertEqual(sorted(got), ["test runs", "tiles"])
        self.assertEqual(got["test runs"].gate, outcome.PASS)
        self.assertEqual(got["test runs"].headline, outcome.GREEN)
        self.assertEqual(got["tiles"].gate, outcome.FAIL)
        self.assertEqual(got["tiles"].headline, outcome.RED)
        self.assertEqual(got["tiles"].counts["fail"], 1)
        self.assertEqual(
            got["tiles"].stack,
            [
                "review · r1 · RED · gate FAIL",
                "review · cpu · no tier · m · tiles_wide · boom · team-a",
            ],
        )
        self.assertEqual(got["test runs"].stack, ["review · r1 · GREEN · gate PASS"])
        self.assertEqual(got["tiles"].links, [])

    def test_nothing_with_the_feature_off(self):
        self.save(run_record("r1"))
        for cfg in ({}, {"features": {"test_runs": {"enabled": False}}}):
            self.assertEqual(source.results(cfg, self.store, HEAD, "develop"), {})

    def test_pending_not_run_with_no_run(self):
        self.save(run_record("r1"))
        for head, base_ref in (("e" * 40, "develop"), (HEAD, "main")):
            got = source.results(ON, self.store, head, base_ref)
            self.assertEqual(
                got,
                {
                    plans.CONTEXT_CHECK: Result(
                        outcome.PENDING, outcome.NOT_RUN, {}, [], []
                    )
                },
            )
            cfg = dict(ON, test_results={"default_source": "test_runs"})
            gate = test_results.answer(cfg, self.store, head, base_ref)
            self.assertEqual(
                [(r.gate, r.headline) for r in gate.values()],
                [(test_results.PENDING, test_results.NOT_RUN)],
            )


class TestBesideAnotherSource(Source):
    """The interface with test runs and a made-up second source: a check moved between them by the setting alone."""

    def setUp(self):
        super().setUp()
        other = {"tiles": Result("PASS", "GREEN", {"ran": 8}, [], [])}
        extensions.add(
            "sources",
            "other_ci",
            test_results.Source(lambda cfg, store, head, base_ref: dict(other)),
        )
        self.addCleanup(extensions.remove, "sources", "other_ci")
        self.save(run_record("r1"))

    def answer(self, setting):
        cfg = dict(ON, test_results=setting)
        return test_results.answer(cfg, self.store, HEAD, "develop")

    def test_test_runs_alone(self):
        got = self.answer({"default_source": "test_runs"})
        self.assertEqual(got["tiles"].gate, "FAIL")
        self.assertEqual(got["test runs"].gate, "PASS")

    def test_a_check_moved_to_the_other_source(self):
        got = self.answer(
            {"default_source": "test_runs", "sources": {"tiles": "other_ci"}}
        )
        self.assertEqual(got["tiles"], Result("PASS", "GREEN", {"ran": 8}, [], []))
        self.assertEqual(got["test runs"].headline, outcome.GREEN)

    def test_the_other_source_alone_and_test_runs_for_the_gap(self):
        got = self.answer(
            {"default_source": "other_ci", "sources": {"test runs": "test_runs"}}
        )
        self.assertEqual(sorted(got), ["test runs", "tiles"])
        self.assertEqual(got["tiles"].counts, {"ran": 8})
        self.assertEqual(got["test runs"].counts["ran"], 7)

    def test_no_source_set_reads_nothing(self):
        self.assertEqual(self.answer({}), {})


if __name__ == "__main__":
    unittest.main()
