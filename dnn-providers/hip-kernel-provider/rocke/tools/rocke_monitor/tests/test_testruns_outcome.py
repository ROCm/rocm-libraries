# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/outcome.py: a job's verdict from every signal it gives, its test counts, and `outcome(run)` with
every headline, gate and commit status, per check.
"""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib.testruns import outcome as oc  # noqa: E402
from rkmon_lib.testruns import plans  # noqa: E402
from rkmon_lib.testruns import results as run_results  # noqa: E402

DEFAULT = dict(plans.DEFAULT_EXIT_CODES)
DECLARED = plans.exit_table(
    {
        "exit_codes": {
            "0": "passed",
            "1": "failed",
            "2": "cannot_run_here",
            "3": "ci_broken",
        }
    },
    {},
)


def check_job(**fields):
    return plans.job({"name": "lint", "kind": "check", "command": ["x"], **fields})


def test_job(**fields):
    return plans.job(
        {"name": "tests", "kind": "test", "command": ["x"], "results": "json", **fields}
    )


def results(*tests, **extra):
    return {
        "format": "testruns.results",
        "edition": 1,
        "complete": True,
        "tests": list(tests),
        **extra,
    }


def passing(n, prefix="T"):
    return [{"test": f"{prefix}{i}", "status": "pass"} for i in range(n)]


def failed(name, base="passes"):
    return {"test": name, "status": "fail", "base": base, "reason": "diff"}


class TestJudge(unittest.TestCase):
    def test_a_plain_verdict(self):
        block = {"kind": "missing_input", "job": "build"}
        v = oc.plain(oc.INCOMPLETE, "blocked by build (RED)", block)
        self.assertEqual(
            v,
            {
                "outcome": oc.INCOMPLETE,
                "reasons": ["blocked by build (RED)"],
                "notes": [],
                "counts": None,
                "failures": [],
                "also_fail_on_base": [],
                "passed_on_rerun": [],
                "cannot_run_here": block,
            },
        )
        self.assertEqual(oc.plain(oc.GREEN)["reasons"], [])
        self.assertEqual(
            set(
                oc.judge(test_job(), DEFAULT, exit_code=0, results=results(*passing(3)))
            ),
            set(v),
        )

    def test_every_exit_code_under_both_tables(self):
        cases = [
            (DEFAULT, 0, None, oc.GREEN, []),
            (DEFAULT, 1, None, oc.RED, []),
            (DEFAULT, 3, None, oc.INCOMPLETE, []),
            (DEFAULT, 77, None, oc.INCOMPLETE, ["refused by the job: no reason given"]),
            (DEFAULT, 139, None, oc.RED, ["job exited 139"]),
            (DEFAULT, 0, "timed out", oc.INCOMPLETE, ["timed out"]),
            (DECLARED, 0, None, oc.GREEN, []),
            (DECLARED, 1, None, oc.RED, []),
            (DECLARED, 3, None, oc.CI_BROKEN, []),
            (DECLARED, 2, None, oc.INCOMPLETE, ["refused by the job: no reason given"]),
            (DECLARED, 77, None, oc.RED, ["job exited 77"]),
            (DECLARED, 139, None, oc.RED, ["job exited 139"]),
            (DECLARED, 1, "cancelled", oc.INCOMPLETE, ["cancelled"]),
            ({0: "skipped"}, 0, None, oc.SKIPPED, []),
        ]
        for table, code, killed, want, reasons in cases:
            with self.subTest(table=table, code=code, killed=killed):
                v = oc.judge(check_job(), table, exit_code=code, killed=killed)
                self.assertEqual((v["outcome"], v["reasons"]), (want, reasons))
        v = oc.judge(check_job(), DEFAULT, exit_code=77)
        self.assertEqual(
            v["cannot_run_here"], {"kind": "refused_command", "reason": ""}
        )

    def test_cannot_run_here_by_kind(self):
        self.assertEqual(
            oc.cannot_run_here(
                {"kind": "missing_capability", "missing": ["program:docker"]}
            ),
            (oc.CANNOT_RUN_HERE, "missing: program:docker"),
        )
        self.assertEqual(
            oc.cannot_run_here({"kind": "missing_input", "job": "build"}),
            (oc.INCOMPLETE, "input from build missing"),
        )
        self.assertEqual(
            oc.cannot_run_here({"kind": "refused_command", "reason": "shard 5 of 4"}),
            (oc.INCOMPLETE, "refused by the job: shard 5 of 4"),
        )
        self.assertEqual(
            oc.cannot_run_here({}),
            (oc.INCOMPLETE, "refused by the job: no reason given"),
        )
        block = {"kind": "missing_capability", "missing": ["resource:kit"]}
        v = oc.judge(
            test_job(), DEFAULT, exit_code=77, results=results(cannot_run_here=block)
        )
        self.assertEqual(
            (v["outcome"], v["cannot_run_here"]), (oc.CANNOT_RUN_HERE, block)
        )
        v = oc.judge(
            check_job(),
            DEFAULT,
            preflight={"verdict": "cannot_run_here", "cannot_run_here": block},
        )
        self.assertEqual(v["outcome"], oc.CANNOT_RUN_HERE)
        v = oc.judge(
            check_job(), DEFAULT, preflight={"verdict": "broken", "reason": "no device"}
        )
        self.assertEqual(
            (v["outcome"], v["reasons"]),
            (oc.INCOMPLETE, ["preflight broken: no device"]),
        )

    def test_steps_that_disagree_take_the_most_severe(self):
        steps = [
            {"name": "configure", "verdict": "ci_broken"},
            {"name": "test", "verdict": "failed"},
        ]
        v = oc.judge(
            test_job(), DEFAULT, exit_code=0, results=results(*passing(5), steps=steps)
        )
        self.assertEqual(
            (v["outcome"], v["reasons"]), (oc.CI_BROKEN, ["step configure: ci_broken"])
        )
        v = oc.judge(
            test_job(), DEFAULT, exit_code=0, results=results(failed("A"), *passing(5))
        )
        self.assertEqual((v["outcome"], v["reasons"]), (oc.RED, ["1 failed: A"]))
        v = oc.judge(
            test_job(), DECLARED, exit_code=3, results=results(failed("A"), *passing(5))
        )
        self.assertEqual(v["outcome"], oc.CI_BROKEN)
        v = oc.judge(
            test_job(),
            DEFAULT,
            exit_code=0,
            results=results(*passing(5), complete=False),
        )
        self.assertEqual(
            (v["outcome"], v["reasons"]), (oc.INCOMPLETE, ["results incomplete"])
        )
        v = oc.judge(
            test_job(),
            DEFAULT,
            exit_code=0,
            results=None,
            results_problem="results unreadable",
        )
        self.assertEqual(
            (v["outcome"], v["reasons"]), (oc.INCOMPLETE, ["results unreadable"])
        )

    def test_failures_that_also_fail_on_base_pass(self):
        r = results(failed("A", base="fails"), failed("B", base="fails"), *passing(5))
        v = oc.judge(test_job(), DEFAULT, exit_code=1, results=r, baseline_ran=7)
        self.assertEqual(
            (v["outcome"], v["notes"]), (oc.GREEN, ["2 also fail on base"])
        )
        self.assertEqual(v["also_fail_on_base"], ["A", "B"])
        v = oc.judge(
            test_job(),
            DEFAULT,
            exit_code=1,
            results=dict(r, tests=r["tests"] + [failed("C")]),
        )
        self.assertEqual((v["outcome"], v["reasons"]), (oc.RED, ["1 failed: C"]))

    def test_a_test_that_passed_on_its_rerun_passes(self):
        r = results(failed("A"), *passing(5))
        v = oc.judge(
            test_job(),
            DEFAULT,
            exit_code=1,
            results=r,
            reruns={("", "A"): "pass"},
            baseline_ran=6,
        )
        self.assertEqual((v["outcome"], v["notes"]), (oc.GREEN, ["passed on rerun: A"]))
        v = oc.judge(
            test_job(), DEFAULT, exit_code=1, results=r, reruns={("", "A"): "fail"}
        )
        self.assertEqual(v["outcome"], oc.RED)

    def test_a_rerun_counts_for_the_test_of_its_module_only(self):
        r = results(
            dict(failed("test_x"), module="mod_a"),
            dict(failed("test_x"), module="mod_b"),
            *passing(4),
        )
        again = {("mod_a", "test_x"): "fail", ("mod_b", "test_x"): "pass"}
        v = oc.judge(
            test_job(), DEFAULT, exit_code=1, results=r, reruns=again, baseline_ran=6
        )
        self.assertEqual((v["outcome"], v["reasons"]), (oc.RED, ["1 failed: test_x"]))
        self.assertEqual(
            [(t["module"], t["test"]) for t in v["failures"]], [("mod_a", "test_x")]
        )
        self.assertEqual(v["passed_on_rerun"], ["test_x"])
        run = {"id": "r1", "context": "review"}
        entry = {"run": "tests", "runner": "cpu"}
        flakes = run_results.flake_lines(run, entry, r["tests"], v)
        self.assertEqual(
            [(f["module"], f["test"]) for f in flakes], [("mod_b", "test_x")]
        )

    def test_counts(self):
        def judged(tests, **kw):
            return oc.judge(
                test_job(**kw.pop("job", {})),
                DEFAULT,
                exit_code=0,
                results=results(*tests, **kw.pop("res", {})),
                **kw,
            )

        v = judged([])
        self.assertEqual((v["outcome"], v["reasons"]), (oc.PARTIAL, ["ran 0 tests"]))
        v = judged(passing(120), baseline_ran=812)
        self.assertEqual(
            (v["outcome"], v["reasons"]), (oc.PARTIAL, ["ran 120; last green ran 812"])
        )
        self.assertEqual(judged(passing(700), baseline_ran=812)["outcome"], oc.GREEN)
        v = judged(passing(3))
        self.assertEqual((v["outcome"], v["notes"]), (oc.GREEN, ["no baseline yet"]))
        v = judged(passing(3), res={"selection": {"selected": 10}})
        self.assertEqual(
            (v["outcome"], v["reasons"]), (oc.PARTIAL, ["ran 3 of 10 selected"])
        )
        v = judged(passing(3), job={"expect_tests": 10})
        self.assertEqual(v["reasons"], ["ran 3 of 10 selected"])
        v = judged(passing(4) + [{"test": "S", "status": "skip", "reason": "r"}] * 5)
        self.assertEqual(v["reasons"], ["skipped 5 of 9"])
        v = judged(passing(4) + [{"test": "S", "status": "skip"}])
        self.assertEqual(v["reasons"], ["a skip has no reason: S"])
        self.assertEqual(v["counts"]["ran"], 4)

    def test_a_changed_selection_is_checked_against_its_selected_count_not_the_baseline(
        self,
    ):
        job = {"selection": "changed"}
        v = oc.judge(
            test_job(**job),
            DEFAULT,
            exit_code=0,
            results=results(*passing(10), selection={"selected": 10}),
            baseline_ran=800,
        )
        self.assertEqual((v["outcome"], v["notes"]), (oc.GREEN, []))
        v = oc.judge(
            test_job(**job),
            DEFAULT,
            exit_code=0,
            results=results(*passing(10), selection={"selected": 20}),
            baseline_ran=10,
        )
        self.assertEqual(v["reasons"], ["ran 10 of 20 selected"])

    def test_a_recorded_selection_is_checked_against_the_baseline_like_all(self):
        """A `recorded` job runs all its tests: a big drop from the baseline is PARTIAL, as for `all`."""
        for selection in ("all", "recorded"):
            with self.subTest(selection):
                job = test_job(selection=selection, selected_tests=["t0"])
                v = oc.judge(
                    job,
                    DEFAULT,
                    exit_code=0,
                    results=results(*passing(120)),
                    baseline_ran=812,
                )
                self.assertEqual(
                    (v["outcome"], v["reasons"]),
                    (oc.PARTIAL, ["ran 120; last green ran 812"]),
                )
                self.assertEqual(
                    oc.count_problem({"ran": 700, "skip": 0}, None, selection, 812),
                    ("", ""),
                )
        self.assertEqual(
            oc.count_problem({"ran": 120, "skip": 0}, None, "changed", 812), ("", "")
        )


def entry(run, outcome=None, state="done", runner="cpu", **fields):
    verdict = None
    if outcome:
        verdict = {
            "outcome": outcome,
            "reasons": fields.pop("reasons", []),
            "notes": [],
            "counts": fields.pop("counts", None),
            "failures": fields.pop("failures", []),
            "also_fail_on_base": fields.pop("base", []),
            "passed_on_rerun": fields.pop("rerun", []),
        }
    return {
        "run": run,
        "job": run,
        "runner": runner,
        "kind": "test",
        "owner": "<owner A>",
        "gate": "blocking",
        "check": "test runs",
        "audit": False,
        "selection": "all",
        "selection_reason": "",
        "state": state,
        "verdict": verdict,
        **fields,
    }


def run(*jobs, **extra):
    return {
        "draft": False,
        "bypass": None,
        "counted_runners": ["cpu", "acc-a"],
        "jobs": list(jobs),
        **extra,
    }


class TestOutcome(unittest.TestCase):
    def test_every_headline(self):
        green = entry("a", oc.GREEN)
        cases = [
            (run(green, draft=True), oc.DRAFT, oc.PENDING),
            (
                run(entry("a", oc.RED), bypass={"reason": "urgent fix"}),
                oc.BYPASSED,
                oc.PASS,
            ),
            (run(green, entry("b", state="running")), oc.RUNNING, oc.PENDING),
            (run(green, entry("b", oc.RED)), oc.RED, oc.FAIL),
            (run(green, entry("b", oc.CI_BROKEN)), oc.CI_BROKEN, oc.PENDING),
            (
                run(green, entry("b", oc.INCOMPLETE, reasons=["timed out"])),
                oc.INCOMPLETE,
                oc.PENDING,
            ),
            (run(green, entry("b", state="not_run")), oc.INCOMPLETE, oc.PENDING),
            (
                run(green, entry("b", oc.PARTIAL, reasons=["ran 0 tests"])),
                oc.PARTIAL,
                oc.PENDING,
            ),
            (run(green, entry("w", oc.RED, gate="warning")), oc.WARNING, oc.PASS),
            (run(green), oc.GREEN, oc.PASS),
            (run(), oc.NOTHING_TO_RUN, oc.PASS),
            (run(entry("s", oc.SKIPPED)), oc.NOTHING_TO_RUN, oc.PASS),
        ]
        for r, headline, gate in cases:
            with self.subTest(headline):
                got = oc.outcome(r)
                self.assertEqual((got["headline"], got["gate"]), (headline, gate))
        self.assertEqual(oc.outcome(None)["headline"], oc.NOT_RUN)
        self.assertEqual(oc.outcome(None, draft=True)["headline"], oc.DRAFT)
        self.assertEqual(oc.outcome(None)["gate"], oc.PENDING)

    def test_red_with_ci_broken_beside_fails_and_shows_both(self):
        got = oc.outcome(
            run(entry("a", oc.RED, failures=[{"test": "A"}]), entry("b", oc.CI_BROKEN))
        )
        self.assertEqual(
            (got["gate"], got["headline"], got["beside"]),
            (oc.FAIL, oc.RED, [oc.CI_BROKEN]),
        )
        self.assertEqual(
            got["checks"]["test runs"]["status"],
            {"state": "failure", "description": "1 failed: A"},
        )

    def test_bypass_shows_what_the_run_found(self):
        got = oc.outcome(run(entry("a", oc.RED), bypass={"reason": "urgent fix"}))
        check = got["checks"]["test runs"]
        self.assertEqual(check["beside"], [oc.RED])
        self.assertEqual(
            check["status"],
            {"state": "success", "description": "bypassed by admin: urgent fix"},
        )

    def test_only_counted_jobs_hold_the_gate(self):
        listed = [
            entry("w", oc.RED, gate="warning", runner="acc-b"),
            entry("r", oc.RED, gate="report"),
            entry("n", oc.RED, runner="acc-b"),
            entry("x", oc.RED, audit=True, failures=[{"test": "Out"}]),
        ]
        got = oc.outcome(run(entry("a", oc.GREEN), *listed))
        self.assertEqual((got["gate"], got["headline"]), (oc.PASS, oc.GREEN))
        shown = got["checks"]["test runs"]["shown"]
        self.assertEqual([j["run"] for j in shown["report"]], ["r"])
        self.assertEqual([j["run"] for j in shown["non_blocking"]], ["w", "n"])
        self.assertEqual([j["run"] for j in shown["audit"]], ["x"])
        self.assertEqual(shown["audit_failures"], [{"test": "Out"}])

    def test_planned_but_not_run_holds_the_gate(self):
        got = oc.outcome(run(entry("a", oc.GREEN), entry("b", state="not_run")))
        check = got["checks"]["test runs"]
        self.assertEqual(check["gate"], oc.PENDING)
        self.assertEqual(
            check["status"],
            {"state": "error", "description": "incomplete: planned, not run: b"},
        )
        self.assertEqual([j["run"] for j in check["shown"]["not_run"]], ["b"])

    def test_two_checks_each_failing_only_its_own(self):
        tests_red = run(
            entry("tests", oc.RED),
            entry("consumer", oc.GREEN, check="integration"),
            checks=["test runs", "integration"],
        )
        got = oc.outcome(tests_red)
        self.assertEqual(got["checks"]["test runs"]["gate"], oc.FAIL)
        self.assertEqual(got["checks"]["integration"]["gate"], oc.PASS)
        self.assertEqual(got["gate"], oc.FAIL)
        consumer_red = run(
            entry("tests", oc.GREEN), entry("consumer", oc.RED, check="integration")
        )
        got = oc.outcome(consumer_red)
        self.assertEqual(
            (got["checks"]["test runs"]["gate"], got["checks"]["integration"]["gate"]),
            (oc.PASS, oc.FAIL),
        )
        self.assertEqual(got["gate"], oc.FAIL)
        one_pending = run(
            entry("tests", oc.GREEN),
            entry("consumer", oc.INCOMPLETE, check="integration"),
        )
        self.assertEqual(oc.outcome(one_pending)["gate"], oc.PENDING)
        both = run(
            entry("tests", oc.GREEN), entry("consumer", oc.GREEN, check="integration")
        )
        self.assertEqual(oc.outcome(both)["gate"], oc.PASS)
        only_integration = oc.outcome(
            run(entry("consumer", oc.GREEN, check="integration"))
        )
        self.assertEqual(
            only_integration["checks"]["test runs"]["headline"], oc.NOTHING_TO_RUN
        )

    def test_statuses(self):
        def status(*jobs, **extra):
            return oc.outcome(run(*jobs, **extra))["checks"]["test runs"]["status"]

        self.assertEqual(
            status(entry("a", oc.GREEN), entry("b", state="queued")),
            {"state": "pending", "description": "running: 1 of 2 jobs done"},
        )
        self.assertEqual(
            status(entry("a", oc.GREEN, rerun=["A"])),
            {"state": "success", "description": "passed · passed on rerun: 1"},
        )
        self.assertEqual(
            status(), {"state": "success", "description": "nothing to run"}
        )
        self.assertEqual(
            status(entry("a", oc.RED)),
            {"state": "failure", "description": "1 failed: a"},
        )
        self.assertEqual(
            status(entry("a", oc.CI_BROKEN)),
            {"state": "error", "description": "CI broken: a"},
        )
        self.assertEqual(
            status(entry("a", oc.PARTIAL, reasons=["ran 0 tests"])),
            {"state": "error", "description": "partial: a: ran 0 tests"},
        )
        self.assertIsNone(status(entry("a", oc.GREEN), draft=True))
        long = status(entry("a", oc.INCOMPLETE, reasons=["x" * 300]))
        self.assertEqual(len(long["description"]), oc.STATUS_MAX)

    def test_shown(self):
        counts = {
            "pass": 5,
            "fail": 1,
            "error": 0,
            "skip": 0,
            "ran": 6,
            "selected": 6,
            "total": 30,
        }
        got = oc.outcome(
            run(
                entry(
                    "a",
                    oc.RED,
                    counts=counts,
                    selection="changed",
                    base=["B"],
                    rerun=["R"],
                ),
                entry(
                    "c",
                    oc.GREEN,
                    selection_reason="not mapped",
                    counts=dict(counts, fail=0),
                ),
                entry("d", oc.INCOMPLETE, reasons=["blocked by a (RED)"]),
                entry(
                    "e",
                    oc.GREEN,
                    counts=dict(counts, fail=0),
                    selection="recorded",
                    recorded_selection=4,
                ),
                not_placed=[{"job": "win", "why": "needs windows"}],
            )
        )
        shown = got["checks"]["test runs"]["shown"]
        self.assertEqual(
            shown["selection"],
            [
                "ran 6 of 30 tests, selected by change",
                "all tests, 4 selected by change (recorded)",
                "all tests: not mapped",
            ],
        )
        self.assertEqual(
            shown["runners"]["cpu"], {"passed": 15, "failed": 1, "jobs": 4}
        )
        self.assertEqual([j["run"] for j in shown["blocked"]], ["d"])
        self.assertEqual(shown["not_placed"], [{"job": "win", "why": "needs windows"}])
        self.assertEqual(
            (shown["passed_on_rerun"], shown["also_fail_on_base"]), (["R"], ["B"])
        )


if __name__ == "__main__":
    unittest.main()
