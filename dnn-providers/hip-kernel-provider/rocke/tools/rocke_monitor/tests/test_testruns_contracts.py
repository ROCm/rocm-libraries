# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/formats.py, plans.py and settings.py: every file's format and edition, refused when unknown; a
plan's job defaults, exit-code tables, order, run names and refusals; the feature's settings, off unless they say on.
"""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib.testruns import formats, plans, settings  # noqa: E402

PLAN_INPUT = {
    "format": "testruns.plan_input",
    "edition": 1,
    "context": "review",
    "context_kind": "pull_request",
    "repository": "<org>/<repo>",
    "base_sha": "4f2c9e1d0a7b",
    "changed_files": ["src/a.cpp"],
    "runners": [
        {
            "name": "cpu",
            "accelerator": None,
            "blocking": True,
            "labels": {},
            "capabilities": {
                "os": "linux",
                "programs": ["git"],
                "resources": [{"name": "kit"}],
            },
        }
    ],
    "overrides": {"tier_at_least": None, "added_runners": []},
    "options": {"tiers": ["quick"]},
    "audit": False,
    "limits": {"max_job_minutes": 230},
}


def plan(*jobs, **extra):
    return formats.stamped("testruns.plan", {"jobs": list(jobs), **extra})


def job(name, **fields):
    return {"name": name, "kind": "check", "command": ["true"], **fields}


class TestFormats(unittest.TestCase):
    def test_every_point_example_reads(self):
        examples = {
            "testruns.plan_input": PLAN_INPUT,
            "testruns.plan": plan(
                job("lint", requirements={"os": "linux", "programs": ["git"]}),
                job(
                    "tests",
                    kind="test",
                    needs=["lint"],
                    results="junit",
                    shards={
                        "from_output": {"job": "lint", "file": "n.json", "count": "c"}
                    },
                    requirements={"accelerator": {"targets": ["t-a"], "devices": 1}},
                ),
                not_placed=[{"job": "w", "why": "needs windows"}],
            ),
            "testruns.preflight_input": {
                "format": "testruns.preflight_input",
                "edition": 1,
                "runner": "acc-a",
                "requirements": {"resources": [{"name": "kit", "owner": "account"}]},
                "work": "/w",
                "output": "/o",
            },
            "testruns.preflight": {
                "format": "testruns.preflight",
                "edition": 1,
                "verdict": "cannot_run_here",
                "cannot_run_here": {
                    "kind": "missing_capability",
                    "missing": ["program:docker"],
                },
            },
            "testruns.classify_input": {
                "format": "testruns.classify_input",
                "edition": 1,
                "job": "tests-t-a-2",
                "failures": [{"test": "A.b", "reason": "diff"}],
            },
            "testruns.classify": {
                "format": "testruns.classify",
                "edition": 1,
                "labels": [{"test": "A.b", "label": "test", "reason": "numeric"}],
            },
            "testruns.parse_input": {
                "format": "testruns.parse_input",
                "edition": 1,
                "job": "j",
                "output": "o",
            },
            "testruns.parse": {
                "format": "testruns.parse",
                "edition": 1,
                "refused": "unknown summary edition 3",
            },
            "testruns.prepare_input": {
                "format": "testruns.prepare_input",
                "edition": 1,
                "environment": "env",
                "component": {"name": "kit", "kind": "tree"},
                "pin": "p1",
                "into": "/s/kit/p1",
            },
            "testruns.prepare": {
                "format": "testruns.prepare",
                "edition": 1,
                "prepared": "/s/kit/p1",
                "bytes": 5,
            },
            "testruns.results": {
                "format": "testruns.results",
                "edition": 1,
                "complete": True,
                "selection": {
                    "tier": "standard",
                    "shard": [1, 4],
                    "selected": 3,
                    "total": 9,
                },
                "steps": [
                    {
                        "name": "test",
                        "verdict": "failed",
                        "exit_code": 1,
                        "junit": "junit/t.xml",
                    }
                ],
                "tests": [
                    {
                        "test": "A.b",
                        "status": "fail",
                        "base": "passes",
                        "properties": {"seed": "1"},
                    },
                    {"test": "A.c", "status": "skip", "reason": "needs 2"},
                ],
            },
        }
        for name, doc in examples.items():
            with self.subTest(name):
                self.assertEqual(formats.check(doc, name), [])
                self.assertIs(formats.read(doc, name), doc)
        self.assertEqual(
            set(examples) | {"testruns.check_input", "testruns.run_summary"},
            set(formats.EDITIONS),
        )

    def test_an_unknown_edition_is_refused(self):
        doc = dict(plan(job("a")), edition=2)
        with self.assertRaises(formats.Refused) as caught:
            formats.read(doc, "testruns.plan")
        self.assertIn(
            "edition: 2 is an edition the reader can't read (it reads 1)",
            caught.exception.problems[0],
        )
        self.assertTrue(formats.check(dict(doc, edition=True), "testruns.plan"))
        self.assertTrue(formats.check(dict(doc, edition="1"), "testruns.plan"))

    def test_an_unknown_field_is_refused_at_any_depth(self):
        doc = plan(job("a", requirements={"gpu": 1}), extra=1)
        self.assertEqual(
            formats.check(doc, "testruns.plan"),
            [
                "jobs[0].requirements.gpu: a field edition 1 does not have",
                "extra: a field edition 1 does not have",
            ],
        )

    def results_doc(self, **head):
        test = {"test": "adds", "status": "pass"}
        return {"format": "testruns.results", **head, "tests": [test]}

    def test_min_reader_at_most_the_highest_edition_is_read(self):
        """A document the repository writes, of a later edition, with min_reader at most the highest edition known:
        read at that edition, the keys it does not know passed over at any depth, its known fields still checked.
        """
        self.assertEqual(formats.REPOSITORY_WRITTEN, ("testruns.results",))
        self.assertEqual(formats.MIN_READER, "min_reader")
        doc = self.results_doc(edition=3, min_reader=1, added={"x": 1})
        doc["tests"][0]["added_too"] = True
        self.assertEqual(formats.check(doc, "testruns.results"), [])
        self.assertIs(formats.read(doc, "testruns.results"), doc)
        known = self.results_doc(edition=1, min_reader=1, added=1)
        self.assertEqual(formats.check(known, "testruns.results"), [])
        broken = self.results_doc(edition=3, min_reader=1, steps={})
        self.assertEqual(
            formats.check(broken, "testruns.results"), ["steps: should be a list"]
        )
        del broken["tests"]
        self.assertIn("tests: missing", formats.check(broken, "testruns.results"))

    def test_min_reader_above_the_highest_edition_is_refused(self):
        doc = self.results_doc(edition=4, min_reader=2)
        self.assertEqual(
            formats.check(doc, "testruns.results"),
            ["min_reader: 2 is above edition 1, the highest this monitor reads"],
        )
        for bad in (0, True, "1", None):
            with self.subTest(bad):
                self.assertEqual(
                    formats.check(
                        self.results_doc(edition=1, min_reader=bad), "testruns.results"
                    ),
                    [f"min_reader: {bad!r} should be a whole number from 1"],
                )

    def test_without_min_reader_only_known_editions_are_read(self):
        self.assertEqual(
            formats.check(self.results_doc(edition=2), "testruns.results"),
            ["edition: 2 is an edition the reader can't read (it reads 1)"],
        )
        self.assertEqual(
            formats.check(self.results_doc(edition=1, added=1), "testruns.results"),
            ["added: a field edition 1 does not have"],
        )

    def test_min_reader_only_where_the_repository_writes(self):
        """A format the monitor's own hooks write knows no min_reader: it is a field like any other."""
        self.assertEqual(
            formats.check(dict(plan(job("a")), min_reader=1), "testruns.plan"),
            ["min_reader: a field edition 1 does not have"],
        )
        self.assertTrue(
            formats.check(
                dict(plan(job("a")), edition=2, min_reader=1), "testruns.plan"
            )
        )

    def test_the_wrong_format_missing_fields_and_shapes(self):
        self.assertEqual(
            formats.check(plan(), "testruns.results"),
            ["format: 'testruns.plan', not testruns.results"],
        )
        self.assertEqual(
            formats.check(plan({"name": "a"}), "testruns.plan"),
            ["jobs[0].kind: missing", "jobs[0].command: missing"],
        )
        self.assertEqual(
            formats.check(dict(plan(), jobs={}), "testruns.plan"),
            ["jobs: should be a list"],
        )
        self.assertEqual(
            formats.check([], "testruns.plan"), ["testruns.plan: not an object"]
        )
        self.assertEqual(formats.check(plan(job("a", shards=4)), "testruns.plan"), [])
        with self.assertRaises(ValueError):
            formats.check({}, "testruns.nothing")

    def test_stamped_puts_the_format_first(self):
        doc = formats.stamped("testruns.parse", {"edition": 9, "refused": "x"})
        self.assertEqual(list(doc), ["format", "edition", "refused"])
        self.assertEqual(doc["edition"], 1)


class TestPlans(unittest.TestCase):
    def test_job_defaults(self):
        j = plans.job(job("a"))
        self.assertEqual(
            (j["gate"], j["check"], j["cwd"], j["results"]),
            ("blocking", "test runs", "{tree}", "exit"),
        )
        self.assertIsNone(j["selection"])
        self.assertEqual(plans.job(job("t", kind="test"))["selection"], "all")
        self.assertIsNone(plans.job(job("t", kind="test"))["selected_tests"])
        self.assertEqual(plans.SELECTIONS, ("all", "changed", "recorded"))
        self.assertEqual(plans.BASELINE_SELECTIONS, ("all", "recorded"))
        self.assertEqual(
            plans.job(job("a", gate="report", check=None))["check"], "test runs"
        )

    def test_a_shard_count_by_key_or_dotted_path(self):
        doc = {"generic": 2, "standard": {"f1": 4, "f2": 0}, "a.b": 5}
        self.assertEqual(plans.count_at(doc, "generic"), 2)
        self.assertEqual(plans.count_at(doc, "standard.f1"), 4)
        self.assertEqual(plans.count_at(doc, "a.b"), 5)
        for path in ("standard.f2", "standard", "standard.f3", "generic.x", "none"):
            with self.subTest(path), self.assertRaises((ValueError, KeyError)):
                plans.count_at(doc, path)
        for bad in (True, "3", 1.5):
            with self.subTest(bad), self.assertRaises(ValueError):
                plans.count_at({"n": bad}, "n")

    def test_exit_tables(self):
        default = plans.exit_table({}, plans.job(job("a")))
        self.assertEqual(plans.meaning(default, 0), ("passed", ""))
        self.assertEqual(plans.meaning(default, 1), ("failed", ""))
        self.assertEqual(plans.meaning(default, 3), ("incomplete", ""))
        self.assertEqual(plans.meaning(default, 77), ("cannot_run_here", ""))
        self.assertEqual(plans.meaning(default, 139), ("failed", "job exited 139"))
        self.assertEqual(
            plans.meaning(default, 0, killed="timed out"), ("incomplete", "timed out")
        )
        declared = {
            "exit_codes": {"0": "passed", "2": "cannot_run_here", "3": "ci_broken"}
        }
        table = plans.exit_table(declared, plans.job(job("a")))
        self.assertEqual(plans.meaning(table, 3), ("ci_broken", ""))
        self.assertEqual(plans.meaning(table, 77), ("failed", "job exited 77"))
        own = plans.exit_table(
            declared, plans.job(job("a", exit_codes={"5": "skipped"}))
        )
        self.assertEqual(own, {5: "skipped"})

    def test_time_limit(self):
        self.assertEqual(plans.time_limit_min(plans.job(job("a")), 230), 230)
        self.assertEqual(plans.time_limit_min(plans.job(job("a")), None), 240)
        self.assertEqual(
            plans.time_limit_min(plans.job(job("a", time_limit_min=90)), 230), 90
        )

    def test_placeholders_expanded(self):
        values = {
            "tree": "/t",
            "output_of:build": "/o/build",
            "label:family": "f1",
            "shard": "2",
        }
        self.assertEqual(
            plans.expand(
                "{tree}/x --out {output_of:build} -k {label:family}-{shard}", values
            ),
            "/t/x --out /o/build -k f1-2",
        )
        # The job script's own placeholders are left for it.
        self.assertEqual(
            plans.expand("{work}/a {output} {inputs} {python}", {}),
            "{work}/a {output} {inputs} {python}",
        )
        self.assertEqual(
            plans.expand("no {placeholders here", {}), "no {placeholders here"
        )
        for text in ("{base_tree}", "{label:other}", "{output_of:tests}"):
            with self.assertRaises(ValueError) as e:
                plans.expand(text, values)
            self.assertEqual(
                str(e.exception), f"{text}: no value for this placeholder here"
            )

    def test_order_and_names(self):
        jobs = [job("c", after=["b"]), job("b", needs=["a"]), job("a"), job("d")]
        self.assertEqual(plans.order(jobs), ["a", "b", "c", "d"])
        with self.assertRaises(ValueError):
            plans.order([job("a", needs=["b"]), job("b", after=["a"])])
        self.assertEqual(plans.run_name("tests", "t-a", 2), "tests-t-a-2")
        self.assertEqual(plans.run_name("lint"), "lint")
        self.assertEqual(
            plans.checks([job("a", check="integration"), job("b")]),
            ["test runs", "integration"],
        )

    def test_a_plan_that_stands(self):
        good = plan(
            job("build", kind="build"),
            job(
                "tests",
                kind="test",
                results="junit",
                needs=["build"],
                shards={
                    "from_output": {"job": "build", "file": "n.json", "count": "c"}
                },
                time_limit_min=90,
            ),
            job("sum", after=["tests"]),
        )
        self.assertEqual(plans.refusals(good, PLAN_INPUT), [])
        self.assertEqual(plans.refusals(plan(), PLAN_INPUT), [])

    def test_refused_plans(self):
        cases = {
            "a test job judged by its exit code": plan(job("t", kind="test")),
            "the name is repeated": plan(job("a"), job("a")),
            "needs or after names no job: x": plan(job("a", needs=["x"])),
            "form a loop": plan(job("a", needs=["b"]), job("b", after=["a"])),
            "which it doesn't need": plan(
                job("b"),
                job(
                    "t",
                    shards={"from_output": {"job": "b", "file": "f", "count": "c"}},
                    after=["b"],
                ),
            ),
            "the input asks for no audit": plan(job("a", audit=True)),
            "above max_job_minutes 230": plan(job("a", time_limit_min=231)),
            "gate 'block' is not one of": plan(job("a", gate="block")),
            "command is not an argument list": plan(job("a", command="make test")),
            "'maybe' is no meaning": plan(job("a"), exit_codes={"0": "maybe"}),
            "a selection: recorded job has no selected_tests": plan(
                job("t", kind="test", results="junit", selection="recorded")
            ),
            "selection 'some' is not one of all, changed, recorded": plan(
                job("t", kind="test", results="junit", selection="some")
            ),
            "artifacts names '../up', no path inside": plan(
                job("b", artifacts=["install/", "../up"])
            ),
            "artifacts names '/abs', no path inside": plan(
                job("b", artifacts=["/abs"])
            ),
            "artifacts is no list of paths": plan(job("b", artifacts="install")),
        }
        for words, bad in cases.items():
            with self.subTest(words):
                self.assertTrue(
                    any(words in p for p in plans.refusals(bad, PLAN_INPUT)),
                    plans.refusals(bad, PLAN_INPUT),
                )
        self.assertEqual(
            plans.refusals(plan(job("a", audit=True)), dict(PLAN_INPUT, audit=True)), []
        )
        recorded = job(
            "t",
            kind="test",
            results="junit",
            selection="recorded",
            selected_tests=["adds", "divides"],
        )
        self.assertEqual(plans.refusals(plan(recorded), PLAN_INPUT), [])
        kept = job("b", artifacts=["install/", "lib/x.so"])
        self.assertEqual(plans.refusals(plan(kept), PLAN_INPUT), [])
        self.assertEqual(
            [plans.inside(p) for p in ("install/", "a/./b", "a/../b", ".", "", 3)],
            ["install", "a/b", "b", None, None, None],
        )
        self.assertEqual(formats.check(plan(recorded), "testruns.plan"), [])


class TestSettings(unittest.TestCase):
    def test_off_unless_the_settings_say_on(self):
        self.assertFalse(settings.enabled({}))
        self.assertFalse(
            settings.enabled({"features": {"test_runs": {"enabled": "yes"}}})
        )
        self.assertTrue(
            settings.enabled({"features": {"test_runs": {"enabled": True}}})
        )
        self.assertEqual(settings.raw({"features": None}), {})

    def test_hooks_and_contexts(self):
        cfg = {
            "features": {
                "test_runs": {
                    "hooks": {"plan": "package:p.py", "parse": "repo:tools/parse.py"},
                    "runners": [
                        {"name": "cpu"},
                        {"name": "acc-a", "accelerator": "t-a"},
                        {"name": "acc-b"},
                    ],
                    "contexts": {
                        "review": {
                            "plan": "deploy:small.py",
                            "runners": ["cpu", "acc-a"],
                            "blocking_runners": ["cpu"],
                        },
                        "nightly": {
                            "enabled": True,
                            "runners": "all",
                            "non_blocking_runners": ["acc-b"],
                        },
                    },
                    "backends": {
                        "here": {"type": "local"},
                        "far": {
                            "type": "slurm",
                            "storage": {"allow_writable_parents": True},
                        },
                    },
                }
            }
        }
        self.assertEqual(settings.hook(cfg, "plan", "review"), "deploy:small.py")
        self.assertEqual(settings.hook(cfg, "plan", "nightly"), "package:p.py")
        self.assertIsNone(settings.hook(cfg, "classify"))
        with self.assertRaises(ValueError):
            settings.hook(cfg, "deploy")
        review = settings.context(cfg, "review")
        self.assertEqual(
            (review["kind"], review["enabled"], review["infra_retries"]),
            ("pull_request", False, 1),
        )
        self.assertEqual(settings.counted_runners(review), ["cpu"])
        nightly = settings.context(cfg, "nightly")
        self.assertEqual(nightly["runners"], ["cpu", "acc-a", "acc-b"])
        self.assertEqual(settings.counted_runners(nightly), ["cpu", "acc-a"])
        self.assertEqual(settings.context(cfg, "weekly")["infra_retries"], 3)
        runners = {r["name"]: r for r in settings.runners(cfg)}
        self.assertEqual(
            (runners["cpu"]["devices"], runners["acc-a"]["devices"]), (0, 1)
        )
        b = settings.backends(cfg)
        self.assertEqual(b["here"]["slots"], 1)
        self.assertFalse(b["here"]["storage"]["allow_writable_parents"])
        self.assertTrue(b["far"]["storage"]["allow_writable_parents"])
        self.assertNotIn("slots", b["far"])


if __name__ == "__main__":
    unittest.main()
