# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/ci_scope.py and tools/ci_scope.py: what the CI at a PR's head covers of what the PR changes (the rules
NO_TESTS, BASE and ARCH), on made-up check runs, job logs and a small made-up repository. gh is faked; no network.
"""

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib import ci_scope, gh, paths  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
from tree_repo import commit, g  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ci_scope_tool", ROOT / "tools" / "ci_scope.py"
)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

K = "prov/kit"
PAT = re.compile("kit|dnn", re.I)
T94 = "Linux / Test gfx94X / Test kit (shard 1/2) (gfx94X)"
T94B = "Linux / Test gfx94X / Test kit (shard 2/2) (gfx94X)"
T950 = "Linux / Test gfx950 / Test kit (shard 1/2) (gfx950)"
DNN = "Linux / Test gfx94X / Test dnn-samples (gfx94X)"
BUILD = "Linux / Build gfx94X"
SUPER = "Superbuild kit"


def job(
    name: str, job_id: int = 1, conclusion: str = "success", status: str = "completed"
) -> dict:
    done = status == "completed"
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion if done else "-",
        "started": "2026-01-05T10:00:00Z",
        "completed": "2026-01-05T11:00:00Z" if done else "",
        "url": f"https://github.com/ROCm/r/actions/runs/1/job/{job_id}",
    }


def latest(*runs: dict) -> dict:
    return {r["name"]: r for r in runs}


class TestArches(unittest.TestCase):
    def test_arch_tokens_in_paths_and_job_names(self):
        for text, want in (
            ("Linux / Test gfx94X-dcgpu / Test kit (gfx94X-dcgpu)", {"gfx94x"}),
            ("a/gfx90a/b.py", {"gfx90a"}),
            ("kernels/gfx942_tuning.py", {"gfx942"}),
            ("IntegrationGpuGfx950Conv.cpp", {"gfx950"}),
            ("TestGfx1250Geometry.cpp", {"gfx1250"}),
            ("Windows (gfx110X-all)", {"gfx110x"}),
            ("gfx11-generic", {"gfx11"}),
            ("configure_gfx", set()),
            ("hipgfx942", set()),  # inside a lower-case word: no token
            ("gfx1151w", set()),
        ):
            with self.subTest(text=text):
                self.assertEqual(ci_scope.arch_tokens(text), want)

    def test_a_family_covers_the_arches_it_starts(self):
        self.assertTrue(ci_scope.covers("gfx942", "gfx942"))
        self.assertTrue(ci_scope.covers("gfx94x", "gfx942"))
        self.assertTrue(ci_scope.covers("gfx110x", "gfx1100"))
        self.assertFalse(ci_scope.covers("gfx110x", "gfx1151"))
        self.assertFalse(ci_scope.covers("gfx950", "gfx942"))
        self.assertTrue(
            ci_scope.covers("gfx1151", "gfx11")
        )  # a short token: any arch it starts
        self.assertTrue(
            ci_scope.covers("gfx942", "gfx94x")
        )  # a job on one arch of a family runs the family's code


class TestNames(unittest.TestCase):
    def test_the_project_and_its_names(self):
        self.assertEqual(ci_scope.project(K), "prov")
        self.assertEqual(ci_scope.project("kit"), "kit")
        self.assertEqual(ci_scope.own_names("prov/hip-kit"), ("hipkit", "prov"))
        self.assertEqual(ci_scope.own_names("kit"), ("kit",))
        self.assertEqual(ci_scope.module_name("a/b/helpers.py"), "helpers")
        self.assertEqual(ci_scope.module_name("a/common/__init__.py"), "common")

    def test_the_test_pattern_is_the_configurations_without_regard_to_case(self):
        self.assertTrue(
            ci_scope.test_pattern({"develop_rocke_job_pattern": "kit"}).search(
                "Test KIT"
            )
        )
        self.assertTrue(
            ci_scope.test_pattern({"develop_rocke_job_pattern": ""}).search("any job")
        )

    def test_the_facts_file_is_read_only_for_its_head(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"paths": {"working_dir": d}}
            self.assertIsNone(ci_scope.read_facts(cfg, 7, "a" * 40))
            p = ci_scope.facts_path(cfg, 7)
            self.assertEqual(
                p,
                pathlib.Path(
                    paths.get(cfg, "workers"), "pr7", "checks", ci_scope.FACTS
                ),
            )
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"head": "a" * 40, "in_scope": True}))
            self.assertEqual(ci_scope.read_facts(cfg, 7, "a" * 40)["in_scope"], True)
            self.assertIsNone(ci_scope.read_facts(cfg, 7, "b" * 40))
            p.write_text("not json")
            self.assertIsNone(ci_scope.read_facts(cfg, 7, "a" * 40))
            self.assertEqual(
                ci_scope.cache_dir(cfg), str(pathlib.Path(d, "cache", "ci_scope"))
            )


class TestReach(unittest.TestCase):
    """A shared C++ header and a shared Python module, the arch-named files that include or import them, and files
    that only look alike."""

    FILES = {
        "prov/shared/geom.hpp": "struct Geom {};\n",
        "prov/gfx950/engine.cpp": '#include "shared/geom.hpp"\n',
        "prov/gfx942/other.cpp": "#include <geom.hpp>\n",
        "prov/gfx1100/alike.cpp": '#include "elsewhere/geom.hpp"\n',
        "prov/common/helpers.py": "X = 1\n",
        "prov/gfx950/kern.py": "from common import helpers\n",
        "prov/gfx942/kern2.py": "y = helpers.X  # not an import\n",
        "other/gfx1250/far.cpp": '#include "shared/geom.hpp"\n',
    }

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        g(cls.tmp.name, "init", "-q")
        cls.sha = commit(cls.tmp.name, cls.FILES, "files")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_includers_in_the_tree_at_a_commit_and_in_the_working_tree(self):
        shared = ["prov/shared/geom.hpp", "prov/common/helpers.py"]
        want = {
            "prov/shared/geom.hpp": ["prov/gfx942/other.cpp", "prov/gfx950/engine.cpp"],
            "prov/common/helpers.py": ["prov/gfx950/kern.py"],
        }
        self.assertEqual(
            ci_scope.includers(self.tmp.name, "prov", shared, rev=self.sha), want
        )
        self.assertEqual(ci_scope.includers(self.tmp.name, "prov", shared), want)
        self.assertEqual(ci_scope.includers(self.tmp.name, "prov", []), {})

    def test_reach_the_arches_a_change_names_or_its_includers_name(self):
        changed = [
            "prov/shared/geom.hpp",
            "prov/common/helpers.py",
            "prov/gfx1100/alike.cpp",
            "other/gfx1250/far.cpp",
        ]
        shared = ci_scope.shared_files(changed, "prov")
        self.assertEqual(shared, ["prov/shared/geom.hpp", "prov/common/helpers.py"])
        incl = ci_scope.includers(self.tmp.name, "prov", shared, rev=self.sha)
        self.assertEqual(
            ci_scope.reach(changed, "prov", incl),
            {
                "gfx1100": [["prov/gfx1100/alike.cpp", "prov/gfx1100/alike.cpp"]],
                "gfx942": [["prov/shared/geom.hpp", "prov/gfx942/other.cpp"]],
                "gfx950": [
                    ["prov/shared/geom.hpp", "prov/gfx950/engine.cpp"],
                    ["prov/common/helpers.py", "prov/gfx950/kern.py"],
                ],
            },
        )


class TestLogs(unittest.TestCase):
    LOG = (
        "2026-01-05T10:00:00Z Start 1: kit_unit\n"
        "2026-01-05T10:00:01Z 1/2 Test #1: kit_unit ......   Passed    0.10 sec\n"
        "2026-01-05T10:00:02Z Start 2: kit_gpu\n"
    )

    def test_the_ctest_entries_a_log_runs_and_those_a_log_can_show(self):
        self.assertEqual(ci_scope.ctest_names(self.LOG), ["kit_gpu", "kit_unit"])
        # CTest's own lines, as shard_times reads them: a result line counts when the log no longer holds its start (a
        # log cut at its head); a `ctest -N` listing's line names an entry it does not run.
        cut = (
            "2026-01-05T10:00:03Z 2/3 Test #2: kit_tail ...***Failed    1.50 sec\n"
            "  Test  #9: kit_listed\n"
        )
        self.assertEqual(ci_scope.ctest_names(cut), ["kit_tail"])
        entries = [
            types.SimpleNamespace(name=n) for n in ("kit_unit", "kit_${X}", "kit_{a}")
        ]
        self.assertEqual(ci_scope.registered_names(entries), {"kit_unit"})

    def test_lognames_reads_each_job_once_keeps_it_and_counts_a_failed_read(self):
        asked = []

        def raw(path):
            asked.append(path)
            if "/jobs/9/" in path:
                raise gh.GhError("HTTP 502")
            return self.LOG

        with tempfile.TemporaryDirectory() as d, mock.patch.object(
            ci_scope.gh, "raw", raw
        ):
            old = pathlib.Path(d, "5.json")
            old.write_text('{"ran": ["stale"]}')
            past = time.time() - (ci_scope.CACHE_DAYS + 1) * 86400
            os.utime(old, (past, past))
            names = ci_scope.LogNames({"repo": "o/r"}, d)
            self.assertFalse(old.exists())  # kept longer than CACHE_DAYS: removed
            self.assertEqual(names(job("a", 7)), ["kit_gpu", "kit_unit"])
            self.assertEqual(names(job("a", 7)), ["kit_gpu", "kit_unit"])
            self.assertEqual(asked, ["repos/o/r/actions/jobs/7/logs"])
            again = ci_scope.LogNames({"repo": "o/r"}, d)
            self.assertEqual(
                again(job("a", 7)), ["kit_gpu", "kit_unit"]
            )  # from the cache folder
            self.assertEqual(len(asked), 1)
            self.assertIsNone(again(job("b", 9)))
            self.assertEqual((again.failed, again.read), (1, 0))
            self.assertIsNone(again(dict(job("c"), url="")))  # no job id


class TestCoverage(unittest.TestCase):
    REGISTERED = {"kit_unit", "kit_gpu"}

    def cover(self, *runs, logs=None, ci_change=False, reached=None, registered=None):
        def names(run):
            return (logs or {}).get(int(run["url"].rsplit("/", 1)[1]))

        return ci_scope.coverage(
            latest(*runs),
            PAT,
            registered=self.REGISTERED if registered is None else registered,
            names=names,
            ci_change=ci_change,
            reached=reached or {},
            prefer=("kit", "prov"),
        )

    def test_nothing_is_decided_while_a_check_run_still_runs(self):
        items, facts = self.cover(job(BUILD, 1, status="in_progress"), job(SUPER, 2))
        self.assertEqual(items, [])
        self.assertEqual(facts["running"], [BUILD])
        self.assertIn("still run", facts["entries"][1])

    def test_a_job_that_is_no_build_and_no_test_does_not_hold_the_rules(self):
        lint = "Lint / docs"
        items, facts = self.cover(
            job(BUILD, 1),
            job(T94, 3),
            job(lint, 9, status="in_progress"),
            logs={3: ["other"]},
        )
        self.assertEqual(facts["running"], [])
        self.assertEqual([i["rule"] for i in items], ["BASE"])
        items, facts = self.cover(job(lint, 9, status="in_progress"))
        self.assertEqual((items, facts["running"]), ([], [lint]))  # no test job yet

    def test_no_tests_when_no_gpu_test_job_ran(self):
        items, _ = self.cover(
            job(BUILD, 1), job(SUPER, 2)
        )  # the CI names arches: the superbuild is no GPU test
        self.assertEqual([i["key"] for i in items], ["NO_TESTS"])
        self.assertIn("no CI job at the head is a GPU test job", items[0]["what"])
        items, _ = self.cover(
            job(BUILD, 1), job(T94, 3, "skipped"), job(T950, 4, "cancelled")
        )
        self.assertIn("(2 skipped or cancelled)", items[0]["what"])

    def test_the_logs_decide_whether_the_watched_folders_entries_ran(self):
        items, facts = self.cover(job(T94, 3), logs={3: ["other", "kit_unit"]})
        self.assertEqual(items, [])
        self.assertEqual(facts["entries"], ["yes", T94, ["kit_unit"]])
        self.assertEqual(facts["arches"], ["gfx94x"])
        items, _ = self.cover(job(T94, 3), logs={3: ["other"]})
        self.assertEqual([i["rule"] for i in items], ["BASE"])
        self.assertIn(
            "its base branch's CI, or the build's settings, leave them out",
            items[0]["what"],
        )
        items, _ = self.cover(
            job(DNN, 5), logs={5: ["dnn_one"]}
        )  # only another project's test job ran
        self.assertEqual([i["rule"] for i in items], ["BASE"])
        self.assertIn(
            "no GPU test job named after the watched folder or its project ran (a re-run may start them",
            items[0]["what"],
        )
        items, _ = self.cover(job(T94, 3), logs={3: ["other"]}, ci_change=True)
        self.assertEqual([i["rule"] for i in items], ["NO_TESTS"])
        self.assertIn("the PR changes CI workflow files", items[0]["what"])
        items, facts = self.cover(job(T94, 3))  # its log is not read: not told
        self.assertEqual(items, [])
        self.assertEqual(facts["entries"][0], "unknown")
        items, facts = self.cover(job(T94, 3), registered=set())
        self.assertEqual((items, facts["entries"][0]), ([], "unknown"))

    def test_the_logs_named_after_the_watched_folder_go_first_and_only_so_many(self):
        tests = latest(job(DNN, 5), job(T94B, 6), job(T94, 3), job(BUILD, 1))
        order = ci_scope.log_order(
            {k: r for k, r in tests.items() if k != BUILD}, prefer=("kit",)
        )
        self.assertEqual(order, [T94, T94B, DNN])
        logs = {5: ["dnn_one"], 6: ["other"], 3: ["other"]}
        got = ci_scope.tests_ran(
            {k: r for k, r in tests.items() if k != BUILD},
            self.REGISTERED,
            lambda run: logs[int(run["url"].rsplit("/", 1)[1])],
            most=2,
            prefer=("kit",),
        )
        self.assertEqual(got, ("no", f"{T94}; {T94B}", []))

    def test_an_arch_the_pr_reaches_that_no_gpu_test_job_ran_on(self):
        reached = {
            "gfx942": [["prov/gfx942/a.py", "prov/gfx942/a.py"]],
            "gfx950": [["prov/shared/geom.hpp", "prov/gfx950/engine.cpp"]],
            "gfx1250": [["prov/gfx1250/b.py", "prov/gfx1250/b.py"]],
        }
        items, facts = self.cover(
            job(T94, 3),
            job(T950, 4, "skipped"),
            logs={3: ["kit_unit"]},
            reached=reached,
        )
        self.assertEqual(
            [i["key"] for i in items], ["ARCH:gfx950"]
        )  # gfx942 ran; no CI job names gfx1250
        self.assertIn(
            "prov/shared/geom.hpp (included by prov/gfx950/engine.cpp)",
            items[0]["what"],
        )
        self.assertEqual(facts["known"], ["gfx94x", "gfx950"])

    def test_a_ci_that_names_no_arch_takes_every_test_job(self):
        items, facts = self.cover(job("Unit tests kit", 9), logs={9: ["kit_gpu"]})
        self.assertEqual((items, facts["entries"][0]), ([], "yes"))
        items, _ = self.cover(job("Unit tests kit", 9, "skipped"))
        self.assertIn("no test job of the watched folder ran", items[0]["what"])

    def test_items_at_reads_the_checks_facts(self):
        self.assertEqual(
            ci_scope.items_at({}, {}, {"in_scope": False}),
            ([], {"note": "the PR changes nothing in the watched folder's project"}),
        )
        facts = {
            "in_scope": True,
            "registered": ["kit_unit"],
            "ci_change": False,
            "reach": {},
        }
        cfg = {"develop_rocke_job_pattern": "kit", "rocke_path": K}
        items, _ = ci_scope.items_at(
            cfg, latest(job(T94, 3)), facts, lambda run: ["other"]
        )
        self.assertEqual([i["rule"] for i in items], ["BASE"])

    def test_standing_items_and_what_still_runs(self):
        a, b = {"key": "BASE"}, {"key": "ARCH:gfx950"}
        self.assertEqual(ci_scope.split_standing([a, b], [b]), ([a], [b]))
        self.assertEqual(ci_scope.split_standing([a, b], None), ([a, b], []))
        last = latest(
            job(T94, 3, status="queued"),
            job("Summary", 4, status="in_progress"),
            job("Other", 5, status="in_progress"),
            job(T94B, 6),
        )
        self.assertEqual(ci_scope.pending(last, PAT, ["Summary"]), [T94, "Summary"])


class TestTool(unittest.TestCase):
    """tools/ci_scope.py on a made-up repository: a project whose watched folder registers two CTest entries, and a
    PR that changes a shared header a gfx950 engine includes."""

    BASE = {
        f"{K}/CMakeLists.txt": "add_test(NAME kit_unit COMMAND python3 t.py)\nadd_test(NAME kit_gpu COMMAND x)\n",
        "prov/shared/geom.hpp": "struct Geom {};\n",
        "prov/gfx950/engine.cpp": '#include "shared/geom.hpp"\n',
    }

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        g(d, "init", "-q", "-b", "develop")
        cls.base = commit(d, cls.BASE, "base")
        g(d, "checkout", "-q", "-b", "pr")
        cls.head = commit(
            d, {"prov/shared/geom.hpp": "struct Geom { int x; };\n"}, "pr"
        )
        g(d, "checkout", "-q", "-b", "docs", cls.base)
        cls.docs = commit(d, {"README.md": "words\n"}, "docs")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_tool(
        self, head: str, runs: list, logs: dict, reviewed: str = "", at_reviewed=()
    ):
        cfg = {"repo": "o/r", "develop_rocke_job_pattern": "kit", "rocke_path": K}

        def check_runs(_cfg, sha):
            return list(at_reviewed) if sha == reviewed else runs

        def raw(path):
            job_id = int(path.split("/jobs/")[1].split("/")[0])
            if job_id not in logs:
                raise gh.GhError("HTTP 404")
            return logs[job_id]

        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(
            tool.store, "load_config", return_value=cfg
        ), mock.patch.object(tool.gh, "configure"), mock.patch.object(
            tool.ci_runs, "check_runs", check_runs
        ), mock.patch.object(
            tool.snapshot, "required_contexts", return_value=["Summary"]
        ), mock.patch.object(
            ci_scope.gh, "raw", raw
        ), contextlib.redirect_stdout(
            out
        ):
            facts = pathlib.Path(d, "facts.json")
            args = [
                "--repo",
                self.tmp.name,
                "--head",
                head,
                "--base",
                "develop",
                "--rocke-path",
                K,
            ]
            args += ["--json", str(facts), "--cache", str(pathlib.Path(d, "cache"))]
            code = tool.main(args + (["--reviewed", reviewed] if reviewed else []))
            written = json.loads(facts.read_text()) if facts.exists() else None
        return code, out.getvalue().splitlines(), written

    def test_a_pr_whose_ci_runs_none_of_its_tests_and_misses_an_arch_it_reaches(self):
        runs = [job(T94, 3), job(T950, 4, "skipped"), job(BUILD, 1)]
        code, lines, facts = self.run_tool(
            self.head, runs, {3: "Start 1: other_test\n"}
        )
        self.assertEqual(code, 0)
        self.assertEqual(lines[-2].split(" ")[:3], ["CISCOPE", "fail", "BASE:"])
        self.assertEqual(lines[-1].split(" ")[:3], ["CIARCH", "fail", "ARCH:gfx950:"])
        self.assertIn("arches the PR reaches: gfx950", "\n".join(lines))
        self.assertEqual(facts["head"], self.head)
        self.assertEqual(facts["registered"], ["kit_gpu", "kit_unit"])
        self.assertEqual(
            facts["reach"],
            {"gfx950": [["prov/shared/geom.hpp", "prov/gfx950/engine.cpp"]]},
        )
        self.assertEqual([i["key"] for i in facts["items"]], ["BASE", "ARCH:gfx950"])

    def test_items_that_stood_at_our_reviewed_head_pass(self):
        runs = [job(T94, 3), job(T950, 4, "skipped")]
        code, lines, _ = self.run_tool(
            self.head,
            runs,
            {3: "Start 1: other_test\n"},
            reviewed="r" * 40,
            at_reviewed=runs,
        )
        self.assertEqual(
            lines[-2], "CISCOPE pass 1 coverage item standing since our reviewed head"
        )
        self.assertIn("(standing since our reviewed head)", "\n".join(lines))

    def test_while_ci_runs_nothing_is_decided_and_what_runs_is_listed(self):
        runs = [job(T94, 3, status="in_progress"), job("Summary", 5, status="queued")]
        code, lines, facts = self.run_tool(self.head, runs, {})
        self.assertEqual(code, 0)
        self.assertTrue(
            lines[-2].startswith(
                "CISCOPE pass the CI jobs the coverage rules read still run (1)"
            )
        )
        self.assertIn(
            f"still running, test jobs and required checks (2): {T94.rsplit(' / ', 1)[-1]}; Summary",
            lines,
        )
        self.assertEqual(facts["pending"], [T94, "Summary"])

    def test_a_pr_outside_the_project_and_reads_that_fail(self):
        code, lines, facts = self.run_tool(self.docs, [], {})
        self.assertEqual(
            lines[-2:],
            [
                "CISCOPE pass the PR changes nothing in the watched folder's project",
                "CIARCH pass the PR changes nothing in the watched folder's project",
            ],
        )
        self.assertFalse(facts["in_scope"])
        runs = [job(T94, 3)]
        code, lines, _ = self.run_tool(self.head, runs, {})  # the log is not read
        self.assertEqual(code, 1)
        code, lines, facts = self.run_tool(
            "f" * 40, runs, {}
        )  # a head the clone does not have
        self.assertEqual((code, facts), (0, None))
        self.assertTrue(lines[-2].startswith("CISCOPE skip the trees were not read"))


if __name__ == "__main__":
    unittest.main()
