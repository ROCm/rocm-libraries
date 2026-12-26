# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/runs.py with the `local` backend (backends/local.py) and the job script (script.py), end to end
on a made-up repository: a passing and a failing test, `needs` and `after`, `slots: 1`, the job-start ownership
re-check with `allow_writable_parents`, a hang timed out once and then twice, the flaky rerun (a fail then a pass, a
fail twice, the whole job again), and the run's record saved and read. With a backend that runs nothing: moves,
retries and lines, nightly comparisons, `base` from the last nightly, reproduce blocks and `rk tests repro`
(commands.repro).
"""

import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import types
import unittest
import warnings
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from rkmon_lib import jobs  # noqa: E402
from rkmon_lib.store import Store  # noqa: E402
from rkmon_lib.testruns import backends, outcome, place, plans, runs  # noqa: E402
from rkmon_lib.testruns import cases, commands, script, settings  # noqa: E402
from rkmon_lib.testruns.backends import local  # noqa: E402
from tree_repo import commit, g  # noqa: E402

TESTS = """import json, os, sys
out = sys.argv[1]
tests = [{"test": "adds", "status": "pass"}, {"test": "divides", "status": "fail", "reason": "boom"}]
doc = {"format": "testruns.results", "edition": 1, "complete": True, "tests": tests}
with open(os.path.join(out, "testruns_results.json.tmp"), "w") as f:
    json.dump(doc, f)
os.replace(os.path.join(out, "testruns_results.json.tmp"), os.path.join(out, "testruns_results.json"))
sys.exit(1)
"""
HANG = "import sys, time\nprint('case_slow', flush=True)\ntime.sleep(120)\n"
MAKE = "import os, sys\nopen(os.path.join(sys.argv[1], 'made'), 'w').write('x')\nsys.exit(int(sys.argv[2]))\n"
SUMMARY = (
    "import os, sys\n"
    "ok = os.path.exists(os.path.join(sys.argv[1], 'made')) and not os.path.exists(sys.argv[2])\n"
    "sys.exit(0 if ok else 1)\n"
)
HOST = {"name": "host", "kind": "host", "provides": {"os": "linux"}}
# A made-up test runner writing JUnit: adds passes; divides fails the first time the work folder sees it, and passes
# after that unless the mode is `broken`. Names after the mode pick the tests (a rerun of one).
FLAKY = """import os, sys
out, work, mode, only = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
again = os.path.exists(os.path.join(work, "ran"))
open(os.path.join(work, "ran"), "a").write("x")
ok = {"adds": True, "divides": again and mode == "flaky"}
picked = [n for n in ok if not only or n in only]
cases = []
for name in picked:
    bad = "" if ok[name] else '<failure message="boom">trace</failure><system-out>step 1\\nstep 2</system-out>'
    cases.append('<testcase classname="test_calc" name="%s"><properties><property name="device" value="a"/>'
                 '</properties>%s</testcase>' % (name, bad))
os.makedirs(os.path.join(out, "junit"), exist_ok=True)
with open(os.path.join(out, "junit", "tests.xml"), "w") as f:
    f.write('<testsuite name="calc"><properties><property name="seed" value="7"/></properties>'
            + "".join(cases) + "</testsuite>")
sys.exit(0 if all(ok[n] for n in picked) else 1)
"""


def cfg_for(storage=None, environment=None):
    backend = {"type": "local", "slots": 1}
    if storage:
        backend["storage"] = storage
    return {
        "features": {
            "test_runs": {
                "enabled": True,
                "backends": {"here": backend},
                "runners": [{"name": "cpu", "backend": "here", "environment": "env"}],
                "environments": {"env": {"components": environment or [HOST]}},
                "contexts": {
                    "review": {
                        "enabled": True,
                        "runners": ["cpu"],
                        "blocking_runners": ["cpu"],
                    },
                    "nightly": {"enabled": True, "runners": ["cpu"]},
                },
            }
        }
    }


def job(name, *argv, **fields):
    return {"name": name, "kind": "check", "command": list(argv), **fields}


class Runs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", self.tmp])
        os.makedirs(os.path.join(self.tmp, "slots"))
        environ = {k: v for k, v in os.environ.items() if k != "RKMON_PR_RUNNER"}
        environ["TMPDIR"] = os.path.join(self.tmp, "slots")
        patcher = mock.patch.dict(os.environ, environ, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.repo = os.path.join(self.tmp, "repo")
        os.makedirs(self.repo)
        g(self.repo, "init", "-q", "-b", "develop")
        files = {
            "run_tests.py": TESTS,
            "hang.py": HANG,
            "make.py": MAKE,
            "summary.py": SUMMARY,
            "flaky.py": FLAKY,
        }
        self.base = commit(self.repo, files, "base")
        g(self.repo, "checkout", "-q", "-b", "pr")
        self.head = commit(self.repo, {"notes.txt": "a change\n"}, "pr")
        g(self.repo, "checkout", "-q", "develop")
        self.store = Store(pathlib.Path(self.tmp, "state"))
        self.pins = {}
        # A detached job outlives the Popen that started it, as jobs.start means it to.
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("ignore", ResourceWarning)

    def start(self, plan_jobs, context="nightly", cfg=None, pr=None):
        cfg = cfg or cfg_for()
        self.cfg = cfg
        backends = runs.backends_for(
            cfg, self.store, self.repo, os.path.join(self.tmp, "work")
        )
        self.w = runs.where(cfg, self.store, context, backends, self.pins.get)
        normal = [plans.job(j) for j in plan_jobs]
        placements, not_placed = place.place(
            normal, self.w.views, self.w.order, self.w.blocking
        )
        shas = {"base": self.base}
        if pr is not None:
            shas["head"] = self.head
        ctx = settings.context(cfg, context)
        return runs.new(ctx, {"jobs": plan_jobs}, placements, not_placed, shas, pr=pr)

    def finish(self, run, timeout_s=90, each=None):
        lines = []
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            lines += runs.advance(run, self.w)
            runs.save(self.store, run)
            if each:
                each(run)
            if run["ended"]:
                return lines
            time.sleep(0.2)
        self.fail(f"the run did not end: {lines}")

    def entry(self, run, name):
        return next(e for e in run["jobs"] if e["run"] == name)


class TestRuns(Runs):
    def test_a_passing_and_a_failing_test_give_red_with_one_entry(self):
        run = self.start(
            [
                job(
                    "tests",
                    "{python}",
                    "run_tests.py",
                    "{output}",
                    kind="test",
                    results="json",
                )
            ],
            context="review",
            pr=7,
        )
        self.assertTrue(run["id"].endswith(f"-{self.head[:8]}-pr7"))
        runs.advance(run, self.w)
        # The job runs in the merge's shallow repository, staged until the run ends.
        tree = os.path.join(self.tmp, "work", "here", "stage", run["id"], "tree")
        merge = run["shas"]["merge"]
        self.assertEqual(g(tree, "rev-parse", "HEAD"), merge)
        self.assertEqual(g(tree, "rev-parse", "--is-shallow-repository"), "true")
        self.assertEqual(g(tree, "rev-parse", f"refs/testruns/{self.base}"), self.base)
        parents = [
            ln
            for ln in g(tree, "cat-file", "-p", merge).splitlines()
            if ln.startswith("parent ")
        ]
        self.assertEqual(parents, [f"parent {self.base}", f"parent {self.head}"])
        gone = subprocess.run(
            ["git", "-C", tree, "cat-file", "-e", self.head], capture_output=True
        )
        self.assertNotEqual(gone.returncode, 0)  # the head itself is not shipped
        self.finish(run)
        e = self.entry(run, "tests")
        self.assertEqual(e["verdict"]["outcome"], outcome.RED)
        self.assertEqual([f["test"] for f in e["verdict"]["failures"]], ["divides"])
        self.assertEqual(len(e["tries"]), 1)
        self.assertEqual(outcome.outcome(run)["gate"], "FAIL")
        rec = script.read_record(os.path.join(e["tries"][0]["folder"], "record"))
        self.assertEqual((rec["phase"], rec["rc"]), ("done", 1))
        self.assertEqual(rec["environment"]["runner"], "cpu")
        self.assertFalse(os.path.exists(os.path.dirname(tree)))
        # The run's record reads back as saved.
        self.assertEqual(runs.load(self.store, run["id"]), run)
        index = self.store.read_jsonl("testruns/runs.jsonl")
        self.assertEqual([r["id"] for r in index], [run["id"]])

    def test_needs_blocked_and_after_running_whatever_the_outcome(self):
        run = self.start(
            [
                job("build", "{python}", "make.py", "{output}", "1"),
                job(
                    "tests",
                    "{python}",
                    "run_tests.py",
                    "{output}",
                    kind="test",
                    results="json",
                    needs=["build"],
                ),
                job(
                    "summary",
                    "{python}",
                    "summary.py",
                    "{output_of:build}",
                    "{output_of:tests}",
                    after=["build", "tests"],
                ),
            ]
        )
        self.finish(run)
        self.assertEqual(self.entry(run, "build")["verdict"]["outcome"], outcome.RED)
        tests = self.entry(run, "tests")
        self.assertEqual(
            (tests["verdict"]["outcome"], tests["verdict"]["reasons"], tests["tries"]),
            (outcome.INCOMPLETE, ["blocked by build (RED)"], []),
        )
        # The summary ran after both, read the build's output, and found the blocked job's absent.
        self.assertEqual(
            self.entry(run, "summary")["verdict"]["outcome"], outcome.GREEN
        )

    def test_artifacts_reach_the_jobs_that_need_them_and_never_the_state(self):
        run = self.start(
            [
                job(
                    "build", "{python}", "make.py", "{output}", "0", artifacts=["made"]
                ),
                job(
                    "use",
                    "{python}",
                    "summary.py",
                    "{output_of:build}",
                    "{output}/absent",
                    needs=["build"],
                ),
            ]
        )
        self.finish(run)
        self.assertEqual(self.entry(run, "use")["verdict"]["outcome"], outcome.GREEN)
        build = self.entry(run, "build")
        self.assertEqual(build["verdict"]["outcome"], outcome.GREEN)
        self.assertEqual(
            os.listdir(os.path.join(build["tries"][0]["folder"], "output")), []
        )
        in_state = [f for _, _, files in os.walk(self.store.dir) for f in files]
        self.assertNotIn("made", in_state)
        stage = os.path.join(self.tmp, "work", "here", "stage")
        self.assertEqual(os.listdir(stage), [])

    def test_a_needed_job_that_passes_lets_its_job_run(self):
        run = self.start(
            [
                job("build", "{python}", "make.py", "{output}", "0"),
                job(
                    "tests",
                    "{python}",
                    "run_tests.py",
                    "{output}",
                    kind="test",
                    results="json",
                    needs=["build"],
                ),
            ]
        )
        self.finish(run)
        self.assertEqual(self.entry(run, "build")["verdict"]["outcome"], outcome.GREEN)
        self.assertEqual(self.entry(run, "tests")["verdict"]["outcome"], outcome.RED)

    def test_one_slot_runs_one_job_at_a_time(self):
        run = self.start(
            [
                job("one", "{python}", "-c", "import time; time.sleep(1)"),
                job("two", "{python}", "-c", "import time; time.sleep(1)"),
            ]
        )
        most = []
        self.finish(
            run,
            each=lambda r: most.append(sum(e["state"] == "running" for e in r["jobs"])),
        )
        self.assertEqual(max(most), 1)
        self.assertEqual(most[0], 1)
        self.assertEqual(
            [e["verdict"]["outcome"] for e in run["jobs"]],
            [outcome.GREEN, outcome.GREEN],
        )

    def test_the_job_kind_is_a_pr_code_kind(self):
        self.assertTrue(jobs.pr_code(local.JOB_KIND))


class TestRecheck(Runs):
    """A backend whose storage allows writable parents: the job script re-checks its storage folders before the
    command."""

    def python_env(self):
        envs_folder = os.path.join(self.tmp, "storage", "envs")
        prepared = os.path.join(envs_folder, "py-p1")
        os.makedirs(os.path.join(prepared, "bin"))
        os.symlink(sys.executable, os.path.join(prepared, "bin", "python3"))
        os.chmod(os.path.join(self.tmp, "storage"), 0o777)  # a parent others may write
        self.pins = {"env": {"py": "p1"}}
        cfg = cfg_for(
            storage={"envs": envs_folder, "allow_writable_parents": True},
            environment=[HOST, {"name": "py", "kind": "python", "packages": []}],
        )
        return cfg, prepared

    def test_a_folder_that_still_passes_runs_the_job(self):
        cfg, _ = self.python_env()
        run = self.start(
            [job("check", "{python}", "-c", "import sys; sys.exit(0)")], cfg=cfg
        )
        self.finish(run)
        e = self.entry(run, "check")
        self.assertEqual(e["verdict"]["outcome"], outcome.GREEN, e["verdict"])
        rec = script.read_record(os.path.join(e["tries"][0]["folder"], "record"))
        self.assertEqual(rec["recheck"]["verdict"], "ok")
        self.assertEqual(run["needs_you"], [])

    def test_a_folder_others_can_write_makes_the_job_incomplete_with_no_retry(self):
        cfg, prepared = self.python_env()
        os.chmod(prepared, 0o777)
        run = self.start(
            [job("check", "{python}", "-c", "import sys; sys.exit(0)")], cfg=cfg
        )
        self.assertEqual(settings.context(cfg, "nightly")["infra_retries"], 3)
        self.finish(run)
        e = self.entry(run, "check")
        why = f"{os.path.realpath(prepared)} is no longer owned by the job's account"
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["reasons"]),
            (outcome.INCOMPLETE, [why]),
        )
        self.assertEqual(len(e["tries"]), 1)
        rec = script.read_record(os.path.join(e["tries"][0]["folder"], "record"))
        self.assertIsNone(rec["rc"])  # the command never ran
        self.assertEqual(
            [n["line"] for n in run["needs_you"]],
            [f"{why}; a person must look, it may be tampering"],
        )


class TestTimeOuts(Runs):
    def hang(self, **fields):
        with mock.patch.object(runs, "MINUTE_S", 1), mock.patch.object(
            script, "GRACE_S", 1
        ):
            run = self.start([job("slow", "{python}", "hang.py", **fields)])
            lines = self.finish(run)
        return run, lines

    def test_two_time_outs_with_a_declared_limit_are_red(self):
        run, lines = self.hang(time_limit_min=2)
        e = self.entry(run, "slow")
        self.assertEqual(len(e["tries"]), 2)
        first = e["tries"][0]["verdict"]
        self.assertEqual(
            (first["outcome"], first["reasons"]),
            (outcome.INCOMPLETE, ["timed out: last test case_slow"]),
        )
        self.assertIn(
            "slow: INCOMPLETE (timed out: last test case_slow), tried again", lines
        )
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["reasons"]),
            (outcome.RED, ["timed out twice: last test case_slow"]),
        )
        rec = script.read_record(os.path.join(e["tries"][1]["folder"], "record"))
        self.assertTrue(rec["timed_out"])
        self.assertEqual(rec["last_lines"], ["case_slow"])
        self.assertEqual(run["needs_you"], [])

    def test_two_time_outs_without_a_declared_limit_are_incomplete_with_a_line(self):
        with mock.patch.object(plans, "DEFAULT_TIME_LIMIT_MIN", 2):
            run, _ = self.hang()
        e = self.entry(run, "slow")
        self.assertEqual(len(e["tries"]), 2)
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["reasons"]),
            (outcome.INCOMPLETE, ["timed out twice: last test case_slow"]),
        )
        self.assertEqual(
            [n["line"] for n in run["needs_you"]],
            ["slow timed out twice; its plan declares no time limit"],
        )


class Fake(backends.Backend):
    """A backend that runs nothing: each submission's record and output are what PLAY(spec) gives, written at once,
    and each poll finds it done on node n1."""

    TYPE = "fake"

    def __init__(self, name, settings, play, stage_fails=0):
        super().__init__(name, settings)
        self.play, self.stage_fails, self.specs = play, stage_fails, []
        self.released = []

    def describe(self):
        return {
            "kinds": ["host"],
            "slots": None,
            "storage": [],
            "max_job_minutes": None,
        }

    def busy(self):
        return 0

    def stage(self, job, files):
        if self.stage_fails:
            self.stage_fails -= 1
            raise OSError("no room")
        return {
            "tree": "/t",
            "base_tree": None,
            "merge": None,
            "outputs": {n: f"/staged/{n}" for n in files.get("outputs") or {}},
        }

    def submit(self, spec, avoid=(), exclusive=False):
        self.specs.append(dict(spec, avoid=list(avoid)))
        record, output = (os.path.join(spec["dest"], f) for f in ("record", "output"))
        os.makedirs(record)
        os.makedirs(output)
        files = {"phase": "done", "rc": "0", **self.play(spec)}
        for name, text in files.items():
            where = output if name.startswith("output/") else record
            path = pathlib.Path(where, name.removeprefix("output/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return {"dest": spec["dest"]}

    def poll(self, handles):
        return [{"state": "done", "node": "n1", "lost": False} for _ in handles]

    def collect(self, handle):
        return handle["dest"]

    def release(self, run_id):
        self.released.append(run_id)

    def prepared(self, component, pin):
        return None


def refused(kind, **block):
    return json.dumps(
        {
            "format": "testruns.preflight",
            "edition": 1,
            "verdict": "cannot_run_here",
            "cannot_run_here": {"kind": kind, **block},
        }
    )


def results_with(*tests, **extra):
    return json.dumps(
        {"format": "testruns.results", "edition": 1, "tests": list(tests), **extra}
    )


NO_CMAKE = refused("missing_capability", missing=["program:cmake"], reason="no cmake")


class TestPassesWithAFakeBackend(unittest.TestCase):
    """The run's moves, retries and lines, with a backend that runs nothing."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", self.tmp])

    def go(
        self,
        plan_jobs,
        play,
        context="review",
        runners=("cpu1", "cpu2"),
        plan=None,
        store=None,
        now=None,
        **fake,
    ):
        kit = {
            "name": "kit",
            "kind": "tree",
            "source": {"installed": "/opt/kit"},
            "provides": {"resources": ["kit"]},
        }
        cfg = {
            "features": {
                "test_runs": {
                    "enabled": True,
                    "backends": {"far": {"type": "fake"}},
                    "runners": [
                        {
                            "name": r,
                            "backend": "far",
                            "environment": "env",
                            "labels": {"family": "f1"},
                        }
                        for r in runners
                    ],
                    "environments": {"env": {"components": [HOST, kit]}},
                    "contexts": {
                        "review": {
                            "enabled": True,
                            "runners": list(runners),
                            "blocking_runners": list(runners),
                        },
                        "nightly": {"enabled": True, "runners": list(runners)},
                    },
                }
            }
        }
        # Each run its own state unless STORE is given: runs started in the same second share an id.
        self.store = store or Store(pathlib.Path(tempfile.mkdtemp(dir=self.tmp)))
        self.cfg = cfg
        self.fake = Fake("far", {"type": "fake"}, play, **fake)
        w = runs.where(
            cfg, self.store, context, {"far": self.fake}, lambda env: {"host": "v1"}
        )
        normal = [plans.job(j) for j in plan_jobs]
        placements, not_placed = place.place(normal, w.views, w.order, w.blocking)
        ctx = settings.context(cfg, context)
        run = runs.new(
            ctx,
            dict(plan or {}, jobs=plan_jobs),
            placements,
            not_placed,
            {"base": "b" * 40},
            now=now,
        )
        lines = []
        for _ in range(20):
            lines += runs.advance(run, w)
            if run["ended"]:
                return run, lines
        self.fail(f"the run did not end: {lines}")

    def entry(self, run, name):
        return next(e for e in run["jobs"] if e["run"] == name)

    def test_a_missing_capability_moves_the_job(self):
        run, lines = self.go(
            [job("check", "x")],
            lambda spec: (
                {"preflight.json": NO_CMAKE} if spec["runner"] == "cpu1" else {}
            ),
        )
        e = self.entry(run, "check")
        self.assertEqual(
            (e["runner"], e["tried"], e["retries"]), ("cpu2", ["cpu1", "cpu2"], 0)
        )
        self.assertEqual(e["verdict"]["outcome"], outcome.GREEN)
        self.assertIn("check: moved to cpu2 (program:cmake missing)", lines)
        self.assertEqual(
            [n["line"] for n in run["needs_you"]],
            ["cpu1 lists program:cmake, but check found it missing: no cmake"],
        )

    def test_no_runner_left_is_not_run_and_holds_the_gate(self):
        run, _ = self.go(
            [job("check", "x", owner="team-a")],
            lambda spec: {"preflight.json": NO_CMAKE},
        )
        e = self.entry(run, "check")
        self.assertEqual((e["state"], len(e["tries"])), ("not_run", 2))
        self.assertEqual(outcome.outcome(run)["gate"], "PENDING")
        self.assertIn(
            "check (team-a) not placed: no runner has program:cmake",
            [n["line"] for n in run["needs_you"]],
        )

    def test_a_refused_command_is_not_moved_or_tried_again(self):
        block = {"kind": "refused_command", "reason": "shard 9 of 4"}
        run, _ = self.go(
            [job("tests", "x", kind="test", results="json")],
            lambda spec: {
                "rc": "77",
                "output/testruns_results.json": results_with(cannot_run_here=block),
            },
        )
        e = self.entry(run, "tests")
        self.assertEqual(
            (
                e["verdict"]["outcome"],
                e["verdict"]["reasons"],
                len(e["tries"]),
                e["runner"],
            ),
            (outcome.INCOMPLETE, ["refused by the job: shard 9 of 4"], 1, "cpu1"),
        )
        self.assertEqual(
            [n["line"] for n in run["needs_you"]],
            ["tests refused by the job: shard 9 of 4"],
        )

    def test_a_missing_input(self):
        missing = results_with(
            cannot_run_here={"kind": "missing_input", "job": "build"}
        )
        plan_jobs = [
            job("build", "x"),
            job("tests", "x", kind="test", results="json", after=["build"]),
        ]
        for build_rc, reason in (
            ("1", "blocked by build (RED)"),
            ("0", "input from build missing"),
        ):
            run, _ = self.go(
                plan_jobs,
                lambda spec: (
                    {"rc": build_rc}
                    if spec["run"] == "build"
                    else {"rc": "77", "output/testruns_results.json": missing}
                ),
            )
            e = self.entry(run, "tests")
            self.assertEqual(
                (e["verdict"]["outcome"], e["verdict"]["reasons"], len(e["tries"])),
                (outcome.INCOMPLETE, [reason], 1),
            )

    def test_ci_broken_gives_its_line_and_no_retry(self):
        run, _ = self.go(
            [job("check", "x", owner="team-a")],
            lambda spec: {"rc": "5"},
            plan={"exit_codes": {"0": "passed", "5": "ci_broken"}},
        )
        e = self.entry(run, "check")
        self.assertEqual(
            (e["verdict"]["outcome"], len(e["tries"])), (outcome.CI_BROKEN, 1)
        )
        self.assertEqual(
            [n["line"] for n in run["needs_you"]], ["check (team-a): CI broken on cpu1"]
        )

    def test_infrastructure_failures_are_tried_again_avoiding_their_nodes(self):
        run, lines = self.go(
            [job("check", "x")],
            lambda spec: {"activation_failed": "kit", "phase": "activation"},
        )
        e = self.entry(run, "check")
        self.assertEqual(
            (len(e["tries"]), e["retries"]), (2, 1)
        )  # review: one infrastructure retry
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["reasons"]),
            (outcome.INCOMPLETE, ["activation failed: kit"]),
        )
        self.assertEqual([s["avoid"] for s in self.fake.specs], [[], ["n1"]])
        self.assertIn("check: INCOMPLETE (activation failed: kit), tried again", lines)
        run, _ = self.go([job("check", "x")], lambda spec: {}, stage_fails=1)
        e = self.entry(run, "check")
        self.assertEqual(
            (e["verdict"]["outcome"], len(e["tries"]), e["retries"]),
            (outcome.GREEN, 1, 1),
        )
        run, _ = self.go(
            [job("check", "x")], lambda spec: {"rc": ""}, context="nightly"
        )
        e = self.entry(run, "check")
        self.assertEqual((e["verdict"]["reasons"], len(e["tries"])), (["node lost"], 4))

    def test_a_placeholder_with_no_value_ends_the_job(self):
        run, _ = self.go([job("check", "x", "{label:missing}")], lambda spec: {})
        e = self.entry(run, "check")
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["reasons"], e["tries"]),
            (
                outcome.INCOMPLETE,
                ["{label:missing}: no value for this placeholder here"],
                [],
            ),
        )

    def test_the_submission(self):
        tests = job(
            "tests",
            "run",
            "{tree}",
            "{base_ref}",
            "{runner}",
            "{label:family}",
            "{resource:kit}",
            "{output_of:build}",
            "{shard}/{shards}",
            needs=["build"],
            shards=2,
            time_limit_min=3,
            cwd="{output_of:build}",
            env={"WHERE": "{tree}"},
        )
        run, _ = self.go([job("build", "make", "{output}"), tests], lambda spec: {})
        self.assertEqual(
            [e["run"] for e in run["jobs"]], ["build", "tests-1", "tests-2"]
        )
        first = next(s for s in self.fake.specs if s["run"] == "tests-1")
        self.assertEqual(
            first["argv"],
            ["run", "/t", "b" * 40, "cpu1", "f1", "/opt/kit", "/staged/build", "1/2"],
        )
        self.assertEqual(
            (first["cwd"], first["env"]), ("/staged/build", {"WHERE": "/t"})
        )
        self.assertEqual(first["limit_s"], 3 * runs.MINUTE_S)
        self.assertEqual(self.fake.specs[0]["argv"], ["make", "{output}"])
        self.assertFalse(first["recheck"])
        self.assertEqual(
            first["check_input"]["trees"], [{"component": "kit", "path": "/opt/kit"}]
        )
        self.assertTrue(
            first["dest"].endswith(os.path.join(run["id"], "jobs", "tests-1", "try-1"))
        )
        self.assertEqual(first["artifacts"], [])
        self.assertEqual(
            self.entry(run, "build")["tries"][0]["name"], self.fake.specs[0]["name"]
        )
        # The run ended once, and each backend released what it staged for it.
        self.assertEqual(self.fake.released, [run["id"]])
        runs.advance(
            run,
            runs.where(
                self.cfg, self.store, "review", {"far": self.fake}, lambda env: {}
            ),
        )
        self.assertEqual(self.fake.released, [run["id"]])

    def test_shards_counted_by_a_needed_job(self):
        shards = {
            "from_output": {
                "job": "build",
                "file": "counts-{label:family}.json",
                "count": "tier-a",
            }
        }
        plan_jobs = [
            job("build", "make"),
            job("tests", "run", "{shard}", needs=["build"], shards=shards),
        ]
        count = json.dumps({"tier-a": 3})
        run, _ = self.go(
            plan_jobs,
            lambda spec: (
                {"output/counts-f1.json": count} if spec["run"] == "build" else {}
            ),
        )
        self.assertEqual(
            [e["run"] for e in run["jobs"]], ["build", "tests-1", "tests-2", "tests-3"]
        )
        self.assertEqual([s["argv"][-1] for s in self.fake.specs[1:]], ["1", "2", "3"])
        run, _ = self.go(plan_jobs, lambda spec: {})
        e = self.entry(run, "tests")
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["reasons"]),
            (outcome.INCOMPLETE, ["shard count unreadable from build"]),
        )
        shards["from_output"]["count"] = "standard.{label:family}"
        nested = json.dumps({"standard": {"f1": 2, "f2": 5}})
        run, _ = self.go(
            plan_jobs,
            lambda spec: (
                {"output/counts-f1.json": nested} if spec["run"] == "build" else {}
            ),
        )
        self.assertEqual(
            [e["run"] for e in run["jobs"]], ["build", "tests-1", "tests-2"]
        )

    def test_run_ids(self):
        now = runs.dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=runs.dt.timezone.utc)
        self.assertEqual(
            runs.run_id({"base": "a" * 40}, now=now), "20260102T030405Z-aaaaaaaa"
        )
        self.assertEqual(
            runs.run_id({"base": "a" * 40, "head": "c" * 40}, pr=12, now=now),
            "20260102T030405Z-cccccccc-pr12",
        )

    def test_a_recorded_selection_s_size_on_its_entries(self):
        jobs = [
            job("r", kind="test", results="junit", selection="recorded"),
            job("a", kind="test", results="junit"),
        ]
        jobs[0]["selected_tests"] = ["adds", "divides"]
        run = runs.new(
            settings.context({}, "review"),
            {"jobs": jobs},
            [{"job": "r", "runner": "cpu1"}, {"job": "a", "runner": "cpu1"}],
            [],
            {"base": "b" * 40},
        )
        self.assertEqual(
            [(e["selection"], e["recorded_selection"]) for e in run["jobs"]],
            [("recorded", 2), ("all", None)],
        )

    # History: comparisons, `base` and reproducing one test.

    def day(self, n):
        return runs.dt.datetime(2026, 1, n, tzinfo=runs.dt.timezone.utc)

    def with_tests(self, statuses, store, n, context="nightly", reason="boom"):
        found = [
            {"module": "m", "test": name, "status": status}
            | ({"reason": reason} if status == "fail" else {})
            for name, status in statuses.items()
        ]
        rc = "1" if "fail" in statuses.values() else "0"
        run, _ = self.go(
            [job("tests", "x", kind="test", results="json")],
            lambda spec: {
                "rc": rc,
                "output/testruns_results.json": results_with(*found),
            },
            context=context,
            store=store,
            now=self.day(n),
        )
        return run, self.entry(run, "tests")

    def test_nightly_failures_are_compared_with_the_runs_before(self):
        store = Store(pathlib.Path(self.tmp, "shared"))
        first, e = self.with_tests({"a": "fail", "b": "pass", "c": "fail"}, store, 1)
        self.assertEqual(
            [(c["test"], c["mark"]) for c in e["comparison"]],
            [("a", "new"), ("c", "new")],
        )
        _, e = self.with_tests({"a": "fail", "b": "fail", "c": "pass"}, store, 2)
        self.assertEqual(
            {c["test"]: c["mark"] for c in e["comparison"]},
            {"a": f"still failing since {first['id']}", "b": "new", "c": "fixed"},
        )
        _, e = self.with_tests({"a": "fail"}, store, 3, context="review")
        self.assertNotIn("comparison", e)  # a review is not compared run to run

    def test_a_review_failure_that_failed_the_same_way_in_the_last_nightly(self):
        store = Store(pathlib.Path(self.tmp, "shared"))
        self.with_tests({"a": "fail"}, store, 1)
        _, e = self.with_tests({"a": "fail"}, store, 2, context="review")
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["also_fail_on_base"]),
            (outcome.GREEN, ["a"]),
        )
        self.assertIn("1 also fail on base", e["verdict"]["notes"])
        _, e = self.with_tests(
            {"a": "fail"}, store, 3, context="review", reason="other"
        )
        self.assertEqual(e["verdict"]["outcome"], outcome.RED)

    def test_a_big_drop_from_the_last_green_run_is_partial(self):
        store = Store(pathlib.Path(self.tmp, "shared"))
        _, e = self.with_tests({f"t{k}": "pass" for k in range(10)}, store, 1)
        self.assertEqual(e["verdict"]["notes"], ["no baseline yet"])
        _, e = self.with_tests({"t0": "pass", "t1": "pass"}, store, 2)
        self.assertEqual(
            (e["verdict"]["outcome"], e["verdict"]["reasons"]),
            (outcome.PARTIAL, ["ran 2; last green ran 10"]),
        )

    def failed_shard(self, rerun_test=None):
        """A review run whose second shard of `tests` failed `divides`, saved."""
        failing = results_with(
            {"module": "m", "test": "divides", "status": "fail", "reason": "boom"}
        )
        passing = results_with({"module": "m", "test": "adds", "status": "pass"})
        fields = {"rerun_test": rerun_test} if rerun_test else {}
        plan_jobs = [
            job("build", "make"),
            job(
                "tests",
                "run",
                "{shard}",
                kind="test",
                results="json",
                needs=["build"],
                shards=2,
                **fields,
            ),
        ]
        outputs = {
            "tests-1": {"output/testruns_results.json": passing},
            "tests-2": {"rc": "1", "output/testruns_results.json": failing},
        }
        run, _ = self.go(
            plan_jobs, lambda spec: outputs.get(spec["run"], {}), now=self.day(1)
        )
        runs.save(self.store, run)
        return run

    def repro(self, run_id, test, play=lambda spec: {}):
        self.again = Fake("far", {"type": "fake"}, play)
        said = []
        code = commands.repro(
            self.cfg,
            self.store,
            run_id,
            test,
            backends={"far": self.again},
            say=said.append,
            sleep=lambda s: None,
            now=self.day(2),
        )
        return code, said

    def test_repro_reruns_one_test_after_its_needs_chain(self):
        old = self.failed_shard(rerun_test=["run", "--only", "{module}::{test}"])
        failed = self.entry(old, "tests-2")
        block = failed["reproduce"]["divides"]
        self.assertIn("test:     run --only m::divides", block)
        self.assertIn("pins:     host v1", block)
        self.assertEqual(block[-1], f"rerun:    rk tests repro {old['id']} divides")
        code, said = self.repro(old["id"], "divides")
        self.assertEqual(code, 0, said)
        self.assertEqual([s["run"] for s in self.again.specs], ["build", "tests"])
        last = self.again.specs[1]
        self.assertEqual(
            (last["argv"], last["runner"], last["rerun"]),
            (["run", "--only", "m::divides"], failed["runner"], None),
        )
        new_id = said[0].rsplit(" ", 1)[1]
        self.assertEqual(said[0], f"repro of divides from {old['id']}: run {new_id}")
        new = runs.load(self.store, new_id)
        self.assertEqual(
            (new["repro"], new["pins"], new["shas"]["base"]),
            (
                {"of": old["id"], "test": "divides", "job_run": "tests-2"},
                old["pins"],
                old["shas"]["base"],
            ),
        )
        self.assertIn(f"review · {new_id} · GREEN · gate PASS", said)

    def test_repro_without_rerun_test_reruns_the_shard(self):
        old = self.failed_shard()
        self.assertEqual(
            self.entry(old, "tests-2")["reproduce"]["divides"][-2],
            "test:     run {shard}",
        )
        passing = results_with({"module": "m", "test": "divides", "status": "pass"})
        code, said = self.repro(
            old["id"],
            "divides",
            lambda spec: {"output/testruns_results.json": passing},
        )
        self.assertEqual(code, 0, said)
        self.assertEqual(
            [(s["run"], s["argv"]) for s in self.again.specs],
            [("build", ["make"]), ("tests-2", ["run", "2"])],
        )

    def test_repro_refuses_what_it_cannot_find(self):
        old = self.failed_shard()
        self.assertEqual(
            self.repro(old["id"], "nope"),
            (4, [f"REFUSED: no job of run {old['id']} failed or reran nope"]),
        )
        self.assertEqual(
            self.repro("20260101T000000Z-none", "divides"),
            (4, ["REFUSED: no run 20260101T000000Z-none in the test runs' state"]),
        )
        args = types.SimpleNamespace(
            verb="repro", words=[old["id"]], context=None, pr=None
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = commands.main(args, self.cfg, self.store, backends={})
        self.assertEqual(
            (code, out.getvalue()), (4, "REFUSED: rk tests repro RUN-ID TEST\n")
        )


class TestFlakyReruns(Runs):
    """The flaky rerun on the local backend: in the job's slot, before its work folder goes."""

    def flaky(self, mode, alone=True):
        argv = ["{python}", "flaky.py", "{output}", "{work}", mode]
        fields = {"kind": "test", "results": "junit"}
        if alone:
            fields["rerun_test"] = argv + ["{test}"]
        run = self.start([job("tests", *argv, **fields)], context="review", pr=7)
        self.finish(run)
        return run, self.entry(run, "tests")

    def test_a_fail_then_pass_is_green_with_its_note_and_a_flake_line(self):
        run, e = self.flaky("flaky")
        v = e["verdict"]
        self.assertEqual(
            (v["outcome"], v["passed_on_rerun"]), (outcome.GREEN, ["divides"])
        )
        self.assertIn("passed on rerun: divides", v["notes"])
        self.assertEqual((outcome.outcome(run)["gate"], len(e["tries"])), ("PASS", 1))
        flakes = self.store.read_jsonl("testruns/flakes.jsonl")
        self.assertEqual(
            [(f["run"], f["test"], f["reason"]) for f in flakes],
            [(run["id"], "divides", "boom")],
        )
        # Both attempts' JUnit are kept: the first run's output, and the rerun's own folder.
        folder = e["tries"][0]["folder"]
        first = cases.junit(os.path.join(folder, "output"))
        self.assertEqual(
            [(t["test"], t["status"]) for t in first],
            [("adds", "pass"), ("divides", "fail")],
        )
        again = cases.junit(os.path.join(folder, "record", script.RERUN_FOLDER, "1"))
        self.assertEqual(
            [(t["test"], t["status"]) for t in again], [("divides", "pass")]
        )
        history = self.store.read_jsonl("testruns/history.jsonl")
        self.assertEqual(
            [(h["test"], h["status"], h["rerun"]) for h in history],
            [("adds", "pass", None), ("divides", "fail", "pass")],
        )

    def test_a_fail_twice_is_red_and_shows_properties_as_they_are(self):
        run, e = self.flaky("broken")
        v = e["verdict"]
        self.assertEqual((v["outcome"], v["passed_on_rerun"]), (outcome.RED, []))
        self.assertEqual(
            v["failures"][0]["properties"],
            [{"name": "seed", "value": "7"}, {"name": "device", "value": "a"}],
        )
        self.assertEqual(v["failures"][0]["tail"], ["step 1", "step 2"])
        self.assertEqual(self.store.read_jsonl("testruns/flakes.jsonl"), [])
        self.assertIn(
            "test:     {python} flaky.py {output} {work} broken divides",
            e["reproduce"]["divides"],
        )
        self.assertEqual(outcome.outcome(run)["gate"], "FAIL")

    def test_the_whole_job_again_without_rerun_test(self):
        _, e = self.flaky("flaky", alone=False)
        self.assertEqual(e["verdict"]["outcome"], outcome.GREEN)
        again = cases.junit(
            os.path.join(
                e["tries"][0]["folder"], "record", script.RERUN_FOLDER, "output"
            )
        )
        self.assertEqual([t["status"] for t in again], ["pass", "pass"])


if __name__ == "__main__":
    unittest.main()
