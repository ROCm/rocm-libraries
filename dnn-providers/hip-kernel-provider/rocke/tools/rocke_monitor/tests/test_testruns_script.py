# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/script.py, trees.py, results.py and backends/: the job script run alone (its order, its
environment allow-list, a stop at each step, the record), each activation piece, the trees made from a clone (the
merge commit, the shallow repository), a job's results read, and the backend registry and the `local` backend's own
answers.
"""

import json
import os
import pathlib
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from rkmon_lib.store import Store  # noqa: E402
from rkmon_lib.testruns import backends, results, script, trees  # noqa: E402
from rkmon_lib.testruns.backends import local  # noqa: E402
from tree_repo import commit, g  # noqa: E402

# A made-up test runner: adds passes; divides and "it's odd" fail the first time the work folder sees them, and pass
# after that unless the mode is `broken`. Names after the mode pick the tests (a rerun of one).
RERUNNABLE = """import json, os, sys
out, work, mode, only = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
again = os.path.exists(os.path.join(work, "ran"))
open(os.path.join(work, "ran"), "a").write("x")
names = ["adds", "divides", "it's odd"]
ok = {n: n == "adds" or (again and mode == "flaky") for n in names}
tests = [{"test": n, "status": "pass" if ok[n] else "fail", "reason": "" if ok[n] else "boom"}
         for n in names if not only or n in only]
doc = {"format": "testruns.results", "edition": 1, "tests": tests}
json.dump(doc, open(os.path.join(out, "testruns_results.json"), "w"))
sys.exit(0 if all(t["status"] == "pass" for t in tests) else 1)
"""
TWO_MODULES = """import json, os, sys
out, work, only = sys.argv[1], sys.argv[2], sys.argv[3:]
again = os.path.exists(os.path.join(work, "ran"))
open(os.path.join(work, "ran"), "a").write("x")
ok = {"mod_a": False, "mod_b": again}
tests = [{"module": m, "test": "test_x", "status": "pass" if ok[m] else "fail", "reason": "" if ok[m] else "boom"}
         for m in ok if not only or only == [m, "test_x"]]
doc = {"format": "testruns.results", "edition": 1, "tests": tests}
json.dump(doc, open(os.path.join(out, "testruns_results.json"), "w"))
sys.exit(0 if all(t["status"] == "pass" for t in tests) else 1)
"""
CHECK_INPUT = {"format": "testruns.check_input", "edition": 1, "trees": []}
SHOW = "import json, os, sys; json.dump(dict(os.environ), open(sys.argv[1], 'w')); print('ran')"
# A made-up preflight that shows its environment in the work folder and answers ok.
PREFLIGHT_SHOWS = """import json, os, sys
a = sys.argv
out, work = a[a.index("--out") + 1], a[a.index("--work") + 1]
json.dump(dict(os.environ), open(os.path.join(work, "preflight_env.json"), "w"))
json.dump({"verdict": "ok"}, open(out, "w"))
"""


def gone(pid, wait_s=10):
    """Whether process PID ends (or is left a zombie) within WAIT_S seconds."""
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        try:
            state = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1]
        except OSError:
            return True
        if state.split()[0] == "Z":
            return True
        time.sleep(0.1)
    return False


class Job(unittest.TestCase):
    """The job script run as a backend runs it, in folders of a temporary one."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", self.tmp])
        self.inputs = os.path.join(self.tmp, "inputs")
        os.makedirs(self.inputs)
        for name, path in script.HANDED.items():
            pathlib.Path(self.inputs, name).write_text(pathlib.Path(path).read_text())
        pathlib.Path(self.inputs, "check_input.json").write_text(
            json.dumps(CHECK_INPUT)
        )
        self.record = os.path.join(self.tmp, "record")
        self.output = os.path.join(self.tmp, "output")

    def run_job(self, **spec):
        spec = {
            "run": "one",
            "runner": "cpu",
            "argv": [sys.executable, "-c", SHOW, "{output}/env.json"],
            "cwd": self.tmp,
            "env": {},
            "pieces": [],
            "limit_s": 60,
            **spec,
        }
        path = os.path.join(self.tmp, "job.sh")
        pathlib.Path(path).write_text(script.write(spec))
        folders = ["work", "output", "record", "inputs", "private"]
        args = [os.path.join(self.tmp, f) for f in folders]
        env = {
            "PATH": os.environ["PATH"],
            "HOME": self.tmp,
            "SECRET_LIKE": "x",
            "LANG": "C.UTF-8",
        }
        done = subprocess.run(
            ["bash", path, *args], env=env, capture_output=True, text=True, timeout=60
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return script.read_record(self.record)


class TestJobScript(Job):
    def test_the_command_runs_with_the_allow_list_and_the_plan_s_env(self):
        rec = self.run_job(
            env={"MODE": "fast"},
            pieces=[script.Piece("kit", ("export KIT_HOME=/k",), ("KIT_HOME",))],
        )
        self.assertEqual(
            (rec["phase"], rec["rc"], rec["timed_out"]), ("done", 0, False)
        )
        env = json.loads(pathlib.Path(self.output, "env.json").read_text())
        self.assertEqual(env["MODE"], "fast")
        self.assertEqual(env["KIT_HOME"], "/k")
        self.assertEqual(env["TMPDIR"], os.path.join(self.tmp, "private", "tmp"))
        self.assertNotIn("SECRET_LIKE", env)
        self.assertNotIn("RECORD", env)
        self.assertTrue(
            set(env) <= set(script.ALLOWED_ENV) | {"MODE", "KIT_HOME"}, sorted(env)
        )
        self.assertEqual(rec["preflight"]["verdict"], "ok")
        self.assertIsNone(rec["recheck"])
        self.assertEqual(rec["environment"]["runner"], "cpu")
        self.assertEqual(pathlib.Path(self.record, "command.log").read_text(), "ran\n")
        self.assertEqual(set(os.listdir(self.record)) - set(script.RECORD_FILES), set())

    def test_the_pieces_and_the_preflight_see_the_allow_list_alone(self):
        pathlib.Path(self.inputs, "preflight.py").write_text(PREFLIGHT_SHOWS)
        show = f'"$PYTHON" -c {shlex.quote(SHOW)} "$PRIVATE/activation_env.json"'
        rec = self.run_job(pieces=[script.Piece("kit", (show,), ())])
        self.assertEqual((rec["phase"], rec["rc"]), ("done", 0))
        for seen in (
            os.path.join(self.tmp, "private", "activation_env.json"),
            os.path.join(self.tmp, "work", "preflight_env.json"),
        ):
            env = json.loads(pathlib.Path(seen).read_text())
            self.assertNotIn("SECRET_LIKE", env)
            self.assertEqual(env["HOME"], self.tmp)
            self.assertTrue(
                set(env) <= set(script.ALLOWED_ENV) | {"_", "PWD", "OLDPWD", "SHLVL"}
            )

    def test_a_preflight_that_hangs_is_stopped_at_its_limit(self):
        pathlib.Path(self.inputs, "preflight.py").write_text(
            "import time\ntime.sleep(60)\n"
        )
        started = time.monotonic()
        rec = self.run_job(preflight_limit_s=1, grace_s=0)
        self.assertLess(time.monotonic() - started, 30)
        self.assertEqual(
            (rec["phase"], rec["preflight"], rec["rc"]), ("preflight", None, None)
        )

    def test_what_the_command_leaves_running_is_stopped_when_it_ends(self):
        leave = (
            "import subprocess, sys; p = subprocess.Popen(['sleep', '300']); "
            "open(sys.argv[1], 'w').write(str(p.pid))"
        )
        rec = self.run_job(argv=[sys.executable, "-c", leave, "{output}/pid"])
        self.assertEqual((rec["phase"], rec["rc"]), ("done", 0))
        pid = int(pathlib.Path(self.output, "pid").read_text())
        self.assertTrue(gone(pid), f"process {pid} still runs")

    def test_the_artifacts_are_moved_out_of_the_output(self):
        make = (
            "import os, sys; o = sys.argv[1]; os.makedirs(o + '/install/lib'); "
            "open(o + '/install/lib/x.so', 'w').write('x'); open(o + '/log.txt', 'w').write('l'); "
            "open(o + '/one', 'w').write('1')"
        )
        rec = self.run_job(
            argv=[sys.executable, "-c", make, "{output}"],
            artifacts=["install/lib", "one", "absent"],
        )
        self.assertEqual((rec["phase"], rec["rc"]), ("done", 0))
        kept = os.path.join(self.tmp, script.ARTIFACTS)
        self.assertEqual(sorted(os.listdir(self.output)), ["install", "log.txt"])
        self.assertEqual(os.listdir(os.path.join(self.output, "install")), [])
        self.assertEqual(sorted(os.listdir(kept)), ["install", "one"])
        self.assertEqual(pathlib.Path(kept, "install", "lib", "x.so").read_text(), "x")

    def test_the_exit_code_is_recorded_and_the_script_ends_0(self):
        rec = self.run_job(argv=[sys.executable, "-c", "import sys; sys.exit(5)"])
        self.assertEqual((rec["phase"], rec["rc"]), ("done", 5))

    def test_each_step_that_stops_the_job_says_why(self):
        rec = self.run_job(pieces=[script.Piece("kit", ("false",), ())])
        self.assertEqual(
            (rec["phase"], rec["activation_failed"], rec["rc"]),
            ("activation", "kit", None),
        )
        os.remove(os.path.join(self.record, "phase"))
        os.remove(os.path.join(self.record, "activation_failed"))
        rec = self.run_job(cwd=os.path.join(self.tmp, "absent"))
        self.assertEqual(
            (rec["phase"], rec["cwd_missing"], rec["rc"]),
            ("command", os.path.join(self.tmp, "absent"), None),
        )

    def test_a_preflight_that_refuses_stops_before_the_command(self):
        pathlib.Path(self.inputs, "check_input.json").write_text(
            json.dumps(dict(CHECK_INPUT, programs=["no-such-program-here"]))
        )
        rec = self.run_job()
        self.assertEqual((rec["phase"], rec["rc"]), ("preflight", None))
        self.assertEqual(rec["preflight"]["verdict"], "cannot_run_here")
        self.assertFalse(os.path.exists(os.path.join(self.output, "env.json")))

    def test_the_recheck_runs_before_the_command(self):
        store = os.path.join(self.tmp, "store")
        os.makedirs(os.path.join(store, "envs"))
        pathlib.Path(self.inputs, "check_input.json").write_text(
            json.dumps(
                dict(
                    CHECK_INPUT,
                    recheck=[{"stop": store, "path": os.path.join(store, "envs")}],
                )
            )
        )
        rec = self.run_job(recheck=True)
        self.assertEqual((rec["recheck"]["verdict"], rec["rc"]), ("ok", 0))
        os.chmod(os.path.join(store, "envs"), 0o777)
        for name in os.listdir(self.record):
            os.remove(os.path.join(self.record, name))
        os.remove(os.path.join(self.output, "env.json"))
        rec = self.run_job(recheck=True)
        self.assertEqual(rec["recheck"]["verdict"], "broken")
        self.assertEqual(
            rec["recheck"]["reason"],
            f"{os.path.realpath(os.path.join(store, 'envs'))} is no longer owned by the job's account",
        )
        self.assertEqual((rec["phase"], rec["rc"]), ("recheck", None))

    def test_the_watch_stops_a_hang(self):
        hang = (
            "import time; print('case_a'); print('case_b', flush=True); time.sleep(60)"
        )
        diagnose = [sys.executable, "-c", "print('state of the node')"]
        rec = self.run_job(
            argv=[sys.executable, "-c", hang], limit_s=1, grace_s=1, diagnose=diagnose
        )
        self.assertTrue(rec["timed_out"])
        self.assertEqual(
            (rec["last_lines"], rec["last_test"]), (["case_a", "case_b"], "case_b")
        )
        self.assertEqual(
            pathlib.Path(self.record, "diagnose.log").read_text(), "state of the node\n"
        )
        self.assertIsNotNone(rec["rc"])
        self.assertEqual(rec["phase"], "done")

    def test_an_empty_record_reads(self):
        rec = script.read_record(os.path.join(self.tmp, "none"))
        self.assertEqual(
            (
                rec["phase"],
                rec["rc"],
                rec["timed_out"],
                rec["preflight"],
                rec["environment"],
            ),
            ("", None, False, None, {}),
        )


class TestFlakyRerun(Job):
    """The job script's rerun of the failing tests, in the work folder the first run left."""

    def rerunnable(self, mode, alone=True, **spec):
        runner = os.path.join(self.tmp, "rerunnable.py")
        pathlib.Path(runner).write_text(RERUNNABLE)
        argv = [sys.executable, runner, "{output}", "{work}", mode]
        rerun = {"results": "json", "argv": argv + ["{test}"] if alone else None}
        return self.run_job(argv=argv, rerun=rerun, **spec)

    def attempt(self, *parts):
        return os.path.join(self.record, script.RERUN_FOLDER, *parts)

    def test_each_failing_test_rerun_alone(self):
        rec = self.rerunnable("flaky")
        self.assertEqual((rec["rc"], rec["phase"]), (1, "done"))
        self.assertEqual(
            pathlib.Path(self.attempt("tests")).read_text().splitlines(),
            ["divides\t", "it's odd\t"],
        )
        self.assertEqual(
            results.reruns({"results": "json"}, self.record),
            {("", "divides"): "pass", ("", "it's odd"): "pass"},
        )
        # Each rerun has its own output folder; the first attempt's results stay as they were.
        again = json.loads(
            pathlib.Path(self.attempt("2", results.RESULTS_FILE)).read_text()
        )
        self.assertEqual([t["test"] for t in again["tests"]], ["it's odd"])
        first = json.loads(pathlib.Path(self.output, results.RESULTS_FILE).read_text())
        self.assertEqual(
            [t["status"] for t in first["tests"]], ["pass", "fail", "fail"]
        )

    def test_tests_that_fail_again(self):
        self.rerunnable("broken")
        self.assertEqual(
            results.reruns({"results": "json"}, self.record),
            {("", "divides"): "fail", ("", "it's odd"): "fail"},
        )

    def test_the_whole_command_again(self):
        self.rerunnable("flaky", alone=False)
        self.assertTrue(os.path.exists(self.attempt("output", results.RESULTS_FILE)))
        self.assertEqual(
            results.reruns({"results": "json"}, self.record),
            {("", "divides"): "pass", ("", "it's odd"): "pass"},
        )

    def test_two_modules_with_a_test_of_the_same_name(self):
        runner = os.path.join(self.tmp, "two_modules.py")
        pathlib.Path(runner).write_text(TWO_MODULES)
        argv = [sys.executable, runner, "{output}", "{work}"]
        for alone in (True, False):
            with self.subTest(alone=alone):
                for folder in ("work", "output", "record"):
                    subprocess.run(["rm", "-rf", os.path.join(self.tmp, folder)])
                    os.makedirs(os.path.join(self.tmp, folder))
                rerun = {
                    "results": "json",
                    "argv": argv + ["{module}", "{test}"] if alone else None,
                }
                self.run_job(argv=argv, rerun=rerun)
                self.assertEqual(
                    pathlib.Path(self.attempt("tests")).read_text(),
                    "test_x\tmod_a\ntest_x\tmod_b\n",
                )
                self.assertEqual(
                    results.reruns({"results": "json"}, self.record),
                    {("mod_a", "test_x"): "fail", ("mod_b", "test_x"): "pass"},
                )

    def test_nothing_failing_reruns_nothing(self):
        rec = self.run_job(rerun={"results": "json", "argv": None})
        self.assertEqual(
            (rec["rc"], pathlib.Path(self.attempt("tests")).read_text()), (0, "")
        )
        self.assertFalse(os.path.exists(self.attempt("output")))

    def test_no_rerun_after_a_time_out(self):
        hang = "import time; time.sleep(60)"
        rec = self.run_job(
            argv=[sys.executable, "-c", hang],
            limit_s=1,
            grace_s=0,
            rerun={"results": "json", "argv": None},
        )
        self.assertTrue(rec["timed_out"])
        self.assertFalse(os.path.exists(self.attempt()))


class TestPieces(unittest.TestCase):
    def test_words(self):
        self.assertEqual(script.word("{output}/junit"), '"$OUTPUT"/junit')
        self.assertEqual(script.word("{python}"), '"$PYTHON"')
        self.assertEqual(script.word("a b;$(x)"), "'a b;$(x)'")
        self.assertEqual(script.word(""), "''")
        self.assertEqual(script.word("{output_of:build}"), "'{output_of:build}'")

    def test_activation_by_kind(self):
        self.assertEqual(
            script.activation({"name": "host", "kind": "host"}),
            script.Piece("host", (), ()),
        )
        tree = {
            "name": "kit",
            "kind": "tree",
            "path_var": "KIT",
            "source": {"installed": "/opt/kit"},
        }
        self.assertEqual(
            script.activation(tree),
            script.Piece("kit", ("export KIT=/opt/kit",), ("KIT",)),
        )
        self.assertEqual(
            script.activation(tree, "/p/kit").lines, ("export KIT=/p/kit",)
        )
        py = {"name": "py", "kind": "python", "develop": ["tools/pkg"]}
        piece = script.activation(py, "/envs/py-1", "/t")
        self.assertEqual(piece.names, ("VIRTUAL_ENV",))
        self.assertIn(
            '/envs/py-1/bin/python3 -m venv --without-pip "$PRIVATE/venv"', piece.lines
        )
        self.assertIn('PYTHON="$PRIVATE/venv/bin/python3"', piece.lines)
        self.assertEqual(
            piece.lines[-1],
            '"$PYTHON" -m pip install -q --no-deps --no-build-isolation -e /t/tools/pkg',
        )
        for bad in (({"name": "img", "kind": "image"},), (py,), (py, "/envs/py-1")):
            with self.assertRaises(ValueError):
                script.activation(*bad)

    def test_the_light_python_layer_sees_the_prepared_packages(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", tmp])
        piece = script.activation(
            {"name": "py", "kind": "python"},
            os.path.dirname(os.path.dirname(sys.executable)),
        )
        body = "\n".join(
            [
                "set -e",
                "PRIVATE=$1",
                *piece.lines,
                '"$PYTHON" -c "import sys; print(sys.prefix)"',
            ]
        )
        done = subprocess.run(
            ["bash", "-c", body, "x", tmp], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), os.path.join(tmp, "venv"))
        site = subprocess.run(
            [
                os.path.join(tmp, "venv", "bin", "python3"),
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.assertTrue(os.path.exists(os.path.join(site, script.LAYER)))


class TestTrees(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", self.tmp])
        self.repo = os.path.join(self.tmp, "repo")
        os.makedirs(self.repo)
        g(self.repo, "init", "-q", "-b", "develop")
        self.base = commit(self.repo, {"a.txt": "a\n", "b.txt": "b\n"}, "base")
        g(self.repo, "checkout", "-q", "-b", "pr")
        self.head = commit(self.repo, {"a.txt": "a2\n"}, "pr")
        g(self.repo, "checkout", "-q", "-b", "other", self.base)
        self.clash = commit(self.repo, {"a.txt": "a3\n"}, "other")

    def test_the_merge_commit_is_the_same_each_time(self):
        merge = trees.merge_commit(self.repo, self.base, self.head)
        self.assertEqual(trees.merge_commit(self.repo, self.base, self.head), merge)
        self.assertEqual(
            g(self.repo, "rev-parse", f"{merge}^1", f"{merge}^2").split(),
            [self.base, self.head],
        )
        with self.assertRaises(ValueError):
            trees.merge_commit(self.repo, self.clash, self.head)

    def test_the_shallow_repository_holds_exactly_its_commits(self):
        merge = trees.merge_commit(self.repo, self.base, self.head)
        dest = os.path.join(self.tmp, "tree")
        trees.shallow(self.repo, dest, [self.base, merge], merge)
        self.assertEqual(g(dest, "symbolic-ref", "HEAD"), "refs/heads/testruns")
        self.assertEqual(g(dest, "rev-parse", "HEAD"), merge)
        self.assertEqual(g(dest, "rev-parse", f"refs/testruns/{self.base}"), self.base)
        self.assertEqual(pathlib.Path(dest, "a.txt").read_text(), "a2\n")
        self.assertEqual(g(dest, "status", "--porcelain"), "")
        self.assertEqual(g(dest, "diff", "--name-only", self.base, "HEAD"), "a.txt")
        self.assertEqual(g(dest, "rev-list", "--count", "HEAD"), "1")
        absent = subprocess.run(
            ["git", "-C", dest, "cat-file", "-e", self.head], capture_output=True
        )
        self.assertNotEqual(absent.returncode, 0)

    def test_unpack(self):
        dest = os.path.join(self.tmp, "files")
        trees.unpack(self.repo, self.base, dest)
        self.assertEqual(sorted(os.listdir(dest)), ["a.txt", "b.txt"])
        with self.assertRaises(ValueError):
            trees.unpack(self.repo, "0" * 40, os.path.join(self.tmp, "none"))


class TestResults(unittest.TestCase):
    def test_read(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", tmp])
        self.assertEqual(results.read({"results": "exit"}, tmp), (None, ""))
        self.assertEqual(
            results.read({"results": "hook"}, tmp),
            (None, "results of kind hook are not read here"),
        )
        job = {"results": "json"}
        self.assertEqual(results.read(job, tmp), (None, "results missing"))
        path = pathlib.Path(tmp, results.RESULTS_FILE)
        path.write_text("{")
        self.assertTrue(results.read(job, tmp)[1].startswith("results unreadable: "))
        path.write_text(
            json.dumps({"format": "testruns.results", "edition": 9, "tests": []})
        )
        self.assertTrue(results.read(job, tmp)[1].startswith("results refused: "))
        doc = {
            "format": "testruns.results",
            "edition": 1,
            "tests": [{"test": "a", "status": "pass"}],
        }
        path.write_text(json.dumps(doc))
        self.assertEqual(results.read(job, tmp), (doc, ""))


class TestBackends(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", self.tmp])
        self.store = Store(pathlib.Path(self.tmp, "state"))

    def make(self, settings):
        return backends.make(
            "here",
            settings,
            store=self.store,
            repo=self.tmp,
            work_root=os.path.join(self.tmp, "w"),
        )

    def test_the_registry(self):
        with self.assertRaises(ValueError) as e:
            backends.make("far", {"type": "elsewhere"})
        self.assertEqual(str(e.exception), "far: no backend of type 'elsewhere' here")
        self.assertIsInstance(self.make({"type": "local"}), local.Local)
        for op, args in (
            ("describe", ()),
            ("busy", ()),
            ("poll", ([],)),
            ("prune", ([],)),
            ("release", ("r1",)),
        ):
            with self.assertRaises(NotImplementedError):
                getattr(backends.Backend("b", {}), op)(*args)

    def test_the_local_backend_s_answers(self):
        b = self.make({"type": "local", "slots": 2})
        d = b.describe()
        self.assertEqual(
            (d["kinds"], d["exclusive_machine"], d["slots"], d["storage"]),
            (
                ["host", "tree", "python"],
                False,
                2,
                [os.path.join(self.tmp, "w", "envs")],
            ),
        )
        self.assertEqual(b.busy(), 0)
        self.assertEqual(b.list_ours(), [])
        py = {"name": "py", "kind": "python"}
        self.assertEqual(
            b.prepared(py, "p1"), os.path.join(self.tmp, "w", "envs", "py-p1")
        )
        self.assertIsNone(b.prepared(py, None))
        self.assertIsNone(b.prepared({"name": "kit", "kind": "tree"}, "1"))
        self.assertIsNone(b.prepare({"name": "host", "kind": "host"}, None))
        self.assertIsNone(
            b.prepare(
                {"name": "kit", "kind": "tree", "source": {"installed": "/k"}}, "1"
            )
        )
        for c in (py, {"name": "kit", "kind": "tree", "source": {"git": "x"}}):
            with self.assertRaises(ValueError):
                b.prepare(c, "1")
        with self.assertRaises(ValueError):
            b.submit({}, exclusive=True)
        envs_folder = os.path.join(self.tmp, "w", "envs")
        for name in ("py-old", "py-p1", "py-tools-p2"):
            os.makedirs(os.path.join(envs_folder, name))
        self.assertEqual(b.prune(["p1", "p2"]), [os.path.join(envs_folder, "py-old")])
        self.assertEqual(sorted(os.listdir(envs_folder)), ["py-p1", "py-tools-p2"])
        self.assertEqual(b.prune(["p2"]), [os.path.join(envs_folder, "py-p1")])
        self.assertEqual(b.prune([]), [os.path.join(envs_folder, "py-tools-p2")])
        self.assertEqual(os.listdir(envs_folder), [])
        stage = os.path.join(self.tmp, "w", "stage")
        os.makedirs(os.path.join(stage, "r1", "tree"))
        os.makedirs(os.path.join(stage, "r2"))
        b.release("r1")
        b.release("r3")
        self.assertEqual(os.listdir(stage), ["r2"])
        other = self.make({"type": "local", "storage": {"envs": "/elsewhere/envs"}})
        self.assertEqual(other.describe()["storage"], ["/elsewhere/envs"])

    def test_a_full_backend_leaves_the_job_waiting(self):
        b = self.make({"type": "local", "slots": 1})
        with mock.patch.object(local.Local, "busy", return_value=1):
            self.assertIsNone(b.submit({"dest": os.path.join(self.tmp, "d")}))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "d")))


if __name__ == "__main__":
    unittest.main()
