# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/hooks.py and commands.py, with tools/testruns_hooks/example.py: hook references, a slot hook's
run (its input, output, time limit, retry and the plan's exit 77), each point's example, bad hooks, the plan placed,
a `repo:` hook a PR changes still read from the base, the pin verbs, and every verb off while the feature is off.
"""

import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from rkmon_lib import features, prcode, runtime_config  # noqa: E402
from rkmon_lib.testruns import commands, formats, hooks, settings  # noqa: E402
from tree_repo import commit, g  # noqa: E402

EXAMPLE = "package:tools/testruns_hooks/example.py"
CPU = [
    {
        "name": "cpu",
        "backend": "here",
        "accelerator": None,
        "devices": 0,
        "blocking": True,
        "labels": {},
        "capabilities": {
            "os": "linux",
            "programs": ["git"],
            "python_modules": [],
            "resources": [],
            "exclusive_machine": False,
        },
    }
]


def cfg_with(**test_runs):
    return {"features": {"test_runs": {"enabled": True, **test_runs}}}


CFG = cfg_with(
    hooks={"plan": EXAMPLE},
    runners=[{"name": "cpu", "backend": "here", "environment": "host-env"}],
    environments={
        "host-env": {
            "components": [
                {
                    "name": "host",
                    "kind": "host",
                    "provides": {"os": "linux", "programs": ["git"]},
                }
            ]
        }
    },
    backends={"here": {"type": "local"}},
    contexts={
        "review": {"enabled": True, "runners": ["cpu"], "blocking_runners": ["cpu"]},
        "nightly": {"runners": ["cpu"]},
    },
)


class Slots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ["rm", "-rf", self.tmp])
        environ = {k: v for k, v in os.environ.items() if k != "RKMON_PR_RUNNER"}
        self.slot = lambda: prcode.Slot(
            environ=environ, tmp=os.path.join(self.tmp, "slots")
        )
        self.where = {
            "package_root": str(ROOT),
            "base_tree": self.tmp,
            "python": sys.executable,
            "slot": self.slot,
        }

    def hook(self, name, text):
        p = os.path.join(self.tmp, name)
        pathlib.Path(p).write_text(text)
        os.chmod(p, 0o755)
        return f"repo:{name}"


def plan_input(**extra):
    context = settings.context(CFG, "review")
    return hooks.plan_input(
        CFG,
        context,
        runners=CPU,
        shas={"base": "b" * 12},
        trees={},
        changed_files=[],
        **extra,
    )


class TestReferences(unittest.TestCase):
    def test_references(self):
        self.assertEqual(hooks.reference("repo:tools/h.py"), ("repo", "tools/h.py"))
        self.assertEqual(hooks.reference("deploy:./h.sh"), ("deploy", "h.sh"))
        for bad in (
            "h.py",
            "other:h.py",
            "repo:",
            "repo:/abs/h.py",
            "repo:../h.py",
            "repo:a/../../h.py",
            "repo:a/../h",
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                hooks.reference(bad)
        with self.assertRaises(ValueError):
            hooks.locate("deploy:h.py", "/p", "/b")
        with self.assertRaises(ValueError):
            hooks.locate("package:no/such.py", str(ROOT), "/b")

    def test_runtimes(self):
        self.assertEqual(
            hooks.argv("/h.py", "plan", "i", "o", "py"),
            ["py", "/h.py", "plan", "--input", "i", "--out", "o"],
        )
        self.assertEqual(
            hooks.argv("/h.sh", "plan", "i", "o", "py")[:2], ["bash", "/h.sh"]
        )
        self.assertEqual(hooks.argv("/h", "parse", "i", "o", "py")[:2], ["/h", "parse"])


class TestInvoke(Slots):
    def test_each_point_of_the_example(self):
        got = hooks.invoke("plan", EXAMPLE, plan_input(), **self.where)
        self.assertEqual(got.problem, "")
        self.assertEqual([j["name"] for j in got.doc["jobs"]], ["smoke"])
        doc = formats.stamped(
            "testruns.classify_input", {"job": "j", "failures": [{"test": "A.b"}]}
        )
        got = hooks.invoke("classify", EXAMPLE, doc, **self.where)
        self.assertEqual(got.doc["labels"], [{"test": "A.b", "label": "test"}])
        out = os.path.join(self.tmp, "output")
        os.makedirs(out)
        pathlib.Path(out, "summary.json").write_text(
            json.dumps({"tests": [{"name": "A", "status": "pass"}]})
        )
        doc = formats.stamped("testruns.parse_input", {"job": "j", "output": out})
        got = hooks.invoke("parse", EXAMPLE, doc, **self.where)
        self.assertEqual(
            (got.doc["format"], got.doc["tests"]),
            ("testruns.results", [{"test": "A", "status": "pass"}]),
        )
        got = hooks.invoke("parse", EXAMPLE, dict(doc, output=self.tmp), **self.where)
        self.assertEqual(got.doc["format"], "testruns.parse")
        with self.assertRaises(ValueError):
            hooks.invoke("preflight", EXAMPLE, doc, **self.where)
        src, dest = os.path.join(self.tmp, "p.json"), os.path.join(self.tmp, "pre.json")
        pathlib.Path(src).write_text(
            json.dumps(formats.stamped("testruns.preflight_input", {"runner": "cpu"}))
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/testruns_hooks/example.py"),
                "preflight",
                "--input",
                src,
                "--out",
                dest,
            ],
            check=True,
        )
        self.assertEqual(
            formats.check(
                json.loads(pathlib.Path(dest).read_text()), "testruns.preflight"
            ),
            [],
        )

    def test_bad_hooks(self):
        count = os.path.join(self.tmp, "count")
        failing = self.hook("fail.sh", f"echo x >> {count}\necho broken >&2\nexit 1\n")
        got = hooks.invoke("plan", failing, plan_input(), **self.where)
        self.assertEqual(got.problem, "hook failed: plan (broken)")
        self.assertEqual(pathlib.Path(count).read_text().count("x"), 2, "retried once")
        os.remove(count)
        nothing = self.hook("none.sh", f"echo x >> {count}\nexit 77\n")
        got = hooks.invoke("plan", nothing, plan_input(), **self.where)
        self.assertTrue(got.nothing_here)
        self.assertEqual(
            pathlib.Path(count).read_text().count("x"), 1, "exit 77 is not retried"
        )
        garbage = self.hook("garbage.sh", 'echo "{" > "$5"\n')
        self.assertTrue(
            hooks.invoke(
                "plan", garbage, plan_input(), **self.where
            ).problem.startswith("hook failed: plan (its output")
        )
        edition = self.hook(
            "edition.sh",
            'echo \'{"format": "testruns.plan", "edition": 2, "jobs": []}\' > "$5"\n',
        )
        got = hooks.invoke("plan", edition, plan_input(), **self.where)
        self.assertIn("edition: 2 is an edition the reader can't read", got.problem)
        field = self.hook(
            "field.sh",
            'echo \'{"format": "testruns.plan", "edition": 1, "jobs": [], "extra": 1}\' > "$5"\n',
        )
        self.assertIn(
            "extra: a field edition 1 does not have",
            hooks.invoke("plan", field, plan_input(), **self.where).problem,
        )
        slow = self.hook("slow.sh", "sleep 5\n")
        with mock.patch.dict(hooks.SECONDS, {"plan": 1}):
            got = hooks.invoke("plan", slow, plan_input(), attempts=1, **self.where)
        self.assertEqual(got.code, 124)
        self.assertTrue(got.problem.startswith("hook failed: plan"))
        self.assertTrue(
            hooks.invoke(
                "plan", "repo:missing.py", plan_input(), **self.where
            ).problem.startswith("hook failed: plan")
        )

    def test_the_input_reaches_the_hook_and_a_deploy_hook_is_handed_over(self):
        deploy = os.path.join(self.tmp, "deploy")
        os.makedirs(deploy)
        pathlib.Path(deploy, "echo.sh").write_text(
            'python3 -c "import json,sys; d=json.load(open(sys.argv[1])); '
            "json.dump({'format': 'testruns.plan', 'edition': 1, 'jobs': [], 'notes': [d['context'], d['options']['k']]}, open(sys.argv[2], 'w'))\" \"$3\" \"$5\"\n"
        )
        doc = plan_input()
        doc["options"] = {"k": "v"}
        got = hooks.invoke(
            "plan", "deploy:echo.sh", doc, deploy_folder=deploy, **self.where
        )
        self.assertEqual((got.problem, got.doc["notes"]), ("", ["review", "v"]))

    def test_the_plan_refused_and_placed(self):
        jobs = {
            "jobs": [
                {
                    "name": "lint",
                    "kind": "check",
                    "command": ["x"],
                    "requirements": {"os": "linux"},
                },
                {
                    "name": "win",
                    "kind": "check",
                    "command": ["x"],
                    "requirements": {"os": "windows"},
                },
            ]
        }
        context = settings.context(CFG, "review")
        doc = plan_input()
        doc["options"] = jobs
        got = hooks.plan(CFG, context, runners=CPU, plan_input=doc, **self.where)
        self.assertEqual(got["problem"], "")
        self.assertEqual(
            [(p["run"], p["runner"]) for p in got["placements"]], [("lint", "cpu")]
        )
        self.assertEqual(
            [g["why"] for g in got["not_placed"]], ["no runner has: os:windows"]
        )
        doc["options"] = {"jobs": [{"name": "t", "kind": "test", "command": ["x"]}]}
        got = hooks.plan(CFG, context, runners=CPU, plan_input=doc, **self.where)
        self.assertTrue(
            got["problem"].startswith(
                "plan refused: t: a test job judged by its exit code"
            )
        )
        got = hooks.plan(cfg_with(), context, runners=CPU, plan_input=doc, **self.where)
        self.assertIn("no plan hook", got["problem"])


class TestPlanCommand(Slots):
    def test_a_repo_hook_the_pr_changes_is_read_from_the_base(self):
        repo = os.path.join(self.tmp, "clone")
        os.makedirs(repo)
        g(repo, "init", "-q", "-b", "develop")
        hook = 'import json,sys\njson.dump({"format": "testruns.plan", "edition": 1, "jobs": [{"name": "%s", "kind": "check", "command": ["x"]}]}, open(sys.argv[5], "w"))\n'
        base = commit(repo, {"ci/plan.py": hook % "from-base"}, "base")
        g(repo, "checkout", "-qb", "pr")
        head = commit(repo, {"ci/plan.py": hook % "from-the-pr"}, "pr changes its hook")
        g(repo, "update-ref", "refs/remotes/origin/develop", base)
        g(repo, "update-ref", "refs/remotes/origin/pr7", head)
        cfg = dict(CFG)
        cfg["features"] = {
            "test_runs": dict(
                CFG["features"]["test_runs"], hooks={"plan": "repo:ci/plan.py"}
            )
        }
        kw = {
            "repo": repo,
            "package_root": str(ROOT),
            "deploy_folder": None,
            "python": sys.executable,
            "slot": self.slot,
        }
        scratch = os.path.join(self.tmp, "scratch")
        os.makedirs(scratch)
        code, lines = commands.plan_lines(cfg, "review", 7, scratch=scratch, **kw)
        self.assertEqual((code, lines[1:]), (0, ["  from-base -> cpu"]), lines)
        self.assertTrue(
            pathlib.Path(scratch, "tree", "ci", "plan.py")
            .read_text()
            .count("from-the-pr")
        )
        code, lines = commands.plan_lines(
            cfg, "review", 8, scratch=os.path.join(self.tmp, "s2"), **kw
        )
        self.assertEqual(
            (code, lines),
            (4, ["REFUSED: the clone has no head of PR 8; its review fetches it"]),
        )
        code, lines = commands.plan_lines(
            cfg, "nightly", None, scratch=os.path.join(self.tmp, "s3"), **kw
        )
        self.assertEqual(code, 0, lines)

    def test_a_deploy_hook_is_read_beside_the_confirmed_settings(self):
        """rk tests plan reads a `deploy:` hook from the folder your confirmed deploy settings are delivered to; where
        none are delivered there is no deploy folder."""
        repo = os.path.join(self.tmp, "clone")
        os.makedirs(repo)
        g(repo, "init", "-q", "-b", "develop")
        base = commit(repo, {"README": "x\n"}, "base")
        g(repo, "update-ref", "refs/remotes/origin/develop", base)
        delivered = os.path.join(self.tmp, "settings")
        os.makedirs(os.path.join(delivered, "hooks"))
        pathlib.Path(delivered, runtime_config.LAYER_FILE).write_text("{}")
        pathlib.Path(delivered, "hooks", "plan.py").write_text(
            'import json,sys\njson.dump({"format": "testruns.plan", "edition": 1, "jobs": [{"name": "from-deploy", '
            '"kind": "check", "command": ["x"]}]}, open(sys.argv[5], "w"))\n'
        )
        cfg = dict(CFG, paths={"working_dir": self.tmp, "repo": repo})
        cfg["features"] = {
            "test_runs": dict(
                CFG["features"]["test_runs"], hooks={"plan": "deploy:hooks/plan.py"}
            )
        }
        args = types.SimpleNamespace(verb="plan", words=[], context="nightly", pr=None)
        store = types.SimpleNamespace(dir=pathlib.Path(self.tmp))
        with mock.patch.object(runtime_config, "SETTINGS_DIR", delivered):
            self.assertEqual(commands.deploy_hooks({"RKMON_CONTAINER": "1"}), delivered)
            self.assertIsNone(commands.deploy_hooks({}))
            out = io.StringIO()
            with mock.patch.dict(
                os.environ, {"RKMON_CONTAINER": "1"}
            ), contextlib.redirect_stdout(out):
                code = commands.main(
                    args, cfg, store, slot=self.slot, package_root=str(ROOT)
                )
        lines = out.getvalue().splitlines()
        self.assertEqual((code, lines[1:]), (0, ["  from-deploy -> cpu"]), lines)


class TestMain(unittest.TestCase):
    def run_main(self, cfg, verb, *words, **opts):
        args = types.SimpleNamespace(
            verb=verb, words=list(words), context=opts.get("context"), pr=opts.get("pr")
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = commands.main(args, cfg, self.store)
        return code, out.getvalue().splitlines()

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.store = types.SimpleNamespace(dir=pathlib.Path(d.name))

    def test_every_verb_is_off_while_the_feature_is_off(self):
        for verb in commands.VERBS:
            with self.subTest(verb):
                code, lines = self.run_main({}, verb)
                self.assertEqual(code, features.EXIT_OFF)
                self.assertEqual(
                    lines,
                    [
                        "OFF: test runs are off (features.test_runs.enabled), so nothing was done."
                    ],
                )
        self.assertFalse((self.store.dir / "testruns").exists())

    def test_the_pin_verbs(self):
        self.assertEqual(self.run_main(CFG, "pins"), (0, ["no pins yet"]))
        self.assertEqual(self.run_main(CFG, "set-pin", "host-env", "nope", "1")[0], 4)
        self.assertEqual(self.run_main(CFG, "set-pin", "other", "host", "1")[0], 4)
        self.assertEqual(self.run_main(CFG, "set-pin", "host-env")[0], 4)
        code, lines = self.run_main(CFG, "set-pin", "host-env", "host", "v1")
        self.assertEqual(
            (code, lines),
            (
                0,
                [
                    "host-env host: candidate v1; approve it with rk tests approve-pin host-env"
                ],
            ),
        )
        self.assertEqual(
            self.run_main(CFG, "approve-pin", "host-env"),
            (0, ["host-env host: active v1"]),
        )
        self.assertEqual(
            self.run_main(CFG, "decline-pin", "host-env"),
            (4, ["REFUSED: host-env has no candidate pin"]),
        )
        self.run_main(CFG, "set-pin", "host-env", "host", "v2")
        self.assertEqual(
            self.run_main(CFG, "decline-pin", "host-env"),
            (0, ["host-env host: declined v2"]),
        )
        self.assertEqual(
            self.run_main(CFG, "pins"),
            (0, ["host-env host: active v1, candidate None, cited none"]),
        )
        self.assertEqual(self.run_main(CFG, "plan")[0], 4)


if __name__ == "__main__":
    unittest.main()
