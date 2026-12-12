# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/carried.py and tools/carried.py: the content that lands with a PR and that is another open PR's work too
(stacked on its branch, or its commits carried), on a small made-up repository and state.
"""

import contextlib
import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib import carried, gitops, review  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
from tree_repo import commit, g  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "carried_tool", ROOT / "tools" / "carried.py"
)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

DEV = gitops.branch_ref("develop")
MISSING = "9" * 40
PASS = "CARRIED pass carries no other open PR's commits"


class Repo(unittest.TestCase):
    """develop; #1 (a1, a2) on develop; #2 built on #1's head, targeting develop (b1); #3 on #1's branch as its base
    (c1); #4 and #5 both on a third branch's commit s1 (d1, e1); #6 (f1, then a merge of a newer develop: m) and #7
    built on it (h1); #8 whose base is a branch no open PR heads (k1 on the branch's j1).
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        r = cls.repo = cls.tmp.name
        g(r, "init", "-q", "-b", "main")
        s = cls.sha = {"d0": commit(r, {"base.txt": "0\n"}, "d0")}
        g(r, "checkout", "-q", "-b", "a")
        s["a1"] = commit(r, {"a/one.cpp": "1\n"}, "a1")
        s["a2"] = commit(r, {"a/two.cpp": "2\n"}, "a2")
        g(r, "checkout", "-q", "-b", "b")
        s["b1"] = commit(r, {"b/x.py": "x\n"}, "b1")
        g(r, "checkout", "-q", "-b", "c", s["a2"])
        s["c1"] = commit(r, {"c/y.txt": "y\n"}, "c1")
        g(r, "checkout", "-q", "-b", "shared", s["d0"])
        s["s1"] = commit(r, {"s/z.cpp": "z\n"}, "s1")
        g(r, "checkout", "-q", "-b", "four")
        s["d1"] = commit(r, {"d/four.cpp": "4\n"}, "d1")
        g(r, "checkout", "-q", "-b", "five", s["s1"])
        s["e1"] = commit(r, {"e/five.cpp": "5\n"}, "e1")
        g(r, "checkout", "-q", "-b", "dev2", s["d0"])
        s["d2"] = commit(r, {"dev/new.cpp": "n\n"}, "d2")
        g(r, "checkout", "-q", "-b", "six", s["d0"])
        s["f1"] = commit(r, {"f/six.cpp": "6\n"}, "f1")
        g(r, "merge", "-q", "--no-edit", s["d2"])
        s["m"] = g(r, "rev-parse", "HEAD")
        g(r, "checkout", "-q", "-b", "seven")
        s["h1"] = commit(r, {"h/seven.cpp": "7\n"}, "h1")
        g(r, "checkout", "-q", "-b", "feature", s["d2"])
        s["j1"] = commit(r, {"j/feature.cpp": "j\n"}, "j1")
        g(r, "checkout", "-q", "-b", "eight")
        s["k1"] = commit(r, {"k/eight.cpp": "k\n"}, "k1")
        g(r, "update-ref", DEV, s["d2"])
        g(r, "update-ref", gitops.branch_ref("a"), s["a2"])
        g(r, "update-ref", gitops.branch_ref("feature"), s["j1"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def state(self, **extra) -> dict:
        s = self.sha

        def rec(n, head, head_ref, base="develop", status="open"):
            return {
                "n": n,
                "head": head,
                "head_ref": head_ref,
                "base": base,
                "status": status,
            }

        prs = {
            "1": rec(1, s["a2"], "a"),
            "2": rec(2, s["b1"], "b"),
            "3": rec(3, s["c1"], "c", base="a"),
            "4": rec(4, s["d1"], "four"),
            "5": rec(5, s["e1"], "five"),
            "6": rec(6, s["m"], "six"),
            "7": rec(7, s["h1"], "seven"),
            "8": rec(8, s["k1"], "eight", base="feature"),
        }
        prs.update(extra)
        return {"prs": prs}


class TestLibrary(Repo):
    def test_commits_and_their_files_a_merge_commit_brings_none(self):
        s = self.sha
        self.assertEqual(carried.commits(self.repo, DEV, s["a2"]), [s["a2"], s["a1"]])
        self.assertEqual(
            carried.files_of(self.repo, [s["a2"], s["a1"]]), ["a/one.cpp", "a/two.cpp"]
        )
        self.assertEqual(carried.files_of(self.repo, [s["m"], s["f1"]]), ["f/six.cpp"])
        self.assertEqual(carried.files_of(self.repo, []), [])

    def test_stacked_lists_what_the_base_holds_that_the_target_does_not(self):
        s = self.sha
        self.assertEqual(
            carried.stacked(self.repo, DEV, gitops.branch_ref("a")), [s["a2"], s["a1"]]
        )
        self.assertEqual(carried.stacked(self.repo, DEV, DEV), [])

    def test_carried_a_pr_built_on_another_carries_its_commits(self):
        s = self.sha
        found, unread = carried.carried(
            self.repo, DEV, s["b1"], [(1, s["a2"], DEV), (4, s["d1"], DEV)]
        )
        self.assertEqual(found, {1: [s["a2"], s["a1"]]})
        self.assertEqual(unread, 0)

    def test_a_pr_built_on_this_one_is_not_counted(self):
        s = self.sha
        found, unread = carried.carried(self.repo, DEV, s["a2"], [(2, s["b1"], DEV)])
        self.assertEqual((found, unread), ({}, 0))

    def test_both_carry_a_third_branch(self):
        s = self.sha
        self.assertEqual(
            carried.carried(self.repo, DEV, s["d1"], [(5, s["e1"], DEV)]),
            ({5: [s["s1"]]}, 0),
        )
        self.assertEqual(
            carried.carried(self.repo, DEV, s["e1"], [(4, s["d1"], DEV)]),
            ({4: [s["s1"]]}, 0),
        )

    def test_another_pr_at_the_same_head_carries_all_of_it(self):
        s = self.sha
        self.assertEqual(
            carried.carried(self.repo, DEV, s["d1"], [(9, s["d1"], DEV)]),
            ({9: [s["d1"], s["s1"]]}, 0),
        )

    def test_an_other_pr_the_clone_cannot_read_is_counted(self):
        s = self.sha
        found, unread = carried.carried(
            self.repo, DEV, s["b1"], [(9, MISSING, DEV), (1, s["a2"], "no-such-ref")]
        )
        self.assertEqual((found, unread), ({}, 2))

    def test_no_own_commits_nothing_to_compare(self):
        s = self.sha
        self.assertEqual(
            carried.carried(self.repo, DEV, s["d2"], [(9, MISSING, DEV)]), ({}, 0)
        )

    def test_an_unreadable_range_raises(self):
        with self.assertRaises(gitops.GitError):
            carried.carried(self.repo, DEV, MISSING, [])


class TestTool(Repo):
    def report(self, n, base=DEV, st=None):
        s = {1: "a2", 2: "b1", 3: "c1", 4: "d1", 5: "e1", 6: "m", 7: "h1", 8: "k1"}
        return tool.report(
            self.repo, st or self.state(), n, self.sha[s[n]], base, "develop"
        )

    def test_a_pr_carrying_another_prs_commits_lists_them_in_scope(self):
        s = self.sha
        out = self.report(2)
        self.assertEqual(
            out,
            [
                f"carried: 2 of this PR's commits are also #1's own (newest {s['a2'][:10]}); they land with this PR, "
                "and their files are in this PR's scope: review them here, not as the other PR's:",
                "  a/one.cpp",
                "  a/two.cpp",
                "CARRIED fail carries #1's commits (2): their files are in this PR's scope",
            ],
        )

    def test_the_pr_others_are_built_on_or_stacked_on_passes(self):
        self.assertEqual(self.report(1), [PASS])

    def test_a_pr_on_another_open_prs_branch_names_it_and_leaves_its_content_to_it(
        self,
    ):
        self.assertEqual(
            self.report(3, base=gitops.branch_ref("a")),
            [
                "stacked: the base is #1's head branch a, with 2 commits not on develop: #1's own, which its review "
                "reads; this PR's diff does not show them",
                PASS,
            ],
        )

    def test_a_base_branch_no_open_pr_heads_is_not_named(self):
        self.assertEqual(self.report(8, base=gitops.branch_ref("feature")), [PASS])

    def test_a_merge_of_develop_brings_no_files(self):
        out = self.report(7)
        self.assertIn("  f/six.cpp", out)
        self.assertNotIn("  dev/new.cpp", out)
        self.assertEqual(
            out[-1],
            "CARRIED fail carries #6's commits (2): their files are in this PR's scope",
        )

    def test_closed_prs_are_not_compared_and_unread_ones_are_counted(self):
        st = self.state()
        st["prs"]["1"]["status"] = "closed"
        st["prs"]["9"] = {
            "n": 9,
            "head": MISSING,
            "head_ref": "nine",
            "base": "develop",
            "status": "open",
        }
        self.assertEqual(
            self.report(2, st=st),
            ["(1 other open PR not read: the clone lacks its head or range)", PASS],
        )
        st["prs"]["10"] = dict(st["prs"]["9"], n=10)
        self.assertEqual(
            self.report(2, st=st)[0],
            "(2 other open PRs not read: the clone lacks their heads or ranges)",
        )

    def test_files_beyond_the_shown_count_are_counted(self):
        with mock.patch.object(tool, "FILES_SHOWN", 1):
            out = self.report(2)
        self.assertEqual(out[1:3], ["  a/one.cpp", "  (+1 more files)"])

    def test_an_unreadable_range_skips(self):
        out = tool.report(self.repo, self.state(), 2, MISSING, DEV, "develop")
        self.assertEqual(len(out), 1)
        self.assertTrue(
            out[0].startswith("CARRIED skip the PR's commits were not read ("), out
        )

    def test_main_reads_the_state_file_and_the_configured_clone(self):
        with tempfile.TemporaryDirectory() as d:
            state = pathlib.Path(d, "state.json")
            state.write_text(json.dumps(self.state()))
            cfg = {"paths": {"working_dir": d, "repo": self.repo}}
            buf = io.StringIO()
            with mock.patch.object(
                tool.config, "load", return_value=cfg
            ), contextlib.redirect_stdout(buf):
                rc = tool.main(["5", "--head", self.sha["e1"], "--state", str(state)])
        self.assertEqual(rc, 0)
        lines = buf.getvalue().splitlines()
        self.assertEqual(
            lines[1:],
            [
                "  s/z.cpp",
                "CARRIED fail carries #4's commits (1): their files are in this PR's scope",
            ],
        )


class TestChecksWiring(unittest.TestCase):
    CFG = {"rocke_path": "rk", "repo": "o/r", "paths": {"working_dir": "/w"}}

    def test_a_review_runs_it_as_a_lead_and_a_gate_does_not(self):
        plan = review.plan_checks(self.CFG, {"n": 7}, ["rk/platform/x.py"], {})
        plan["_dirs"] = {}
        script = review.checks_script(self.CFG, 7, "a" * 40, "first-round", plan, None)
        sec = script.split(f"sec '{review.CARRIED_SECTION}'", 1)[1].split("\nsec ", 1)[
            0
        ]
        self.assertIn(
            f"timeout {review.CARRIED_S} python -I -B $M/tools/carried.py $N --head {'a' * 40} --base $BREF "
            '> "$OUT/carried.txt" 2>&1',
            sec,
        )
        self.assertIn("st carried ", sec)
        self.assertIn("carried", review.LEAD_SECTIONS)
        self.assertEqual(
            subprocess.run(
                ["bash", "-n"], input=script, capture_output=True, text=True
            ).returncode,
            0,
        )
        gate = review.checks_script(
            self.CFG, 7, "a" * 40, "first-round", plan, None, mode="gate"
        )
        self.assertNotIn(review.CARRIED_SECTION, gate)


if __name__ == "__main__":
    unittest.main()
