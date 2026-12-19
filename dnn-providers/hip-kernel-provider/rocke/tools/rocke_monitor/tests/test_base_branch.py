# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The repository's base branch (repository.base_branch, config `base_branch`) reaches each git ref, fetch, clone and
GitHub query that means develop; and a scope label with a colon and a space in it, such as `area: widgets`, goes
through the searches whole."""

import datetime
import pathlib
import sys
import tempfile
import unittest
from unittest import mock
from urllib.parse import unquote

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rkmon_lib import (  # noqa: E402
    answers,
    config,
    conflicts,
    deploy,
    gitops,
    prtree,
    queue,
    schema,
    scoreboard,
    snapshot,
    stats,
)
from rkmon_lib.store import empty_state  # noqa: E402

LABEL = "area: widgets"


class TestBaseBranch(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.cfg = {
            "repo": "my-org/my-repo",
            "base_branch": "main",
            "scope": {"labels": [LABEL]},
            "paths": {"repo": str(pathlib.Path(self.d.name) / "clone")},
        }

    def tearDown(self):
        self.d.cleanup()

    def test_blank_or_missing_is_develop(self):
        for cfg in ({}, {"base_branch": ""}, {"base_branch": "  "}):
            with self.subTest(cfg=cfg):
                self.assertEqual(config.base_branch(cfg), "develop")
                self.assertEqual(config.develop_ref(cfg), "refs/remotes/origin/develop")
        self.assertEqual(config.base_branch(self.cfg), "main")
        self.assertEqual(config.develop_ref(self.cfg), "refs/remotes/origin/main")

    def test_the_jobs_get_it(self):
        self.assertEqual(config.env(self.cfg)["RKMON_BASE_BRANCH"], "main")

    def test_a_check_s_default_base_is_the_job_s_branch(self):
        """A check's --base left out (prtree.base_argument): the job's RKMON_BASE_BRANCH; with neither that nor any
        configuration, the setting's default, develop; a --base given is taken as it is.
        """
        with mock.patch.dict("os.environ", {"RKMON_BASE_BRANCH": "main"}):
            self.assertEqual(prtree.base_argument(""), "refs/remotes/origin/main")
            self.assertEqual(prtree.base_argument("abc123"), "abc123")
        with mock.patch.dict(
            "os.environ", {"RKMON_BASE_BRANCH": ""}
        ), mock.patch.object(
            config, "load", side_effect=config.NoConfiguration("none")
        ):
            self.assertEqual(prtree.base_argument(""), "refs/remotes/origin/develop")
        with mock.patch.dict(
            "os.environ", {"RKMON_BASE_BRANCH": ""}
        ), mock.patch.object(config, "load", return_value={"base_branch": "main"}):
            self.assertEqual(prtree.base_argument(""), "refs/remotes/origin/main")

    def test_git_refs_and_the_clone_use_it(self):
        self.assertEqual(
            queue.base_of(self.cfg, {"base": "main"}), "refs/remotes/origin/main"
        )
        self.assertEqual(queue.base_of(self.cfg, None), "refs/remotes/origin/main")
        argv = deploy.clone_commands(self.cfg, url="https://example.invalid/r.git")[0]
        self.assertEqual(argv[argv.index("--branch") + 1], "main")
        rec = {"status": "open", "base": "main", "mergeable": "CONFLICTING"}
        self.assertTrue(conflicts.conflicting(rec, "main"))
        self.assertFalse(conflicts.conflicting(dict(rec, base="develop"), "main"))
        self.assertTrue(gitops.is_develop("", "main"))
        self.assertEqual(
            gitops.base_ref("feature", "main"), "refs/remotes/origin/feature"
        )

    def test_github_reads_use_it(self):
        def answer(
            path, *_a, **_k
        ):  # GitHub's answer: an object for the runs, a list for the rules
            return {} if "/actions/runs?" in path else []

        with mock.patch.object(snapshot.gh, "rest", side_effect=answer) as rest:
            snapshot.required_contexts(self.cfg)
            snapshot.watched_runs(
                dict(self.cfg, develop_watched_workflows=[]), "a" * 40
            )
        paths = [c.args[0] for c in rest.call_args_list]
        self.assertEqual(paths[0], "repos/my-org/my-repo/rules/branches/main")
        self.assertIn("runs?branch=main&", paths[1])
        with mock.patch.object(stats, "_search", return_value=[]) as search:
            stats._scoped(self.cfg, empty_state(), "is:merged base:main")
        (q,) = [c.args[0] for c in search.call_args_list]
        self.assertEqual(
            q, f'repo:my-org/my-repo is:pr label:"{LABEL}" is:merged base:main'
        )
        with mock.patch.object(scoreboard.gh, "rest", return_value=[]) as rest:
            scoreboard.github_merges(
                self.cfg, mock.Mock(landings=lambda: {}), datetime.datetime(2026, 1, 5)
            )
        (path,) = [c.args[0] for c in rest.call_args_list]
        self.assertIn(
            f'is:merged base:main label:"{LABEL}" merged:>=2026-01-05', unquote(path)
        )


class TestLabelsWithColonAndSpace(unittest.TestCase):
    def test_the_searches_quote_it_whole(self):
        cfg = {"repo": "my-org/my-repo"}
        self.assertEqual(
            snapshot.label_query(cfg, [LABEL, "b"], without=["on hold: x"]),
            f'repo:my-org/my-repo is:pr is:open label:"{LABEL}","b" -label:"on hold: x"',
        )
        q = snapshot.label_query(cfg, [LABEL], kind="issue", repo="my-org/issues")
        self.assertEqual(q, f'repo:my-org/issues is:issue is:open label:"{LABEL}"')

    def test_scope_takes_it_as_written(self):
        sc = config.scope({"scope": {"labels": [LABEL]}})
        self.assertEqual(sc.searched(), [LABEL])
        self.assertTrue(sc.takes([LABEL], lambda folder: None))
        self.assertFalse(sc.takes(["projects"], lambda folder: None))

    def test_a_template_writes_it_quoted_and_reads_it_back(self):
        for value in (LABEL, "ends:", [LABEL, "b"]):
            with self.subTest(value=value):
                text = f"labels: {schema._scalar(value)}\n"
                self.assertEqual(answers.loads(text)["labels"], value)
                as_item = f"labels:\n  - {schema._scalar(LABEL)}\n"
                self.assertEqual(answers.loads(as_item)["labels"], [LABEL])


if __name__ == "__main__":
    unittest.main()
