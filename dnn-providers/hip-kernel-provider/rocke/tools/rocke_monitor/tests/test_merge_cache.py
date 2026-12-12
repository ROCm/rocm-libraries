# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/merge_cache.py: a merge of the same commits is made once, whoever asks (G4 after the merge plan's develop
merge, the conflict log, the head-to-head check); a result whose tree the clone pruned is merged again when the tree is
needed, and reused when only its conflicts are; a kept result's tree outlives the upkeep's prune, and goes with it once
the result goes; a result unused for KEEP_H hours goes; an undecided merge, or one the caller's merger declines, is
never kept. gitops.merge_tree is wrapped by a stub that fails on a merge made twice.
"""

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rkmon_lib import gitops, merge_cache, queue  # noqa: E402
from rkmon_lib.store import empty_state  # noqa: E402

ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = self.tmp.name
        self.git("init", "-q", "-b", "develop")
        self.write("rk/a.py", "1\n2\n3\n")
        self.base = self.commit("base")
        self.git("checkout", "-q", "-b", "pr")
        self.write("rk/a.py", "1\n2\n3pr\n")
        self.head = self.commit("the PR")
        self.git("checkout", "-q", "develop")
        self.write("rk/b.py", "b\n")
        self.dev = self.commit("develop moves")
        self.git("update-ref", "refs/remotes/origin/develop", self.dev)
        self.git("update-ref", "refs/remotes/origin/pr7", self.head)
        self.cfg = {"repo": "o/r", "paths": {"repo": self.repo}}
        self.st = empty_state()
        self.merges = []
        real = gitops.merge_tree

        def once(repo, a, b, base=None, timeout=600):
            key = (a, b, base)
            if key in self.merges and not self.allow_again:
                self.fail(f"merged again: {key}")
            self.merges.append(key)
            return real(repo, a, b, base=base, timeout=timeout)

        self.allow_again = False
        patcher = mock.patch.object(merge_cache.gitops, "merge_tree", once)
        patcher.start()
        self.addCleanup(patcher.stop)

    def git(self, *args) -> str:
        return subprocess.run(
            ["git", "-C", self.repo, *args],
            env=ENV,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        p = pathlib.Path(self.repo, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-qm", msg)
        return self.git("rev-parse", "HEAD")


class TestMerged(Base):
    def test_g4_after_the_merge_plan_merges_nothing_again(self):
        tree, conflicts = merge_cache.merged(self.cfg, self.st, self.dev, self.head)
        self.assertEqual(conflicts, [])
        rec = {"n": 7, "head": self.head, "mergeable": "MERGEABLE"}
        g4 = queue.gate_fresh_merge(self.cfg, rec, True, self.st)
        self.assertEqual(g4[0], queue.PASS)
        self.assertEqual(self.merges, [(self.dev, self.head, None)])
        # and the conflict log's check, and a refs-by-name ask, of the same commits
        self.assertEqual(
            merge_cache.merged(self.cfg, self.st, self.dev, self.head, tree=False),
            (tree, []),
        )
        self.assertEqual(len(self.merges), 1)

    def test_a_kept_tree_outlives_the_upkeep_and_goes_with_its_result(self):
        """The upkeep's prune (here with no grace) leaves a kept result's tree, so its reuse merges nothing again
        (the stub fails on a second merge); once the result goes, its ref goes, and the next prune drops the tree.
        """
        tree, _ = merge_cache.merged(self.cfg, self.st, self.dev, self.head)
        self.git("prune", "--expire=now")
        self.assertEqual(
            merge_cache.merged(self.cfg, self.st, self.dev, self.head), (tree, [])
        )
        self.assertEqual(len(self.merges), 1)
        self.git("update-ref", f"{merge_cache.REFS}/stray", tree)  # no kept result's
        used = self.st[merge_cache.KEY]["results"][f"{self.dev}:{self.head}"]["used"]
        later = used + (merge_cache.KEEP_H + 1) * 3600
        self.assertEqual(merge_cache.prune(self.st, later, self.repo), 1)
        self.assertEqual(
            self.git("for-each-ref", "--format=%(refname)", merge_cache.REFS + "/"),
            "",
        )
        self.git("prune", "--expire=now")
        self.assertFalse(gitops.has_object(self.repo, tree))

    def test_a_pruned_tree_is_merged_again_when_it_is_needed(self):
        tree, _ = merge_cache.merged(self.cfg, self.st, self.dev, self.head)
        self.assertTrue(gitops.has_object(self.repo, tree))
        self.git(
            "update-ref", "-d", merge_cache.ref(f"{self.dev}:{self.head}")
        )  # a ref that could not be written
        self.git(
            "prune", "--expire=now"
        )  # the upkeep's prune: nothing reaches the merge's tree
        self.assertFalse(gitops.has_object(self.repo, tree))
        self.assertEqual(
            merge_cache.merged(self.cfg, self.st, self.dev, self.head, tree=False),
            (tree, []),
        )  # only the conflicts: no merge
        self.assertEqual(len(self.merges), 1)
        self.allow_again = True
        again, _ = merge_cache.merged(self.cfg, self.st, self.dev, self.head)
        self.assertEqual((again, len(self.merges)), (tree, 2))
        self.assertTrue(gitops.has_object(self.repo, tree))

    def test_old_results_go(self):
        merge_cache.merged(self.cfg, self.st, self.dev, self.head)
        results = self.st[merge_cache.KEY]["results"]
        (key,) = results
        now = results[key]["used"]
        self.assertEqual(
            merge_cache.prune(self.st, now + (merge_cache.KEEP_H - 1) * 3600), 0
        )
        self.assertEqual(
            merge_cache.prune(self.st, now + (merge_cache.KEEP_H + 1) * 3600), 1
        )
        self.assertEqual(self.st[merge_cache.KEY]["results"], {})

    def test_a_merge_prunes_at_most_once_an_hour(self):
        merge_cache.merged(self.cfg, self.st, self.dev, self.head)
        mem = self.st[merge_cache.KEY]
        mem["results"]["x:y"] = {"tree": "t", "conflicts": [], "used": 0}
        merge_cache.merged(self.cfg, self.st, self.dev, self.head, tree=False)
        self.assertIn("x:y", mem["results"])  # pruned under an hour ago
        self.git("update-ref", merge_cache.ref("x:y"), self.dev)
        mem["pruned"] -= merge_cache.PRUNE_EVERY_S + 1
        merge_cache.merged(self.cfg, self.st, self.dev, self.head, tree=False)
        self.assertNotIn("x:y", mem["results"])
        self.assertEqual(  # its ref too, and only its
            self.git("for-each-ref", "--format=%(refname)", merge_cache.REFS + "/"),
            merge_cache.ref(f"{self.dev}:{self.head}"),
        )

    def test_undecided_and_declined_merges_are_not_kept(self):
        self.assertEqual(
            merge_cache.merged(self.cfg, self.st, self.dev, "f" * 40), (None, None)
        )
        self.assertEqual(
            merge_cache.merged(self.cfg, self.st, self.dev, "nosuchref"), (None, None)
        )
        self.assertIsNone(
            merge_cache.merged(
                self.cfg,
                self.st,
                self.dev,
                self.head,
                merge=lambda a, b, base=None: None,
            )
        )
        self.assertEqual(self.st[merge_cache.KEY]["results"], {})

    def test_a_conflict_is_kept_and_the_merge_base_is_part_of_the_key(self):
        self.git("checkout", "-q", "develop")
        self.write("rk/a.py", "1\n2\n3dev\n")
        dev2 = self.commit("develop changes the PR's line")
        _, conflicts = merge_cache.merged(self.cfg, self.st, dev2, self.head)
        self.assertEqual(conflicts, ["rk/a.py"])
        self.assertEqual(
            merge_cache.merged(self.cfg, self.st, dev2, self.head, tree=False)[1],
            ["rk/a.py"],
        )
        merge_cache.merged(self.cfg, self.st, dev2, self.head, base=self.base)
        self.assertEqual(len(self.merges), 2)


if __name__ == "__main__":
    unittest.main()
