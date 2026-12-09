#!/usr/bin/env python3

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import pr_merge_sync_push_range as sut
from repo_config_model import RepoEntry


def make_entry(name: str, *, auto_push: bool = True) -> RepoEntry:
    return RepoEntry(
        name=name,
        url=f"ROCm/{name}",
        branch="develop",
        category="projects",
        auto_subtree_pull=False,
        auto_subtree_push=auto_push,
        monorepo_source_of_truth=True,
    )


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


class ListPushCommitsTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmpdir.name)
        git(self.repo, "init")
        git(self.repo, "config", "user.name", "Test")
        git(self.repo, "config", "user.email", "test@example.com")
        (self.repo / "file.txt").write_text("base\n")
        git(self.repo, "add", "file.txt")
        git(self.repo, "commit", "-m", "base")
        self.before = git(self.repo, "rev-parse", "HEAD")
        self.commits = []
        for value in ("first\n", "second\n"):
            (self.repo / "file.txt").write_text(value)
            git(self.repo, "commit", "-am", value.strip())
            self.commits.append(git(self.repo, "rev-parse", "HEAD"))

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_lists_every_pushed_commit_oldest_first(self):
        with patch.object(sut, "_run_git", wraps=lambda args: git(self.repo, *args)):
            result = sut.list_push_commits(self.before, self.commits[-1])
        self.assertEqual(result, self.commits)

    def test_rejects_non_ancestor_range(self):
        with patch.object(sut, "_run_git", side_effect=RuntimeError("not an ancestor")):
            with self.assertRaisesRegex(RuntimeError, "not an ancestor"):
                sut.list_push_commits(self.commits[-1], self.before)

    def test_rejects_new_branch_zero_before_sha(self):
        with self.assertRaisesRegex(RuntimeError, "New-branch push"):
            sut.list_push_commits("0" * 40, self.commits[-1])

    def test_recovers_replaced_pending_commit_oldest_first(self):
        event_before = self.commits[0]
        event_after = self.commits[1]
        actions_client = MagicMock()
        actions_client.has_successful_workflow_run.side_effect = (
            lambda repo, workflow, branch, sha: sha == self.before
        )
        mirror_client = MagicMock()
        mirror_client.get_pull_requests_for_commit.side_effect = lambda repo, sha: [
            {
                "number": 101 if sha == self.commits[0] else 102,
                "merged_at": "2026-01-01",
                "merge_commit_sha": sha,
            }
        ]
        mirror_client.get_changed_files.side_effect = lambda repo, pr: [
            f"projects/composablekernel/include/{pr}.hpp"
        ]
        config = [make_entry("composablekernel")]
        with patch.object(
            sut, "_run_git", wraps=lambda args: git(self.repo, *args)
        ), patch.object(sut, "sync_pull_request") as sync:
            sut.sync_from_mirror_checkpoint(
                mirror_client,
                actions_client,
                config,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                event_before,
                event_after,
            )
        self.assertEqual(
            [
                invocation.kwargs["expected_merge_sha"]
                for invocation in sync.call_args_list
            ],
            self.commits,
        )

    def test_rejects_force_push_before_checkpoint_search(self):
        actions_client = MagicMock()
        with patch.object(
            sut,
            "_run_git",
            side_effect=RuntimeError(
                "Git command failed: git merge-base --is-ancestor"
            ),
        ), patch.object(sut, "sync_push_range") as sync:
            with self.assertRaisesRegex(RuntimeError, "merge-base --is-ancestor"):
                sut.sync_from_mirror_checkpoint(
                    MagicMock(),
                    actions_client,
                    [],
                    "ROCm/rocm-libraries",
                    "pr-merge-sync-patches.yml",
                    "develop",
                    self.commits[-1],
                    self.before,
                )
        actions_client.has_successful_workflow_run.assert_not_called()
        sync.assert_not_called()


class SuccessfulWorkflowRunsClientTest(unittest.TestCase):
    def test_queries_one_exact_source_sha(self):
        client = sut.GitHubCLIClient(token="token")
        with patch.object(
            client,
            "_get_json",
            return_value={"workflow_runs": [{"id": 12}]},
        ) as get_json:
            found = client.has_successful_workflow_run(
                "ROCm/rocm-libraries",
                ".github/workflows/pr merge.yml",
                "users/name/a&b",
                "a" * 40,
            )
        self.assertTrue(found)
        self.assertEqual(
            get_json.call_args.args[0],
            "https://api.github.com/repos/ROCm/rocm-libraries/actions/workflows/"
            ".github%2Fworkflows%2Fpr%20merge.yml/runs?"
            "branch=users%2Fname%2Fa%26b&event=push&status=success&"
            f"head_sha={'a' * 40}&per_page=1",
        )


class FindMirrorCheckpointTest(unittest.TestCase):
    CANDIDATES = ["c" * 40, "b" * 40, "a" * 40]

    def test_selects_nearest_successful_first_parent(self):
        client = MagicMock()
        client.has_successful_workflow_run.side_effect = [False, True]
        with patch.object(
            sut, "_run_git", return_value="\n".join(self.CANDIDATES)
        ) as run_git:
            result = sut.find_latest_mirror_checkpoint_source_sha(
                client,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.CANDIDATES[0],
            )
        self.assertEqual(result, self.CANDIDATES[1])
        run_git.assert_called_once_with(
            [
                "rev-list",
                "--first-parent",
                "--max-count=100",
                self.CANDIDATES[0],
            ]
        )
        self.assertEqual(client.has_successful_workflow_run.call_count, 2)

    def test_exhaustion_fails_without_synchronizing(self):
        client = MagicMock()
        client.has_successful_workflow_run.return_value = False
        with patch.object(
            sut, "_run_git", return_value="\n".join(self.CANDIDATES)
        ), patch.object(sut, "sync_push_range") as sync:
            with self.assertRaisesRegex(RuntimeError, "No successful"):
                sut.sync_from_mirror_checkpoint(
                    MagicMock(),
                    client,
                    [],
                    "ROCm/rocm-libraries",
                    "pr-merge-sync-patches.yml",
                    "develop",
                    self.CANDIDATES[0],
                    "d" * 40,
                )
        sync.assert_not_called()


class ResolvePullRequestTest(unittest.TestCase):
    SHA = "a" * 40

    def test_requires_exact_merge_commit_match(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = [
            {"number": 41, "merged_at": "2026-01-01", "merge_commit_sha": "b" * 40},
            {"number": 42, "merged_at": "2026-01-01", "merge_commit_sha": self.SHA},
        ]
        self.assertEqual(sut.resolve_pull_request(client, "ROCm/repo", self.SHA), 42)

    def test_unclassified_commit_fails_instead_of_skipping(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = []
        with self.assertRaisesRegex(RuntimeError, "refusing to skip or guess"):
            sut.resolve_pull_request(client, "ROCm/repo", self.SHA)

    def test_ambiguous_commit_fails_instead_of_guessing(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = [
            {"number": 41, "merged_at": "2026-01-01", "merge_commit_sha": self.SHA},
            {"number": 42, "merged_at": "2026-01-01", "merge_commit_sha": self.SHA},
        ]
        with self.assertRaisesRegex(RuntimeError, "2 exact merged PRs"):
            sut.resolve_pull_request(client, "ROCm/repo", self.SHA)


class PushPlanTest(unittest.TestCase):
    SHAS = ["1" * 40, "2" * 40]

    def _client(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.side_effect = [
            [
                {
                    "number": 101,
                    "merged_at": "2026-01-01",
                    "merge_commit_sha": self.SHAS[0],
                }
            ],
            [
                {
                    "number": 102,
                    "merged_at": "2026-01-01",
                    "merge_commit_sha": self.SHAS[1],
                }
            ],
        ]
        client.get_changed_files.side_effect = [
            ["projects/composablekernel/include/first.hpp"],
            ["projects/composablekernel/include/second.hpp"],
        ]
        return client

    def test_batched_prs_remain_in_source_order(self):
        client = self._client()
        with patch.object(sut, "list_push_commits", return_value=self.SHAS):
            plan = sut.build_push_plan(
                client,
                [make_entry("composablekernel")],
                "ROCm/rocm-libraries",
                "before",
                "after",
            )
        self.assertEqual([item.pr_number for item in plan], [101, 102])
        self.assertEqual([item.commit_sha for item in plan], self.SHAS)
        self.assertEqual(
            [item.subtrees for item in plan],
            [("projects/composablekernel",), ("projects/composablekernel",)],
        )

    def test_non_auto_push_change_is_classified_without_work(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = [
            {"number": 101, "merged_at": "2026-01-01", "merge_commit_sha": self.SHAS[0]}
        ]
        client.get_changed_files.return_value = ["projects/other/file.cpp"]
        with patch.object(sut, "list_push_commits", return_value=[self.SHAS[0]]):
            plan = sut.build_push_plan(
                client,
                [make_entry("composablekernel")],
                "ROCm/rocm-libraries",
                "before",
                "after",
            )
        self.assertEqual(plan, [])

    def test_empty_changed_file_response_fails_visibly(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = [
            {"number": 101, "merged_at": "2026-01-01", "merge_commit_sha": self.SHAS[0]}
        ]
        client.get_changed_files.return_value = []
        with patch.object(sut, "list_push_commits", return_value=[self.SHAS[0]]):
            with self.assertRaisesRegex(RuntimeError, "returned no changed files"):
                sut.build_push_plan(
                    client,
                    [make_entry("composablekernel")],
                    "ROCm/rocm-libraries",
                    "before",
                    "after",
                )

    def test_syncs_each_planned_pr_oldest_first_with_exact_sha(self):
        client = MagicMock()
        plan = [
            sut.PushSyncItem(self.SHAS[0], 101, ("projects/composablekernel",)),
            sut.PushSyncItem(self.SHAS[1], 102, ("projects/composablekernel",)),
        ]
        config = [make_entry("composablekernel")]
        with patch.object(sut, "build_push_plan", return_value=plan), patch.object(
            sut, "sync_pull_request"
        ) as sync:
            sut.sync_push_range(
                client,
                config,
                "ROCm/rocm-libraries",
                "before",
                "after",
            )
        self.assertEqual(
            sync.call_args_list,
            [
                call(
                    client,
                    config,
                    "ROCm/rocm-libraries",
                    101,
                    ["projects/composablekernel"],
                    expected_merge_sha=self.SHAS[0],
                    dry_run=False,
                ),
                call(
                    client,
                    config,
                    "ROCm/rocm-libraries",
                    102,
                    ["projects/composablekernel"],
                    expected_merge_sha=self.SHAS[1],
                    dry_run=False,
                ),
            ],
        )

    def test_replayed_range_passes_same_identity_to_idempotent_sync(self):
        client = MagicMock()
        item = sut.PushSyncItem(self.SHAS[0], 101, ("projects/composablekernel",))
        with patch.object(sut, "build_push_plan", return_value=[item]), patch.object(
            sut, "sync_pull_request"
        ) as sync:
            for _ in range(2):
                sut.sync_push_range(
                    client, [], "ROCm/rocm-libraries", "before", "after"
                )
        self.assertEqual(sync.call_count, 2)
        for invocation in sync.call_args_list:
            self.assertEqual(invocation.kwargs["expected_merge_sha"], self.SHAS[0])


if __name__ == "__main__":
    unittest.main()
