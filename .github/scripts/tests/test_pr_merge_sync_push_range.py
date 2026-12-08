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


class SuccessfulWorkflowRunsClientTest(unittest.TestCase):
    def test_requests_only_successful_push_runs_for_the_branch(self):
        client = sut.GitHubCLIClient(token="token")
        with patch.object(
            client,
            "_get_json",
            return_value={"workflow_runs": [{"id": 12, "head_sha": "a" * 40}]},
        ) as get_json:
            runs = client.get_successful_workflow_runs(
                "ROCm/rocm-libraries", "pr-merge-sync-patches.yml", "develop"
            )
        self.assertEqual(runs, [{"id": 12, "head_sha": "a" * 40}])
        url = get_json.call_args.args[0]
        self.assertIn("branch=develop", url)
        self.assertIn("event=push", url)
        self.assertIn("status=success", url)


class FindLastSuccessfulShaTest(unittest.TestCase):
    AFTER = "e" * 40
    CHECKPOINT = "a" * 40

    def test_uses_newest_ancestral_success_and_excludes_current_run(self):
        client = MagicMock()
        client.get_successful_workflow_runs.return_value = [
            {"id": 400, "head_sha": "d" * 40},
            {"id": 399, "head_sha": "c" * 40},
            {"id": 398, "head_sha": self.CHECKPOINT},
        ]
        with patch.object(sut, "_is_ancestor", side_effect=[False, True]) as check:
            result = sut.find_last_successful_sha(
                client,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                400,
                self.AFTER,
            )
        self.assertEqual(result, self.CHECKPOINT)
        self.assertEqual(
            check.call_args_list,
            [call("c" * 40, self.AFTER), call(self.CHECKPOINT, self.AFTER)],
        )

    def test_fails_without_a_successful_ancestral_checkpoint(self):
        client = MagicMock()
        client.get_successful_workflow_runs.return_value = [
            {"id": 399, "head_sha": "c" * 40}
        ]
        with patch.object(sut, "_is_ancestor", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "refusing to use"):
                sut.find_last_successful_sha(
                    client,
                    "ROCm/rocm-libraries",
                    "pr-merge-sync-patches.yml",
                    "develop",
                    400,
                    self.AFTER,
                )

    def test_replaced_pending_range_resumes_from_last_success(self):
        mirror_client = MagicMock()
        actions_client = MagicMock()
        with patch.object(
            sut, "find_last_successful_sha", return_value=self.CHECKPOINT
        ), patch.object(sut, "sync_push_range") as sync:
            sut.sync_push_event(
                mirror_client,
                actions_client,
                [],
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                400,
                "d" * 40,
                self.AFTER,
            )
        sync.assert_called_once_with(
            mirror_client,
            [],
            "ROCm/rocm-libraries",
            self.CHECKPOINT,
            self.AFTER,
            dry_run=False,
        )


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
