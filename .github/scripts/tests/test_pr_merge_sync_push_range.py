#!/usr/bin/env python3

import io
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import pr_merge_sync_push_range as sut
from mirror_state import healthy_state
from repo_config_model import RepoEntry


def make_entry(
    name: str, *, auto_push: bool = True, verified: bool = False
) -> RepoEntry:
    return RepoEntry(
        name=name,
        url=f"ROCm/{name}",
        branch="develop",
        category="projects",
        auto_subtree_pull=False,
        auto_subtree_push=auto_push,
        monorepo_source_of_truth=True,
        verify_tree_parity=verified,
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

    def test_changed_files_preserve_non_ascii_path(self):
        path = "projects/composablekernel/café.hpp"
        (self.repo / path).parent.mkdir(parents=True)
        (self.repo / path).write_text("content\n")
        git(self.repo, "add", path)
        git(self.repo, "commit", "-m", "non-ascii path")
        commit_sha = git(self.repo, "rev-parse", "HEAD")
        with patch.object(
            sut,
            "_run_git_bytes",
            wraps=lambda args: subprocess.check_output(["git", *args], cwd=self.repo),
        ):
            self.assertEqual(sut.list_commit_changed_files(commit_sha), [path])


class WorkflowHistoryClientTest(unittest.TestCase):
    class Response:
        def __init__(self, payload=None, next_url=None, content=b""):
            self._payload = payload
            self.links = {"next": {"url": next_url}} if next_url else {}
            self.content = content

        def json(self):
            return self._payload

    def test_paginates_completed_workflow_runs(self):
        client = sut.GitHubCLIClient(token="token")
        with patch.object(
            client,
            "_get_with_retries",
            side_effect=[
                self.Response({"workflow_runs": [{"id": 12}]}, "next-page"),
                self.Response({"workflow_runs": [{"id": 11}]}),
            ],
        ) as get:
            runs = client.get_workflow_runs(
                "ROCm/rocm-libraries",
                ".github/workflows/pr merge.yml",
                "users/name/a&b",
                max_results=2,
            )
        self.assertEqual(runs, [{"id": 12}, {"id": 11}])
        self.assertEqual(get.call_args_list[1].args[0], "next-page")
        self.assertEqual(
            get.call_args_list[0].args[0],
            "https://api.github.com/repos/ROCm/rocm-libraries/actions/workflows/"
            ".github%2Fworkflows%2Fpr%20merge.yml/runs?"
            "branch=users%2Fname%2Fa%26b&event=push&status=completed&"
            "per_page=2",
        )

    def test_workflow_history_failure_is_not_an_empty_result(self):
        client = sut.GitHubCLIClient(token="token")
        with patch.object(client, "_get_with_retries", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Failed to fetch completed"):
                client.get_workflow_runs(
                    "ROCm/rocm-libraries",
                    "pr-merge-sync-patches.yml",
                    "develop",
                    max_results=100,
                )

    def test_paginates_workflow_jobs(self):
        client = sut.GitHubCLIClient(token="token")
        with patch.object(
            client,
            "_get_with_retries",
            side_effect=[
                self.Response({"jobs": [{"name": "plan"}]}, "next-jobs"),
                self.Response({"jobs": [{"name": "mirror"}]}),
            ],
        ):
            jobs = client.get_workflow_run_jobs("ROCm/rocm-libraries", 12)
        self.assertEqual(jobs, [{"name": "plan"}, {"name": "mirror"}])

    def test_downloads_plan_manifest_from_artifact(self):
        client = sut.GitHubCLIClient(token="token")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("mirror-plan.json", '{"include":[]}')
        with patch.object(
            client,
            "_get_paginated_object_field",
            return_value=[
                {
                    "name": "mirror-plan",
                    "expired": False,
                    "archive_download_url": "download-url",
                }
            ],
        ), patch.object(
            client,
            "_get_with_retries",
            return_value=self.Response(content=buffer.getvalue()),
        ):
            manifest = client.get_workflow_run_artifact_json(
                "ROCm/rocm-libraries", 12, "mirror-plan", "mirror-plan.json"
            )
        self.assertEqual(manifest, {"include": []})

    def test_missing_plan_artifact_fails_closed(self):
        client = sut.GitHubCLIClient(token="token")
        with patch.object(client, "_get_paginated_object_field", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "expected exactly one"):
                client.get_workflow_run_artifact_json(
                    "ROCm/rocm-libraries", 12, "mirror-plan", "mirror-plan.json"
                )


class DestinationQueueTest(unittest.TestCase):
    SHAS = [character * 40 for character in "123"]

    @staticmethod
    def _job(subtree, conclusion):
        return {"name": f"mirror / {subtree}", "conclusion": conclusion}

    @staticmethod
    def _manifest(*queues):
        return {
            "include": [
                {"subtree": subtree, "start": start, "after": after}
                for subtree, start, after in queues
            ]
        }

    def test_completed_plan_snapshot_isolates_destination_progress(self):
        client = MagicMock()
        client.get_workflow_runs.return_value = [{"id": 20, "head_sha": self.SHAS[1]}]
        client.get_workflow_run_jobs.return_value = [
            {"name": "Plan destination queues", "conclusion": "success"},
            self._job("projects/composablekernel", "success"),
            self._job("projects/hipblaslt", "failure"),
        ]
        client.get_workflow_run_artifact_json.return_value = self._manifest(
            ("projects/composablekernel", self.SHAS[0], self.SHAS[2]),
            ("projects/hipblaslt", self.SHAS[0], self.SHAS[2]),
        )
        with patch.object(sut, "_run_git", return_value="\n".join(reversed(self.SHAS))):
            starts = sut.find_destination_queue_starts(
                client,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                [
                    "projects/composablekernel",
                    "projects/hipblaslt",
                    "projects/rocblas",
                ],
            )
        self.assertEqual(starts["projects/composablekernel"], self.SHAS[2])
        self.assertEqual(starts["projects/hipblaslt"], self.SHAS[0])
        self.assertEqual(starts["projects/rocblas"], self.SHAS[1])

    def test_blocked_snapshot_retains_verified_start_for_legacy_rollback(self):
        client = MagicMock()
        client.get_workflow_runs.return_value = [{"id": 20, "head_sha": self.SHAS[1]}]
        client.get_workflow_run_jobs.return_value = [
            {"name": "Plan destination queues", "conclusion": "success"},
            self._job("projects/composablekernel", "failure"),
        ]
        client.get_workflow_run_artifact_json.return_value = {
            "include": [
                {
                    "subtree": "projects/composablekernel",
                    "start": self.SHAS[0],
                    "after": self.SHAS[2],
                    "mode": "blocked",
                }
            ]
        }
        with patch.object(sut, "_run_git", return_value="\n".join(reversed(self.SHAS))):
            starts = sut.find_destination_queue_starts(
                client,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                ["projects/composablekernel"],
            )
        self.assertEqual(starts["projects/composablekernel"], self.SHAS[0])

    def test_failed_snapshot_does_not_regress_past_older_success(self):
        client = MagicMock()
        client.get_workflow_runs.return_value = [
            {"id": 20, "head_sha": self.SHAS[2]},
            {"id": 10, "head_sha": self.SHAS[1]},
        ]
        client.get_workflow_run_jobs.side_effect = [
            [
                {"name": "Plan destination queues", "conclusion": "success"},
                self._job("projects/hipblaslt", "failure"),
            ],
            [
                {"name": "Plan destination queues", "conclusion": "success"},
                self._job("projects/hipblaslt", "success"),
            ],
        ]
        client.get_workflow_run_artifact_json.side_effect = [
            self._manifest(("projects/hipblaslt", self.SHAS[0], self.SHAS[2])),
            self._manifest(("projects/hipblaslt", "0" * 40, self.SHAS[1])),
        ]
        with patch.object(sut, "_run_git", return_value="\n".join(reversed(self.SHAS))):
            starts = sut.find_destination_queue_starts(
                client,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                ["projects/hipblaslt"],
            )
        self.assertEqual(starts["projects/hipblaslt"], self.SHAS[1])

    def test_truncated_failed_worker_retains_manifest_start(self):
        client = MagicMock()
        client.get_workflow_runs.return_value = [{"id": 20, "head_sha": self.SHAS[1]}]
        client.get_workflow_run_jobs.return_value = [
            {"name": "Plan destination queues", "conclusion": "success"},
            self._job("projects/composablekernel", "success"),
            {"name": "mirror / projects/hipblas", "conclusion": "failure"},
        ]
        client.get_workflow_run_artifact_json.return_value = self._manifest(
            ("projects/composablekernel", self.SHAS[0], self.SHAS[2]),
            ("projects/hipblaslt", self.SHAS[0], self.SHAS[2]),
        )
        with patch.object(sut, "_run_git", return_value="\n".join(reversed(self.SHAS))):
            starts = sut.find_destination_queue_starts(
                client,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                ["projects/composablekernel", "projects/hipblaslt"],
            )
        self.assertEqual(starts["projects/composablekernel"], self.SHAS[2])
        self.assertEqual(starts["projects/hipblaslt"], self.SHAS[0])

    def test_legacy_success_bootstraps_every_destination(self):
        client = MagicMock()
        client.get_workflow_runs.return_value = [{"id": 10, "head_sha": self.SHAS[0]}]
        client.get_workflow_run_jobs.return_value = [
            {"name": "patch", "conclusion": "success"}
        ]
        with patch.object(sut, "_run_git", return_value="\n".join(reversed(self.SHAS))):
            starts = sut.find_destination_queue_starts(
                client,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                ["projects/composablekernel", "projects/hipblaslt"],
            )
        self.assertEqual(
            starts,
            {
                "projects/composablekernel": self.SHAS[0],
                "projects/hipblaslt": self.SHAS[0],
            },
        )

    def test_missing_complete_snapshot_fails_closed(self):
        client = MagicMock()
        client.get_workflow_runs.return_value = []
        with patch.object(sut, "_run_git", return_value=self.SHAS[2]):
            with self.assertRaisesRegex(RuntimeError, "refusing to skip pending work"):
                sut.find_destination_queue_starts(
                    client,
                    "ROCm/rocm-libraries",
                    "pr-merge-sync-patches.yml",
                    "develop",
                    self.SHAS[2],
                    ["projects/composablekernel"],
                )

    def test_matrix_emits_every_pending_destination_with_its_own_start(self):
        config = [make_entry("composablekernel"), make_entry("hipblaslt")]
        with patch.object(
            sut,
            "find_destination_queue_starts",
            return_value={
                "projects/composablekernel": self.SHAS[1],
                "projects/hipblaslt": self.SHAS[0],
            },
        ), patch.object(
            sut,
            "list_push_commits",
            side_effect=lambda start, after: (
                [self.SHAS[2]]
                if start == self.SHAS[1]
                else [self.SHAS[1], self.SHAS[2]]
            ),
        ), patch.object(
            sut,
            "list_commit_changed_files",
            side_effect=lambda sha: (
                ["projects/hipblaslt/README.md"]
                if sha == self.SHAS[1]
                else ["projects/composablekernel/README.md"]
            ),
        ):
            matrix = sut.build_destination_matrix(
                MagicMock(),
                config,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
            )
        self.assertEqual(
            matrix,
            [
                sut.DestinationQueue(
                    "projects/composablekernel",
                    self.SHAS[1],
                    self.SHAS[2],
                    repository="composablekernel",
                ),
                sut.DestinationQueue(
                    "projects/hipblaslt",
                    self.SHAS[0],
                    self.SHAS[2],
                    repository="hipblaslt",
                ),
            ],
        )

    def test_verified_cursor_replaces_legacy_checkpoint_only_for_ck(self):
        config = [
            make_entry("composablekernel", verified=True),
            make_entry("hipblaslt"),
        ]
        state = healthy_state(
            "ROCm/rocm-libraries",
            config[0],
            self.SHAS[1],
            "a" * 40,
            "b" * 40,
            now="now",
        )
        state_store = MagicMock()
        state_store.read.return_value = state
        with patch.object(sut, "validate_persisted_state"), patch.object(
            sut,
            "find_destination_queue_starts",
            return_value={"projects/hipblaslt": self.SHAS[0]},
        ) as legacy, patch.object(
            sut,
            "list_push_commits",
            side_effect=lambda start, after: (
                [self.SHAS[2]]
                if start == self.SHAS[1]
                else [self.SHAS[1], self.SHAS[2]]
            ),
        ), patch.object(
            sut,
            "list_commit_changed_files",
            side_effect=lambda sha: (
                ["projects/hipblaslt/README.md"]
                if sha == self.SHAS[1]
                else ["projects/composablekernel/README.md"]
            ),
        ):
            matrix = sut.build_destination_matrix(
                MagicMock(),
                config,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                state_store=state_store,
            )
        self.assertEqual(
            matrix,
            [
                sut.DestinationQueue(
                    "projects/composablekernel",
                    self.SHAS[1],
                    self.SHAS[2],
                    repository="composablekernel",
                ),
                sut.DestinationQueue(
                    "projects/hipblaslt",
                    self.SHAS[0],
                    self.SHAS[2],
                    repository="hipblaslt",
                ),
            ],
        )
        self.assertEqual(legacy.call_args.args[5], ["projects/hipblaslt"])

    def test_unbootstrapped_verified_destination_schedules_bootstrap(self):
        config = [make_entry("composablekernel", verified=True)]
        state_store = MagicMock()
        state_store.read.return_value = None
        with patch.object(
            sut,
            "find_destination_queue_starts",
            return_value={"projects/composablekernel": self.SHAS[0]},
        ) as legacy:
            matrix = sut.build_destination_matrix(
                MagicMock(),
                config,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                state_store=state_store,
            )
        self.assertEqual(
            matrix,
            [
                sut.DestinationQueue(
                    "projects/composablekernel",
                    self.SHAS[0],
                    self.SHAS[2],
                    "bootstrap",
                    "Initialize verified state",
                    "composablekernel",
                )
            ],
        )
        self.assertEqual(legacy.call_args.args[5], ["projects/composablekernel"])

    def test_blocked_verified_destination_is_not_retried_automatically(self):
        config = [make_entry("composablekernel", verified=True)]
        state_store = MagicMock()
        state_store.read.return_value = MagicMock(
            status="blocked",
            verified_source_cursor=self.SHAS[0],
            last_error_class="patch_conflict",
            last_error="cannot apply",
        )
        with patch.object(sut, "find_destination_queue_starts") as legacy:
            matrix = sut.build_destination_matrix(
                MagicMock(),
                config,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                state_store=state_store,
            )
        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0].mode, "blocked")
        self.assertEqual(matrix[0].start_exclusive_sha, self.SHAS[0])
        self.assertIn("patch_conflict", matrix[0].message)
        legacy.assert_not_called()

    def test_verified_state_read_failure_does_not_block_legacy_destination(self):
        config = [
            make_entry("composablekernel", verified=True),
            make_entry("hipblaslt"),
        ]
        state_store = MagicMock()
        state_store.read.side_effect = RuntimeError("state API unavailable")
        with patch.object(
            sut,
            "find_destination_queue_starts",
            return_value={
                "projects/composablekernel": self.SHAS[0],
                "projects/hipblaslt": self.SHAS[2],
            },
        ) as legacy:
            matrix = sut.build_destination_matrix(
                MagicMock(),
                config,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                state_store=state_store,
            )
        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0].subtree, "projects/composablekernel")
        self.assertEqual(matrix[0].mode, "state_error")
        self.assertEqual(
            matrix[0].message,
            "Durable state is unavailable; inspect the planner log",
        )
        self.assertEqual(
            legacy.call_args.args[5],
            ["projects/composablekernel", "projects/hipblaslt"],
        )
        self.assertEqual(matrix[0].start_exclusive_sha, self.SHAS[0])

    def test_invalid_verified_evidence_becomes_visible_state_error(self):
        config = [make_entry("composablekernel", verified=True)]
        state = healthy_state(
            "ROCm/rocm-libraries",
            config[0],
            self.SHAS[1],
            "a" * 40,
            "b" * 40,
            now="now",
        )
        state_store = MagicMock()
        state_store.read.return_value = state
        with patch.object(
            sut,
            "validate_persisted_state",
            side_effect=RuntimeError("stored tree mismatch"),
        ):
            matrix = sut.build_destination_matrix(
                MagicMock(),
                config,
                "ROCm/rocm-libraries",
                "pr-merge-sync-patches.yml",
                "develop",
                self.SHAS[2],
                state_store=state_store,
            )
        self.assertEqual(matrix[0].mode, "state_error")
        self.assertEqual(matrix[0].start_exclusive_sha, self.SHAS[1])
        self.assertEqual(
            matrix[0].message,
            "Durable state evidence is invalid; inspect the planner log",
        )

    def test_manifest_preserves_blocked_mode_and_safe_start(self):
        payload = {
            "include": [
                {
                    "subtree": "projects/composablekernel",
                    "start": self.SHAS[0],
                    "after": self.SHAS[2],
                    "mode": "blocked",
                }
            ]
        }
        queues = sut._parse_plan_manifest(payload, ["projects/composablekernel"])
        self.assertEqual(queues["projects/composablekernel"].mode, "blocked")
        self.assertEqual(
            queues["projects/composablekernel"].start_exclusive_sha,
            self.SHAS[0],
        )

    def test_manifest_ignores_destination_outside_requested_subset(self):
        payload = self._manifest(
            ("projects/composablekernel", self.SHAS[0], self.SHAS[2]),
            ("projects/hipblaslt", self.SHAS[0], self.SHAS[2]),
        )
        queues = sut._parse_plan_manifest(payload, ["projects/hipblaslt"])
        self.assertEqual(list(queues), ["projects/hipblaslt"])

    def test_matrix_output_contract(self):
        matrix = [
            sut.DestinationQueue(
                "projects/composablekernel",
                self.SHAS[0],
                self.SHAS[2],
                repository="composablekernel",
            )
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "output"
            matrix_file = Path(tmpdir) / "mirror-plan.json"
            with patch.dict(os.environ, {"GITHUB_OUTPUT": os.fspath(output)}):
                sut.output_destination_matrix(
                    matrix, dry_run=False, matrix_file=os.fspath(matrix_file)
                )
            expected = (
                'matrix={"include":[{"subtree":"projects/composablekernel",'
                f'"start":"{self.SHAS[0]}","after":"{self.SHAS[2]}",'
                '"mode":"sync","message":"","repository":"composablekernel"}]}\n'
            )
            self.assertEqual(output.read_text(), expected)
            self.assertEqual(matrix_file.read_text(), expected.removeprefix("matrix="))


class ResolvePullRequestTest(unittest.TestCase):
    SHA = "a" * 40

    def test_requires_exact_merge_commit_match(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = [
            {"number": 41, "merged_at": "2026-01-01", "merge_commit_sha": "b" * 40},
            {"number": 42, "merged_at": "2026-01-01", "merge_commit_sha": self.SHA},
        ]
        self.assertEqual(sut.resolve_pull_request(client, "ROCm/repo", self.SHA), 42)

    def test_unclassified_commit_names_supported_merge_strategy(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = []
        with self.assertRaisesRegex(RuntimeError, "one-commit squash merges"):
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

    def test_scoped_plan_ignores_unrelated_unclassifiable_commit(self):
        client = MagicMock()
        client.get_pull_requests_for_commit.return_value = [
            {
                "number": 102,
                "merged_at": "2026-01-01",
                "merge_commit_sha": self.SHAS[1],
            }
        ]
        with patch.object(
            sut, "list_push_commits", return_value=self.SHAS
        ), patch.object(
            sut,
            "list_commit_changed_files",
            side_effect=[
                ["projects/hipblaslt/README.md"],
                ["projects/composablekernel/include/second.hpp"],
            ],
        ):
            plan = sut.build_push_plan(
                client,
                [make_entry("hipblaslt"), make_entry("composablekernel")],
                "ROCm/rocm-libraries",
                "before",
                "after",
                subtree="projects/composablekernel",
            )
        self.assertEqual([item.pr_number for item in plan], [102])
        client.get_pull_requests_for_commit.assert_called_once_with(
            "ROCm/rocm-libraries", self.SHAS[1]
        )

    def test_scoped_plan_preserves_order_around_unrelated_commit(self):
        shas = [character * 40 for character in "123"]
        client = MagicMock()
        client.get_pull_requests_for_commit.side_effect = [
            [{"number": 101, "merged_at": "2026-01-01", "merge_commit_sha": shas[0]}],
            [{"number": 103, "merged_at": "2026-01-01", "merge_commit_sha": shas[2]}],
        ]
        with patch.object(sut, "list_push_commits", return_value=shas), patch.object(
            sut,
            "list_commit_changed_files",
            side_effect=[
                ["projects/composablekernel/first.hpp"],
                ["projects/hipblaslt/unrelated.hpp"],
                ["projects/composablekernel/third.hpp"],
            ],
        ):
            plan = sut.build_push_plan(
                client,
                [make_entry("composablekernel"), make_entry("hipblaslt")],
                "ROCm/rocm-libraries",
                "before",
                "after",
                subtree="projects/composablekernel",
            )
        self.assertEqual([item.commit_sha for item in plan], [shas[0], shas[2]])
        self.assertEqual([item.pr_number for item in plan], [101, 103])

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

    def test_automatic_range_refuses_already_blocked_state(self):
        entry = make_entry("composablekernel", verified=True)
        store = MagicMock()
        store.read.return_value = MagicMock(status="blocked")
        with patch.object(sut, "build_push_plan") as build:
            with self.assertRaisesRegex(
                RuntimeError, "only replay through reconciliation"
            ):
                sut.sync_push_range(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    self.SHAS[0],
                    self.SHAS[1],
                    subtree="projects/composablekernel",
                    state_store=store,
                )
        build.assert_not_called()

    def test_verified_range_advances_only_after_all_items_sync(self):
        entry = make_entry("composablekernel", verified=True)
        client = MagicMock()
        store = MagicMock()
        store.read.return_value = None
        plan = [
            sut.PushSyncItem(self.SHAS[0], 101, ("projects/composablekernel",)),
            sut.PushSyncItem(self.SHAS[1], 102, ("projects/composablekernel",)),
        ]
        with patch.object(sut, "build_push_plan", return_value=plan), patch.object(
            sut, "sync_pull_request"
        ) as sync, patch.object(sut, "verify_and_advance") as verify:
            sut.sync_push_range(
                client,
                [entry],
                "ROCm/rocm-libraries",
                "before",
                self.SHAS[1],
                subtree="projects/composablekernel",
                state_store=store,
            )
        self.assertEqual(sync.call_count, 2)
        verify.assert_called_once()
        self.assertEqual(verify.call_args.args[4], self.SHAS[1])

    def test_verified_failure_retains_cursor_and_records_blocked_state(self):
        entry = make_entry("composablekernel", verified=True)
        previous = healthy_state(
            "ROCm/rocm-libraries",
            entry,
            self.SHAS[0],
            "a" * 40,
            "b" * 40,
            now="now",
        )
        store = MagicMock()
        store.read.return_value = previous
        plan = [sut.PushSyncItem(self.SHAS[1], 102, ("projects/composablekernel",))]
        failure = RuntimeError("repository lacks the necessary blob")
        with patch.object(sut, "build_push_plan", return_value=plan), patch.object(
            sut, "sync_pull_request", side_effect=failure
        ), patch.object(sut, "record_blocked_failure") as blocked:
            with self.assertRaisesRegex(RuntimeError, "necessary blob"):
                sut.sync_push_range(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    self.SHAS[0],
                    self.SHAS[1],
                    subtree="projects/composablekernel",
                    state_store=store,
                )
        blocked.assert_called_once()
        self.assertIs(blocked.call_args.args[5], previous)
        self.assertIs(blocked.call_args.args[6], failure)

    def test_partial_progress_reports_only_remaining_items(self):
        entry = make_entry("composablekernel", verified=True)
        previous = healthy_state(
            "ROCm/rocm-libraries",
            entry,
            self.SHAS[0],
            "a" * 40,
            "b" * 40,
            now="now",
        )
        plan = [
            sut.PushSyncItem(self.SHAS[0], 101, ("projects/composablekernel",)),
            sut.PushSyncItem(self.SHAS[1], 102, ("projects/composablekernel",)),
        ]
        store = MagicMock()
        store.read.return_value = previous
        with patch.object(sut, "build_push_plan", return_value=plan), patch.object(
            sut,
            "sync_pull_request",
            side_effect=[None, RuntimeError("second failed")],
        ), patch.object(sut, "record_blocked_failure") as blocked:
            with self.assertRaisesRegex(RuntimeError, "second failed"):
                sut.sync_push_range(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    self.SHAS[0],
                    self.SHAS[1],
                    subtree="projects/composablekernel",
                    state_store=store,
                )
        self.assertEqual(blocked.call_args.kwargs["pending_count"], 1)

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
