#!/usr/bin/env python3

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import verified_mirror as sut
from mirror_state import healthy_state
from repo_config_model import RepoEntry


SOURCE = "1" * 40
HEAD = "2" * 40
TREE = "a" * 40


def make_entry() -> RepoEntry:
    return RepoEntry(
        name="composablekernel",
        url="ROCm/composable_kernel",
        branch="develop",
        category="projects",
        auto_subtree_pull=False,
        auto_subtree_push=True,
        monorepo_source_of_truth=False,
        verify_tree_parity=True,
    )


class SourceSubtreeTreeTest(unittest.TestCase):
    def test_reads_tree_from_real_git_commit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=repo,
                check=True,
            )
            (repo / "projects" / "composablekernel").mkdir(parents=True)
            (repo / "projects" / "composablekernel" / "file").write_text("data\n")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True)
            source = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True
            ).strip()
            expected = subprocess.check_output(
                ["git", "rev-parse", f"{source}:projects/composablekernel"],
                cwd=repo,
                text=True,
            ).strip()
            previous = Path.cwd()
            try:
                os.chdir(repo)
                observed = sut.source_subtree_tree(source, "projects/composablekernel")
            finally:
                os.chdir(previous)
        self.assertEqual(observed, expected)


class PersistedStateValidationTest(unittest.TestCase):
    def test_accepts_matching_source_and_destination_evidence(self):
        entry = make_entry()
        state = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="now"
        )
        client = MagicMock()
        client.get_commit_tree_sha.return_value = TREE
        ancestry = MagicMock(returncode=0, stderr="")
        with patch.object(sut.subprocess, "run", return_value=ancestry), patch.object(
            sut, "source_subtree_tree", return_value=TREE
        ):
            sut.validate_persisted_state(client, entry, state, "3" * 40)

    def test_rejects_stored_source_tree_mismatch(self):
        entry = make_entry()
        state = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="now"
        )
        ancestry = MagicMock(returncode=0, stderr="")
        with patch.object(sut.subprocess, "run", return_value=ancestry), patch.object(
            sut, "source_subtree_tree", return_value="b" * 40
        ):
            with self.assertRaisesRegex(RuntimeError, "Stored source tree"):
                sut.validate_persisted_state(MagicMock(), entry, state, "3" * 40)

    def test_rejects_stored_destination_tree_mismatch(self):
        entry = make_entry()
        state = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="now"
        )
        client = MagicMock()
        client.get_commit_tree_sha.return_value = "b" * 40
        ancestry = MagicMock(returncode=0, stderr="")
        with patch.object(sut.subprocess, "run", return_value=ancestry), patch.object(
            sut, "source_subtree_tree", return_value=TREE
        ):
            with self.assertRaisesRegex(RuntimeError, "Stored mirror tree"):
                sut.validate_persisted_state(client, entry, state, "3" * 40)

    def test_rejects_cursor_outside_current_first_parent_history(self):
        entry = make_entry()
        state = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="now"
        )
        ancestry = MagicMock(returncode=1, stderr="")
        with patch.object(sut.subprocess, "run", return_value=ancestry):
            with self.assertRaisesRegex(RuntimeError, "not an ancestor"):
                sut.validate_persisted_state(MagicMock(), entry, state, "3" * 40)


class VerifyAndAdvanceTest(unittest.TestCase):
    def test_exact_tree_writes_healthy_cursor(self):
        entry = make_entry()
        client = MagicMock()
        store = MagicMock()
        observation = sut.MirrorObservation(SOURCE, HEAD, TREE, TREE)
        with patch.object(sut, "observe_mirror", return_value=observation):
            state = sut.verify_and_advance(
                client,
                store,
                "ROCm/rocm-libraries",
                entry,
                SOURCE,
                previous=None,
            )
        self.assertEqual(state.status, "healthy")
        self.assertEqual(state.verified_source_cursor, SOURCE)
        store.write.assert_called_once_with(entry, state)

    def test_healthy_transition_reuses_blob_observed_at_read(self):
        entry = make_entry()
        previous = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="before"
        )
        previous.state_blob_sha = "observed-blob"
        store = MagicMock()
        observation = sut.MirrorObservation(SOURCE, HEAD, TREE, TREE)
        with patch.object(sut, "observe_mirror", return_value=observation):
            state = sut.verify_and_advance(
                MagicMock(),
                store,
                "ROCm/rocm-libraries",
                entry,
                SOURCE,
                previous=previous,
            )
        self.assertEqual(state.state_blob_sha, "observed-blob")
        store.write.assert_called_once_with(entry, state)

    def test_tree_mismatch_does_not_advance_state(self):
        entry = make_entry()
        store = MagicMock()
        observation = sut.MirrorObservation(SOURCE, HEAD, TREE, "b" * 40)
        with patch.object(sut, "observe_mirror", return_value=observation):
            with self.assertRaisesRegex(RuntimeError, "Tree mismatch"):
                sut.verify_and_advance(
                    MagicMock(),
                    store,
                    "ROCm/rocm-libraries",
                    entry,
                    SOURCE,
                    previous=None,
                )
        store.write.assert_not_called()

    def test_blocked_failure_retains_previous_cursor(self):
        entry = make_entry()
        previous = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="before"
        )
        client = MagicMock()
        client.get_repository_ref.return_value = HEAD
        client.get_commit_tree_sha.return_value = "b" * 40
        store = MagicMock()
        with patch.object(sut, "source_subtree_tree", return_value=TREE):
            state = sut.record_blocked_failure(
                client,
                store,
                "ROCm/rocm-libraries",
                entry,
                "3" * 40,
                previous,
                RuntimeError(
                    "fatal: unable to access "
                    "https://x-access-token:secret-value@github.com/ROCm/repo.git: "
                    "permission denied"
                ),
                pending_count=2,
            )
        self.assertEqual(state.status, "blocked")
        self.assertEqual(state.verified_source_cursor, SOURCE)
        self.assertEqual(state.last_error_class, "authentication")
        self.assertEqual(state.last_error, "Authentication or permission failure")
        self.assertNotIn("secret-value", state.last_error)
        store.write.assert_called_once_with(entry, state)


if __name__ == "__main__":
    unittest.main()
