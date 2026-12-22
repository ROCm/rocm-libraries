#!/usr/bin/env python3

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import pr_merge_sync_reconcile as sut
from mirror_state import MirrorStateReadError, blocked_state, healthy_state
from repo_config_model import RepoEntry
from verified_mirror import MirrorObservation


SOURCE = "1" * 40
HEAD = "2" * 40
TREE = "a" * 40


def make_entry(*, verified: bool = True) -> RepoEntry:
    return RepoEntry(
        name="composablekernel",
        url="ROCm/composable_kernel",
        branch="develop",
        category="projects",
        auto_subtree_pull=False,
        auto_subtree_push=True,
        monorepo_source_of_truth=False,
        verify_tree_parity=verified,
    )


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


class ParseArgumentsTest(unittest.TestCase):
    BASE = [
        "--repo",
        "ROCm/rocm-libraries",
        "--subtree",
        "projects/composablekernel",
        "--source-tip",
        SOURCE,
    ]

    def test_repair_requires_reason(self):
        with self.assertRaises(SystemExit):
            sut.parse_arguments([*self.BASE, "--repair-tree"])

    def test_reason_requires_repair(self):
        with self.assertRaises(SystemExit):
            sut.parse_arguments([*self.BASE, "--repair-reason", "why"])

    def test_repair_and_reason_are_accepted_together(self):
        args = sut.parse_arguments(
            [*self.BASE, "--repair-tree", "--repair-reason", "operator decision"]
        )
        self.assertTrue(args.repair_tree)
        self.assertEqual(args.repair_reason, "operator decision")


class VerifiedEntryTest(unittest.TestCase):
    def test_rejects_destination_without_verification_enabled(self):
        with self.assertRaisesRegex(RuntimeError, "not enabled"):
            sut.get_verified_entry(
                [make_entry(verified=False)], "projects/composablekernel"
            )


class ReplaceWorktreeTest(unittest.TestCase):
    def test_replaces_destination_from_real_source_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            destination = root / "destination"
            source.mkdir()
            destination.mkdir()
            for repo in (source, destination):
                git(repo, "init")
                git(repo, "config", "user.name", "Test")
                git(repo, "config", "user.email", "test@example.com")

            subtree = source / "projects" / "composablekernel"
            subtree.mkdir(parents=True)
            (subtree / "new.txt").write_text("authoritative\n")
            git(source, "add", ".")
            git(source, "commit", "-m", "source")
            source_sha = git(source, "rev-parse", "HEAD")

            (destination / "old.txt").write_text("obsolete\n")
            git(destination, "add", ".")
            git(destination, "commit", "-m", "destination")

            previous = Path.cwd()
            try:
                os.chdir(source)
                sut.replace_worktree_from_source(
                    destination, source_sha, "projects/composablekernel"
                )
            finally:
                os.chdir(previous)

            self.assertFalse((destination / "old.txt").exists())
            self.assertEqual((destination / "new.txt").read_text(), "authoritative\n")
            self.assertTrue(git(destination, "diff", "--cached", "--name-only"))


class BlockedTransitionTest(unittest.TestCase):
    def test_secondary_state_failure_does_not_mask_primary_failure(self):
        primary = RuntimeError("tree mismatch")
        with patch.object(
            sut, "record_blocked_failure", side_effect=RuntimeError("HTTP 409 conflict")
        ):
            with self.assertRaisesRegex(
                RuntimeError, "tree mismatch.*HTTP 409 conflict"
            ):
                sut.record_blocked_or_raise(
                    MagicMock(),
                    MagicMock(),
                    "ROCm/rocm-libraries",
                    make_entry(),
                    SOURCE,
                    None,
                    primary,
                    dry_run=False,
                )


class ReconcileVerifiedDestinationTest(unittest.TestCase):
    def test_bootstraps_only_from_exact_tree(self):
        entry = make_entry()
        store = MagicMock()
        store.read.return_value = None
        observation = MirrorObservation(SOURCE, HEAD, TREE, TREE)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(sut, "verify_and_advance") as verify:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                SOURCE,
            )
        verify.assert_called_once()

    def test_missing_state_replays_legacy_range_before_bootstrap(self):
        entry = make_entry()
        store = MagicMock()
        store.read.return_value = None
        observation = MirrorObservation(SOURCE, HEAD, TREE, "b" * 40)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "validate_persisted_state"
        ) as validate, patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(
            sut, "sync_push_range"
        ) as sync:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                "3" * 40,
                bootstrap_start=SOURCE,
            )
        validate.assert_not_called()
        self.assertEqual(sync.call_args.args[3], SOURCE)
        self.assertEqual(sync.call_args.args[4], "3" * 40)
        self.assertIs(sync.call_args.kwargs["state_store"], store)

    def test_missing_baseline_mismatch_records_blocked_and_requires_repair(self):
        entry = make_entry()
        store = MagicMock()
        store.read.return_value = None
        observation = MirrorObservation(SOURCE, HEAD, TREE, "b" * 40)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(
            sut, "verify_and_advance", side_effect=RuntimeError("Tree mismatch")
        ), patch.object(
            sut, "record_blocked_failure"
        ) as blocked:
            with self.assertRaisesRegex(RuntimeError, "explicit repair is required"):
                sut.reconcile_verified_destination(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    "projects/composablekernel",
                    SOURCE,
                )
        blocked.assert_called_once()

    def test_cursorless_blocked_state_requires_repair_before_validation(self):
        entry = make_entry()
        state = blocked_state(
            "ROCm/rocm-libraries",
            entry,
            None,
            mirror_head=HEAD,
            expected_tree=TREE,
            observed_tree="b" * 40,
            error_class="tree_mismatch",
            pending_count=1,
            now="before",
        )
        store = MagicMock()
        store.read.return_value = state
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "validate_persisted_state"
        ) as validate, patch.object(sut, "observe_mirror") as observe:
            with self.assertRaisesRegex(RuntimeError, "without a verified cursor"):
                sut.reconcile_verified_destination(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    "projects/composablekernel",
                    SOURCE,
                )
        validate.assert_not_called()
        observe.assert_not_called()

    def test_cursorless_blocked_state_can_be_repaired(self):
        entry = make_entry()
        state = blocked_state(
            "ROCm/rocm-libraries",
            entry,
            None,
            mirror_head=HEAD,
            expected_tree=TREE,
            observed_tree="b" * 40,
            error_class="tree_mismatch",
            pending_count=1,
            now="before",
        )
        state.state_blob_sha = "blob"
        store = MagicMock()
        store.read.return_value = state
        observation = MirrorObservation(SOURCE, HEAD, TREE, "b" * 40)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "validate_persisted_state"
        ) as validate, patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(
            sut, "repair_destination_tree"
        ) as repair, patch.object(
            sut, "verify_and_advance"
        ) as verify:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                SOURCE,
                repair_tree=True,
                repair_reason="operator approved",
            )
        validate.assert_not_called()
        repair.assert_called_once()
        self.assertIs(verify.call_args.kwargs["previous"], state)

    def test_corrupt_state_repair_uses_observed_blob_for_cas(self):
        entry = make_entry()
        store = MagicMock()
        store.read.side_effect = MirrorStateReadError("invalid", "corrupt-blob")
        observation = MirrorObservation(SOURCE, HEAD, TREE, TREE)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(sut, "verify_and_advance") as verify:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                SOURCE,
                repair_tree=True,
                repair_reason="replace corrupt state",
            )
        self.assertEqual(verify.call_args.kwargs["expected_blob_sha"], "corrupt-blob")

    def test_non_dry_repair_commits_and_pushes(self):
        entry = make_entry()
        with patch.object(sut.mirror_git, "clone_subrepo"), patch.object(
            sut.mirror_git, "run_git", return_value=HEAD
        ), patch.object(sut.mirror_git, "configure_git_user"), patch.object(
            sut, "replace_worktree_from_source"
        ) as replace, patch.object(
            sut.mirror_git, "has_staged_changes", return_value=True
        ), patch.object(
            sut.mirror_git, "commit_changes"
        ) as commit, patch.object(
            sut.mirror_git, "set_authenticated_remote"
        ), patch.object(
            sut.mirror_git, "push_changes"
        ) as push:
            sut.repair_destination_tree(
                entry,
                SOURCE,
                "projects/composablekernel",
                TREE,
                repair_reason="operator approved",
                dry_run=False,
            )
        replace.assert_called_once()
        self.assertIn("Reason: operator approved", commit.call_args.args[1])
        push.assert_called_once()

    def test_current_exact_state_is_noop(self):
        entry = make_entry()
        state = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="before"
        )
        store = MagicMock()
        store.read.return_value = state
        observation = MirrorObservation(SOURCE, HEAD, TREE, TREE)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "validate_persisted_state"
        ) as validate, patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(
            sut, "sync_push_range"
        ) as sync:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                SOURCE,
            )
        validate.assert_called_once()
        sync.assert_not_called()
        store.write.assert_not_called()

    def test_invalid_persisted_state_stops_before_observation(self):
        entry = make_entry()
        state = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="before"
        )
        store = MagicMock()
        store.read.return_value = state
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut,
            "validate_persisted_state",
            side_effect=RuntimeError("stored tree mismatch"),
        ), patch.object(sut, "observe_mirror") as observe, patch.object(
            sut, "sync_push_range"
        ) as sync:
            with self.assertRaisesRegex(RuntimeError, "stored tree mismatch"):
                sut.reconcile_verified_destination(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    "projects/composablekernel",
                    SOURCE,
                )
        observe.assert_not_called()
        sync.assert_not_called()

    def test_blocked_state_replays_from_last_verified_cursor(self):
        entry = make_entry()
        previous = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="before"
        )
        previous.status = "blocked"
        previous.pending_count = 2
        previous.last_error_class = "missing_predecessor"
        previous.last_error = "missing blob"
        store = MagicMock()
        store.read.return_value = previous
        observation = MirrorObservation("3" * 40, HEAD, "c" * 40, TREE)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "validate_persisted_state"
        ) as validate, patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(
            sut, "sync_push_range"
        ) as sync:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                "3" * 40,
            )
        self.assertEqual(sync.call_args.args[3], SOURCE)
        self.assertEqual(sync.call_args.args[4], "3" * 40)
        self.assertIs(sync.call_args.kwargs["state_store"], store)

    def test_blocked_current_cursor_returns_to_healthy_when_parity_recovers(self):
        entry = make_entry()
        previous = healthy_state(
            "ROCm/rocm-libraries", entry, SOURCE, HEAD, TREE, now="before"
        )
        previous.status = "blocked"
        previous.pending_count = 1
        previous.last_error_class = "tree_mismatch"
        previous.last_error = "Expected and observed trees differ"
        store = MagicMock()
        store.read.return_value = previous
        observation = MirrorObservation(SOURCE, HEAD, TREE, TREE)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "validate_persisted_state"
        ), patch.object(sut, "observe_mirror", return_value=observation), patch.object(
            sut, "verify_and_advance"
        ) as verify:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                SOURCE,
            )
        verify.assert_called_once()
        self.assertIs(verify.call_args.kwargs["previous"], previous)

    def test_bootstrap_at_source_tip_records_tree_mismatch_not_empty_range(self):
        entry = make_entry()
        store = MagicMock()
        store.read.return_value = None
        observation = MirrorObservation(SOURCE, HEAD, TREE, "b" * 40)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(sut, "sync_push_range") as sync, patch.object(
            sut, "record_blocked_failure"
        ) as blocked:
            with self.assertRaisesRegex(RuntimeError, "explicit repair is required"):
                sut.reconcile_verified_destination(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    "projects/composablekernel",
                    SOURCE,
                    bootstrap_start=SOURCE,
                )
        sync.assert_not_called()
        self.assertIn("Tree mismatch", str(blocked.call_args.args[6]))

    def test_exact_bootstrap_write_failure_is_not_mislabeled_as_drift(self):
        entry = make_entry()
        store = MagicMock()
        store.read.return_value = None
        observation = MirrorObservation(SOURCE, HEAD, TREE, TREE)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(
            sut, "verify_and_advance", side_effect=RuntimeError("HTTP 409 conflict")
        ), patch.object(
            sut, "record_blocked_failure"
        ) as blocked:
            with self.assertRaisesRegex(RuntimeError, "state publication failed"):
                sut.reconcile_verified_destination(
                    MagicMock(),
                    [entry],
                    "ROCm/rocm-libraries",
                    "projects/composablekernel",
                    SOURCE,
                )
        blocked.assert_not_called()

    def test_explicit_repair_dry_run_never_advances_state(self):
        entry = make_entry()
        store = MagicMock()
        store.read.return_value = None
        observation = MirrorObservation(SOURCE, HEAD, TREE, "b" * 40)
        with patch.object(sut, "MirrorStateStore", return_value=store), patch.object(
            sut, "observe_mirror", return_value=observation
        ), patch.object(sut, "repair_destination_tree") as repair, patch.object(
            sut, "verify_and_advance"
        ) as verify:
            sut.reconcile_verified_destination(
                MagicMock(),
                [entry],
                "ROCm/rocm-libraries",
                "projects/composablekernel",
                SOURCE,
                repair_tree=True,
                repair_reason="fixture mismatch",
                dry_run=True,
            )
        repair.assert_called_once()
        verify.assert_not_called()
        store.write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
