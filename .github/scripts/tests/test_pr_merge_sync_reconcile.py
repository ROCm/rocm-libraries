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
from mirror_state import healthy_state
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
