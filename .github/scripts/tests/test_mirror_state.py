#!/usr/bin/env python3

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import mirror_state as sut
from config_loader import load_repo_config
from repo_config_model import RepoEntry


SHA1 = "1" * 40
SHA2 = "2" * 40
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


class VerifiedConfigurationTest(unittest.TestCase):
    def test_only_ck_is_opted_into_verified_state(self):
        config_path = Path(__file__).parents[2] / "repos-config.json"
        verified = [
            sut.subtree_name(entry)
            for entry in load_repo_config(os.fspath(config_path))
            if entry.verify_tree_parity
        ]
        self.assertEqual(verified, ["projects/composablekernel"])


class MirrorStateValidationTest(unittest.TestCase):
    def test_healthy_state_requires_equal_trees(self):
        entry = make_entry()
        state = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="now"
        )
        state.observed_tree = "b" * 40
        with self.assertRaisesRegex(RuntimeError, "unequal trees"):
            sut.validate_state(state, entry, "ROCm/rocm-libraries")

    def test_blocked_state_retains_previous_verified_cursor(self):
        entry = make_entry()
        previous = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="before"
        )
        previous.state_blob_sha = "observed-blob"
        state = sut.blocked_state(
            "ROCm/rocm-libraries",
            entry,
            previous,
            mirror_head=SHA2,
            expected_tree=TREE,
            observed_tree="b" * 40,
            error_class="tree_mismatch",
            pending_count=3,
            now="after",
        )
        self.assertEqual(state.verified_source_cursor, SHA1)
        self.assertEqual(state.verified_mirror_head, SHA2)
        self.assertEqual(state.verified_tree, TREE)
        self.assertEqual(state.last_verified_at, "before")
        self.assertEqual(state.pending_count, 3)
        self.assertEqual(state.state_blob_sha, "observed-blob")


class MirrorStateStoreTest(unittest.TestCase):
    def test_read_tracks_observed_blob_without_serializing_it(self):
        entry = make_entry()
        state = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="now"
        )
        client = MagicMock()
        client.get_repository_file.return_value = (sut.state_json(state), "blob-sha")
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")
        observed = store.read(entry)
        self.assertEqual(observed.state_blob_sha, "blob-sha")
        self.assertNotIn("state_blob_sha", sut.state_json(observed))

    def test_missing_state_returns_none(self):
        client = MagicMock()
        client.get_repository_file.return_value = None
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")
        self.assertIsNone(store.read(make_entry()))

    def test_corrupt_state_fails_closed(self):
        client = MagicMock()
        client.get_repository_file.return_value = ("not json", "blob")
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")
        with self.assertRaisesRegex(RuntimeError, "Invalid mirror state"):
            store.read(make_entry())

    def test_unknown_state_field_fails_closed(self):
        entry = make_entry()
        state = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="now"
        )
        payload = json.loads(sut.state_json(state))
        payload["misspelled_cursor"] = SHA1
        client = MagicMock()
        client.get_repository_file.return_value = (json.dumps(payload), "blob")
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")
        with self.assertRaisesRegex(RuntimeError, "Invalid mirror state"):
            store.read(entry)

    def test_public_error_summary_never_contains_raw_exception(self):
        entry = make_entry()
        state = sut.blocked_state(
            "ROCm/rocm-libraries",
            entry,
            None,
            mirror_head=SHA2,
            expected_tree=TREE,
            observed_tree="b" * 40,
            error_class="authentication",
            pending_count=1,
            now="now",
        )
        serialized = sut.state_json(state)
        self.assertEqual(state.last_error, "Authentication or permission failure")
        self.assertNotIn("x-access-token", serialized)

    def test_cross_wired_state_fails_closed(self):
        entry = make_entry()
        state = sut.healthy_state("ROCm/other", entry, SHA1, SHA2, TREE, now="now")
        client = MagicMock()
        client.get_repository_file.return_value = (sut.state_json(state), "blob")
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")
        with self.assertRaisesRegex(RuntimeError, "Invalid mirror state"):
            store.read(entry)

    def test_first_write_creates_parentless_state_branch(self):
        entry = make_entry()
        state = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="now"
        )
        client = MagicMock()
        client.get_repository_ref.return_value = None
        client.create_git_blob.return_value = "b" * 40
        client.create_git_tree.return_value = "t" * 40
        client.create_git_commit.return_value = "c" * 40
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")

        result = store.write(entry, state)

        self.assertEqual(result, "c" * 40)
        written = client.create_git_blob.call_args.args[1]
        self.assertEqual(json.loads(written)["verified_source_cursor"], SHA1)
        client.create_git_tree.assert_called_once_with(
            entry.url, sut.STATE_PATH, "b" * 40
        )
        client.create_git_commit.assert_called_once()
        client.create_repository_ref.assert_called_once_with(
            entry.url, sut.STATE_BRANCH, "c" * 40
        )
        client.put_repository_file.assert_not_called()

    def test_existing_state_branch_without_observed_blob_fails_closed(self):
        entry = make_entry()
        state = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="now"
        )
        client = MagicMock()
        client.get_repository_ref.return_value = "state-head"
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")
        with self.assertRaisesRegex(RuntimeError, "requires the blob SHA"):
            store.write(entry, state)
        client.put_repository_file.assert_not_called()

    def test_update_uses_existing_blob_sha(self):
        entry = make_entry()
        state = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="now"
        )
        client = MagicMock()
        client.get_repository_ref.return_value = "state-head"
        state.state_blob_sha = "blob-sha"
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")

        store.write(entry, state)

        client.create_repository_ref.assert_not_called()
        client.get_repository_file.assert_not_called()
        self.assertEqual(
            client.put_repository_file.call_args.kwargs["blob_sha"], "blob-sha"
        )

    def test_stale_blob_conflict_fails_closed(self):
        entry = make_entry()
        state = sut.healthy_state(
            "ROCm/rocm-libraries", entry, SHA1, SHA2, TREE, now="now"
        )
        state.state_blob_sha = "stale-blob"
        client = MagicMock()
        client.get_repository_ref.return_value = "state-head"
        client.put_repository_file.side_effect = RuntimeError("HTTP 409 conflict")
        store = sut.MirrorStateStore(client, "ROCm/rocm-libraries")
        with self.assertRaisesRegex(RuntimeError, "HTTP 409"):
            store.write(entry, state)


if __name__ == "__main__":
    unittest.main()
