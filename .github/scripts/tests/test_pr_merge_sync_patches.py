#!/usr/bin/env python3
"""
Baseline unit tests for pr_merge_sync_patches.py.

These tests cover the mirror worker's destination validation, patch application,
source metadata, provenance, and publication behavior.
"""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import pr_merge_sync_patches as sut
from repo_config_model import RepoEntry

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_entry(
    name: str,
    category: str = "projects",
    url: str = None,
    branch: str = "develop",
) -> RepoEntry:
    return RepoEntry(
        name=name,
        url=url or f"ROCm/{name}",
        branch=branch,
        category=category,
        auto_subtree_pull=False,
        auto_subtree_push=True,
        monorepo_source_of_truth=True,
    )


def _git(args, cwd=None):
    """Thin wrapper around git for test repo setup."""
    subprocess.run(
        ["git"] + args,
        cwd=cwd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def make_git_repo(path: Path) -> None:
    """Create a minimal initialised git repository at path."""
    _git(["init", str(path)])
    _git(["config", "user.name", "Test"], cwd=path)
    _git(["config", "user.email", "test@test.com"], cwd=path)


def make_initial_commit(
    repo: Path, filename: str = "README.md", content: str = "hello\n"
) -> str:
    """Write a file, commit it, and return the commit SHA."""
    (repo / filename).write_text(content)
    _git(["add", filename], cwd=repo)
    _git(["commit", "-m", "initial commit"], cwd=repo)
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo).decode().strip()
    )


# ---------------------------------------------------------------------------
# get_subtree_info
# ---------------------------------------------------------------------------


class GetSubtreeInfoTest(unittest.TestCase):

    def setUp(self):
        self.config = [
            make_entry("rocblas"),
            make_entry("hipcub"),
            make_entry("tensile", category="shared"),
        ]

    def test_single_matching_subtree_returned(self):
        result = sut.get_subtree_info(self.config, ["projects/rocblas"])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].name, "rocblas")

    def test_multiple_matching_subtrees_returned(self):
        result = sut.get_subtree_info(
            self.config, ["projects/rocblas", "projects/hipcub"]
        )
        names = {e.name for e in result}
        self.assertEqual(names, {"rocblas", "hipcub"})

    def test_shared_category_matched_correctly(self):
        result = sut.get_subtree_info(self.config, ["shared/tensile"])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].name, "tensile")

    def test_unmatched_subtree_fails_with_its_name(self):
        with self.assertRaisesRegex(RuntimeError, "projects/doesnotexist"):
            sut.get_subtree_info(self.config, ["projects/doesnotexist"])

    def test_mix_of_matched_and_unmatched_fails_before_returning_matches(self):
        with self.assertRaisesRegex(RuntimeError, "projects/doesnotexist"):
            sut.get_subtree_info(
                self.config, ["projects/rocblas", "projects/doesnotexist"]
            )

    def test_empty_subtrees_list_returns_empty(self):
        result = sut.get_subtree_info(self.config, [])
        self.assertEqual(result, [])

    def test_empty_config_rejects_requested_subtree(self):
        with self.assertRaisesRegex(RuntimeError, "projects/rocblas"):
            sut.get_subtree_info([], ["projects/rocblas"])


# ---------------------------------------------------------------------------
# _read_source_commit_message
# ---------------------------------------------------------------------------


class ReadSourceCommitMessageTest(unittest.TestCase):

    def test_reads_lossless_message_and_strips_only_trailing_pr_reference(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            make_git_repo(repo)
            message = (
                "feat: preserve a deliberately long naïve source subject without "
                "mail-header folding or MIME encoding (#42)\n\n"
                "First paragraph.\n\n"
                "--- visual separator ---\n\n"
                "Second paragraph.\n\n"
                "Co-authored-by: Contributor <contributor@example.com>\n"
            )
            self.assertGreater(len(message.splitlines()[0]), 76)
            message_file = repo / "message.txt"
            message_file.write_text(message, encoding="utf-8")
            _git(["commit", "--allow-empty", "-F", str(message_file)], cwd=repo)
            merge_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True
            ).strip()

            result = sut._read_source_commit_message(merge_sha, repo)

        self.assertEqual(
            result,
            message.replace(" (#42)\n", "\n", 1).rstrip(),
        )

    def test_subject_without_pr_reference_is_unchanged(self):
        with patch.object(sut.mirror_git, "run_git", return_value="subject\n\nbody"):
            result = sut._read_source_commit_message("abc1234")
        self.assertEqual(result, "subject\n\nbody")


# ---------------------------------------------------------------------------
# _format_commit_message
# ---------------------------------------------------------------------------


class FormatCommitMessageTest(unittest.TestCase):

    def test_annotation_prepended_to_original_message(self):
        result = sut._format_commit_message(
            "ROCm/rocm-libraries", 42, "abc1234xyz", "Fix the thing"
        )
        self.assertTrue(result.startswith("[rocm-libraries] ROCm/rocm-libraries#42"))

    def test_sha_truncated_to_7_characters(self):
        result = sut._format_commit_message(
            "ROCm/rocm-libraries", 99, "abc1234xyz9999999", "Fix"
        )
        self.assertIn("commit abc1234", result)
        self.assertNotIn("abc1234x", result)

    def test_original_message_appears_after_blank_line(self):
        result = sut._format_commit_message(
            "ROCm/rocm-libraries", 1, "a" * 40, "My message"
        )
        lines = result.splitlines()
        self.assertEqual(lines[1], "")
        self.assertEqual(lines[2], "My message")

    def test_multiline_original_message_preserved(self):
        original = "Subject line\n\nBody paragraph."
        result = sut._format_commit_message(
            "ROCm/rocm-libraries", 1, "a" * 40, original
        )
        self.assertIn("Subject line", result)
        self.assertIn("Body paragraph.", result)

    def test_pr_number_appears_in_annotation(self):
        result = sut._format_commit_message(
            "ROCm/rocm-libraries", 1234, "a" * 40, "msg"
        )
        self.assertIn("#1234", result)


class AuthenticatedRemoteTest(unittest.TestCase):

    def test_missing_token_has_actionable_error(self):
        env = {key: value for key, value in os.environ.items() if key != "GH_TOKEN"}
        with patch.dict(os.environ, env, clear=True), patch.object(
            sut.mirror_git, "run_git"
        ) as run_git:
            with self.assertRaisesRegex(RuntimeError, "GH_TOKEN.*not set"):
                sut.mirror_git.set_authenticated_remote(
                    Path("/tmp/repo"), "ROCm/rocblas"
                )
        run_git.assert_not_called()


# ---------------------------------------------------------------------------
# resolve_patch_author — PR body parsing logic
# ---------------------------------------------------------------------------


class ResolvePatchAuthorTest(unittest.TestCase):
    """
    Tests for the author-resolution logic inside resolve_patch_author().
    We mock GitHubCLIClient so no real HTTP calls are made.
    """

    def _make_client(
        self, pr_body: str, pr_author: str, user_name: str, user_email: str
    ):
        client = MagicMock()
        client.get_pr_by_number.return_value = {
            "body": pr_body,
            "user": {"login": pr_author},
        }
        client.get_user.return_value = (user_name, user_email)
        return client

    def test_uses_explicitly_listed_original_author(self):
        client = self._make_client(
            pr_body="Originally authored by @jdoe\nOther text",
            pr_author="bot-user",
            user_name="Jane Doe",
            user_email="jane@example.com",
        )
        name, email = sut.resolve_patch_author(client, "ROCm/rocm-libraries", 42)
        client.get_user.assert_called_once_with("jdoe")
        self.assertEqual(name, "Jane Doe")
        self.assertEqual(email, "jane@example.com")

    def test_falls_back_to_pr_author_when_no_explicit_original_author(self):
        client = self._make_client(
            pr_body="Regular PR description",
            pr_author="actual-author",
            user_name="Actual Author",
            user_email="actual@example.com",
        )
        name, email = sut.resolve_patch_author(client, "ROCm/rocm-libraries", 42)
        client.get_user.assert_called_once_with("actual-author")
        self.assertEqual(name, "Actual Author")

    def test_falls_back_to_pr_author_when_body_is_none(self):
        client = self._make_client(
            pr_body=None,
            pr_author="pr-author",
            user_name="PR Author",
            user_email="pr@example.com",
        )
        # Should not raise even with None body.
        name, email = sut.resolve_patch_author(client, "ROCm/rocm-libraries", 42)
        client.get_user.assert_called_once_with("pr-author")

    def test_falls_back_to_pr_author_when_body_is_empty_string(self):
        client = self._make_client(
            pr_body="",
            pr_author="pr-author",
            user_name="PR Author",
            user_email="pr@example.com",
        )
        name, email = sut.resolve_patch_author(client, "ROCm/rocm-libraries", 42)
        client.get_user.assert_called_once_with("pr-author")

    def test_author_regex_accepts_hyphens_in_username(self):
        client = self._make_client(
            pr_body="Originally authored by @john-doe",
            pr_author="bot",
            user_name="John Doe",
            user_email="john@example.com",
        )
        sut.resolve_patch_author(client, "ROCm/rocm-libraries", 42)
        client.get_user.assert_called_once_with("john-doe")

    def test_author_regex_accepts_underscores_in_username(self):
        client = self._make_client(
            pr_body="Originally authored by @john_doe",
            pr_author="bot",
            user_name="John Doe",
            user_email="john@example.com",
        )
        sut.resolve_patch_author(client, "ROCm/rocm-libraries", 42)
        client.get_user.assert_called_once_with("john_doe")

    def test_get_user_name_falls_back_to_username_when_none(self):
        client = MagicMock()
        client.get_pr_by_number.return_value = {
            "body": "",
            "user": {"login": "myuser"},
        }
        # get_user returns (None, email) — name should fall back to the login.
        client.get_user.return_value = (None, "myuser@example.com")
        name, email = sut.resolve_patch_author(client, "ROCm/rocm-libraries", 1)
        self.assertEqual(name, "myuser")


# ---------------------------------------------------------------------------
# mirror_git.stage_changes — git-level behavior
# ---------------------------------------------------------------------------


class StageChangesTest(unittest.TestCase):
    """
    Tests for mirror_git.stage_changes(repo_path). These use a real local Git
    repository to exercise the invocation rather than mocking run_git.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmpdir.name)
        make_git_repo(self.repo)
        make_initial_commit(self.repo)

    def tearDown(self):
        self._tmpdir.cleanup()

    def _staged_files(self):
        out = (
            subprocess.check_output(
                ["git", "diff", "--cached", "--name-only"], cwd=self.repo
            )
            .decode()
            .strip()
        )
        return set(out.splitlines()) if out else set()

    def test_new_file_is_staged(self):
        (self.repo / "new_file.cpp").write_text("int main() {}")
        sut.mirror_git.stage_changes(self.repo)
        self.assertIn("new_file.cpp", self._staged_files())

    def test_modified_tracked_file_is_staged(self):
        (self.repo / "README.md").write_text("modified content")
        sut.mirror_git.stage_changes(self.repo)
        self.assertIn("README.md", self._staged_files())

    def test_gitignored_file_is_staged(self):
        (self.repo / ".gitignore").write_text("*.log\n")
        _git(["add", ".gitignore"], cwd=self.repo)
        _git(["commit", "-m", "add gitignore"], cwd=self.repo)

        (self.repo / "output.log").write_text("some log content")
        sut.mirror_git.stage_changes(self.repo)

        self.assertIn("output.log", self._staged_files())

    def test_previously_force_tracked_file_modifications_are_staged(self):
        # Modifications to already-tracked files were staged even before `-f`,
        # because git only skips *new untracked* files that match an ignore rule.
        # Kept as a boundary marker: this case was never the broken one.
        (self.repo / ".gitignore").write_text("generated/\n")
        _git(["add", ".gitignore"], cwd=self.repo)
        _git(["commit", "-m", "add gitignore"], cwd=self.repo)

        gen_dir = self.repo / "generated"
        gen_dir.mkdir()
        (gen_dir / "output.h").write_text("// generated")
        _git(["add", "--force", "generated/output.h"], cwd=self.repo)
        _git(["commit", "-m", "force-add generated file"], cwd=self.repo)

        (gen_dir / "output.h").write_text("// updated generated")
        sut.mirror_git.stage_changes(self.repo)

        # Modifications to already-tracked files ARE staged even under .gitignore.
        self.assertIn("generated/output.h", self._staged_files())

    def test_new_gitignored_file_added_by_patch_is_staged(self):
        (self.repo / ".gitignore").write_text("generated/\n")
        _git(["add", ".gitignore"], cwd=self.repo)
        _git(["commit", "-m", "add gitignore"], cwd=self.repo)

        # Simulate a patch dropping a brand-new file that matches .gitignore.
        gen_dir = self.repo / "generated"
        gen_dir.mkdir()
        (gen_dir / "new_output.h").write_text("// brand new generated file")

        sut.mirror_git.stage_changes(self.repo)

        self.assertIn("generated/new_output.h", self._staged_files())

    def test_new_file_outside_nested_ignore_allowlist_is_staged(self):
        # The shape that actually dropped a file: a nested .gitignore excluding a
        # glob and allowlisting specific names. Siblings on the allowlist synced
        # normally, which is why the missing one went unnoticed.
        heuristics = self.repo / "heuristics"
        heuristics.mkdir()
        (heuristics / ".gitignore").write_text("*.md\n!README.md\n")
        _git(["add", "heuristics/.gitignore"], cwd=self.repo)
        _git(["commit", "-m", "add nested gitignore"], cwd=self.repo)

        (heuristics / "README.md").write_text("# allowlisted")
        (heuristics / "HEURISTIC_REPORT.md").write_text("# not allowlisted")

        sut.mirror_git.stage_changes(self.repo)

        staged = self._staged_files()
        self.assertIn("heuristics/README.md", staged)
        self.assertIn("heuristics/HEURISTIC_REPORT.md", staged)


# ---------------------------------------------------------------------------
# _apply_patch — git-level behavior
# ---------------------------------------------------------------------------


class ApplyPatchTest(unittest.TestCase):
    """
    Tests for _apply_patch(repo_path, patch_path). Uses real local git repos.
    """

    def setUp(self):
        # Strategy: we need a real .patch file and a real target repo to apply it
        # to. We build both from scratch in a temp directory so these tests have
        # no dependency on the state of the working tree.
        #
        # Layout:
        #   <tmpdir>/repo/       - the "sub-repo" we will apply the patch to
        #   <tmpdir>/patch_repo/ - a scratch repo used only to generate the patch
        #   <tmpdir>/change.patch
        self._tmpdir = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmpdir.name) / "repo"
        self.repo.mkdir()
        make_git_repo(self.repo)
        base_content = "".join(f"line{i}\n" for i in range(1, 10))
        make_initial_commit(self.repo, "file.txt", base_content)

        patch_repo = Path(self._tmpdir.name) / "patch_repo"
        patch_repo.mkdir()
        make_git_repo(patch_repo)
        make_initial_commit(patch_repo, "file.txt", base_content)
        (patch_repo / "file.txt").write_text(
            base_content.replace("line5\n", "line5 modified\n")
        )
        _git(["add", "file.txt"], cwd=patch_repo)
        _git(["commit", "-m", "modify line5"], cwd=patch_repo)

        self.patch_file = Path(self._tmpdir.name) / "change.patch"
        subprocess.run(
            ["git", "format-patch", "-1", "HEAD", "--output", str(self.patch_file)],
            cwd=patch_repo,
            check=True,
        )

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_clean_patch_applied_successfully(self):
        with patch.object(
            sut.mirror_git, "run_git", wraps=sut.mirror_git.run_git
        ) as run_git:
            sut._apply_patch(self.repo, self.patch_file)

        expected = "".join(
            "line5 modified\n" if i == 5 else f"line{i}\n" for i in range(1, 10)
        )
        self.assertEqual((self.repo / "file.txt").read_text(), expected)
        self.assertEqual(
            [call.args[0] for call in run_git.call_args_list],
            [["apply", str(self.patch_file)]],
        )

    def test_drifted_context_uses_three_way_fallback(self):
        # Change context that the patch does not modify. Strict application fails,
        # while the common base blobs let --3way merge both independent edits.
        drifted_content = "".join(
            "line2 drifted\n" if i == 2 else f"line{i}\n" for i in range(1, 10)
        )
        (self.repo / "file.txt").write_text(drifted_content)
        _git(["add", "file.txt"], cwd=self.repo)
        _git(["commit", "-m", "drift patch context"], cwd=self.repo)

        with patch.object(
            sut.mirror_git, "run_git", wraps=sut.mirror_git.run_git
        ) as run_git:
            sut._apply_patch(self.repo, self.patch_file)

        expected = drifted_content.replace("line5\n", "line5 modified\n")
        self.assertEqual((self.repo / "file.txt").read_text(), expected)
        self.assertEqual(
            [call.args[0] for call in run_git.call_args_list],
            [
                ["apply", str(self.patch_file)],
                ["apply", "--3way", str(self.patch_file)],
            ],
        )

    def test_already_present_patch_records_empty_provenance_commit(self):
        sut._apply_patch(self.repo, self.patch_file)
        sut.mirror_git.stage_changes(self.repo)
        sut.mirror_git.commit_changes(
            self.repo, "first sync", "Original Author", "author@example.com"
        )

        sut._apply_patch(self.repo, self.patch_file)
        sut.mirror_git.stage_changes(self.repo)
        self.assertFalse(sut.mirror_git.has_staged_changes(self.repo))

        sut.mirror_git.commit_changes(
            self.repo,
            "provenance for existing content",
            "Original Author",
            "author@example.com",
            allow_empty=True,
        )
        subject = subprocess.check_output(
            ["git", "log", "-1", "--format=%s"], cwd=self.repo, text=True
        ).strip()
        self.assertEqual(subject, "provenance for existing content")

    def test_patch_failure_reports_both_attempts(self):
        # Change the same line as the patch, making the three-way merge conflict.
        conflicting_content = "".join(
            "conflicting line5\n" if i == 5 else f"line{i}\n" for i in range(1, 10)
        )
        (self.repo / "file.txt").write_text(conflicting_content)
        _git(["add", "file.txt"], cwd=self.repo)
        _git(["commit", "-m", "conflict with patch"], cwd=self.repo)

        with self.assertRaises(RuntimeError) as raised:
            sut._apply_patch(self.repo, self.patch_file)

        message = str(raised.exception)
        self.assertIn("Strict apply failure:", message)
        self.assertIn(f"git apply {self.patch_file}", message)
        self.assertIn("Three-way apply failure:", message)
        self.assertIn(f"git apply --3way {self.patch_file}", message)


# ---------------------------------------------------------------------------
# _is_already_synced — provenance-log guard
# ---------------------------------------------------------------------------


class AlreadySyncedTest(unittest.TestCase):

    MONOREPO = "ROCm/rocm-libraries"
    PR = 42
    MERGE_SHA = "abc1234def567890"

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmpdir.name)
        make_git_repo(self.repo)
        make_initial_commit(self.repo)

    def tearDown(self):
        self._tmpdir.cleanup()

    def _commit_message(self, subject: str, body: str | None = None) -> None:
        args = ["commit", "--allow-empty", "-m", subject]
        if body is not None:
            args.extend(["-m", body])
        _git(args, cwd=self.repo)

    def _is_synced(
        self,
        *,
        monorepo: str = MONOREPO,
        pr: int = PR,
        merge_sha: str = MERGE_SHA,
    ) -> bool:
        return sut._is_already_synced(self.repo, monorepo, pr, merge_sha)

    def test_formatted_provenance_is_detected_below_head(self):
        message = sut._format_commit_message(
            self.MONOREPO, self.PR, self.MERGE_SHA, "Original subject"
        )
        self._commit_message(message)
        self._commit_message("later unrelated commit")

        self.assertTrue(self._is_synced())

    def test_different_pr_is_not_detected(self):
        marker = sut._sync_annotation(self.MONOREPO, self.PR - 1, self.MERGE_SHA)
        self._commit_message(marker)

        self.assertFalse(self._is_synced())

    def test_different_monorepo_is_not_detected(self):
        marker = sut._sync_annotation("ROCm/another-repo", self.PR, self.MERGE_SHA)
        self._commit_message(marker)

        self.assertFalse(self._is_synced())

    def test_different_merge_sha_is_not_detected(self):
        marker = sut._sync_annotation(self.MONOREPO, self.PR, "def5678abc1234")
        self._commit_message(marker)

        self.assertFalse(self._is_synced())

    def test_marker_quoted_only_in_body_is_not_detected(self):
        marker = sut._sync_annotation(self.MONOREPO, self.PR, self.MERGE_SHA)
        self._commit_message("ordinary commit", f"Diagnostic output quoted {marker}")

        self.assertFalse(self._is_synced())


# ---------------------------------------------------------------------------
# mirror_git.push_changes — behavior on failure
# ---------------------------------------------------------------------------


FAKE_SHA = "abc1234def5678901234567890123456789abcdef"


class PushChangesTest(unittest.TestCase):
    """Tests for mirror_git.push_changes(repo_path, branch).

    run_git is always mocked. The call sequence for a clean push is:
      1. rev-parse HEAD          -> local SHA
      2. push origin <branch>    -> ""
      3. ls-remote origin <ref>  -> "<sha>\trefs/heads/<branch>"
    """

    def _make_git_mock(self, *, push_side_effect=None):
        """Return a side_effect function that routes by git sub-command."""

        def _git(args, **kwargs):
            sub = args[0]
            if sub == "rev-parse":
                return FAKE_SHA
            if sub == "push":
                if push_side_effect:
                    return push_side_effect(args, **kwargs)
                return ""
            if sub == "ls-remote":
                return f"{FAKE_SHA}\trefs/heads/develop"
            if sub in ("fetch", "rebase"):
                return ""
            raise AssertionError(f"Unexpected git call: {args}")

        return _git

    def test_successful_push_calls_git_push_origin_branch(self):
        calls = []

        def side_effect(args, **kwargs):
            calls.append((args, kwargs))
            return self._make_git_mock()(args, **kwargs)

        with patch.object(sut.mirror_git, "run_git", side_effect=side_effect):
            sut.mirror_git.push_changes(Path("/tmp/repo"), "develop")

        push_call = next(((args, kw) for args, kw in calls if args[0] == "push"), None)
        self.assertIsNotNone(push_call, "expected a push call but none was made")
        push_args, push_kwargs = push_call
        self.assertEqual(push_args, ["push", "origin", "develop"])
        self.assertEqual(push_kwargs.get("cwd"), Path("/tmp/repo"))

    def test_transient_failure_is_retried_and_succeeds(self):
        push_calls = []

        def push_side_effect(args, **kwargs):
            push_calls.append(args)
            if len(push_calls) == 1:
                raise RuntimeError(
                    "Git command failed: push\nremote: Internal Server Error"
                )
            return ""

        with patch.object(
            sut.mirror_git,
            "run_git",
            side_effect=self._make_git_mock(push_side_effect=push_side_effect),
        ), patch.object(time, "sleep"):
            sut.mirror_git.push_changes(
                Path("/tmp/fake"), "develop"
            )  # should not raise

        self.assertEqual(len(push_calls), 2)

    def test_transient_failure_exhausts_retries_and_raises(self):
        def push_side_effect(args, **kwargs):
            raise RuntimeError(
                "Git command failed: push\nremote: Internal Server Error"
            )

        with patch.object(
            sut.mirror_git,
            "run_git",
            side_effect=self._make_git_mock(push_side_effect=push_side_effect),
        ), patch.object(time, "sleep"):
            with self.assertRaises(RuntimeError):
                sut.mirror_git.push_changes(
                    Path("/tmp/fake"), "develop", max_attempts=1
                )

    def test_non_fast_forward_triggers_rebase_and_retry(self):
        push_calls = []
        extra_calls = []

        def push_side_effect(args, **kwargs):
            push_calls.append(args)
            if len(push_calls) == 1:
                raise RuntimeError(
                    "Git command failed: push\nerror: failed to push some refs (non-fast-forward)"
                )
            return ""

        def side_effect(args, **kwargs):
            result = self._make_git_mock(push_side_effect=push_side_effect)(
                args, **kwargs
            )
            if args[0] in ("fetch", "rebase"):
                extra_calls.append(args[0])
            return result

        with patch.object(sut.mirror_git, "run_git", side_effect=side_effect):
            sut.mirror_git.push_changes(
                Path("/tmp/fake"), "develop"
            )  # should not raise

        self.assertEqual(len(push_calls), 2)
        self.assertEqual(extra_calls, ["fetch", "rebase"])

    def test_non_fast_forward_exhausts_retries_and_raises(self):
        def push_side_effect(args, **kwargs):
            raise RuntimeError(
                "Git command failed: push\nerror: failed to push some refs (non-fast-forward)"
            )

        with patch.object(
            sut.mirror_git,
            "run_git",
            side_effect=self._make_git_mock(push_side_effect=push_side_effect),
        ):
            with self.assertRaises(RuntimeError):
                sut.mirror_git.push_changes(
                    Path("/tmp/fake"), "develop", max_attempts=1
                )

    def test_auth_failure_propagates_immediately(self):
        push_calls = []

        def push_side_effect(args, **kwargs):
            push_calls.append(args)
            raise RuntimeError("Git command failed: push\nerror: authentication failed")

        with patch.object(
            sut.mirror_git,
            "run_git",
            side_effect=self._make_git_mock(push_side_effect=push_side_effect),
        ):
            with self.assertRaises(RuntimeError):
                sut.mirror_git.push_changes(Path("/tmp/fake"), "develop")

        self.assertEqual(len(push_calls), 1)  # no retry on auth failure

    def test_post_push_verification_uses_ls_remote(self):
        calls = []

        def side_effect(args, **kwargs):
            calls.append(args[0])
            return self._make_git_mock()(args, **kwargs)

        with patch.object(sut.mirror_git, "run_git", side_effect=side_effect):
            sut.mirror_git.push_changes(Path("/tmp/repo"), "develop")

        self.assertIn("ls-remote", calls)

    def test_verification_fails_if_remote_sha_does_not_match(self):
        wrong_sha = "0" * 40

        def side_effect(args, **kwargs):
            if args[0] == "rev-parse":
                return FAKE_SHA
            if args[0] == "push":
                return ""
            if args[0] == "ls-remote":
                return f"{wrong_sha}\trefs/heads/develop"
            return ""

        with patch.object(sut.mirror_git, "run_git", side_effect=side_effect):
            with self.assertRaises(RuntimeError):
                sut.mirror_git.push_changes(Path("/tmp/repo"), "develop")

    def test_ls_remote_empty_output_raises(self):
        def side_effect(args, **kwargs):
            if args[0] == "rev-parse":
                return FAKE_SHA
            if args[0] == "push":
                return ""
            if args[0] == "ls-remote":
                return ""  # branch not found on remote
            return ""

        with patch.object(sut.mirror_git, "run_git", side_effect=side_effect):
            with self.assertRaises(RuntimeError):
                sut.mirror_git.push_changes(Path("/tmp/repo"), "develop")


# ---------------------------------------------------------------------------
# apply_patch_to_subrepo — dry-run gate
# ---------------------------------------------------------------------------


class ApplyPatchToSubrepoTest(unittest.TestCase):

    def test_dry_run_inspects_provenance_then_skips_mutating_git_operations(self):
        with patch.object(sut.mirror_git, "clone_subrepo") as mock_clone, patch.object(
            sut, "_is_already_synced", return_value=False
        ) as already_synced, patch.object(
            sut, "_apply_patch"
        ) as mock_apply, patch.object(
            sut.mirror_git, "push_changes"
        ) as mock_push:
            sut.apply_patch_to_subrepo(
                entry=make_entry("rocblas"),
                monorepo_url="ROCm/rocm-libraries",
                monorepo_pr=1,
                patch_path=Path("/tmp/test.patch"),
                author_name="Jane Doe",
                author_email="jane@example.com",
                merge_sha="abc1234",
                original_commit_msg="Original source message",
                dry_run=True,
            )
        mock_clone.assert_called_once()
        already_synced.assert_called_once_with(ANY, "ROCm/rocm-libraries", 1, "abc1234")
        mock_apply.assert_not_called()
        mock_push.assert_not_called()

    def test_already_synced_pr_skips_apply_commit_and_push(self):
        with patch.object(sut.mirror_git, "clone_subrepo"), patch.object(
            sut, "_is_already_synced", return_value=True
        ) as already_synced, patch.object(
            sut, "_apply_patch"
        ) as mock_apply, patch.object(
            sut.mirror_git, "commit_changes"
        ) as mock_commit, patch.object(
            sut.mirror_git, "push_changes"
        ) as mock_push:
            sut.apply_patch_to_subrepo(
                entry=make_entry("rocblas"),
                monorepo_url="ROCm/rocm-libraries",
                monorepo_pr=99,
                patch_path=Path("/tmp/test.patch"),
                author_name="Jane Doe",
                author_email="jane@example.com",
                merge_sha="abc1234",
                original_commit_msg="Original source message",
                dry_run=False,
            )

        already_synced.assert_called_once_with(
            ANY, "ROCm/rocm-libraries", 99, "abc1234"
        )
        mock_apply.assert_not_called()
        mock_commit.assert_not_called()
        mock_push.assert_not_called()

    def test_content_without_provenance_records_empty_commit(self):
        with patch.object(sut.mirror_git, "clone_subrepo"), patch.object(
            sut, "_is_already_synced", return_value=False
        ), patch.object(sut.mirror_git, "configure_git_user"), patch.object(
            sut, "_apply_patch"
        ), patch.object(
            sut.mirror_git, "stage_changes"
        ), patch.object(
            sut.mirror_git, "has_staged_changes", return_value=False
        ), patch.object(
            sut.mirror_git, "commit_changes"
        ) as mock_commit, patch.object(
            sut.mirror_git, "set_authenticated_remote"
        ), patch.object(
            sut.mirror_git, "push_changes"
        ):
            sut.apply_patch_to_subrepo(
                entry=make_entry("rocblas"),
                monorepo_url="ROCm/rocm-libraries",
                monorepo_pr=99,
                patch_path=Path("/tmp/test.patch"),
                author_name="Jane Doe",
                author_email="jane@example.com",
                merge_sha="abc1234",
                original_commit_msg="Original source message",
                dry_run=False,
            )

        self.assertTrue(mock_commit.call_args.kwargs["allow_empty"])

    def test_non_dry_run_commits_and_pushes(self):
        """The full pipeline runs commit and push exactly once."""
        with patch.object(sut.mirror_git, "clone_subrepo"), patch.object(
            sut, "_is_already_synced", return_value=False
        ), patch.object(sut.mirror_git, "configure_git_user"), patch.object(
            sut, "_apply_patch"
        ), patch.object(
            sut.mirror_git, "stage_changes"
        ), patch.object(
            sut.mirror_git, "has_staged_changes", return_value=True
        ), patch.object(
            sut.mirror_git, "commit_changes"
        ) as mock_commit, patch.object(
            sut.mirror_git, "set_authenticated_remote"
        ), patch.object(
            sut.mirror_git, "push_changes"
        ) as mock_push:
            sut.apply_patch_to_subrepo(
                entry=make_entry("rocblas"),
                monorepo_url="ROCm/rocm-libraries",
                monorepo_pr=99,
                patch_path=Path("/tmp/test.patch"),
                author_name="Jane Doe",
                author_email="jane@example.com",
                merge_sha="abc1234",
                original_commit_msg="Original source message",
                dry_run=False,
            )
        mock_commit.assert_called_once()
        self.assertFalse(mock_commit.call_args.kwargs["allow_empty"])
        mock_push.assert_called_once()


class SyncPullRequestTest(unittest.TestCase):

    def test_rejects_commit_that_does_not_match_planned_push_sha(self):
        client = MagicMock()
        client.get_squash_merge_commit.return_value = "actual"
        with self.assertRaisesRegex(RuntimeError, "expected expected"):
            sut.sync_pull_request(
                client,
                [make_entry("rocblas")],
                "ROCm/rocm-libraries",
                42,
                ["projects/rocblas"],
                expected_merge_sha="expected",
            )

    def test_resolves_author_once_then_processes_requested_subtrees(self):
        client = MagicMock()
        client.get_squash_merge_commit.return_value = "abc1234"
        config = [make_entry("rocblas"), make_entry("hipcub")]
        with patch.object(
            sut, "_read_source_commit_message", return_value="Original source message"
        ) as source_message, patch.object(
            sut, "resolve_patch_author", return_value=("Author", "author@example.com")
        ) as author, patch.object(
            sut, "generate_patch"
        ), patch.object(
            sut, "apply_patch_to_subrepo"
        ) as apply:
            sut.sync_pull_request(
                client,
                config,
                "ROCm/rocm-libraries",
                42,
                ["projects/rocblas", "projects/hipcub"],
                expected_merge_sha="abc1234",
                dry_run=True,
            )

        source_message.assert_called_once_with("abc1234")
        author.assert_called_once_with(client, "ROCm/rocm-libraries", 42)
        self.assertEqual(apply.call_count, 2)
        for call in apply.call_args_list:
            self.assertEqual(call.args[-2], "Original source message")


if __name__ == "__main__":
    unittest.main()
