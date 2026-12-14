#!/usr/bin/env python3

"""
Sync Patches to Subrepositories
-------------------------------

This script is part of the monorepo synchronization system. It runs after a monorepo pull request
is merged and applies relevant changes to the corresponding sub-repositories using Git patches.

- Uses the merge commit of the monorepo PR to extract subtree changes.
- Generates patch files per changed subtree.
- Skips a mirror that already contains the exact provenance commit.
- Applies each patch strictly, then falls back to a three-way merge for drifted context.
- Records provenance even when the patch content is already present in the mirror.
- Uses the repos-config.json file to map subtrees to sub-repos.
- Assumes this script is run from the root of the monorepo.

Arguments:
    --repo      : Full repository name (e.g., org/repo)
    --pr        : Pull request number
    --subtrees  : A newline-separated list of subtree paths in category/name format (e.g., projects/rocBLAS)
    --config    : OPTIONAL, path to the repos-config.json file
    --dry-run   : If set, will only log actions without making changes.
    --debug     : If set, enables detailed debug logging.

Example Usage:
    python pr_merge_sync_patches.py --repo ROCm/rocm-libraries --pr 123 --subtrees "$(printf 'projects/rocBLAS\nprojects/hipBLASLt\nshared/rocSPARSE')" --dry-run --debug
"""

import argparse
import logging
import os
import re
import subprocess
import tempfile
import time
from typing import Optional, List
from pathlib import Path
from github_cli_client import GitHubCLIClient
from config_loader import load_repo_config
from repo_config_model import RepoEntry

logger = logging.getLogger(__name__)


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Apply subtree patches to sub-repositories."
    )
    parser.add_argument(
        "--repo", required=True, help="Full repository name (e.g., org/repo)"
    )
    parser.add_argument("--pr", required=True, type=int, help="Pull request number")
    parser.add_argument(
        "--subtrees",
        required=True,
        help="Newline-separated list of changed subtrees (category/name)",
    )
    parser.add_argument(
        "--config",
        required=False,
        default=".github/repos-config.json",
        help="Path to the repos-config.json file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="If set, only logs actions without making changes.",
    )
    parser.add_argument(
        "--debug", action="store_true", help="If set, enables detailed debug logging."
    )
    return parser.parse_args(argv)


def get_subtree_info(config: List[RepoEntry], subtrees: List[str]) -> List[RepoEntry]:
    """Return config entries matching the given subtrees in category/name format."""
    requested = set(subtrees)
    matched = [
        entry for entry in config if f"{entry.category}/{entry.name}" in requested
    ]
    missing = requested - {f"{e.category}/{e.name}" for e in matched}
    if missing:
        logger.warning(
            f"Some subtrees not found in config: {', '.join(sorted(missing))}"
        )
    return matched


def _run_git(
    args: List[str], cwd: Optional[Path] = None, *, log_failure: bool = True
) -> str:
    """Run a git command and return stdout."""
    cmd = ["git"] + args
    logger.debug(f"Running git command: {' '.join(cmd)} (cwd={cwd})")
    result = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        message = f"Git command failed: {' '.join(cmd)}\n{result.stderr}"
        if log_failure:
            logger.error(message)
        else:
            logger.debug(message)
        raise RuntimeError(message)
    return result.stdout.strip()


def _clone_subrepo(repo_url: str, branch: str, destination: Path) -> None:
    """Clone a specific branch from the given GitHub repository into the destination path."""
    _run_git(
        [
            "clone",
            "--branch",
            branch,
            "--single-branch",
            f"https://github.com/{repo_url}",
            str(destination),
        ]
    )
    logger.debug(f"Cloned {repo_url} into {destination}")


def _configure_git_user(repo_path: Path) -> None:
    """Configure git user.name and user.email for the given repository directory."""
    _run_git(["config", "user.name", "assistant-librarian[bot]"], cwd=repo_path)
    _run_git(
        ["config", "user.email", "assistant-librarian[bot]@users.noreply.github.com"],
        cwd=repo_path,
    )


def _apply_patch(repo_path: Path, patch_path: Path) -> None:
    """Apply a patch, falling back to a three-way merge for drifted context."""
    try:
        _run_git(["apply", str(patch_path)], cwd=repo_path, log_failure=False)
    except RuntimeError as strict_error:
        error_lines = str(strict_error).splitlines()
        reason = error_lines[1] if len(error_lines) > 1 else error_lines[0]
        logger.warning(
            f"Strict patch application failed ({reason}); retrying with --3way"
        )
        try:
            _run_git(["apply", "--3way", str(patch_path)], cwd=repo_path)
        except RuntimeError as three_way_error:
            raise RuntimeError(
                "Patch application failed in both modes.\n\n"
                f"Strict apply failure:\n{strict_error}\n\n"
                f"Three-way apply failure:\n{three_way_error}"
            ) from three_way_error
    logger.info(f"Applied patch to working tree at {repo_path}")


def _sync_annotation(monorepo_url: str, pr_number: int, merge_sha: str) -> str:
    """Return the first-line provenance annotation for a mirrored commit."""
    return f"[rocm-libraries] {monorepo_url}#{pr_number} (commit {merge_sha[:7]})"


def _is_already_synced(
    repo_path: Path, monorepo_url: str, pr_number: int, merge_sha: str
) -> bool:
    """Return whether the mirror log contains this exact sync commit subject."""
    marker = _sync_annotation(monorepo_url, pr_number, merge_sha)
    subjects = _run_git(
        ["log", "--format=%s", "--fixed-strings", f"--grep={marker}"],
        cwd=repo_path,
    )
    return marker in subjects.splitlines()


def _stage_changes(repo_path: Path) -> None:
    """Stage all changes in the repository, ignore rules included.

    ``-f`` is required. The sub-repo's ignore rules are not the monorepo's, so a
    file that is force-tracked upstream can match an ignore pattern here. A plain
    ``git add .`` skips such a file without an error, and the sync then pushes a
    commit that is missing part of the patch it just applied.
    """
    _run_git(["add", "-f", "."], cwd=repo_path)
    logger.debug(f"Staged all changes in {repo_path}")


def _has_staged_changes(repo_path: Path) -> bool:
    """Return whether patch application changed the mirror's index."""
    return bool(_run_git(["diff", "--cached", "--name-only"], cwd=repo_path))


def _extract_commit_message_from_patch(patch_path: Path) -> str:
    """Extract and clean the original commit message from the patch file,
    removing '[PATCH]' and trailing PR references like (#NN) from the title."""
    with open(patch_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    commit_msg_lines = []
    in_msg = False
    for line in lines:
        if line.startswith("Subject: "):
            subject = line[len("Subject: ") :].strip()
            # Remove leading "[PATCH]" if present
            if subject.startswith("[PATCH]"):
                subject = subject[len("[PATCH]") :].strip()
            # Remove trailing PR refs like (#NN)
            subject = re.sub(r"\s*\(#\d+\)$", "", subject)
            commit_msg_lines.append(subject + "\n")
            in_msg = True
        elif in_msg:
            if line.startswith("---"):
                break
            commit_msg_lines.append(line)
    return "".join(commit_msg_lines).strip()


def _format_commit_message(
    monorepo_url: str, pr_number: int, merge_sha: str, original_msg: str
) -> str:
    """Prepend a sync annotation to the original commit message."""
    annotation = _sync_annotation(monorepo_url, pr_number, merge_sha)
    return f"{annotation}\n\n{original_msg}"


def _commit_changes(
    repo_path: Path,
    message: str,
    author_name: str,
    author_email: str,
    *,
    allow_empty: bool = False,
) -> None:
    """Commit staged changes with the specified author and message."""
    args = ["commit"]
    if allow_empty:
        args.append("--allow-empty")
    args.extend(["--author", f"{author_name} <{author_email}>", "-m", message])
    _run_git(args, cwd=repo_path)
    logger.debug(f"Committed changes with author {author_name} <{author_email}>")


def _set_authenticated_remote(repo_path: Path, repo_url: str) -> None:
    """Set the push URL to use the GitHub App token from GH_TOKEN env."""
    token = os.environ["GH_TOKEN"]
    if not token:
        raise RuntimeError("GH_TOKEN environment variable is not set")
    remote_url = f"https://x-access-token:{token}@github.com/{repo_url}.git"
    _run_git(["remote", "set-url", "origin", remote_url], cwd=repo_path)


def _push_changes(repo_path: Path, branch: str, *, max_attempts: int = 3) -> None:
    """Push the commit to origin/<branch> with retry and post-push verification.

    Retry strategy (up to max_attempts total attempts):
    - Non-fast-forward rejection: fetch + rebase, then retry.
    - Transient / 5xx error: exponential backoff, then retry.
    - Auth / permission error: fail immediately (no retry).

    After a successful push, verifies via ``git ls-remote`` that the remote
    HEAD advanced to the local commit SHA.
    """
    # Capture the local commit SHA before any push attempt.
    local_sha = _run_git(["rev-parse", "HEAD"], cwd=repo_path)

    for attempt in range(max_attempts):
        try:
            _run_git(["push", "origin", branch], cwd=repo_path)
            break  # push accepted by remote — proceed to verification
        except RuntimeError as exc:
            err = str(exc)
            is_last = attempt == max_attempts - 1

            if "non-fast-forward" in err or "fetch first" in err:
                if is_last:
                    raise RuntimeError(
                        f"Push rejected (non-fast-forward) after {attempt + 1} attempt(s)."
                    ) from exc
                logger.warning(
                    f"Push rejected non-fast-forward (attempt {attempt + 1}/{max_attempts}); "
                    f"fetching and rebasing before retry."
                )
                _run_git(["fetch", "origin", branch], cwd=repo_path)
                _run_git(["rebase", f"origin/{branch}"], cwd=repo_path)
                # Re-capture SHA: rebase rewrites the commit, producing a new SHA.
                local_sha = _run_git(["rev-parse", "HEAD"], cwd=repo_path)

            # Indicators of transient GitHub infrastructure errors
            # (matched against git/GitHub CLI stderr output).
            elif any(
                indicator in err
                for indicator in (
                    "HTTP 500",
                    "HTTP 502",
                    "HTTP 503",
                    "HTTP 504",
                    "Internal Server Error",
                    "unavailable",
                )
            ):
                if is_last:
                    raise RuntimeError(
                        f"Push failed with transient error after {attempt + 1} attempt(s): {err}"
                    ) from exc
                delay = 2 ** (attempt + 1)  # 2, 4, 8 … seconds
                logger.warning(
                    f"Push failed with transient error (attempt {attempt + 1}/{max_attempts}); "
                    f"retrying in {delay}s."
                )
                time.sleep(delay)

            else:
                # Auth failure, permission denied, etc. — fail immediately, no retry.
                raise

    # Verify the remote branch actually advanced to our commit.
    ls_output = _run_git(["ls-remote", "origin", f"refs/heads/{branch}"], cwd=repo_path)
    parts = ls_output.split()
    if not parts:
        raise RuntimeError(
            f"Post-push verification failed: ls-remote returned no output for "
            f"refs/heads/{branch}. The branch may not exist on the remote."
        )
    remote_sha = parts[0]
    if remote_sha != local_sha:
        raise RuntimeError(
            f"Post-push verification failed: remote {branch} is at {remote_sha!r} "
            f"but expected {local_sha!r}."
        )
    logger.info(f"Pushed and verified {local_sha[:7]} → origin/{branch}")


def generate_patch(prefix: str, merge_sha: str, patch_path: Path) -> None:
    """Generate a patch file for a given subtree prefix from a merge commit."""
    args = [
        "format-patch",
        "-1",
        merge_sha,
        f"--relative={prefix}",
        "--output",
        str(patch_path),
    ]
    _run_git(args)
    logger.debug(f"Generated patch for prefix '{prefix}' at {patch_path}")


def resolve_patch_author(
    client: GitHubCLIClient, repo: str, pr: int
) -> tuple[str, str]:
    """Determine the appropriate author for the patch
    Returns: (author_name, author_email)"""
    pr_data = client.get_pr_by_number(repo, pr)
    body = pr_data.get("body", "") or ""
    match = re.search(r"Originally authored by @([A-Za-z0-9_-]+)", body)
    if match:
        username = match.group(1)
        logger.debug(f"Found originally authored username in PR body: @{username}")
    else:
        username = pr_data["user"]["login"]
        logger.debug(f"No explicit original author, using PR author: @{username}")
    name, email = client.get_user(username)
    return name or username, email


def apply_patch_to_subrepo(
    entry: RepoEntry,
    monorepo_url: str,
    monorepo_pr: int,
    patch_path: Path,
    author_name: str,
    author_email: str,
    merge_sha: str,
    dry_run: bool = False,
) -> None:
    """Synchronize one patch into its mirror with provenance and attribution.

    Return early when the exact provenance commit already exists. Otherwise apply
    strictly, fall back to a three-way merge for drifted context, and push the
    attributed commit. If the content is already present without provenance,
    record an empty provenance commit so later reruns can identify it exactly.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        subrepo_path = Path(tmpdir) / entry.name
        _clone_subrepo(entry.url, entry.branch, subrepo_path)
        if _is_already_synced(subrepo_path, monorepo_url, monorepo_pr, merge_sha):
            logger.info(
                f"Skipping {entry.url}: monorepo PR #{monorepo_pr} is already synced"
            )
            return
        if dry_run:
            logger.info(
                f"[Dry-run] Would apply patch to {entry.url} as {author_name} <{author_email}>"
            )
            return
        _configure_git_user(subrepo_path)
        _apply_patch(subrepo_path, patch_path)
        _stage_changes(subrepo_path)
        has_changes = _has_staged_changes(subrepo_path)
        if not has_changes:
            logger.info(
                f"Patch content for {entry.url} is already present; "
                "recording provenance with an empty commit"
            )
        original_commit_msg = _extract_commit_message_from_patch(patch_path)
        commit_msg = _format_commit_message(
            monorepo_url, monorepo_pr, merge_sha, original_commit_msg
        )
        _commit_changes(
            subrepo_path,
            commit_msg,
            author_name,
            author_email,
            allow_empty=not has_changes,
        )
        _set_authenticated_remote(subrepo_path, entry.url)
        _push_changes(subrepo_path, entry.branch)
        logger.info(
            f"Patch applied, committed, and pushed to {entry.url} as {author_name} <{author_email}>"
        )


def sync_pull_request(
    client: GitHubCLIClient,
    config: List[RepoEntry],
    repo: str,
    pr_number: int,
    subtrees: List[str],
    *,
    expected_merge_sha: Optional[str] = None,
    dry_run: bool = False,
) -> None:
    """Synchronize one merged pull request to its requested subrepositories."""
    relevant_subtrees = get_subtree_info(config, subtrees)
    merge_sha = client.get_squash_merge_commit(repo, pr_number)
    if not merge_sha:
        raise RuntimeError(f"PR #{pr_number} has no merged commit SHA")
    if expected_merge_sha and merge_sha != expected_merge_sha:
        raise RuntimeError(
            f"PR #{pr_number} resolved to {merge_sha}, expected {expected_merge_sha}"
        )
    logger.debug(f"Merge commit for PR #{pr_number} in {repo}: {merge_sha}")
    author_name, author_email = resolve_patch_author(client, repo, pr_number)
    for entry in relevant_subtrees:
        prefix = f"{entry.category}/{entry.name}"
        logger.debug(f"Processing subtree {prefix}")
        with tempfile.TemporaryDirectory() as tmpdir:
            patch_file = Path(tmpdir) / f"{entry.name}.patch"
            generate_patch(prefix, merge_sha, patch_file)
            apply_patch_to_subrepo(
                entry,
                repo,
                pr_number,
                patch_file,
                author_name,
                author_email,
                merge_sha,
                dry_run,
            )


def main(argv: Optional[List[str]] = None) -> None:
    """Main function to apply patches to sub-repositories."""
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    client = GitHubCLIClient()
    config = load_repo_config(args.config)
    subtrees = [line.strip() for line in args.subtrees.splitlines() if line.strip()]
    sync_pull_request(
        client,
        config,
        args.repo,
        args.pr,
        subtrees,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
