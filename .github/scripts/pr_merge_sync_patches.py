#!/usr/bin/env python3

"""
Sync Patches to Subrepositories
-------------------------------

This script is part of the monorepo synchronization system. It runs after a monorepo pull request
is merged and applies relevant changes to the corresponding sub-repositories using Git patches.

- Uses the merge commit of the monorepo PR to extract subtree changes.
- Generates patch files per changed subtree.
- Reads the public mirror commit message directly from the source commit object.
- Skips a mirror that already contains the exact provenance commit.
- Applies each patch strictly, then falls back to a three-way merge for drifted context.
- Records provenance even when the patch content is already present in the mirror.
- Uses the repos-config.json file to map subtrees to sub-repos.
- Assumes this script is run from the root of the monorepo.

Arguments:
    --repo      : Full repository name (e.g., org/repo)
    --pr        : Pull request number
    --subtrees  : A newline-separated list of subtree paths in category/name format (e.g., projects/rocblas)
    --config    : OPTIONAL, path to the repos-config.json file
    --dry-run   : If set, will only log actions without making changes.
    --debug     : If set, enables detailed debug logging.

Example Usage:
    python pr_merge_sync_patches.py --repo ROCm/rocm-libraries --pr 123 --subtrees "$(printf 'projects/rocblas\nprojects/hipblaslt\nprojects/rocsparse')" --dry-run --debug
"""

import argparse
import logging
import re
import tempfile
from pathlib import Path
from typing import List, Optional

import mirror_git
from config_loader import load_repo_config
from github_cli_client import GitHubCLIClient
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
    """Return configured entries, rejecting every unknown requested subtree."""
    requested = set(subtrees)
    matched = [
        entry for entry in config if f"{entry.category}/{entry.name}" in requested
    ]
    missing = requested - {f"{e.category}/{e.name}" for e in matched}
    if missing:
        raise RuntimeError(
            f"Requested subtrees are not configured: {', '.join(sorted(missing))}"
        )
    return matched


def _apply_patch(repo_path: Path, patch_path: Path) -> None:
    """Apply a patch, falling back to a three-way merge for drifted context."""
    try:
        mirror_git.run_git(["apply", str(patch_path)], cwd=repo_path, log_failure=False)
    except RuntimeError as strict_error:
        error_lines = str(strict_error).splitlines()
        reason = error_lines[1] if len(error_lines) > 1 else error_lines[0]
        logger.warning(
            f"Strict patch application failed ({reason}); retrying with --3way"
        )
        try:
            mirror_git.run_git(["apply", "--3way", str(patch_path)], cwd=repo_path)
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
    subjects = mirror_git.run_git(
        ["log", "--format=%s", "--fixed-strings", f"--grep={marker}"],
        cwd=repo_path,
    )
    return marker in subjects.splitlines()


def _read_source_commit_message(
    merge_sha: str, source_repo_path: Optional[Path] = None
) -> str:
    """Read the source commit message and remove its destination-ambiguous PR suffix."""
    message = mirror_git.run_git(
        ["log", "-1", "--format=%B", merge_sha], cwd=source_repo_path
    )
    subject, separator, body = message.partition("\n")
    subject = re.sub(r"\s*\(#\d+\)$", "", subject)
    return subject + (separator + body if separator else "")


def _format_commit_message(
    monorepo_url: str, pr_number: int, merge_sha: str, original_msg: str
) -> str:
    """Prepend a sync annotation to the original commit message."""
    annotation = _sync_annotation(monorepo_url, pr_number, merge_sha)
    return f"{annotation}\n\n{original_msg}"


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
    mirror_git.run_git(args)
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
    original_commit_msg: str,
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
        mirror_git.clone_subrepo(entry.url, entry.branch, subrepo_path)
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
        mirror_git.configure_git_user(subrepo_path)
        _apply_patch(subrepo_path, patch_path)
        mirror_git.stage_changes(subrepo_path)
        has_changes = mirror_git.has_staged_changes(subrepo_path)
        if not has_changes:
            logger.info(
                f"Patch content for {entry.url} is already present; "
                "recording provenance with an empty commit"
            )
        commit_msg = _format_commit_message(
            monorepo_url, monorepo_pr, merge_sha, original_commit_msg
        )
        mirror_git.commit_changes(
            subrepo_path,
            commit_msg,
            author_name,
            author_email,
            allow_empty=not has_changes,
        )
        mirror_git.set_authenticated_remote(subrepo_path, entry.url)
        mirror_git.push_changes(subrepo_path, entry.branch)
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
    original_commit_msg = _read_source_commit_message(merge_sha)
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
                original_commit_msg,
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
