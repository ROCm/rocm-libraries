#!/usr/bin/env python3
"""Synchronize source commits since the latest successful mirror checkpoint."""

import argparse
import logging
import os
import subprocess
from dataclasses import dataclass
from typing import List, Optional

from config_loader import load_repo_config
from github_cli_client import GitHubCLIClient
from pr_detect_changed_subtrees import find_matched_subtrees, get_valid_prefixes
from pr_merge_sync_patches import sync_pull_request
from repo_config_model import RepoEntry

logger = logging.getLogger(__name__)
_ZERO_SHA = "0" * 40
_CHECKPOINT_SEARCH_LIMIT = 100


@dataclass(frozen=True)
class PushSyncItem:
    commit_sha: str
    pr_number: int
    subtrees: tuple[str, ...]


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synchronize all merged pull requests in a pushed commit range."
    )
    parser.add_argument("--repo", required=True, help="Full repository name")
    parser.add_argument("--before", required=True, help="Range or event before SHA")
    parser.add_argument("--after", required=True, help="Range or event after SHA")
    parser.add_argument(
        "--config", default=".github/repos-config.json", help="Repository config path"
    )
    parser.add_argument(
        "--resume-workflow",
        help="Workflow file whose successful runs define mirror checkpoints",
    )
    parser.add_argument(
        "--branch", help="Branch used to query checkpoint workflow runs"
    )
    parser.add_argument(
        "--checkpoint-search-limit",
        type=int,
        default=_CHECKPOINT_SEARCH_LIMIT,
        help="Maximum first-parent commits to check for a successful run",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.resume_workflow) != bool(args.branch):
        parser.error("--resume-workflow and --branch must be provided together")
    if args.checkpoint_search_limit < 1:
        parser.error("--checkpoint-search-limit must be positive")
    return args


def _run_git(args: List[str]) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Git command failed: git {' '.join(args)}\n{result.stderr}")
    return result.stdout.strip()


def find_latest_mirror_checkpoint_source_sha(
    client: GitHubCLIClient,
    repo: str,
    workflow: str,
    branch: str,
    event_before_sha: str,
    *,
    search_limit: int = _CHECKPOINT_SEARCH_LIMIT,
) -> str:
    """Find the nearest successful checkpoint on local first-parent history."""
    output = _run_git(
        [
            "rev-list",
            "--first-parent",
            f"--max-count={search_limit}",
            event_before_sha,
        ]
    )
    candidates = output.splitlines() if output else []
    for candidate in candidates:
        if client.has_successful_workflow_run(repo, workflow, branch, candidate):
            logger.info(f"Resuming after mirror checkpoint {candidate[:7]}")
            return candidate
    oldest = candidates[-1][:7] if candidates else "none"
    raise RuntimeError(
        f"No successful {workflow} checkpoint found in {len(candidates)} "
        f"first-parent commits through {oldest}; refusing to use the push "
        "event's incomplete range"
    )


def list_push_commits(before_sha: str, after_sha: str) -> List[str]:
    """Return pushed first-parent commits in source order."""
    if before_sha == _ZERO_SHA:
        raise RuntimeError(
            "New-branch push ranges are not valid for the develop mirror"
        )

    _run_git(["merge-base", "--is-ancestor", before_sha, after_sha])
    output = _run_git(
        ["rev-list", "--reverse", "--first-parent", f"{before_sha}..{after_sha}"]
    )
    commits = output.splitlines() if output else []
    if not commits or commits[-1] != after_sha:
        raise RuntimeError(
            f"Push range {before_sha}..{after_sha} did not resolve to the after SHA"
        )
    return commits


def resolve_pull_request(client: GitHubCLIClient, repo: str, commit_sha: str) -> int:
    """Resolve one pushed merge commit to exactly one merged pull request."""
    pull_requests = client.get_pull_requests_for_commit(repo, commit_sha)
    matches = [
        pr
        for pr in pull_requests
        if pr.get("merged_at") and pr.get("merge_commit_sha") == commit_sha
    ]
    if len(matches) != 1:
        numbers = [str(pr.get("number")) for pr in matches]
        detail = ", ".join(numbers) if numbers else "none"
        raise RuntimeError(
            f"Commit {commit_sha} maps to {len(matches)} exact merged PRs ({detail}); "
            "refusing to skip or guess"
        )
    return int(matches[0]["number"])


def build_push_plan(
    client: GitHubCLIClient,
    config: List[RepoEntry],
    repo: str,
    before_sha: str,
    after_sha: str,
) -> List[PushSyncItem]:
    """Classify every pushed commit and return ordered auto-push work."""
    valid_prefixes = get_valid_prefixes(config, require_auto_push=True)
    plan = []
    for commit_sha in list_push_commits(before_sha, after_sha):
        pr_number = resolve_pull_request(client, repo, commit_sha)
        changed_files = client.get_changed_files(repo, pr_number)
        if not changed_files:
            raise RuntimeError(
                f"PR #{pr_number} for commit {commit_sha} returned no changed files"
            )
        subtrees = tuple(find_matched_subtrees(changed_files, valid_prefixes))
        if not subtrees:
            logger.info(
                f"PR #{pr_number} ({commit_sha[:7]}) changes no auto-push subtree"
            )
            continue
        plan.append(PushSyncItem(commit_sha, pr_number, subtrees))
    return plan


def sync_push_range(
    client: GitHubCLIClient,
    config: List[RepoEntry],
    repo: str,
    before_sha: str,
    after_sha: str,
    *,
    dry_run: bool = False,
) -> None:
    """Synchronize an entire pushed range in source order."""
    plan = build_push_plan(client, config, repo, before_sha, after_sha)
    if not plan:
        logger.info("Push range changes no configured auto-push subtree")
        return

    for item in plan:
        logger.info(
            f"Synchronizing PR #{item.pr_number} ({item.commit_sha[:7]}) to "
            f"{', '.join(item.subtrees)}"
        )
        sync_pull_request(
            client,
            config,
            repo,
            item.pr_number,
            list(item.subtrees),
            expected_merge_sha=item.commit_sha,
            dry_run=dry_run,
        )


def sync_from_mirror_checkpoint(
    mirror_client: GitHubCLIClient,
    actions_client: GitHubCLIClient,
    config: List[RepoEntry],
    repo: str,
    workflow: str,
    branch: str,
    event_before_source_sha: str,
    event_after_source_sha: str,
    *,
    search_limit: int = _CHECKPOINT_SEARCH_LIMIT,
    dry_run: bool = False,
) -> None:
    """Recover replaced push events from the latest mirror checkpoint."""
    _run_git(
        [
            "merge-base",
            "--is-ancestor",
            event_before_source_sha,
            event_after_source_sha,
        ]
    )
    checkpoint_source_sha = find_latest_mirror_checkpoint_source_sha(
        actions_client,
        repo,
        workflow,
        branch,
        event_before_source_sha,
        search_limit=search_limit,
    )
    if checkpoint_source_sha != event_before_source_sha:
        logger.info(
            f"Expanding event range {event_before_source_sha[:7]}.."
            f"{event_after_source_sha[:7]} to {checkpoint_source_sha[:7]}.."
            f"{event_after_source_sha[:7]}"
        )
    sync_push_range(
        mirror_client,
        config,
        repo,
        checkpoint_source_sha,
        event_after_source_sha,
        dry_run=dry_run,
    )


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    mirror_client = GitHubCLIClient()
    config = load_repo_config(args.config)
    if args.resume_workflow:
        actions_token = os.getenv("ACTIONS_TOKEN")
        if not actions_token:
            raise RuntimeError(
                "ACTIONS_TOKEN is required when --resume-workflow is set"
            )
        sync_from_mirror_checkpoint(
            mirror_client,
            GitHubCLIClient(token=actions_token),
            config,
            args.repo,
            args.resume_workflow,
            args.branch,
            args.before,
            args.after,
            search_limit=args.checkpoint_search_limit,
            dry_run=args.dry_run,
        )
        return
    sync_push_range(
        mirror_client,
        config,
        args.repo,
        args.before,
        args.after,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
