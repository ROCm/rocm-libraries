#!/usr/bin/env python3
"""Synchronize source commits through independent destination queues."""

import argparse
import json
import logging
import os
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional

from config_loader import load_repo_config
from github_cli_client import GitHubCLIClient
from mirror_state import MirrorStateStore, subtree_name
from pr_detect_changed_subtrees import find_matched_subtrees, get_valid_prefixes
from pr_merge_sync_patches import sync_pull_request
from repo_config_model import RepoEntry
from verified_mirror import (
    record_blocked_failure,
    validate_persisted_state,
    verify_and_advance,
)

logger = logging.getLogger(__name__)
_ZERO_SHA = "0" * 40
_CHECKPOINT_SEARCH_LIMIT = 1000
_PLAN_ARTIFACT_NAME = "mirror-plan"
_PLAN_ARTIFACT_MEMBER = "mirror-plan.json"
_MIRROR_JOB_PREFIX = "mirror / "


@dataclass(frozen=True)
class PushSyncItem:
    commit_sha: str
    pr_number: int
    subtrees: tuple[str, ...]


@dataclass(frozen=True)
class DestinationQueue:
    subtree: str
    start_exclusive_sha: str
    after_sha: str
    mode: str = "sync"
    message: str = ""
    repository: str = ""


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synchronize merged pull requests through destination queues."
    )
    parser.add_argument("--repo", required=True, help="Full repository name")
    parser.add_argument("--before", required=True, help="Exclusive range start SHA")
    parser.add_argument("--after", required=True, help="Inclusive range end SHA")
    parser.add_argument(
        "--config", default=".github/repos-config.json", help="Repository config path"
    )
    parser.add_argument(
        "--resume-workflow",
        help="Workflow file whose runs contain per-destination checkpoints",
    )
    parser.add_argument(
        "--branch", help="Branch used to query checkpoint workflow runs"
    )
    parser.add_argument(
        "--plan-matrix",
        action="store_true",
        help="Emit independent destination queues as a GitHub Actions matrix",
    )
    parser.add_argument(
        "--subtree", help="Synchronize only this configured destination subtree"
    )
    parser.add_argument(
        "--checkpoint-search-limit",
        type=int,
        default=_CHECKPOINT_SEARCH_LIMIT,
        help="Maximum first-parent commits to inspect for checkpoints",
    )
    parser.add_argument(
        "--matrix-file", help="Optional path that persists the planner matrix JSON"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.resume_workflow) != bool(args.branch):
        parser.error("--resume-workflow and --branch must be provided together")
    if args.plan_matrix and not args.resume_workflow:
        parser.error("--plan-matrix requires --resume-workflow and --branch")
    if not args.plan_matrix and args.resume_workflow:
        parser.error("--resume-workflow and --branch are only valid with --plan-matrix")
    if args.plan_matrix and args.subtree:
        parser.error("--plan-matrix and --subtree are mutually exclusive")
    if args.checkpoint_search_limit < 1:
        parser.error("--checkpoint-search-limit must be positive")
    return args


def _run_git(args: List[str]) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Git command failed: git {' '.join(args)}\n{result.stderr}")
    return result.stdout.strip()


def _run_git_bytes(args: List[str]) -> bytes:
    result = subprocess.run(["git", *args], capture_output=True, check=False)
    if result.returncode != 0:
        stderr = os.fsdecode(result.stderr)
        raise RuntimeError(f"Git command failed: git {' '.join(args)}\n{stderr}")
    return result.stdout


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


def list_commit_changed_files(commit_sha: str) -> List[str]:
    """Return unquoted paths changed from a commit's first parent."""
    output = _run_git_bytes(
        ["diff", "--name-only", "-z", f"{commit_sha}^1", commit_sha]
    )
    return [os.fsdecode(path) for path in output.split(b"\0") if path]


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
            "only one-commit squash merges are supported, so refusing to skip or guess"
        )
    return int(matches[0]["number"])


def build_push_plan(
    client: GitHubCLIClient,
    config: List[RepoEntry],
    repo: str,
    before_sha: str,
    after_sha: str,
    *,
    subtree: Optional[str] = None,
) -> List[PushSyncItem]:
    """Classify source commits and return ordered work for one destination."""
    valid_prefixes = get_valid_prefixes(config, require_auto_push=True)
    if subtree and subtree not in valid_prefixes:
        raise RuntimeError(f"{subtree} is not a configured auto-push subtree")

    plan = []
    for commit_sha in list_push_commits(before_sha, after_sha):
        if subtree:
            matched = find_matched_subtrees(
                list_commit_changed_files(commit_sha), valid_prefixes
            )
            if subtree not in matched:
                continue
            subtrees = (subtree,)
        else:
            subtrees = ()

        pr_number = resolve_pull_request(client, repo, commit_sha)
        if not subtree:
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
    subtree: Optional[str] = None,
    dry_run: bool = False,
    state_store: Optional[MirrorStateStore] = None,
    allow_blocked_state: bool = False,
) -> None:
    """Synchronize one ordered range and transactionally verify opted-in state."""
    selected_entry = next(
        (entry for entry in config if subtree_name(entry) == subtree), None
    )
    verified_entry = (
        selected_entry
        if selected_entry is not None and selected_entry.verify_tree_parity
        else None
    )
    if verified_entry and state_store is None:
        raise RuntimeError(f"{subtree} requires a durable mirror state store")
    previous_state = state_store.read(verified_entry) if verified_entry else None
    if (
        previous_state is not None
        and previous_state.status == "blocked"
        and not allow_blocked_state
    ):
        raise RuntimeError(
            f"{subtree} is blocked and may only replay through reconciliation"
        )
    plan: List[PushSyncItem] = []
    completed_items = 0
    try:
        plan = build_push_plan(
            client, config, repo, before_sha, after_sha, subtree=subtree
        )
        if not plan:
            logger.info("Push range changes no selected auto-push subtree")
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
            completed_items += 1
        if verified_entry:
            verify_and_advance(
                client,
                state_store,
                repo,
                verified_entry,
                after_sha,
                previous=previous_state,
                dry_run=dry_run,
            )
    except Exception as error:
        if verified_entry:
            try:
                record_blocked_failure(
                    client,
                    state_store,
                    repo,
                    verified_entry,
                    after_sha,
                    previous_state,
                    error,
                    pending_count=len(plan) - completed_items,
                    dry_run=dry_run,
                )
            except Exception as state_error:
                raise RuntimeError(
                    f"Mirror synchronization failed ({error}); additionally failed "
                    f"to persist blocked state ({state_error})"
                ) from error
        raise


def _parse_mirror_job_name(name: str) -> str | None:
    """Decode the destination identity from a matrix job display name."""
    if not name.startswith(_MIRROR_JOB_PREFIX):
        return None
    subtree = name.removeprefix(_MIRROR_JOB_PREFIX)
    return subtree or None


def _parse_plan_manifest(
    payload: dict, subtrees: List[str]
) -> Dict[str, DestinationQueue]:
    """Validate a persisted planner matrix and index it by destination."""
    include = payload.get("include")
    if not isinstance(include, list):
        raise RuntimeError("Mirror plan artifact has no 'include' list")
    valid_subtrees = set(subtrees)
    queues: Dict[str, DestinationQueue] = {}
    for item in include:
        if not isinstance(item, dict):
            raise RuntimeError("Mirror plan artifact contains a non-object queue")
        subtree = item.get("subtree")
        start_sha = item.get("start")
        after_sha = item.get("after")
        mode = item.get("mode", "sync")
        if (
            not isinstance(subtree, str)
            or not isinstance(start_sha, str)
            or not isinstance(after_sha, str)
            or len(start_sha) != 40
            or len(after_sha) != 40
            or mode not in {"sync", "bootstrap", "blocked", "state_error"}
            or subtree in queues
        ):
            raise RuntimeError("Mirror plan artifact contains an invalid queue")
        if subtree not in valid_subtrees:
            continue
        queues[subtree] = DestinationQueue(subtree, start_sha, after_sha, mode=mode)
    return queues


def find_destination_queue_starts(
    client: GitHubCLIClient,
    repo: str,
    workflow: str,
    branch: str,
    source_tip: str,
    subtrees: List[str],
    *,
    search_limit: int = _CHECKPOINT_SEARCH_LIMIT,
) -> Dict[str, str]:
    """Recover queue starts from the nearest complete planner snapshot."""
    output = _run_git(
        [
            "rev-list",
            "--first-parent",
            f"--max-count={search_limit}",
            source_tip,
        ]
    )
    candidates = output.splitlines() if output else []
    rank = {sha: index for index, sha in enumerate(candidates)}
    runs = client.get_workflow_runs(repo, workflow, branch, max_results=search_limit)
    runs = sorted(
        (run for run in runs if run.get("head_sha") in rank),
        key=lambda run: rank[run["head_sha"]],
    )
    starts: Dict[str, str] | None = None
    unresolved_failures: set[str] = set()

    for run in runs:
        head_sha = run["head_sha"]
        run_id = int(run["id"])
        jobs = client.get_workflow_run_jobs(repo, run_id)
        has_complete_plan = any(
            job.get("name") == "Plan destination queues"
            and job.get("conclusion") == "success"
            for job in jobs
        )
        has_legacy_success = any(
            job.get("name") == "patch" and job.get("conclusion") == "success"
            for job in jobs
        )

        if starts is None:
            if has_complete_plan:
                try:
                    manifest = client.get_workflow_run_artifact_json(
                        repo, run_id, _PLAN_ARTIFACT_NAME, _PLAN_ARTIFACT_MEMBER
                    )
                    expected = _parse_plan_manifest(manifest, subtrees)
                except RuntimeError as error:
                    logger.warning(
                        f"Ignoring incomplete mirror plan run {run_id}: {error}"
                    )
                    continue
                starts = {subtree: head_sha for subtree in subtrees}
                jobs_by_subtree: Dict[str, List[dict]] = {}
                for job in jobs:
                    subtree = _parse_mirror_job_name(job.get("name", ""))
                    if subtree:
                        jobs_by_subtree.setdefault(subtree, []).append(job)
                for subtree, queue in expected.items():
                    matching_jobs = jobs_by_subtree.get(subtree, [])
                    if queue.mode in {"blocked", "state_error"}:
                        starts[subtree] = queue.start_exclusive_sha
                        unresolved_failures.add(subtree)
                        continue
                    if (
                        len(matching_jobs) == 1
                        and matching_jobs[0].get("conclusion") == "success"
                    ):
                        starts[subtree] = queue.after_sha
                    else:
                        starts[subtree] = queue.start_exclusive_sha
                        unresolved_failures.add(subtree)
                if not unresolved_failures:
                    return starts
            elif has_legacy_success:
                return {subtree: head_sha for subtree in subtrees}
            continue

        if has_complete_plan:
            try:
                manifest = client.get_workflow_run_artifact_json(
                    repo, run_id, _PLAN_ARTIFACT_NAME, _PLAN_ARTIFACT_MEMBER
                )
                expected = _parse_plan_manifest(manifest, subtrees)
            except RuntimeError:
                expected = {}
            jobs_by_subtree: Dict[str, List[dict]] = {}
            for job in jobs:
                subtree = _parse_mirror_job_name(job.get("name", ""))
                if subtree:
                    jobs_by_subtree.setdefault(subtree, []).append(job)
            for subtree in list(unresolved_failures):
                queue = expected.get(subtree)
                matching_jobs = jobs_by_subtree.get(subtree, [])
                if (
                    not queue
                    or queue.mode in {"blocked", "state_error"}
                    or len(matching_jobs) != 1
                    or matching_jobs[0].get("conclusion") != "success"
                ):
                    continue
                current_start = starts[subtree]
                if queue.after_sha in rank and (
                    current_start not in rank
                    or rank[queue.after_sha] < rank[current_start]
                ):
                    starts[subtree] = queue.after_sha
                unresolved_failures.remove(subtree)
        if has_legacy_success:
            unresolved_failures.clear()
        if not unresolved_failures:
            return starts

    if starts is not None:
        return starts

    oldest = candidates[-1][:7] if candidates else "none"
    raise RuntimeError(
        f"No complete mirror-plan checkpoint found in {len(candidates)} "
        f"first-parent commits through {oldest}; refusing to skip pending work"
    )


def build_destination_matrix(
    client: GitHubCLIClient,
    config: List[RepoEntry],
    repo: str,
    workflow: str,
    branch: str,
    source_tip: str,
    *,
    search_limit: int = _CHECKPOINT_SEARCH_LIMIT,
    state_store: Optional[MirrorStateStore] = None,
) -> List[DestinationQueue]:
    """Build queues, preferring durable state for opted-in destinations."""
    entries = {
        subtree_name(entry): entry for entry in config if entry.auto_subtree_push
    }
    subtrees = sorted(entries)
    starts: Dict[str, str] = {}
    outcomes: Dict[str, tuple[str, str]] = {}
    legacy_subtrees = []
    for subtree in subtrees:
        entry = entries[subtree]
        if not entry.verify_tree_parity:
            legacy_subtrees.append(subtree)
            continue
        if state_store is None:
            raise RuntimeError(f"{subtree} requires a durable mirror state store")
        try:
            state = state_store.read(entry)
        except RuntimeError as error:
            logger.error(f"{subtree}: durable state could not be read: {error}")
            outcomes[subtree] = (
                "state_error",
                "Durable state is unavailable; inspect the planner log",
            )
            legacy_subtrees.append(subtree)
            continue
        if state is None:
            logger.warning(
                f"{subtree} has no verified state; scheduling exact bootstrap"
            )
            outcomes[subtree] = ("bootstrap", "Initialize verified state")
            legacy_subtrees.append(subtree)
        elif state.status == "blocked":
            if state.verified_source_cursor is not None:
                starts[subtree] = state.verified_source_cursor
            else:
                legacy_subtrees.append(subtree)
            message = (
                f"Blocked at {(state.verified_source_cursor or 'unverified')[:12]}: "
                f"{state.last_error_class}: {state.last_error}"
            )
            logger.warning(f"{subtree}: {message}")
            outcomes[subtree] = ("blocked", message)
        else:
            if state.verified_source_cursor is None:
                raise RuntimeError(f"Healthy {subtree} state has no verified cursor")
            try:
                validate_persisted_state(state_store.client, entry, state, source_tip)
            except RuntimeError as error:
                starts[subtree] = state.verified_source_cursor
                logger.error(f"{subtree}: durable state validation failed: {error}")
                outcomes[subtree] = (
                    "state_error",
                    "Durable state evidence is invalid; inspect the planner log",
                )
                continue
            starts[subtree] = state.verified_source_cursor

    if legacy_subtrees:
        starts.update(
            find_destination_queue_starts(
                client,
                repo,
                workflow,
                branch,
                source_tip,
                legacy_subtrees,
                search_limit=search_limit,
            )
        )

    changed_files: Dict[str, List[str]] = {}
    matrix = []
    valid_prefixes = set(subtrees)
    for subtree in subtrees:
        target_repository = entries[subtree].url.split("/", 1)[1]
        outcome = outcomes.get(subtree)
        if outcome and outcome[0] in {"blocked", "state_error"}:
            matrix.append(
                DestinationQueue(
                    subtree,
                    starts[subtree],
                    source_tip,
                    outcome[0],
                    outcome[1],
                    target_repository,
                )
            )
            continue
        start_sha = starts[subtree]
        if outcome and outcome[0] == "bootstrap":
            matrix.append(
                DestinationQueue(
                    subtree,
                    start_sha,
                    source_tip,
                    "bootstrap",
                    outcome[1],
                    target_repository,
                )
            )
            continue
        if start_sha == source_tip:
            continue
        commits = list_push_commits(start_sha, source_tip)
        for commit_sha in commits:
            if commit_sha not in changed_files:
                changed_files[commit_sha] = list_commit_changed_files(commit_sha)
            if subtree in find_matched_subtrees(
                changed_files[commit_sha], valid_prefixes
            ):
                matrix.append(
                    DestinationQueue(
                        subtree,
                        start_sha,
                        source_tip,
                        repository=target_repository,
                    )
                )
                break
    return matrix


def output_destination_matrix(
    matrix: List[DestinationQueue], dry_run: bool, matrix_file: Optional[str] = None
) -> None:
    """Emit and optionally persist the independent destination matrix."""
    value = json.dumps(
        {
            "include": [
                {
                    "subtree": item.subtree,
                    "start": item.start_exclusive_sha,
                    "after": item.after_sha,
                    "mode": item.mode,
                    "message": item.message,
                    "repository": item.repository,
                }
                for item in matrix
            ]
        },
        separators=(",", ":"),
    )
    if matrix_file:
        with open(matrix_file, "w", encoding="utf-8") as output_file:
            print(value, file=output_file)
    if dry_run:
        logger.info(f"[Dry-run] Would output matrix={value}")
        return
    output_path = os.getenv("GITHUB_OUTPUT")
    if not output_path:
        raise RuntimeError("GITHUB_OUTPUT is required to emit the mirror matrix")
    with open(output_path, "a", encoding="utf-8") as output_file:
        print(f"matrix={value}", file=output_file)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    config = load_repo_config(args.config)
    if args.plan_matrix:
        actions_token = os.getenv("ACTIONS_TOKEN")
        if not actions_token:
            raise RuntimeError("ACTIONS_TOKEN is required with --plan-matrix")
        actions_client = GitHubCLIClient(token=actions_token)
        state_store = (
            MirrorStateStore(GitHubCLIClient(), args.repo)
            if any(entry.verify_tree_parity for entry in config)
            else None
        )
        matrix = build_destination_matrix(
            actions_client,
            config,
            args.repo,
            args.resume_workflow,
            args.branch,
            args.after,
            search_limit=args.checkpoint_search_limit,
            state_store=state_store,
        )
        output_destination_matrix(matrix, args.dry_run, args.matrix_file)
        return

    client = GitHubCLIClient()
    state_store = (
        MirrorStateStore(client, args.repo)
        if args.subtree
        and any(
            entry.verify_tree_parity and subtree_name(entry) == args.subtree
            for entry in config
        )
        else None
    )
    sync_push_range(
        client,
        config,
        args.repo,
        args.before,
        args.after,
        subtree=args.subtree,
        dry_run=args.dry_run,
        state_store=state_store,
    )


if __name__ == "__main__":
    main()
