#!/usr/bin/env python3
"""Bootstrap, reconcile, or explicitly repair verified mirror destinations."""

import argparse
import logging
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import List, Optional

import mirror_git
from config_loader import load_repo_config
from github_cli_client import GitHubCLIClient
from mirror_state import (
    MirrorState,
    MirrorStateReadError,
    MirrorStateStore,
    subtree_name,
)
from pr_merge_sync_push_range import sync_push_range
from repo_config_model import RepoEntry
from verified_mirror import (
    observe_mirror,
    record_blocked_failure,
    validate_persisted_state,
    verify_and_advance,
)

logger = logging.getLogger(__name__)


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconcile one durable, content-verified mirror destination."
    )
    parser.add_argument("--repo", required=True, help="Source repository")
    parser.add_argument("--subtree", required=True, help="Configured subtree")
    parser.add_argument("--source-tip", required=True, help="Source commit to verify")
    parser.add_argument(
        "--bootstrap-start",
        help="Legacy exclusive cursor used only to initialize absent state",
    )
    parser.add_argument(
        "--config", default=".github/repos-config.json", help="Repository config path"
    )
    parser.add_argument(
        "--repair-tree",
        action="store_true",
        help="Explicitly replace destination content from the authoritative subtree",
    )
    parser.add_argument(
        "--repair-reason",
        help="Operator-supplied reason recorded in an authoritative repair commit",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if args.repair_tree and not args.repair_reason:
        parser.error("--repair-tree requires --repair-reason")
    if args.repair_reason and not args.repair_tree:
        parser.error("--repair-reason requires --repair-tree")
    return args


def get_verified_entry(config: List[RepoEntry], subtree: str) -> RepoEntry:
    matches = [entry for entry in config if subtree_name(entry) == subtree]
    if len(matches) != 1:
        raise RuntimeError(f"{subtree} is not exactly one configured destination")
    entry = matches[0]
    if not entry.auto_subtree_push or not entry.verify_tree_parity:
        raise RuntimeError(f"{subtree} is not enabled for verified reconciliation")
    return entry


def replace_worktree_from_source(
    destination: Path, source_tip: str, subtree: str
) -> None:
    """Replace destination files with one trusted source subtree archive."""
    mirror_git.run_git(["rm", "-r", "-f", "--ignore-unmatch", "."], cwd=destination)
    mirror_git.run_git(["clean", "-f", "-d", "-x"], cwd=destination)
    with tempfile.TemporaryFile() as archive_errors:
        archive = subprocess.Popen(
            ["git", "archive", f"{source_tip}:{subtree}"],
            stdout=subprocess.PIPE,
            stderr=archive_errors,
        )
        if archive.stdout is None:
            archive.kill()
            raise RuntimeError("Failed to open git archive output")
        try:
            with tarfile.open(fileobj=archive.stdout, mode="r|*") as contents:
                contents.extractall(destination, filter="data")
        except tarfile.TarError as error:
            archive.wait()
            archive_errors.seek(0)
            detail = archive_errors.read().decode(errors="replace").strip()
            raise RuntimeError(
                f"Failed to archive {source_tip}:{subtree}: {detail}"
            ) from error
        finally:
            archive.stdout.close()
        returncode = archive.wait()
        if returncode != 0:
            archive_errors.seek(0)
            detail = archive_errors.read().decode(errors="replace").strip()
            raise RuntimeError(f"Failed to archive {source_tip}:{subtree}: {detail}")
    mirror_git.stage_changes(destination)


def repair_destination_tree(
    entry: RepoEntry,
    source_tip: str,
    subtree: str,
    expected_tree: str,
    *,
    repair_reason: str,
    dry_run: bool,
) -> None:
    """Create one explicit authoritative repair commit; never called automatically."""
    with tempfile.TemporaryDirectory() as tmpdir:
        destination = Path(tmpdir) / entry.name
        mirror_git.clone_subrepo(entry.url, entry.branch, destination)
        prior_head = mirror_git.run_git(["rev-parse", "HEAD"], cwd=destination)
        if dry_run:
            logger.info(
                "[Dry-run] Would repair %s from %s:%s (tree %s, prior %s)",
                entry.url,
                source_tip,
                subtree,
                expected_tree,
                prior_head,
            )
            return
        mirror_git.configure_git_user(destination)
        replace_worktree_from_source(destination, source_tip, subtree)
        if not mirror_git.has_staged_changes(destination):
            raise RuntimeError(
                f"Authoritative repair for {entry.url} produced no content change"
            )
        message = (
            f"[rocm-libraries repair] {subtree} at {source_tip[:12]}\n\n"
            f"Source commit: {source_tip}\n"
            f"Expected tree: {expected_tree}\n"
            f"Prior mirror HEAD: {prior_head}\n"
            f"Reason: {repair_reason}"
        )
        mirror_git.commit_changes(
            destination,
            message,
            mirror_git.BOT_NAME,
            mirror_git.BOT_EMAIL,
        )
        mirror_git.set_authenticated_remote(destination, entry.url)
        mirror_git.push_changes(destination, entry.branch)


def record_blocked_or_raise(
    client: GitHubCLIClient,
    store: MirrorStateStore,
    source_repo: str,
    entry: RepoEntry,
    source_tip: str,
    previous: Optional[MirrorState],
    error: BaseException,
    *,
    dry_run: bool,
) -> None:
    """Persist a blocked transition without masking its primary failure."""
    try:
        record_blocked_failure(
            client,
            store,
            source_repo,
            entry,
            source_tip,
            previous,
            error,
            pending_count=1,
            dry_run=dry_run,
        )
    except Exception as state_error:
        raise RuntimeError(
            f"Mirror reconciliation failed ({error}); additionally failed to "
            f"persist blocked state ({state_error})"
        ) from error


def reconcile_verified_destination(
    client: GitHubCLIClient,
    config: List[RepoEntry],
    source_repo: str,
    subtree: str,
    source_tip: str,
    *,
    repair_tree: bool = False,
    repair_reason: Optional[str] = None,
    bootstrap_start: Optional[str] = None,
    dry_run: bool = False,
) -> None:
    """Bootstrap exact state, replay from its cursor, or explicitly repair content."""
    entry = get_verified_entry(config, subtree)
    store = MirrorStateStore(client, source_repo)
    previous = None
    repair_blob_sha = None
    try:
        previous = store.read(entry)
    except MirrorStateReadError as error:
        if not repair_tree:
            raise
        logger.warning("Ignoring unreadable prior state for explicit repair: %s", error)
        repair_blob_sha = error.blob_sha

    if repair_tree:
        if not repair_reason:
            raise RuntimeError("Explicit repair requires an operator-supplied reason")
        observation = observe_mirror(client, entry, source_tip)
        if observation.exact:
            logger.info("%s is already exact; no repair commit is needed", entry.url)
        else:
            repair_destination_tree(
                entry,
                source_tip,
                subtree,
                observation.expected_tree,
                repair_reason=repair_reason,
                dry_run=dry_run,
            )
            if dry_run:
                return
        verify_and_advance(
            client,
            store,
            source_repo,
            entry,
            source_tip,
            previous=previous,
            expected_blob_sha=repair_blob_sha,
            observation=observation if observation.exact else None,
            dry_run=dry_run,
        )
        return

    if previous is not None and previous.verified_source_cursor is None:
        raise RuntimeError(
            f"{subtree} is blocked without a verified cursor; explicit repair is required"
        )
    if previous is not None:
        validate_persisted_state(client, entry, previous, source_tip)
    observation = observe_mirror(client, entry, source_tip)

    if previous is None:
        if not observation.exact and bootstrap_start and bootstrap_start != source_tip:
            sync_push_range(
                client,
                config,
                source_repo,
                bootstrap_start,
                source_tip,
                subtree=subtree,
                dry_run=dry_run,
                state_store=store,
            )
            return
        if not observation.exact:
            error = RuntimeError(
                f"Tree mismatch: expected {observation.expected_tree}, "
                f"observed {observation.observed_tree}"
            )
            record_blocked_or_raise(
                client,
                store,
                source_repo,
                entry,
                source_tip,
                None,
                error,
                dry_run=dry_run,
            )
            raise RuntimeError(
                f"{subtree} has no verified baseline; explicit repair is required"
            ) from error
        try:
            verify_and_advance(
                client,
                store,
                source_repo,
                entry,
                source_tip,
                previous=None,
                observation=observation,
                dry_run=dry_run,
            )
        except Exception as error:
            raise RuntimeError(
                f"{subtree} parity is exact, but initial state publication failed"
            ) from error
        return

    cursor = previous.verified_source_cursor
    if cursor == source_tip:
        if observation.exact:
            if previous.status == "healthy":
                logger.info(
                    "%s is already verified at %s; reconciliation is a no-op",
                    entry.url,
                    source_tip[:12],
                )
                return
            verify_and_advance(
                client,
                store,
                source_repo,
                entry,
                source_tip,
                previous=previous,
                observation=observation,
                dry_run=dry_run,
            )
            return
        error = RuntimeError(
            f"Tree mismatch: expected {observation.expected_tree}, "
            f"observed {observation.observed_tree}"
        )
        record_blocked_or_raise(
            client,
            store,
            source_repo,
            entry,
            source_tip,
            previous,
            error,
            dry_run=dry_run,
        )
        raise error

    sync_push_range(
        client,
        config,
        source_repo,
        cursor,
        source_tip,
        subtree=subtree,
        dry_run=dry_run,
        state_store=store,
        allow_blocked_state=True,
    )


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    reconcile_verified_destination(
        GitHubCLIClient(),
        load_repo_config(args.config),
        args.repo,
        args.subtree,
        args.source_tip,
        repair_tree=args.repair_tree,
        repair_reason=args.repair_reason,
        bootstrap_start=args.bootstrap_start,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
