#!/usr/bin/env python3
"""Tree-parity verification and durable cursor transitions."""

import logging
import subprocess
from dataclasses import dataclass
from typing import Optional

from github_cli_client import GitHubCLIClient
from mirror_state import (
    MirrorState,
    MirrorStateStore,
    blocked_state,
    healthy_state,
    subtree_name,
)
from repo_config_model import RepoEntry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MirrorObservation:
    source_cursor: str
    mirror_head: str
    expected_tree: str
    observed_tree: str

    @property
    def exact(self) -> bool:
        return self.expected_tree == self.observed_tree


def source_subtree_tree(source_cursor: str, subtree: str) -> str:
    result = subprocess.run(
        ["git", "rev-parse", f"{source_cursor}:{subtree}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to resolve {source_cursor}:{subtree}: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def validate_persisted_state(
    client: GitHubCLIClient,
    entry: RepoEntry,
    state: MirrorState,
    source_tip: str,
) -> None:
    """Prove stored tree identities and source ancestry before trusting a cursor."""
    cursor = state.verified_source_cursor
    mirror_head = state.verified_mirror_head
    verified_tree = state.verified_tree
    if not all((cursor, mirror_head, verified_tree)):
        raise RuntimeError("Verified state is missing cursor or tree identities")

    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", cursor, source_tip],
        capture_output=True,
        text=True,
        check=False,
    )
    if ancestry.returncode == 1:
        raise RuntimeError(f"Stored cursor {cursor} is not an ancestor of {source_tip}")
    if ancestry.returncode != 0:
        raise RuntimeError(
            f"Failed to validate stored cursor ancestry: {ancestry.stderr.strip()}"
        )

    actual_source_tree = source_subtree_tree(cursor, subtree_name(entry))
    if actual_source_tree != verified_tree:
        raise RuntimeError(
            f"Stored source tree {verified_tree} does not match {actual_source_tree}"
        )
    actual_mirror_tree = client.get_commit_tree_sha(entry.url, mirror_head)
    if actual_mirror_tree != verified_tree:
        raise RuntimeError(
            f"Stored mirror tree {verified_tree} does not match {actual_mirror_tree}"
        )


def observe_mirror(
    client: GitHubCLIClient,
    entry: RepoEntry,
    source_cursor: str,
) -> MirrorObservation:
    """Read authoritative and destination tree identities after refetching state."""
    subtree = subtree_name(entry)
    expected_tree = source_subtree_tree(source_cursor, subtree)
    mirror_head = client.get_repository_ref(entry.url, entry.branch)
    if mirror_head is None:
        raise RuntimeError(f"Destination {entry.url} has no {entry.branch} branch")
    observed_tree = client.get_commit_tree_sha(entry.url, mirror_head)
    return MirrorObservation(
        source_cursor=source_cursor,
        mirror_head=mirror_head,
        expected_tree=expected_tree,
        observed_tree=observed_tree,
    )


def verify_and_advance(
    client: GitHubCLIClient,
    store: MirrorStateStore,
    source_repo: str,
    entry: RepoEntry,
    source_cursor: str,
    *,
    previous: Optional[MirrorState],
    expected_blob_sha: Optional[str] = None,
    observation: Optional[MirrorObservation] = None,
    dry_run: bool = False,
) -> MirrorState:
    """Advance verified state only after exact destination tree equality."""
    observed = observation or observe_mirror(client, entry, source_cursor)
    if not observed.exact:
        raise RuntimeError(
            f"Tree mismatch: expected {observed.expected_tree} at {source_cursor}, "
            f"observed {observed.observed_tree} at {observed.mirror_head}"
        )

    state = healthy_state(
        source_repo,
        entry,
        source_cursor,
        observed.mirror_head,
        observed.expected_tree,
    )
    state.state_blob_sha = (
        expected_blob_sha
        if expected_blob_sha is not None
        else previous.state_blob_sha if previous else None
    )
    if not dry_run:
        store.write(entry, state)
    logger.info(
        "Verified %s at source %s: tree %s",
        entry.url,
        source_cursor[:12],
        observed.expected_tree,
    )
    return state


def classify_failure(error: BaseException) -> str:
    text = str(error).lower()
    if "tree mismatch:" in text:
        return "tree_mismatch"
    if (
        "does not exist in index" in text
        or "repository lacks the necessary blob" in text
    ):
        return "missing_predecessor"
    if "non-fast-forward" in text or "fetch first" in text:
        return "push_race"
    if "authentication" in text or "permission" in text or "http 401" in text:
        return "authentication"
    if "patch application failed" in text:
        return "patch_conflict"
    return "unclassified"


def record_blocked_failure(
    client: GitHubCLIClient,
    store: MirrorStateStore,
    source_repo: str,
    entry: RepoEntry,
    source_cursor: str,
    previous: Optional[MirrorState],
    error: BaseException,
    *,
    pending_count: int,
    dry_run: bool = False,
) -> MirrorState:
    """Retain the previous cursor while publishing structured failure state."""
    mirror_head: Optional[str] = None
    expected_tree: Optional[str]
    observed_tree: Optional[str]
    try:
        mirror_head = client.get_repository_ref(
            entry.url, entry.branch, allow_missing=True
        )
        expected_tree = source_subtree_tree(source_cursor, subtree_name(entry))
        observed_tree = (
            client.get_commit_tree_sha(entry.url, mirror_head) if mirror_head else None
        )
    except Exception as observation_error:
        logger.warning("Could not capture blocked mirror trees: %s", observation_error)
        expected_tree = None
        observed_tree = None
    state = blocked_state(
        source_repo,
        entry,
        previous,
        mirror_head=mirror_head,
        expected_tree=expected_tree,
        observed_tree=observed_tree,
        error_class=classify_failure(error),
        pending_count=max(1, pending_count),
    )
    if not dry_run:
        store.write(entry, state)
    return state
