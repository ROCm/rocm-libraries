#!/usr/bin/env python3
"""Durable, destination-local state for verified monorepo mirrors."""

import json
import re
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from github_cli_client import GitHubCLIClient
from repo_config_model import RepoEntry

STATE_BRANCH = "rocm-libraries-mirror-state"
STATE_PATH = ".rocm-libraries/mirror-state.json"
_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class MirrorStateReadError(RuntimeError):
    """State content is present but cannot be trusted."""

    def __init__(self, message: str, blob_sha: str) -> None:
        super().__init__(message)
        self.blob_sha = blob_sha


class MirrorState(BaseModel):
    """Last content-verified source position plus the latest attempted observation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_repository: str
    destination_repository: str
    subtree: str
    destination_branch: str
    verified_source_cursor: Optional[str] = None
    verified_mirror_head: Optional[str] = None
    verified_tree: Optional[str] = None
    mirror_head: Optional[str] = None
    expected_tree: Optional[str] = None
    observed_tree: Optional[str] = None
    status: Literal["healthy", "blocked"]
    pending_count: int = 0
    last_error_class: Optional[str] = None
    last_error: Optional[str] = None
    last_attempt_at: str
    last_verified_at: Optional[str] = None
    state_blob_sha: Optional[str] = Field(default=None, exclude=True, repr=False)


def subtree_name(entry: RepoEntry) -> str:
    return f"{entry.category}/{entry.name}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_state(state: MirrorState, entry: RepoEntry, source_repo: str) -> None:
    """Reject corrupt or cross-wired state before it can move a cursor."""
    expected_identity = (source_repo, entry.url, subtree_name(entry), entry.branch)
    actual_identity = (
        state.source_repository,
        state.destination_repository,
        state.subtree,
        state.destination_branch,
    )
    if actual_identity != expected_identity:
        raise RuntimeError(
            f"Mirror state identity {actual_identity!r} does not match {expected_identity!r}"
        )
    for field in (
        "verified_source_cursor",
        "verified_mirror_head",
        "verified_tree",
        "mirror_head",
        "expected_tree",
        "observed_tree",
    ):
        value = getattr(state, field)
        if value is not None and not _SHA_PATTERN.fullmatch(value):
            raise RuntimeError(f"Mirror state {field} is not a full lowercase SHA")
    if state.pending_count < 0:
        raise RuntimeError("Mirror state pending_count cannot be negative")
    if state.verified_source_cursor and not all(
        (state.verified_mirror_head, state.verified_tree, state.last_verified_at)
    ):
        raise RuntimeError("Verified mirror baseline evidence is incomplete")
    if state.status == "healthy":
        if not all(
            (
                state.verified_source_cursor,
                state.verified_mirror_head,
                state.verified_tree,
                state.mirror_head,
                state.expected_tree,
                state.observed_tree,
                state.last_verified_at,
            )
        ):
            raise RuntimeError("Healthy mirror state is incomplete")
        if not (
            state.verified_tree == state.expected_tree == state.observed_tree
            and state.verified_mirror_head == state.mirror_head
        ):
            raise RuntimeError("Healthy mirror state records unequal trees or heads")
        if state.last_error_class or state.last_error or state.pending_count:
            raise RuntimeError("Healthy mirror state contains blocked-work fields")


def state_json(state: MirrorState) -> str:
    payload = state.model_dump() if hasattr(state, "model_dump") else state.dict()
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


class MirrorStateStore:
    """Read and update a destination's state on a dedicated branch."""

    def __init__(self, client: GitHubCLIClient, source_repo: str) -> None:
        self.client = client
        self.source_repo = source_repo

    def read(self, entry: RepoEntry) -> Optional[MirrorState]:
        stored = self.client.get_repository_file(entry.url, STATE_PATH, STATE_BRANCH)
        if stored is None:
            return None
        content, blob_sha = stored
        try:
            state = MirrorState(**json.loads(content))
            validate_state(state, entry, self.source_repo)
        except (json.JSONDecodeError, TypeError, ValueError, RuntimeError) as error:
            raise MirrorStateReadError(
                f"Invalid mirror state in {entry.url}", blob_sha
            ) from error
        state.state_blob_sha = blob_sha
        return state

    def write(self, entry: RepoEntry, state: MirrorState) -> str:
        validate_state(state, entry, self.source_repo)
        content = state_json(state)
        message = (
            f"mirror state: {state.status} at "
            f"{(state.verified_source_cursor or 'unverified')[:12]}"
        )
        state_head = self.client.get_repository_ref(
            entry.url, STATE_BRANCH, allow_missing=True
        )
        if state_head is None:
            if state.state_blob_sha is not None:
                raise RuntimeError(
                    f"State branch {entry.url}@{STATE_BRANCH} disappeared after read"
                )
            blob_sha = self.client.create_git_blob(entry.url, content)
            tree_sha = self.client.create_git_tree(entry.url, STATE_PATH, blob_sha)
            commit_sha = self.client.create_git_commit(entry.url, message, tree_sha)
            self.client.create_repository_ref(entry.url, STATE_BRANCH, commit_sha)
            return commit_sha

        if state.state_blob_sha is None:
            raise RuntimeError(
                f"Updating {entry.url}@{STATE_BRANCH} requires the blob SHA observed at read"
            )
        return self.client.put_repository_file(
            entry.url,
            STATE_PATH,
            STATE_BRANCH,
            content,
            message,
            blob_sha=state.state_blob_sha,
        )


def healthy_state(
    source_repo: str,
    entry: RepoEntry,
    source_cursor: str,
    mirror_head: str,
    tree_sha: str,
    *,
    now: Optional[str] = None,
) -> MirrorState:
    timestamp = now or utc_now()
    return MirrorState(
        source_repository=source_repo,
        destination_repository=entry.url,
        subtree=subtree_name(entry),
        destination_branch=entry.branch,
        verified_source_cursor=source_cursor,
        verified_mirror_head=mirror_head,
        verified_tree=tree_sha,
        mirror_head=mirror_head,
        expected_tree=tree_sha,
        observed_tree=tree_sha,
        status="healthy",
        last_attempt_at=timestamp,
        last_verified_at=timestamp,
    )


def safe_error_summary(error_class: str) -> str:
    """Return a public, single-line summary that cannot contain credentials."""
    return {
        "authentication": "Authentication or permission failure",
        "missing_predecessor": "Required predecessor content is absent",
        "patch_conflict": "Patch application failed",
        "push_race": "Destination branch changed during publication",
        "tree_mismatch": "Expected and observed trees differ",
        "unclassified": "Mirror synchronization failed; inspect the workflow log",
    }.get(error_class, "Mirror synchronization failed; inspect the workflow log")


def blocked_state(
    source_repo: str,
    entry: RepoEntry,
    previous: Optional[MirrorState],
    *,
    mirror_head: Optional[str],
    expected_tree: Optional[str],
    observed_tree: Optional[str],
    error_class: str,
    pending_count: int,
    now: Optional[str] = None,
) -> MirrorState:
    return MirrorState(
        source_repository=source_repo,
        destination_repository=entry.url,
        subtree=subtree_name(entry),
        destination_branch=entry.branch,
        verified_source_cursor=(previous.verified_source_cursor if previous else None),
        verified_mirror_head=(previous.verified_mirror_head if previous else None),
        verified_tree=(previous.verified_tree if previous else None),
        mirror_head=mirror_head,
        expected_tree=expected_tree,
        observed_tree=observed_tree,
        status="blocked",
        pending_count=pending_count,
        last_error_class=error_class,
        last_error=safe_error_summary(error_class),
        last_attempt_at=now or utc_now(),
        last_verified_at=previous.last_verified_at if previous else None,
        state_blob_sha=previous.state_blob_sha if previous else None,
    )
