#!/usr/bin/env python3
"""Shared Git operations for mirror publication and authoritative repair."""

import logging
import os
import subprocess
import time
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

BOT_NAME = "assistant-librarian[bot]"
BOT_EMAIL = "assistant-librarian[bot]@users.noreply.github.com"


def run_git(
    args: List[str], cwd: Optional[Path] = None, *, log_failure: bool = True
) -> str:
    """Run a Git command and return stripped stdout."""
    command = ["git", *args]
    logger.debug("Running git command: %s (cwd=%s)", " ".join(command), cwd)
    result = subprocess.run(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        message = f"Git command failed: {' '.join(command)}\n{result.stderr}"
        if log_failure:
            logger.error(message)
        else:
            logger.debug(message)
        raise RuntimeError(message)
    return result.stdout.strip()


def clone_subrepo(repo_url: str, branch: str, destination: Path) -> None:
    """Clone one destination branch."""
    run_git(
        [
            "clone",
            "--branch",
            branch,
            "--single-branch",
            f"https://github.com/{repo_url}",
            str(destination),
        ]
    )
    logger.debug("Cloned %s into %s", repo_url, destination)


def configure_git_user(repo_path: Path) -> None:
    """Configure the mirror bot identity."""
    run_git(["config", "user.name", BOT_NAME], cwd=repo_path)
    run_git(["config", "user.email", BOT_EMAIL], cwd=repo_path)


def stage_changes(repo_path: Path) -> None:
    """Stage all changes, including files hidden by destination ignore rules.

    The destination ignore rules can hide files that are force-tracked in the
    monorepo. A plain ``git add .`` would silently omit those files.
    """
    run_git(["add", "-f", "."], cwd=repo_path)
    logger.debug("Staged all changes in %s", repo_path)


def has_staged_changes(repo_path: Path) -> bool:
    """Return whether the destination index differs from HEAD."""
    return bool(run_git(["diff", "--cached", "--name-only"], cwd=repo_path))


def commit_changes(
    repo_path: Path,
    message: str,
    author_name: str,
    author_email: str,
    *,
    allow_empty: bool = False,
) -> None:
    """Commit staged changes with an explicit public author."""
    args = ["commit"]
    if allow_empty:
        args.append("--allow-empty")
    args.extend(["--author", f"{author_name} <{author_email}>", "-m", message])
    run_git(args, cwd=repo_path)
    logger.debug("Committed changes with author %s <%s>", author_name, author_email)


def set_authenticated_remote(repo_path: Path, repo_url: str) -> None:
    """Set the push URL from the GitHub App token in GH_TOKEN."""
    token = os.getenv("GH_TOKEN")
    if not token:
        raise RuntimeError("GH_TOKEN environment variable is not set")
    remote_url = f"https://x-access-token:{token}@github.com/{repo_url}.git"
    run_git(["remote", "set-url", "origin", remote_url], cwd=repo_path)


def push_changes(repo_path: Path, branch: str, *, max_attempts: int = 3) -> None:
    """Push with bounded retry and verify the exact remote branch SHA."""
    local_sha = run_git(["rev-parse", "HEAD"], cwd=repo_path)
    for attempt in range(max_attempts):
        try:
            run_git(["push", "origin", branch], cwd=repo_path)
            break
        except RuntimeError as error:
            message = str(error)
            is_last = attempt == max_attempts - 1
            if "non-fast-forward" in message or "fetch first" in message:
                if is_last:
                    raise RuntimeError(
                        f"Push rejected (non-fast-forward) after {attempt + 1} attempt(s)."
                    ) from error
                logger.warning(
                    "Push rejected non-fast-forward (attempt %s/%s); fetching and rebasing",
                    attempt + 1,
                    max_attempts,
                )
                run_git(["fetch", "origin", branch], cwd=repo_path)
                run_git(["rebase", f"origin/{branch}"], cwd=repo_path)
                local_sha = run_git(["rev-parse", "HEAD"], cwd=repo_path)
            elif any(
                indicator in message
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
                        f"Push failed with transient error after {attempt + 1} attempt(s): "
                        f"{message}"
                    ) from error
                delay = 2 ** (attempt + 1)
                logger.warning(
                    "Push failed transiently (attempt %s/%s); retrying in %ss",
                    attempt + 1,
                    max_attempts,
                    delay,
                )
                time.sleep(delay)
            else:
                raise

    output = run_git(["ls-remote", "origin", f"refs/heads/{branch}"], cwd=repo_path)
    parts = output.split()
    if not parts:
        raise RuntimeError(
            f"Post-push verification found no refs/heads/{branch} on the remote"
        )
    remote_sha = parts[0]
    if remote_sha != local_sha:
        raise RuntimeError(
            f"Post-push verification found {remote_sha!r}, expected {local_sha!r}"
        )
    logger.info("Pushed and verified %s → origin/%s", local_sha[:7], branch)
