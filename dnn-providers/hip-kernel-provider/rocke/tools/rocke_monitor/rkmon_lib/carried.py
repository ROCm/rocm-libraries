# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Content that lands with a PR and that is another open PR's work too: the checks' section 'Stacked and carried
content' (tools/carried.py) lists the files of the commits a PR carries as in its scope, so the review reads them as
the PR's own and never leaves them to the other PR's review: whichever of the two lands first lands them.

- Carried (`carried`): the PR's own commits (base..head) that another open PR's own commits (its base..its head) hold
  too: the PR carries that PR's work, or both carry a third branch's. An open PR whose head descends from this PR's
  head is built on it and is not counted: this PR's commits are its own there.
- Stacked (`stacked`): the commits a base branch holds that the target branch (develop) does not (target..base). A PR
  whose base branch is another open PR's head branch lands into that PR, whose own content they are: the section names
  that PR and counts them, and leaves them to its review.
Files are each commit's against its parent, a merge commit's none (what it brings from its other parent is that
branch's own content). Git reads of the clone only, never a fetch: an open PR whose head the clone lacks, or whose
range it cannot read, is left out and counted.
"""

from __future__ import annotations

from . import gitops


def commits(repo: str, base: str, head: str) -> list[str]:
    """The commits HEAD has that BASE does not (git rev-list BASE..HEAD), newest first."""
    return gitops.git(repo, "rev-list", f"{base}..{head}", lazy=False).split()


def files_of(repo: str, shas: list[str]) -> list[str]:
    """The files the commits SHAS change, each against its parent (a merge commit: none), sorted."""
    if not shas:
        return []
    out = gitops.git(
        repo,
        "show",
        "--no-renames",
        "--diff-merges=off",
        "--format=",
        "--name-only",
        *shas,
        lazy=False,
    )
    return sorted({ln for ln in out.splitlines() if ln.strip()})


def stacked(repo: str, target: str, base: str) -> list[str]:
    """The commits the base branch BASE holds that the target branch TARGET does not, newest first."""
    return commits(repo, target, base)


def carried(
    repo: str, base: str, head: str, others: list[tuple[int, str, str]]
) -> tuple[dict[int, list[str]], int]:
    """({other open PR: the commits of HEAD's own (BASE..HEAD) that its own commits hold too, newest first}, how many
    of OTHERS were not read). OTHERS: (number, its head, its base) of each other open PR.
    """
    mine = commits(repo, base, head)
    found: dict[int, list[str]] = {}
    unread = 0
    if not mine:
        return found, unread
    for n, other_head, other_base in others:
        if not gitops.has_commit(repo, other_head):
            unread += 1
            continue
        if other_head != head and gitops.is_ancestor(
            repo, head, other_head, lazy=False
        ):
            continue  # built on this PR: these commits are its own there
        try:
            theirs = set(commits(repo, other_base, other_head))
        except gitops.GitError:
            unread += 1
            continue
        common = [c for c in mine if c in theirs]
        if common:
            found[n] = common
    return found, unread
