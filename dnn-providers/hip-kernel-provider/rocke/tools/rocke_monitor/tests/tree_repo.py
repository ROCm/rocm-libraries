# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Small made-up git repositories for the tests of the checks that read a PR's trees (rkmon_lib/tree_checks.py and
its checks, rkmon_lib/carried.py, rkmon_lib/ci_scope.py): git as a test identity, files written and committed, and
`Repo`, a base branch with a PR branch made from it and a base branch that moved on after the fork; `reads`, the
reads of file texts a check makes from git.
"""

import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import tree_checks  # noqa: E402

K = "prov/kit"  # the watched folder of the made-up repositories


def g(repo, *args) -> str:
    """git ARGS in REPO as a test identity; its output, stripped."""
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def write(repo, files: dict) -> None:
    """Each path of FILES written with its text under REPO; a path whose text is None is deleted."""
    for path, text in files.items():
        p = pathlib.Path(repo, path)
        if text is None:
            p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def commit(repo, files: dict, message: str) -> str:
    """FILES written (write) and committed with MESSAGE; the commit's hash."""
    write(repo, files)
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", message)
    return g(repo, "rev-parse", "HEAD")


class Repo:
    """A repository whose base branch `develop` has the commits BASE, then BASE_LATER after the PR branch `pr` forked;
    the PR's commit is PR. `merged`: the tree of the PR merged into the base branch's tip (None when the merge fails).
    """

    def __init__(self, d, base: dict, pr: dict, base_later: dict | None = None):
        self.path = d
        g(d, "init", "-q", "-b", "develop")
        commit(d, base, "base")
        g(d, "checkout", "-q", "-b", "pr")
        self.head = commit(d, pr, "pr")
        g(d, "checkout", "-q", "develop")
        if base_later:
            commit(d, base_later, "later")
        merge = subprocess.run(
            ["git", "-C", str(d), "merge-tree", "--write-tree", "develop", "pr"],
            capture_output=True,
            text=True,
        )
        self.merged = merge.stdout.split()[0] if merge.returncode == 0 else None

    def trees(self, merged: bool = True, meta: str | None = None) -> tree_checks.Trees:
        return tree_checks.Trees(
            self.path, self.head, "develop", K, self.merged if merged else None, meta
        )


def reads(trees: tree_checks.Trees) -> list[tuple[str, list[str]]]:
    """A list that records, from now on, each read of TREES' texts that goes to git (the paths not read before): (rev,
    paths)."""
    out: list[tuple[str, list[str]]] = []
    texts = trees.texts

    def counted(rev: str, paths: list[str]) -> dict:
        want = [p for p in dict.fromkeys(paths) if (rev, p) not in trees._texts]
        if want:
            out.append((rev, want))
        return texts(rev, paths)

    trees.texts = counted
    return out
