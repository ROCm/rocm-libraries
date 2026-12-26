# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The trees hooks and jobs read, made from the monitor's clone as it is: nothing here fetches.

- MERGE_ENV: the merge commit's fixed identity and date, so the same base and head give the same commit every time.
- `unpack(repo, rev, dest)`: the files of REV (a commit or a tree) in DEST, a folder PR code reads (prcode.tree).
- `merge_commit(repo, base, head) -> sha`: the commit that merges HEAD into BASE (BASE its first parent), written as an
  object of the clone with no ref; ValueError when they don't merge cleanly.
- `shallow(repo, dest, commits, checkout)`: DEST (a folder PR code reads) made a shallow git repository holding exactly
  COMMITS and their files, with CHECKOUT's files checked out on the branch `testruns`; every other commit in COMMITS
  keeps a ref under refs/testruns/.
"""

from __future__ import annotations

import os
import subprocess
import tarfile

from .. import gitops, prcode
from ..clashes import NO_LAZY, TEMP_ENV

MERGE_ENV = TEMP_ENV
BRANCH = "testruns"


def unpack(repo: str, rev: str, dest: str) -> None:
    """The files of REV in DEST."""
    why = prcode.tree(dest)
    if why:
        raise ValueError(why)
    p = subprocess.Popen(
        ["git", "-C", repo, "archive", "--format=tar", rev],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, **NO_LAZY},
    )
    try:
        with tarfile.open(fileobj=p.stdout, mode="r|") as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, filter="data")
            else:  # Python before 3.12 has no extraction filters; git archive writes no links out of the tree
                tar.extractall(dest)
    finally:
        p.stdout.close()
        why = p.stderr.read().decode(errors="replace").strip().splitlines()[-1:] or [""]
        p.stderr.close()
        if p.wait() != 0:
            raise ValueError(f"git archive {rev} failed: {why[0][:160]}")


def _git(repo: str, *args: str, input_bytes: bytes | None = None, env=None) -> bytes:
    p = subprocess.run(
        ["git", "-C", repo, *args],
        input=input_bytes,
        capture_output=True,
        env={**os.environ, **NO_LAZY, **(env or {})},
        timeout=600,
    )
    if p.returncode:
        why = p.stderr.decode(errors="replace").strip().splitlines()[-1:] or [""]
        raise ValueError(f"git {args[0]} failed: {why[0][:160]}")
    return p.stdout


def merge_commit(repo: str, base: str, head: str) -> str:
    """The merge of HEAD into BASE, as a commit with no ref."""
    tree, conflicts = gitops.merge_tree(repo, base, head)
    if not tree or conflicts:
        raise ValueError(f"{head[:8]} does not merge cleanly with {base[:8]}")
    out = _git(
        repo,
        "commit-tree",
        tree,
        "-p",
        base,
        "-p",
        head,
        "-m",
        "test runs: the merge",
        env=MERGE_ENV,
    )
    return out.decode().strip()


def shallow(repo: str, dest: str, commits: list, checkout: str) -> None:
    """DEST made a shallow repository of exactly COMMITS, CHECKOUT checked out."""
    why = prcode.tree(dest)
    if why:
        raise ValueError(why)
    objects = _git(repo, "rev-list", "--objects", "--no-walk", *commits)
    pack = _git(repo, "pack-objects", "--stdout", "-q", input_bytes=objects)
    _git(dest, "init", "-q")
    _git(dest, "index-pack", "--stdin", input_bytes=pack)
    with open(os.path.join(dest, ".git", "shallow"), "w", encoding="utf-8") as f:
        f.write("".join(f"{c}\n" for c in sorted(set(commits))))
    _git(dest, "update-ref", f"refs/heads/{BRANCH}", checkout)
    for c in commits:
        if c != checkout:
            _git(dest, "update-ref", f"refs/testruns/{c}", c)
    _git(dest, "symbolic-ref", "HEAD", f"refs/heads/{BRANCH}")
    _git(dest, "reset", "-q", "--hard")
