# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A GPU job's trees, packed from the monitor's own clone for the login host (rkmon_lib/gpu.py): the login host never
reads GitHub, so a private repository needs no login there, and nothing of the monitor's GitHub logins leaves it.

`build(repo, out, mode, head, develop, paths, pr, base_branch)` writes OUT, a tar the staging sends after its script
over its ssh connection (gpu.stage_script), which holds:
- `mode`: the mode the job runs in: "merge" (the PR's head merged with develop: `git merge-tree --write-tree`), "head"
  (the head alone, when the merge conflicts; a merge git cannot make at all is a PackError), "develop" (a develop
  job: the head is develop's);
- `base.tar.gz`: develop's tree (a develop job's: its head's), PATHS alone (the folders gpu.stage_script unpacks:
  paths.sparse_dirs);
- `pr.tar.gz`: the files the job's tree (the merge's, or the head's) adds or changes against develop's, under PATHS;
  `deleted`: the files it deletes, NUL-separated. The login host makes the job's tree from develop's and these. When
  the files it changes are too many for one git command (MAX_LISTED bytes of their names), `pr.tar.gz` holds the whole
  tree instead, and the file `whole` says so. Neither, for a develop job.

The commits are fetched first when the clone lacks them (the PR's head ref, the base branch, then each by its SHA),
and the blobs the archives read, in one request each (prtree.prefetch): the clone is a partial one. Paths are taken
as they are (GIT_LITERAL_PATHSPECS); a folder of PATHS a tree does not have is left out.

`main(argv)`: tools/gpu_pack.py, which the staging job runs. It prints "MODE <mode>", or "STAGE_FAIL <why>" (exit 1),
the line the staging reads (gpu._staged).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile

from . import gitops, prtree

MODES = ("merge", "head", "develop")
MAX_LISTED = (
    512 * 1024
)  # bytes of the changed files' names one git command takes, at most
GIT_TIMEOUT_S = 900


class PackError(RuntimeError):
    """Why the trees were not packed: the staging's STAGE_FAIL line."""


def _git(repo: str, *args: str, out=None) -> subprocess.CompletedProcess:
    """git in REPO, paths taken as they are, lazy fetches on (a partial clone's blobs); stdout to OUT when given."""
    return subprocess.run(
        ["git", "-C", repo, *args],
        stdout=out if out is not None else subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "GIT_LITERAL_PATHSPECS": "1"},
        timeout=GIT_TIMEOUT_S,
    )


def _said(p: subprocess.CompletedProcess) -> str:
    """git's last line on standard error, else its exit code."""
    lines = p.stderr.decode("utf-8", "replace").strip().splitlines()
    return lines[-1][:200] if lines else f"exit {p.returncode}"


def _have(repo: str, sha: str, fetches) -> None:
    """SHA in the clone: fetched as FETCHES do, then by itself, when it lacks it. PackError when GitHub has it not."""
    if gitops.has_commit(repo, sha):
        return
    for fetch in fetches:
        try:
            fetch()
        except gitops.GitError:
            pass
        if gitops.has_commit(repo, sha):
            return
    try:
        gitops.git(repo, "fetch", "-q", "--filter=blob:none", "origin", sha)
        why = ""
    except gitops.GitError as exc:
        why = f": {exc}"
    if not gitops.has_commit(repo, sha):
        raise PackError(
            f"{sha[:10]} is not on GitHub (the PR moved, or develop was rewritten){why}"
        )


def _present(repo: str, rev: str, paths: list[str]) -> list[str]:
    """Those of PATHS REV's tree has (git archive stops on one it has not)."""
    p = _git(repo, "ls-tree", "--name-only", "-z", rev, "--", *paths)
    if p.returncode:
        raise PackError(f"the tree of {rev[:10]} cannot be read: {_said(p)}")
    have = set(p.stdout.decode("utf-8", "surrogateescape").split("\0"))
    return [x for x in paths if x.rstrip("/") in have]


def _archive(repo: str, rev: str, paths: list[str], dest: pathlib.Path) -> None:
    """PATHS of REV as a tar.gz in DEST (an empty one for no path); their blobs fetched first, in one request."""
    if not paths:
        with tarfile.open(dest, "w:gz"):
            return
    prtree.prefetch(repo, rev, paths)
    # --worktree-attributes: the attributes of the clone's work tree, which has none (no checkout); without it, git
    # takes the tree's own .gitattributes, and their export-ignore and export-subst would change the files sent.
    with open(dest, "wb") as fh:
        p = _git(
            repo,
            "archive",
            "--worktree-attributes",
            "--format=tar.gz",
            rev,
            "--",
            *paths,
            out=fh,
        )
    if p.returncode:
        raise PackError(f"git archive of {rev[:10]} failed: {_said(p)}")


def _changed(repo: str, a: str, b: str, paths: list[str], kinds: str) -> list[str]:
    """The files B's tree has as KINDS (git diff's --diff-filter) against A's, under PATHS."""
    if not paths:
        return []
    p = _git(
        repo,
        "diff-tree",
        "-r",
        "-z",
        "--name-only",
        "--no-renames",
        f"--diff-filter={kinds}",
        a,
        b,
        "--",
        *paths,
    )
    if p.returncode:
        raise PackError(f"the files {b[:10]} changes cannot be read: {_said(p)}")
    return [x for x in p.stdout.decode("utf-8", "surrogateescape").split("\0") if x]


def _merge(repo: str, head: str, develop: str) -> str | None:
    """The tree of HEAD merged with DEVELOP; None when they conflict (git's exit 1). PackError when git cannot merge
    them at all (any other exit: a blob it cannot fetch, no common history)."""
    p = _git(repo, "merge-tree", "--write-tree", develop, head)
    if p.returncode == 1:
        return None
    first = p.stdout.decode("utf-8", "replace").split("\n", 1)[0].strip()
    if p.returncode or not first:
        raise PackError(f"{head[:10]} cannot be merged with {develop[:10]}: {_said(p)}")
    return first


def build(
    repo: str,
    out: str | pathlib.Path,
    mode: str,
    head: str,
    develop: str,
    paths: list[str],
    pr: int | None = None,
    base_branch: str = "",
) -> str:
    """Write the payload to OUT: see the module's docstring. The mode the job runs in. PackError when it cannot."""
    if mode not in MODES:
        raise PackError(f"no such mode: {mode}")
    fetches = [lambda: gitops.fetch_pr(repo, pr)] if pr else []
    if base_branch:
        fetches.append(lambda: gitops.fetch_develop(repo, base_branch))
    _have(repo, head, fetches)
    if mode != "develop":
        _have(repo, develop, fetches[-1:] if base_branch else [])
    tree = head
    if mode == "merge":
        tree = _merge(repo, head, develop)
        if tree is None:
            tree, mode = head, "head"
    base = head if mode == "develop" else develop
    with tempfile.TemporaryDirectory(dir=pathlib.Path(out).parent) as tmp:
        t = pathlib.Path(tmp)
        (t / "mode").write_text(mode + "\n")
        _archive(repo, base, _present(repo, base, paths), t / "base.tar.gz")
        names = ["mode", "base.tar.gz"]
        if mode != "develop":
            mine = _present(repo, tree, paths)
            changed = _changed(repo, base, tree, mine, "AMT")
            if (
                sum(len(x.encode("utf-8", "surrogateescape")) + 1 for x in changed)
                > MAX_LISTED
            ):
                _archive(repo, tree, mine, t / "pr.tar.gz")
                (t / "whole").write_text("")
                names += ["pr.tar.gz", "whole"]
            else:
                _archive(repo, tree, changed, t / "pr.tar.gz")
                gone = _changed(repo, base, tree, _present(repo, base, paths), "D")
                (t / "deleted").write_bytes(
                    b"".join(x.encode("utf-8", "surrogateescape") + b"\0" for x in gone)
                )
                names += ["pr.tar.gz", "deleted"]
        part = pathlib.Path(str(out) + ".part")
        with tarfile.open(part, "w") as payload:
            for name in names:
                payload.add(t / name, arcname=name)
        part.replace(out)
    return mode


def main(argv=None) -> int:
    """tools/gpu_pack.py: see the module's docstring."""
    a = argparse.ArgumentParser(
        prog="gpu_pack.py", description="A GPU job's trees, for the login host."
    )
    a.add_argument("--repo", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--mode", required=True, choices=MODES)
    a.add_argument("--head", required=True)
    a.add_argument("--develop", required=True)
    a.add_argument("--pr", type=int)
    a.add_argument("--base-branch", default="")
    a.add_argument("paths", nargs="+")
    args = a.parse_args(argv)
    try:
        mode = build(
            args.repo,
            args.out,
            args.mode,
            args.head,
            args.develop,
            args.paths,
            args.pr,
            args.base_branch,
        )
    except (PackError, gitops.GitError, OSError, subprocess.SubprocessError) as exc:
        why = str(exc).replace("\n", " ")[:300]
        print(f"STAGE_FAIL the trees were not packed: {why}")
        return 1
    print(f"MODE {mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
