# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Local git queries on the review clone (a partial clone: the blobs a read lacks are fetched in batches before it
reads, or on demand one by one; the section on the blobs a partial clone lacks).

Only fetches and read-only plumbing: no checkouts, no merges in worktrees. Merge simulation uses
`git merge-tree --write-tree`, which writes objects but never touches a ref or a working tree.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import time


class GitError(RuntimeError):
    pass


# A partial clone asks the remote for any object it lacks; with this set, a missing object is an error instead. For reads
# the tick must keep cheap (review.merge_only: a pruned old head must not cost a network round trip).
NO_LAZY_FETCH = {"GIT_NO_LAZY_FETCH": "1"}


def lazy_fetch_off(env=None) -> bool:
    """Lazy fetches are off in `env` (default this process's environment): GIT_NO_LAZY_FETCH holds a value git reads as
    true. So it is in a PR runner's slot (docker/rk_prcode.py), whose git fetches nothing.
    """
    value = (os.environ if env is None else env).get("GIT_NO_LAZY_FETCH", "")
    value = value.strip().lower()
    if value in ("", "false", "no", "off"):
        return False
    try:
        return int(value) != 0
    except ValueError:
        return True  # a value git refuses: it fetches nothing either


# The review clone is shared with the stagings (worker/mkwt.py): a fetch while another git changes its shallow history
# fails ("shallow file has changed since we read it"). A fetch holds the clone's lock, whose one home is worker/steps.py
# (clone_lock: its files, their mode, the sole holder the upkeep's prune is), waiting at most CLONE_LOCK_WAIT_S for a
# staging to finish (then it goes on without it, unless a sole holder is there).
CLONE_LOCK_WAIT_S = 120


def _steps():
    from . import (
        paths,
    )  # a call-time import: worker/ is read only this way (paths.worker_module)

    return paths.worker_module("steps")


def clone_lock_path(repo: str) -> str | None:
    """The lock file in the clone's git folder (`.git`, or the folder itself when bare); None for no repository."""
    return _steps().clone_lock_path(repo)


def clone_lock(repo: str, wait_s: float = CLONE_LOCK_WAIT_S, sole: bool = False):
    """worker/steps.py's clone_lock, which says nothing here."""
    return _steps().clone_lock(repo, wait_s, sole=sole, say=None)


def lock_problem(repo: str) -> str:
    """Why the clone's lock files cannot be opened ("" when they can): worker/steps.py's lock_problem."""
    return _steps().lock_problem(repo)


def git(
    repo: str,
    *args: str,
    check: bool = True,
    timeout: int = 300,
    lazy: bool = True,
    errors: str = "strict",
) -> str:
    """`lazy=False`: never fetch a missing object on demand (NO_LAZY_FETCH). ERRORS: how the output is decoded
    ("surrogateescape" for file names that need not be UTF-8). A fetch holds the clone's lock. A failure
    whose words are a login GitHub did not take (a fetch, or a read's fetch of a blob the partial clone lacks) says so
    (git_auth.failure), when git read GitHub."""
    with clone_lock(repo) if args[:1] == ("fetch",) else contextlib.nullcontext():
        p = subprocess.run(
            ["git", "-C", repo, *args],
            capture_output=True,
            text=True,
            errors=errors,
            timeout=timeout,
            env=None if lazy else {**os.environ, **NO_LAZY_FETCH},
        )
    if check and p.returncode:
        from . import git_auth  # a call-time import: git_auth reads gh's settings

        login = git_auth.failure(p.stderr) if _from_github(repo, p.stderr) else None
        why = f" ({login.words})" if login else ""
        raise GitError(f"git {' '.join(args[:3])}: {p.stderr.strip()[:300]}{why}")
    return p.stdout


def _from_github(repo: str, said: str) -> bool:
    """Whether git read GitHub: its words name GitHub's address, or the clone's origin is GitHub's."""
    from . import git_auth

    if git_auth.NAMED.search(said):
        return True
    try:
        p = subprocess.run(
            ["git", "-C", repo, "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return git_auth.github(p.stdout.strip())


def grep_lines(
    repo: str,
    rev: str | None,
    needles,
    under: list[str],
    words: bool = False,
    timeout: int = 300,
    lazy: bool = True,
) -> dict[str, dict[int, str]]:
    """path -> {1-based line number: the line's text} of each line that holds one of NEEDLES (fixed text; WORDS: as
    whole words), for each text file under UNDER (folders or git pathspecs; the whole tree when empty) at REV, or in
    REPO's working tree when REV is None, that has such a line: one `git grep`, binary files left out. LAZY: the blobs
    the clone lacks under UNDER are fetched first, in one request (prefetch), and any the grep still lacks on demand
    (`git`)."""
    needles = sorted({n for n in needles if n})
    if not needles:
        return {}
    if rev and lazy:
        prefetch(repo, rev, under or ["."], timeout)
    args = ["-c", "core.quotepath=false", "grep", "-I", "-n", "-F", "--no-color"]
    args += ["-w"] if words else []
    for n in needles:
        args += ["-e", n]
    out = git(
        repo,
        *args,
        *([rev] if rev else []),
        "--",
        *(under or ["."]),
        check=False,
        timeout=timeout,
        lazy=lazy,
    )
    found: dict[str, dict[int, str]] = {}
    for line in out.splitlines():
        if rev:
            if not line.startswith(rev + ":"):
                continue
            line = line[len(rev) + 1 :]
        path, at, text = (line.split(":", 2) + ["", ""])[:3]
        if at.isdigit():
            found.setdefault(path, {})[int(at)] = text
    return found


# "develop" in these functions' names is the repository's base branch, the one its pull requests merge into, whatever
# its name (config.base_branch reads it): each takes that name as DEVELOP.


def branch_ref(branch: str) -> str:
    """The mirror's remote-tracking ref of BRANCH: refs/remotes/origin/BRANCH."""
    return f"refs/remotes/origin/{branch}"


def fetch_develop(repo: str, develop: str) -> str:
    """Fetch the base branch DEVELOP into its remote-tracking ref (branch_ref); the SHA of its head."""
    git(
        repo,
        "fetch",
        "-q",
        "--filter=blob:none",
        "origin",
        f"+refs/heads/{develop}:{branch_ref(develop)}",
    )
    return git(repo, "rev-parse", branch_ref(develop)).strip()


def is_develop(base: str | None, develop: str) -> bool:
    """A PR's base branch BASE is the base branch DEVELOP (or not known: DEVELOP is the default)."""
    return base in (None, "", develop)


def base_ref(base: str | None, develop: str) -> str:
    """The mirror's remote-tracking ref of a PR's base branch BASE (`base.ref`): DEVELOP's for DEVELOP or none."""
    return branch_ref(develop if is_develop(base, develop) else base)


def fetch_base(repo: str, base: str | None, develop: str) -> str:
    """Fetch a base branch other than DEVELOP into its remote-tracking ref (DEVELOP is the mirror's, as the tick
    fetches it); returns the ref."""
    if not is_develop(base, develop):
        git(
            repo,
            "fetch",
            "-q",
            "--filter=blob:none",
            "origin",
            f"+refs/heads/{base}:{base_ref(base, develop)}",
        )
    return base_ref(base, develop)


def fetch_pr(repo: str, n: int) -> str:
    git(
        repo,
        "fetch",
        "-q",
        "--filter=blob:none",
        "origin",
        f"+refs/pull/{n}/head:refs/remotes/origin/pr{n}",
    )
    return git(repo, "rev-parse", f"refs/remotes/origin/pr{n}").strip()


def has_commit(repo: str, sha: str) -> bool:
    return (
        subprocess.run(
            ["git", "-C", repo, "cat-file", "-e", f"{sha}^{{commit}}"],
            capture_output=True,
        ).returncode
        == 0
    )


def has_object(repo: str, oid: str) -> bool:
    """The object OID is in the clone; a missing one is never fetched for the asking (a partial clone would)."""
    return (
        subprocess.run(
            ["git", "-C", repo, "cat-file", "-e", oid],
            capture_output=True,
            env={**os.environ, **NO_LAZY_FETCH},
        ).returncode
        == 0
    )


def first_parent_since(
    repo: str, old: str, new: str, path: str | None = None
) -> list[tuple[str, str]]:
    """(sha, subject) of first-parent commits in old..new, newest first, optionally touching path."""
    args = ["log", "--first-parent", "--format=%H%x09%s", f"{old}..{new}"]
    if path:
        args += ["--", path]
    out = git(repo, *args)
    return [tuple(line.split("\t", 1)) for line in out.splitlines() if "\t" in line]


def first_parent_recent(repo: str, sha: str, n: int) -> list[tuple[str, str]]:
    """(sha, subject) of the newest n first-parent commits up to sha, newest first. Unlike a `sha~n..sha` range it
    works however short the history is (a new repository, or a shallow clone's boundary).
    """
    out = git(repo, "log", "--first-parent", f"-n{n}", "--format=%H%x09%s", sha)
    return [tuple(line.split("\t", 1)) for line in out.splitlines() if "\t" in line]


def changed_files(repo: str, base_ref: str, head_ref: str) -> list[str]:
    """Files the PR changes relative to its merge base with base_ref."""
    mb = git(repo, "merge-base", base_ref, head_ref).strip()
    return git(repo, "diff", "--name-only", mb, head_ref).splitlines()


def merge_tree(
    repo: str, a: str, b: str, base: str | None = None, timeout: int = 600
) -> tuple[str | None, list[str] | None]:
    """A 3-way merge of a and b, written as objects only: (tree id, conflicted paths). The merge base is their own, or
    `base` (which also merges two trees, e.g. two PRs each merged with develop, on develop). ([] = clean; (None, None)
    when git could not decide.) A result always starts with the tree id: git exits 1, the conflict code, with no output
    when it cannot read an object ("not something we can merge"), and that is no clean merge.
    """
    p = subprocess.run(
        [
            "git",
            "-C",
            repo,
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--no-messages",
            *([f"--merge-base={base}"] if base else []),
            a,
            b,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    lines = p.stdout.splitlines()
    tree = (
        lines[0]
        if lines
        and len(lines[0]) in (40, 64)
        and all(c in "0123456789abcdef" for c in lines[0])
        else None
    )
    if p.returncode not in (0, 1) or not tree:
        return None, None
    return tree, (
        [line for line in lines[1:] if line.strip()] if p.returncode == 1 else []
    )


def merge_conflicts(repo: str, a: str, b: str, timeout: int = 600) -> list[str] | None:
    """Files that conflict when merging a and b (their own merge base). [] = clean; None = could not decide."""
    return merge_tree(repo, a, b, timeout=timeout)[1]


def tree_blobs(repo: str, rev: str, paths: list[str]) -> dict[str, str]:
    """Blob ids of `paths` at `rev`, read from its trees alone (a partial clone fetches no blob for it); paths absent
    at `rev` are left out."""
    out = {}
    for i in range(
        0, len(paths), 400
    ):  # a few hundred paths per call keep the command line short
        raw = git(
            repo,
            "--literal-pathspecs",
            "ls-tree",
            "-r",
            "-z",
            rev,
            "--",
            *paths[i : i + 400],
        )
        for entry in raw.split("\0"):
            meta, _, path = entry.partition("\t")
            parts = meta.split()
            if len(parts) == 3 and parts[1] == "blob":
                out[path] = parts[2]
    return out


def _batch(
    repo: str, specs: list[str], timeout: float, lazy: bool
) -> dict[str, str | None]:
    """cat_blobs' one `git cat-file --batch`; LAZY: a blob the clone lacks is fetched on demand (else it reads as
    None)."""
    p = subprocess.run(
        ["git", "-C", repo, "cat-file", "--batch"],
        input="".join(s + "\n" for s in specs).encode(),
        capture_output=True,
        timeout=timeout,
        env=None if lazy else {**os.environ, **NO_LAZY_FETCH},
    )
    out, buf, i = {}, p.stdout, 0
    for s in specs:
        nl = buf.find(b"\n", i)
        if nl < 0:
            out[s] = None
            continue
        head = buf[i:nl].split(b" ")
        i = nl + 1
        if len(head) != 3 or not head[2].isdigit():  # "<spec> missing" (or ambiguous)
            out[s] = None
            continue
        size = int(head[2])
        out[s] = (
            buf[i : i + size].decode("utf-8", "replace") if head[1] == b"blob" else None
        )
        i += size + 1  # the content, then a newline
    return out


def cat_blobs(repo: str, specs: list[str], timeout: int = 300) -> dict[str, str | None]:
    """The text of each `rev:path` spec (a tree id works as rev; None when there is no such blob), in one
    `git cat-file --batch`; the blobs the clone lacks are fetched first, in one request (_prefetch_specs), then read.
    """
    if not specs:
        return {}
    out = _batch(repo, specs, timeout, lazy=False)
    lacking = [s for s in dict.fromkeys(specs) if out[s] is None]
    if lacking and not lazy_fetch_off():
        _prefetch_specs(repo, lacking, timeout)
        out.update(_batch(repo, lacking, timeout, lazy=True))
    return out


# --- the blobs a partial clone lacks ---------------------------------------------------------------------------------
# The clone holds no blob it has not read (a blobless clone), and a read of one it lacks fetches that blob alone: a
# `git grep` of a tree, or a loop of `git show`s, asks the remote once for each file. So a reader that knows the blobs
# it reads fetches the missing ones first, FETCH_CHUNK ids to a request, as git's own fetch on demand asks for them
# (fetch_blobs; prefetch for the files under some paths): cat_blobs and grep_lines do it themselves. Where lazy fetches
# are off (lazy_fetch_off), nothing is fetched.
FETCH_CHUNK = 2000


def blobs_under(repo: str, rev: str, paths: list[str]) -> list[str]:
    """The ids of the blobs under `paths` (files or directories; "." the whole tree) at `rev`, read from its trees
    alone: no blob is fetched. No path, no blob."""
    if not paths:
        return []
    listing = git(
        repo,
        "ls-tree",
        "-r",
        "-z",
        rev,
        "--",
        *paths,
        lazy=False,
        errors="surrogateescape",  # file names need not be UTF-8
    )
    return [
        e.split("\t", 1)[0].split()[2]
        for e in listing.split("\0")
        if e and e.split()[1:2] == ["blob"]
    ]


def missing_blobs(repo: str, ids) -> list[str]:
    """The blobs of `ids` the clone lacks, read without fetching anything. GitError when git cannot tell."""
    want = sorted(set(ids))
    if not want:
        return []
    p = subprocess.run(
        ["git", "-C", repo, "cat-file", "--batch-check"],
        input="\n".join(want) + "\n",
        capture_output=True,
        text=True,
        env={**os.environ, **NO_LAZY_FETCH},
        timeout=120,
    )
    if p.returncode:
        raise GitError(f"git cat-file --batch-check: {p.stderr.strip()[:300]}")
    return [ln.split()[0] for ln in p.stdout.splitlines() if ln.endswith(" missing")]


def fetch_blobs(repo: str, ids, timeout: float = 600) -> list[str]:
    """Fetch the blobs of `ids` the clone lacks, FETCH_CHUNK to a request, holding the clone's lock; the ones still
    missing after it. Where lazy fetches are off (a PR runner's slot) nothing is fetched: all the missing ones.
    GitError when git cannot fetch; subprocess.TimeoutExpired when the fetches take more than TIMEOUT seconds.
    """
    want = missing_blobs(repo, ids)
    if not want or lazy_fetch_off():
        return want
    end = time.monotonic() + timeout
    with clone_lock(repo):
        for i in range(0, len(want), FETCH_CHUNK):
            chunk = want[i : i + FETCH_CHUNK]
            p = subprocess.run(
                [
                    "git",
                    "-C",
                    repo,
                    "-c",
                    "fetch.negotiationAlgorithm=noop",
                    "fetch",
                    "-q",
                    "--no-tags",
                    "--no-write-fetch-head",
                    "--recurse-submodules=no",
                    "--filter=blob:none",
                    "--stdin",
                    "origin",
                ],
                input="\n".join(chunk) + "\n",
                capture_output=True,
                text=True,
                timeout=max(1.0, end - time.monotonic()),
            )
            if p.returncode:
                raise GitError(
                    f"git fetch of {len(chunk)} blob(s): {p.stderr.strip()[:300]}"
                )
    return missing_blobs(repo, want)


def prefetch(repo: str, rev: str, paths: list[str], timeout: float = 600) -> int:
    """Fetch the blobs under `paths` at `rev` the clone lacks (fetch_blobs), so that what reads them next reads them
    from the clone. Best effort: on any failure the reader fetches what it needs itself, where lazy fetches are on.
    How many were missing."""
    try:
        want = missing_blobs(repo, blobs_under(repo, rev, paths))
        if want:
            fetch_blobs(repo, want, timeout)
        return len(want)
    except (GitError, OSError, subprocess.SubprocessError, IndexError):
        return 0


def _prefetch_specs(repo: str, specs: list[str], timeout: float) -> None:
    """Fetch the blobs of the `rev:path` SPECS the clone lacks (fetch_blobs); best effort, as prefetch."""
    by_rev: dict[str, list[str]] = {}
    for s in specs:
        rev, sep, p = s.partition(":")
        if sep and p:
            by_rev.setdefault(rev, []).append(p)
    try:
        ids = []
        for rev, ps in by_rev.items():
            found = tree_blobs(repo, rev, ps)
            ids += [found[p] for p in ps if p in found]
        if ids:
            fetch_blobs(repo, ids, timeout)
    except (GitError, OSError, subprocess.SubprocessError, IndexError):
        pass


# Where GitHub reads a repository's CODEOWNERS file, in its order.
CODEOWNERS = (".github/CODEOWNERS", "CODEOWNERS", "docs/CODEOWNERS")


def codeowners(repo: str, rev: str) -> str | None:
    """The CODEOWNERS file at REV, from the first place GitHub reads it; None when there is none."""
    got = cat_blobs(repo, [f"{rev}:{name}" for name in CODEOWNERS])
    return next((got[f"{rev}:{n}"] for n in CODEOWNERS if got.get(f"{rev}:{n}")), None)


def is_ancestor(repo: str, a: str, b: str, lazy: bool = True) -> bool:
    return (
        subprocess.run(
            ["git", "-C", repo, "merge-base", "--is-ancestor", a, b],
            capture_output=True,
            timeout=120,
            env=None if lazy else {**os.environ, **NO_LAZY_FETCH},
        ).returncode
        == 0
    )


def expand(repo: str, shorts: list[str]) -> dict[str, str]:
    """Full ids of the abbreviated commit ids the clone has, in one `git cat-file --batch-check`; missing and ambiguous
    ones are left out. No lazy fetch: a prefix cannot be fetched."""
    if not shorts:
        return {}
    p = subprocess.run(
        ["git", "-C", repo, "cat-file", "--batch-check=%(objectname) %(objecttype)"],
        input="".join(s + "\n" for s in shorts),
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )
    out = {}
    for s, line in zip(shorts, p.stdout.splitlines()):
        parts = line.split()
        if len(parts) == 2 and parts[1] == "commit" and parts[0].startswith(s):
            out[s] = parts[0]
    return out
