# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Merge results, each made once: the one home of the 3-way merges the gates, the merge plan and the conflict log share
(gitops.merge_tree). A merge of the same commits gives the same result, so a tick's G4, the merge plan's develop
merges, the head-to-head check and the conflict log merge each pair once between them, and later ticks reuse it while
nothing moved.

- `merged(cfg, st, a, b, base=None, tree=True, merge=None, timeout=600)`: A merged with B (on the merge base BASE when
  given, else their own), as gitops.merge_tree gives it: (tree id, conflicted paths), (None, None) when git could not
  decide (also when the clone cannot resolve a revision). A, B and BASE are revisions; each is resolved to its full id,
  and the result is kept in st[KEY] under
  "A:B[:BASE]". A kept result's tree is reached by the ref REFS/<sha1 of the key> in the clone, so the clone's upkeep
  (which drops what nothing reaches once upkeep.grace_h old) keeps it while the result is kept, however often it is
  reused. A kept result is reused when the caller needs only the conflicts (TREE false), or when its tree is in the
  clone (gitops.has_object, which never fetches; a ref that could not be written leaves the tree to the upkeep).
  Otherwise git merges again: MERGE(a, b, base), the caller's merger (the merge plan's, within its budget; None from it:
  no merge now, and None is returned), else gitops.merge_tree with TIMEOUT. An undecided merge is never kept.
- `prune(st, now=None, repo=None)`: drops the results unused for KEEP_H hours, and with REPO the refs under REFS of no
  kept result, so their trees go with the upkeep; `merged` runs it at most once every PRUNE_EVERY_S.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Callable

from . import gitops

KEY = "merge_cache"
KEEP_H = 48  # a result unused this long goes
PRUNE_EVERY_S = 3600
FULL_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
REFS = "refs/rkmon/merges"  # in the clone: a ref per kept result, to its tree


def ref(key: str) -> str:
    return f"{REFS}/{hashlib.sha1(key.encode()).hexdigest()}"


def _full(repo: str, rev: str) -> str | None:
    """REV's full id; None when the clone cannot resolve it."""
    if FULL_ID.fullmatch(rev):
        return rev
    got = gitops.git(
        repo, "rev-parse", "--verify", "-q", f"{rev}^{{object}}", check=False
    ).strip()
    return got if FULL_ID.fullmatch(got) else None


def prune(st: dict, now: float | None = None, repo: str | None = None) -> int:
    """Drop the results unused for KEEP_H hours, and with REPO the refs of no kept result; how many results went."""
    now = time.time() if now is None else now
    mem = st.setdefault(KEY, {})
    kept = mem.setdefault("results", {})
    old = [k for k, v in kept.items() if v.get("used", 0) < now - KEEP_H * 3600]
    for k in old:
        del kept[k]
    mem["pruned"] = now
    if repo:
        want = {ref(k) for k in kept}
        names = gitops.git(
            repo, "for-each-ref", "--format=%(refname)", REFS + "/", check=False
        )
        for name in names.split():
            if name not in want:
                gitops.git(repo, "update-ref", "-d", name, check=False)
    return len(old)


def merged(
    cfg: dict,
    st: dict,
    a: str,
    b: str,
    base: str | None = None,
    tree: bool = True,
    merge: Callable | None = None,
    timeout: int = 600,
) -> tuple | None:
    repo = cfg["paths"]["repo"]
    now = time.time()
    mem = st.setdefault(KEY, {})
    if mem.get("pruned", 0) < now - PRUNE_EVERY_S:
        prune(st, now, repo)
    kept = mem.setdefault("results", {})
    ids = [_full(repo, a), _full(repo, b)] + ([_full(repo, base)] if base else [])
    if None in ids:
        return None, None  # as git says of a revision it cannot read
    key = ":".join(ids)
    got = kept.get(key)
    if got is not None and (not tree or gitops.has_object(repo, got["tree"])):
        got["used"] = now
        return got["tree"], list(got["conflicts"])
    if merge is not None:
        res = merge(*ids[:2], base=ids[2] if base else None)
        if res is None:
            return None
    else:
        res = gitops.merge_tree(
            repo, *ids[:2], base=ids[2] if base else None, timeout=timeout
        )
    if res[0] is not None and res[1] is not None:
        kept[key] = {"tree": res[0], "conflicts": list(res[1]), "used": now}
        gitops.git(repo, "update-ref", ref(key), res[0], check=False)
    return res
