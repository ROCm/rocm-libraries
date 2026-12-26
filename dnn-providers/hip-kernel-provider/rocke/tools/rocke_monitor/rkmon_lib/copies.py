# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A change made to one copy of the code and not to the others (tree check `copies`, rkmon_lib/tree_checks.py), in two
forms, each a rule for any repository:

- a copy left behind: a file the PR changes had a copy at the merge base, a file with the same text (a flag) or with
  the same file name and most of the same lines (NEAR_COPY of the smaller one's, which holds COPY_SIZE of the larger
  one's lines at least: a trimmed or a grown copy; a lead), that the PR leaves as it was, and a line of code the PR
  changes or removes in the file is still in the copy. One item for each changed file and form, at the first such
  line, naming the copies;
- a second implementation (a lead): a function the PR adds whose code is nearly the same (SAME_CODE of its tokens) as a
  function in another file of its folder at the head (one the tree already has or one the PR adds too), or as one of
  the same name the PR adds in another folder (a helper copied there keeps its name), so a later fix to one would miss
  the other. Of two the PR adds, the later by path is the item. One item for each file and the other file, at the
  first such function, naming the others. Functions of one file are not paired (siblings written side by side as a
  set, such as one for each operand, show each other to the reader of a fix), nor is test code
  (hybrid.common.is_test_path: tests spell out each case on purpose).

Lines count by their code (source_text.code_lines: comments and docstrings left out, as copies word their prose their
own way), stripped, when they have MIN_LINE characters and a letter; a line whose code the PR keeps elsewhere in the
file (a line it moves, or whose comment alone it changes) is no change. A file of fewer than MIN_COPY_KEYS such lines
(a stub: a docstring, a template's few lines, which many files hold alike) has no copies, and is no near copy. A file
name that more than MAX_NAMESAKES files share (`__init__.py`, `CMakeLists.txt`) is read for same-text copies only.
Functions are source_text.functions'; one the PR adds is one whose lines the PR adds nearly all of (ADDED_SHARE), of
MIN_TOKENS tokens at least. A folder of more than MAX_FOLDER_FILES files of the kind is not read for the second form
(the functions the PR adds there are still paired with those of their name it adds elsewhere).
"""

from __future__ import annotations

import difflib
import posixpath
import re

from .hybrid.common import is_test_path
from .source_text import code_lines, functions, kind, prose_lines

MIN_LINE = 12
MIN_COPY_KEYS = 4
NEAR_COPY = 0.8
COPY_SIZE = 0.5
MAX_NAMESAKES = 12
SHOWN = 3
ADDED_SHARE = 0.9
MIN_TOKENS = 60
SAME_CODE = 0.85
MAX_FOLDER_FILES = 80
TOKEN = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s\w]")


def key(line: str) -> str | None:
    """LINE as the copies are compared by it: stripped; None when it is too short or holds no letter."""
    s = line.strip()
    return s if len(s) >= MIN_LINE and re.search(r"[A-Za-z]", s) else None


def code_keys(path: str, text: str) -> list[str | None]:
    """The key (`key`) of each of TEXT's lines, read as PATH's code (source_text.code_lines)."""
    return [key(line) for line in code_lines(path, text)]


def keys(path: str, text: str) -> set[str]:
    """The keys of TEXT's lines of code (`code_keys`)."""
    return set(code_keys(path, text)) - {None}


def head_line(removed: list[int], added: list[int], at: int) -> int:
    """The head's line where the merge base's line AT, which the PR removes, was: the first line of what replaces it
    (REMOVED: the merge base's lines the PR removes; ADDED: the head's lines it adds; both 1-based and sorted).
    """
    gone, new_lines = set(removed), set(added)
    old = new = 1
    while True:
        if old in gone:
            if old == at:
                return new
            old += 1
        elif new in new_lines:
            new += 1
        elif old >= at:
            return new
        else:
            old, new = old + 1, new + 1


def _short(text: str, n: int = 80) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."


def _listed(paths: list[str]) -> str:
    shown = ", ".join(f"`{p}`" for p in paths[:SHOWN])
    return shown + (f" +{len(paths) - SHOWN}" if len(paths) > SHOWN else "")


def copies_left(trees) -> list[dict]:
    """The copies the PR leaves behind: for each file it changes, its same-text copies (one flag) and its near copies
    (one lead) that still have a line it changes."""
    changed = [
        c
        for c in trees.changes
        if c["status"] in ("M", "R")
        and c.get("old")
        and c.get("new")
        and (trees.diff.get(c["new"]) or {}).get("removed")
    ]
    if not changed:
        return []
    ids = trees.ids(trees.mb, "")
    touched = {p for c in trees.changes for p in (c.get("old"), c.get("new")) if p}
    by_id: dict[str, list[str]] = {}
    by_name: dict[str, list[str]] = {}
    for p, oid in ids.items():
        by_id.setdefault(oid, []).append(p)
        by_name.setdefault(posixpath.basename(p), []).append(p)
    found = []  # (change, same-text copies, namesakes)
    for c in changed:
        old = c["old"]
        same = [
            q for q in by_id.get(ids.get(old, ""), []) if q != old and q not in touched
        ]
        names = by_name.get(posixpath.basename(old), [])
        near = []
        if len(names) <= MAX_NAMESAKES:
            near = [q for q in names if q != old and q not in touched and q not in same]
        if same or near:
            found.append((c, same, near))
    if not found:
        return []
    heads = trees.texts(trees.head, [c["new"] for c, _s, _n in found])
    bases = trees.texts(trees.mb, [c["old"] for c, _s, _n in found])
    items = []
    for c, same, near in found:
        d, head = trees.diff[c["new"]], heads.get(c["new"]) or ""
        was = code_keys(c["old"], bases.get(c["old"]) or "")
        base = set(was) - {None}
        if len(base) < MIN_COPY_KEYS:
            continue
        kept = keys(c["new"], head)
        lines = [
            (at, k)
            for at, _line in d["removed"]
            if at <= len(was) and (k := was[at - 1]) and k not in kept
        ]
        if not lines:
            continue
        removed = [at for at, _line in d["removed"]]
        added = [at for at, _line in d["lines"]]
        last = head.count("\n") + 1

        def at_head(at: int) -> str:
            return f"{c['new']}:{min(head_line(removed, added, at), last)}"

        if same:
            at, first = lines[0]
            items.append(
                {
                    "at": at_head(at),
                    "what": f"the PR changes `{_short(first)}` here, but the file's copies with the same text at the "
                    "merge base, which it leaves as they were, still have it",
                    "more": f"({_listed(same)})",
                }
            )
        if near:
            texts = trees.texts(trees.mb, near)
            hits = []  # (first line the copy still has, copy, share, its line there)
            for q in near:
                theirs = code_keys(q, texts.get(q) or "")
                qk = set(theirs) - {None}
                small, large = sorted((len(base), len(qk)))
                share = len(base & qk) / max(small, 1)
                still = [(at, k) for at, k in lines if k in qk]
                if (
                    share >= NEAR_COPY
                    and small >= max(MIN_COPY_KEYS, COPY_SIZE * large)
                    and still
                ):
                    at, k = still[0]
                    hits.append((at, k, q, share, theirs.index(k) + 1))
            if hits:
                hits.sort()
                at, k, _q, _s, _w = hits[0]
                listed = ", ".join(
                    f"`{q}` ({round(100 * s)}% of the smaller file's lines shared, line {w})"
                    for _a, _k, q, s, w in hits[:SHOWN]
                ) + (f" +{len(hits) - SHOWN}" if len(hits) > SHOWN else "")
                items.append(
                    {
                        "at": at_head(at),
                        "what": f"the PR changes `{_short(k)}` here, but files with the same name and most of the "
                        f"same lines at the merge base, which it leaves as they were, still have it: {listed}",
                        "lead": True,
                    }
                )
    return items


def tokens(text: str, first: int, last: int, prose: set[int]) -> list[str]:
    """The code tokens of TEXT's lines FIRST..LAST (1-based), its prose lines left out."""
    lines = text.split("\n")[first - 1 : last]
    return [
        t
        for i, line in enumerate(lines, first)
        if i not in prose
        for t in TOKEN.findall(line)
    ]


def _same(a: list[str], b: list[str]) -> float:
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if m.real_quick_ratio() < SAME_CODE or m.quick_ratio() < SAME_CODE:
        return 0.0
    return m.ratio()


def second_implementations(trees) -> list[dict]:
    """The functions the PR adds, outside the tests, that are nearly the same code as one in another file of their
    folder at the head, or as one of their name the PR adds in another folder; of two the PR adds, the later by path.
    """
    texts = trees.texts(
        trees.head,
        [
            p
            for p, d in trees.diff.items()
            if d["lines"] and kind(p) in ("py", "cxx") and not is_test_path(p)
        ],
    )
    new_fns: dict[str, list[tuple[str, int, list[str]]]] = (
        {}
    )  # path -> (name, line, tokens) of each it adds
    for path, text in texts.items():
        if not text:
            continue
        added = {at for at, _line in trees.diff[path]["lines"]}
        prose = prose_lines(path, text)
        for name, first, last in functions(path, text):
            span = range(first, last + 1)
            if first in added and sum(i in added for i in span) >= ADDED_SHARE * len(
                span
            ):
                toks = tokens(text, first, last, prose)
                if len(toks) >= MIN_TOKENS:
                    new_fns.setdefault(path, []).append((name, first, toks))
    by_name: dict[str, list[tuple]] = (
        {}
    )  # name -> (path, name, line, tokens, True) of each the PR adds
    for path, fns in new_fns.items():
        for name, first, toks in fns:
            by_name.setdefault(name, []).append((path, name, first, toks, True))
    items = []
    for path, fns in sorted(new_fns.items()):
        folder = posixpath.dirname(path)
        near = [
            p
            for p in trees.files(trees.head, folder or "")
            if posixpath.dirname(p) == folder and kind(p) == kind(path)
        ]
        pool = (
            []
        )  # (path, name, line, tokens, whether the PR adds it) of the folder's other files' functions
        if len(near) <= MAX_FOLDER_FILES:
            others = [p for p in near if p != path and not is_test_path(p)]
            for p, t in trees.texts(trees.head, others).items():
                if not t:
                    continue
                prose = prose_lines(p, t)
                mine = {(n, a) for n, a, _t in new_fns.get(p, [])}
                for n, a, b in functions(p, t):
                    toks = tokens(t, a, b, prose)
                    if len(toks) >= MIN_TOKENS:
                        pool.append((p, n, a, toks, (n, a) in mine))
        found: dict[str, list] = (
            {}
        )  # the other file -> (line, name, score, alike, line there, added) of each here
        for name, first, toks in fns:
            far = [
                x
                for x in by_name.get(name, [])
                if posixpath.dirname(x[0]) != folder and kind(x[0]) == kind(path)
            ]
            best = max(
                (
                    (_same(toks, t), p, n, a, new)
                    for p, n, a, t, new in pool + far
                    if not (new and p > path)
                ),
                default=(0.0, "", "", 0, False),
            )
            if best[0] >= SAME_CODE:
                score, p, n, a, new = best
                found.setdefault(p, []).append((first, name, score, n, a, new))
        for p, hits in sorted(found.items(), key=lambda ph: ph[1][0][0]):
            first, name, score, n, a, new = hits[0]
            more = [h[1] for h in hits[1:]]
            items.append(
                {
                    "at": f"{path}:{first}",
                    "what": f"the PR adds `{name}`, which is nearly the same code ({round(100 * score)}% of its "
                    f"tokens) as `{n}` "
                    + (
                        f"it also adds ({p}:{a}): two implementations"
                        if new
                        else f"the tree already has ({p}:{a}): a second implementation"
                    )
                    + " that a fix to one would miss"
                    + (
                        "; it adds more here that repeat functions there: "
                        + ", ".join(f"`{m}`" for m in more[:SHOWN])
                        + (f" +{len(more) - SHOWN}" if len(more) > SHOWN else "")
                        if more
                        else ""
                    ),
                    "lead": True,
                }
            )
    return items


def check(trees, data: dict) -> list[dict]:
    if not trees.changes:
        return []
    return copies_left(trees) + second_implementations(trees)
