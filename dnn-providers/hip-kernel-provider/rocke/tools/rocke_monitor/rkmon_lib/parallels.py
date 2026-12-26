# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Parallel sets that should match but differ (tree check `parallels`, rkmon_lib/tree_checks.py): what a project keeps
once for each member of a set (each arch of a sibling group, each of two engines, each file of a family), where the PR
leaves one member unlike the others. Three forms, each a rule for any repository:

- sibling cases (a lead): recorded expectations (the golden_files data) the PR adds for one member of a sibling group
  (the sibling_groups data: names that stand for parallel targets, such as the arches of one family) that another
  member has no counterpart of: the same entry with the other member's name, where that member has entries of the
  same kind. An entry is a leaf's path of keys up to the segment that names the member (and the one after it when
  the segment is the member's name alone);
- changes tested for some (a lead): the PR changes several product files of one folder and kind (SET_SIZE of them at
  most), the tests it adds or changes name some of them, and no test names the others: a file is named by its stem
  (its file name without the extension) as a word;
- mirrored constants: two files of different languages (Python and C or C++) that define the same named integer
  constants, one of which the PR adds or changes constants in. Names mirror when they are the same once written in
  upper case with underscores, or one ends with the other (two words at least: `TILE_K_RUN` and `PROJ_TILE_K_RUN`);
  two files mirror each other when MIN_SHARED of their names are the same, with the same values, or when one file's
  stem is in the other's name and one of their mirrored names has the same value: names that only end alike are no
  mirror on their own (many names end with `MAX_WAVES`). A mirrored constant with two values is a flag; a limit (a
  name with a word of LIMIT words) that one file defines and the other does not is a lead: the two may refuse at
  different sizes.

Product files are those under the project roots that rkmon_lib/hybrid/common.is_test_path does not take for tests.
Data (tree_checks.*): project_roots, golden_files, sibling_groups (lists of names; blank: no sibling form).
"""

from __future__ import annotations

import fnmatch
import posixpath
import re

from .hybrid.common import is_test_path
from .prtree import project_roots
from .source_text import kind, leaves

SHOWN = 6
SET_SIZE = 12
MIN_SHARED = 2
LIMIT = {"MAX", "MIN", "LIMIT", "CAP"}

INT = r"(-?(?:0[xX][0-9A-Fa-f]+|\d+))"
CONST_PY = re.compile(
    rf"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*[\w.]+\s*)?=\s*\(?{INT}\)?\s*(?:#.*)?$"
)
CONST_CXX = re.compile(
    rf"^\s*(?:#\s*define\s+([A-Za-z_]\w*)\s+\(?{INT}[uUlL]*\)?|(?:(?:static|inline)\s+)*(?:constexpr|const)\s+"
    rf"[\w:<>]+\s+([A-Za-z_]\w*)\s*=\s*\(?{INT}[uUlL]*\)?\s*;)\s*(?://.*|/\*.*)?$"
)
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _in_roots(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r + "/") for r in roots)


def _item(at: str, what: str, lead: bool) -> dict:
    return {"at": at, "what": what, "lead": True} if lead else {"at": at, "what": what}


def _listed(names: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in names[:SHOWN]) + (
        f" +{len(names) - SHOWN}" if len(names) > SHOWN else ""
    )


# --- sibling cases ---


def _entry(key: str, rx: dict[str, re.Pattern]) -> tuple[str, int, str] | None:
    """(member, the segment's index, the entry) of a leaf's KEY that names a member of RX; None when none does."""
    segs = key.split("/")
    for i, seg in enumerate(segs):
        for member, pattern in rx.items():
            if pattern.search(seg):
                end = i + 2 if seg == member and i + 1 < len(segs) else i + 1
                return member, i, "/".join(segs[:end])
    return None


def sibling_cases(trees, data: dict) -> list[dict]:
    globs = [g for g in data.get("golden_files") or [] if g]
    groups = [[m for m in g if m] for g in data.get("sibling_groups") or []]
    groups = [g for g in groups if len(g) >= 2]
    if not (globs and groups):
        return []
    rx = {
        m: re.compile(rf"(?<![A-Za-z0-9]){re.escape(m)}(?![A-Za-z0-9])")
        for g in groups
        for m in g
    }
    items = []
    for c in trees.changes:
        path = c["new"]
        if not path or not any(fnmatch.fnmatchcase(path, g) for g in globs):
            continue
        before = set(leaves(trees.text(trees.mb, c["old"]) if c["old"] else None))
        text = trees.text(trees.head, path) or ""
        entries = {}  # entry -> (member, segment index)
        for key in leaves(text):
            e = _entry(key, rx)
            if e:
                entries.setdefault(e[2], (e[0], e[1], key in before))
        have = set(entries)
        kinds = {(m, "/".join(e.split("/")[:i])) for e, (m, i, _old) in entries.items()}
        added = {e: (m, i) for e, (m, i, old) in entries.items() if not old}
        missing: dict[tuple[str, str], list[str]] = {}
        for e, (m, i) in sorted(added.items()):
            segs = e.split("/")
            prefix = "/".join(segs[:i])
            for g in groups:
                if m not in g:
                    continue
                for other in g:
                    if other == m or (other, prefix) not in kinds:
                        continue
                    twin = "/".join(
                        segs[:i] + [rx[m].sub(other, segs[i])] + segs[i + 1 :]
                    )
                    if twin not in have:
                        missing.setdefault((m, other), []).append(e)
        for (m, other), es in missing.items():
            cases = list(dict.fromkeys(e.rsplit("/", 1)[-1] for e in es))
            line = next(
                (i for i, ln in enumerate(text.split("\n"), 1) if cases[0] in ln), 1
            )
            items.append(
                _item(
                    f"{path}:{line}",
                    f"the PR records {len(cases)} case{'s' if len(cases) != 1 else ''} for `{m}` that `{other}`, "
                    f"which has cases of the same kind, has no counterpart of: {_listed(cases)}",
                    True,
                )
            )
    return items


# --- changes tested for some ---


def _stem(path: str) -> str:
    base = posixpath.basename(path)
    return base.rsplit(".", 1)[0] if "." in base.strip(".") else base


def _names(stem: str) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(stem)}(?![A-Za-z0-9_])")


def changes_tested_for_some(trees, roots: list[str]) -> list[dict]:
    sets: dict[tuple[str, str], list[str]] = {}
    tests = []
    for c in trees.changes:
        p = c["new"]
        if (
            not p
            or c["status"] == "D"
            or not _in_roots(p, roots)
            or kind(p) not in ("py", "cxx")
        ):
            continue
        if is_test_path(p):
            if (trees.diff.get(p) or {}).get("lines"):
                tests.append(p)
        elif _stem(p) != "__init__":
            sets.setdefault((posixpath.dirname(p), kind(p)), []).append(p)
    sets = {k: v for k, v in sets.items() if 2 <= len(v) <= SET_SIZE}
    if not sets or not tests:
        return []
    texts = [t for t in trees.texts(trees.head, tests).values() if t]
    candidates = []  # (folder, named by the PR's tests, the others)
    for (folder, _k), paths in sorted(sets.items()):
        named = [p for p in paths if any(_names(_stem(p)).search(t) for t in texts)]
        others = [p for p in paths if p not in named]
        if named and others:
            candidates.append((folder, named, others))
    if not candidates:
        return []
    stems = {_stem(p) for _f, _n, others in candidates for p in others}
    hits = trees.grep(trees.head, stems, roots)
    hit_texts = [
        t
        for t in trees.texts(trees.head, [p for p in hits if is_test_path(p)]).values()
        if t
    ]
    items = []
    for folder, named, others in candidates:
        bare = [
            p for p in others if not any(_names(_stem(p)).search(t) for t in hit_texts)
        ]
        if not bare:
            continue
        first = (trees.diff.get(bare[0]) or {}).get("lines") or [(1, "")]
        items.append(
            _item(
                f"{bare[0]}:{first[0][0]}",
                f"the PR changes {len(named) + len(others)} files of `{folder}/`; the tests it adds or changes name "
                f"{_listed([posixpath.basename(p) for p in named])}, but no test names "
                f"{_listed([posixpath.basename(p) for p in bare])}: what it changes there runs in no test",
                True,
            )
        )
    return items


# --- mirrored constants ---


def canon(name: str) -> str:
    """NAME in upper case with underscores, a leading `k` of a camel-case constant (`kMaxUnits`) dropped."""
    snake = CAMEL.sub("_", name).upper()
    if re.match(r"K_[A-Z]", snake) and name[:1] == "k":
        snake = snake[2:]
    return snake


def mirrored(a: str, b: str) -> bool:
    """Whether the canonical names A and B mirror: the same, or one ends with the other of two words at least."""
    short, long_ = sorted((a, b), key=len)
    return a == b or (short.count("_") >= 1 and long_.endswith("_" + short))


def constants(path: str, text: str) -> dict[str, tuple[str, int, int]]:
    """canonical name -> (name, value, 1-based line) of each named integer constant TEXT defines at its top level
    (Python: `NAME = 8` of an upper-case NAME; C and C++: `#define NAME 8`, `constexpr int NAME = 8;`).
    """
    out: dict[str, tuple[str, int, int]] = {}
    k = kind(path)
    for i, line in enumerate(text.split("\n"), 1):
        if k == "py":
            m = CONST_PY.match(line)
            if not m or not re.fullmatch(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+", m.group(1)):
                continue
            name, value = m.group(1), m.group(2)
        elif k == "cxx":
            m = CONST_CXX.match(line)
            if not m:
                continue
            name, value = (
                (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            )
        else:
            continue
        out.setdefault(canon(name), (name, _int(value), i))
    return out


def _int(text: str) -> int:
    try:
        return int(text, 0)
    except ValueError:  # a decimal with leading zeros
        return int(text, 10)


def _limit(c: str) -> bool:
    return bool(LIMIT & set(c.split("_")))


def mirrored_constants(trees, roots: list[str]) -> list[dict]:
    touched = (
        []
    )  # (path, its constants at the head, the canonical names the PR's added lines define)
    paths = [
        p
        for p, d in trees.diff.items()
        if d["lines"]
        and kind(p) in ("py", "cxx")
        and not is_test_path(p)
        and _in_roots(p, roots)
    ]
    for path, text in sorted(trees.texts(trees.head, paths).items()):
        added = {at for at, _line in trees.diff[path]["lines"]}
        consts = constants(path, text or "")
        mine = {c for c, (_n, _v, at) in consts.items() if at in added}
        if mine:
            touched.append((path, consts, mine))
    if not touched:
        return []
    needles_of = {
        path: {n.lstrip("k") if n[:1] == "k" else n for n, _v, _at in consts.values()}
        for path, consts, _mine in touched
    }
    hits = trees.grep(trees.head, set().union(*needles_of.values()), roots)
    texts = trees.texts(
        trees.head,
        [p for p in hits if kind(p) in ("py", "cxx") and not is_test_path(p)],
    )
    known: dict[str, dict] = {}  # path -> its constants (`constants`), read once
    items = []
    for path, consts, mine in touched:
        other = "cxx" if kind(path) == "py" else "py"
        for q, qt in sorted(texts.items()):
            if kind(q) != other or not any(n in (qt or "") for n in needles_of[path]):
                continue
            if q not in known:
                known[q] = constants(q, qt or "")
            theirs = known[q]
            pairs = [(a, b) for a in consts for b in theirs if mirrored(a, b)]
            same = [(a, b) for a, b in pairs if consts[a][1] == theirs[b][1]]
            named = (
                _stem(path).lower() in posixpath.basename(q).lower()
                or _stem(q).lower() in posixpath.basename(path).lower()
            )
            exact = [(a, b) for a, b in same if a == b]
            if len(exact) < MIN_SHARED and not (same and named):
                continue
            for a, b in pairs:
                if consts[a][1] != theirs[b][1] and (a in mine or b in mine):
                    name, value, at = consts[a]
                    items.append(
                        _item(
                            f"{path}:{at}",
                            f"`{name}` is {value} here, but its mirror `{theirs[b][0]}` in {q}:{theirs[b][2]} is "
                            f"{theirs[b][1]}",
                            False,
                        )
                    )
            paired_a = {a for a, _b in pairs}
            paired_b = {b for _a, b in pairs}
            only_there = [b for b in theirs if _limit(b) and b not in paired_b]
            only_here = [a for a in consts if _limit(a) and a not in paired_a]
            if only_there or only_here:
                at = consts[sorted(mine, key=lambda c: consts[c][2])[0]][2]
                parts = []
                if only_there:
                    parts.append(
                        f"{q} defines {_listed([f'{theirs[b][0]} = {theirs[b][1]}' for b in only_there])}, which "
                        "this file does not"
                    )
                if only_here:
                    parts.append(
                        f"this file defines {_listed([f'{consts[a][0]} = {consts[a][1]}' for a in only_here])}, "
                        "which it does not"
                    )
                items.append(
                    _item(
                        f"{path}:{at}",
                        f"this file and {q} mirror each other's constants ({len(same)} the same), but their limits "
                        f"differ: {'; '.join(parts)}: the two may refuse at different sizes",
                        True,
                    )
                )
    return items


def check(trees, data: dict) -> list[dict]:
    if not trees.changes:
        return []
    roots = project_roots(trees.K, data)
    return (
        mirrored_constants(trees, roots)
        + sibling_cases(trees, data)
        + changes_tested_for_some(trees, roots)
    )
