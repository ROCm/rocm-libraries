# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks on a PR as a whole: the evidence its kind of change must come with, the spread of its files over owners, and
the fixes its review threads agreed that later commits changed. Each is a peer check of the review's checks:
rkmon_lib/peer_checks.py registers them (CHECKS, KEYS, VALUES_ONLY, LINE_CHECKS and NEEDS below), runs them and reports
them. Git reads, the PR's staged title and description, and its review threads (GitHub reads) only.

Flags:
- evidence: a change of a kind the repository names (evidence_rules) without the evidence the rule asks of it. A rule:
  "what" (the kind of change, as its item names it); when it applies: "changed" (a regular expression searched in
  each changed path, a path under the watched folder relative to it; a rule without it applies to every PR), "title"
  and "body" (patterns the PR's title and description must match, optional); what it asks: "body_needs" (what -> a
  pattern the description must match), "body_refuses" (what -> a pattern it must not match: the description says the
  change misses its bar), "pr_needs" (what -> a pattern some changed path must match) and "tree_needs" (what -> a
  pattern some path at the head must match, where @N stands for group N of the "changed" match, N from 1 to 9, so a
  rule can ask for the files of the same engine or folder). One item per rule (and per value of its groups), at the first
  path it applies to (the PR description for a rule of every PR), naming every piece missing.
- prsize: a PR whose files have more owners than split_owners (the CODEOWNERS file at the head, as GitHub reads it:
  the last matching pattern owns a file, and each team or person it names is an owner); the first round asks for a
  split, as each owner group is asked to review the whole PR.
Leads (never flags):
- evidenceleads: evidence's, for the rules of evidence_lead_rules: the repository's rules whose evidence takes a
  reader's judgement, such as whether a description's correctness statement covers the run it reports.
- undonefixes: a commit of the PR that a reply in a resolved review thread names as the fix, when a commit made after
  that reply (no merge) changed code lines the fix added, in any file it changed (each line followed through the
  later commits of the PR's first-parent history; comments, documents and data aside, and whitespace changes, moves
  within the file or to another file of the commit, and renames of a long line): the agreed fix may be undone.
"""
from __future__ import annotations

import collections
import datetime
import re
import typing

from . import gitops
from .pr_lines import CODE, is_comment, patch_hunks, rel_path

# check -> (status tag, status key, section title, lead)
CHECKS = {
    "evidence": (
        "EVIDENCE",
        "evidence",
        "Changes without the evidence the repository asks of their kind",
        False,
    ),
    "evidenceleads": (
        "EVIDENCELEADS",
        "evidenceleads",
        "Lead, never a flag: changes that may lack the evidence the repository asks of their kind",
        True,
    ),
    "prsize": (
        "PRSIZE",
        "prsize",
        "PRs whose files have more owners than one review asks",
        False,
    ),
    "undonefixes": (
        "UNDONEFIXES",
        "undonefixes",
        "Lead, never a flag: agreed fixes that later commits changed",
        True,
    ),
}
KEYS = {
    "evidence": ("evidence_rules",),
    "evidenceleads": ("evidence_lead_rules",),
    "prsize": ("split_owners",),
}
VALUES_ONLY = ("evidence", "evidenceleads", "prsize")
NEEDS = {
    "evidence": ("meta",),
    "evidenceleads": ("meta",),
    "undonefixes": ("slug", "pr"),
}


def _tree(repo: str, rev: str) -> list[str]:
    """Every file path at REV."""
    out = gitops.git(
        repo, "-c", "core.quotepath=false", "ls-tree", "-r", "--name-only", rev
    )
    return [p for p in out.split("\n") if p]


def _changed_files(repo: str, mb: str, head: str) -> list[str]:
    """Every path the PR changes (git's rename detection on; a moved file counts once, at its new path)."""
    out = gitops.git(
        repo,
        "-c",
        "core.quotepath=false",
        "-c",
        "diff.renameLimit=20000",
        "diff",
        "--name-only",
        "-M",
        mb,
        head,
    )
    return [p for p in out.split("\n") if p]


# --- evidence ---------------------------------------------------------------------------------------------------------


class EvidenceRule(typing.NamedTuple):
    what: str
    changed: re.Pattern | None
    title: re.Pattern | None
    body: re.Pattern | None
    body_needs: tuple
    body_refuses: tuple
    pr_needs: tuple
    tree_needs: (
        tuple  # (what, pattern text where @N stands for group N of the changed match)
    )


def evidence_rule(rule: dict) -> EvidenceRule:
    """A rule of the key evidence_rules, compiled; ValueError naming the rule when it asks nothing or a pattern of it
    does not compile."""

    def pat(text):
        return re.compile(str(text)) if text else None

    def named(key):
        got = rule.get(key) or {}
        if not isinstance(got, dict):
            raise ValueError(f"{key} is no map of what to a pattern")
        return tuple((str(k), str(v)) for k, v in got.items() if v)

    try:
        tree = named("tree_needs")
        for _w, t in tree:
            re.compile(re.sub(r"@\d", "x", t))
        r = EvidenceRule(
            str(rule.get("what") or "a change"),
            pat(rule.get("changed")),
            pat(rule.get("title")),
            pat(rule.get("body")),
            tuple((w, re.compile(p)) for w, p in named("body_needs")),
            tuple((w, re.compile(p)) for w, p in named("body_refuses")),
            tuple((w, re.compile(p)) for w, p in named("pr_needs")),
            tree,
        )
    except (re.error, ValueError, AttributeError) as exc:
        raise ValueError(f"not an evidence rule ({exc}): {rule!r}") from None
    if not (r.body_needs or r.body_refuses or r.pr_needs or r.tree_needs):
        raise ValueError(f"not an evidence rule (it asks nothing): {rule!r}")
    return r


def _quote(m: re.Match) -> str:
    return " ".join(m.group(0).split())[:80]


def evidence(
    repo: str,
    head: str,
    paths: list[str],
    K: str,
    title: str,
    body: str,
    rules,
) -> list[dict]:
    """An item per rule of RULES (the key's) that applies to the PR (its changed PATHS, its TITLE and BODY) and misses
    a piece of the evidence it asks for."""
    rels = sorted(rel_path(p, K) for p in paths)
    tree: list[str] | None = None
    out = []
    for r in (evidence_rule(x) for x in rules or ()):
        if r.title and not r.title.search(title or ""):
            continue
        if r.body and not r.body.search(body or ""):
            continue
        if r.changed:
            groups: dict[tuple, str] = {}
            for p in rels:
                m = r.changed.search(p)
                if m:
                    groups.setdefault(m.groups(), p)
            if not groups:
                continue
        else:
            groups = {(): "PR description"}
        common = []
        for w, p in r.body_needs:
            if not p.search(body or ""):
                common.append(f"the description does not state {w}")
        for w, p in r.body_refuses:
            m = p.search(body or "")
            if m:
                common.append(f"the description says {w} (`{_quote(m)}`)")
        for w, p in r.pr_needs:
            if not any(p.search(x) for x in rels):
                common.append(f"the PR changes no {w}")
        for g, at in groups.items():
            missing = list(common)
            for w, t in r.tree_needs:
                p = re.compile(
                    re.sub(
                        r"@(\d)",
                        lambda m: (
                            re.escape(g[int(m.group(1)) - 1] or "")
                            if 0 < int(m.group(1)) <= len(g)
                            else m.group(0)
                        ),
                        t,
                    )
                )
                if tree is None:
                    tree = [rel_path(x, K) for x in _tree(repo, head)]
                if not any(p.search(x) for x in tree):
                    missing.append(f"the head has no {w}")
            if missing:
                out.append({"at": at, "what": f"{r.what}: " + "; ".join(missing)})
    return out


# --- prsize -----------------------------------------------------------------------------------------------------------


def owner_pattern(pattern: str) -> re.Pattern:
    """A CODEOWNERS pattern as GitHub reads it: a leading or inner slash anchors it at the root, a trailing slash makes
    it a folder, * and ? match within one folder, ** across folders; a pattern names a file or, when its last part has
    no wildcard, everything in the folder of that name."""
    anchored = pattern.startswith("/") or "/" in pattern.strip("/")
    body = pattern.strip("/")
    folder = pattern.endswith("/")
    rx, i = "", 0
    while i < len(body):
        if body.startswith("**/", i):
            rx, i = rx + "(?:.*/)?", i + 3
        elif body.startswith("**", i):
            rx, i = rx + ".*", i + 2
        elif body[i] == "*":
            rx, i = rx + "[^/]*", i + 1
        elif body[i] == "?":
            rx, i = rx + "[^/]", i + 1
        else:
            rx, i = rx + re.escape(body[i]), i + 1
    last = body.rsplit("/", 1)[-1]
    tail = "/.*" if folder else ("" if "*" in last or "?" in last else "(?:/.*)?")
    return re.compile(("^" if anchored else "^(?:.*/)?") + rx + tail + "$")


def owner_rules(text: str | None) -> list[tuple[re.Pattern, tuple]]:
    """A CODEOWNERS file's rules, in its order: (pattern, owners); a pattern with no owners unsets the ones before.
    A line that starts with # is a comment, and so is the rest of a line from a word that starts with #.
    """
    out = []
    for ln in (text or "").split("\n"):
        parts = ln.split()
        if not parts or parts[0].startswith("#"):
            continue
        owners = []
        for word in parts[1:]:
            if word.startswith("#"):
                break
            owners.append(word)
        out.append((owner_pattern(parts[0]), tuple(owners)))
    return out


def owners_of(path: str, rules) -> tuple:
    """PATH's owners: those of the last rule that matches it."""
    got: tuple = ()
    for p, who in rules:
        if p.match(path):
            got = who
    return got


def prsize(repo: str, mb: str, head: str, split_owners: int) -> list[dict]:
    """An item when the PR's changed files have more owners than SPLIT_OWNERS, naming the owners with the most files
    first."""
    files = _changed_files(repo, mb, head)
    rules = owner_rules(gitops.codeowners(repo, head))
    owners = collections.Counter(o for f in files for o in owners_of(f, rules))
    if len(owners) <= int(split_owners):
        return []
    top = [o for o, _n in owners.most_common(6)]
    more = f" +{len(owners) - len(top)}" if len(owners) > len(top) else ""
    return [
        {
            "at": "PR",
            "what": f"{len(files)} changed files of {len(owners)} owners (more than {split_owners}): "
            f"{', '.join(top)}{more}: ask for a split in the first round",
        }
    ]


# --- undonefixes ------------------------------------------------------------------------------------------------------

SHA = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{7,40}(?![0-9a-fA-F])")


def _words(text: str) -> str:
    return " ".join(text.split())


# The words of the languages read here that a rename leaves as they are.
KEYWORDS = frozenset(
    "and as assert async await break case catch class const continue def default del delete do elif else except "
    "False finally for from if import in is lambda new None not nullptr or pass raise return static struct switch "
    "this throw true True try using while with yield auto bool char double float int long void".split()
)
NAME_OR_STRING = re.compile(
    r"(\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')|\b[A-Za-z_]\w*\b"
)
# A line this long or longer that comes back with other names (and the same strings, numbers and syntax) was renamed;
# a shorter one (`return x`) could be any line.
RENAMED_CHARS = 20


def _shape(text: str) -> str:
    """A line's text with each name but the languages' words as `_`: a line and its renamed copy share it."""
    return NAME_OR_STRING.sub(
        lambda m: m.group(1) or (m.group(0) if m.group(0) in KEYWORDS else "_"),
        _words(text),
    )


def _again(texts) -> tuple[set, set]:
    """(words, shapes) of added TEXTS: the lines a removed line may come back as, as it is or renamed."""
    words = {_words(t) for t in texts}
    return words, {_shape(t) for t in words if len(t) >= RENAMED_CHARS}


def _kept(text: str, again: tuple[set, set]) -> bool:
    """Whether TEXT comes back among AGAIN (_again), as it is or renamed."""
    return text in again[0] or (len(text) >= RENAMED_CHARS and _shape(text) in again[1])


def _follow(lines: dict[int, str], hunks: list) -> tuple[dict[int, str], list[str]]:
    """LINES (line number -> text, whitespace collapsed) after a commit's HUNKS on their file (pr_lines.Hunk, in
    order): where each is then (with its text then), and the texts of those the commit removed. A line it removes and
    adds again elsewhere in the file, as it is or renamed (_shape), is followed, not removed.
    """
    again: dict[str, list] = collections.defaultdict(list)
    for h in hunks:
        for i, t in enumerate(h.added):
            w = _words(t)
            again[w].append((h.new + i, w))
            if len(w) >= RENAMED_CHARS:
                again[_shape(w)].append((h.new + i, w))
    out, gone, shift, j = {}, [], 0, 0
    for n, t in sorted(lines.items()):
        # The hunks wholly before line n move it by the lines they add less those they remove.
        while j < len(hunks) and n >= hunks[j].old + max(len(hunks[j].removed), 1):
            shift += len(hunks[j].added) - len(hunks[j].removed)
            j += 1
        h = hunks[j] if j < len(hunks) else None
        back = again.get(t) or (
            again.get(_shape(t)) if len(t) >= RENAMED_CHARS else None
        )
        if not (h and h.removed and n >= h.old):
            out[n + shift] = t
        elif back:
            m, w = back.pop(0)
            out[m] = w
        else:
            gone.append(t)
    return out, gone


def _patch(repo: str, *args: str) -> str:
    """git's diff or log (ARGS) as a patch pr_lines.patch_hunks reads, whatever the user's diff settings, whitespace
    changes aside."""
    return gitops.git(
        repo,
        "-c",
        "core.quotepath=false",
        "-c",
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        *args[:1],
        "-U0",
        "-w",
        "--no-color",
        "--no-ext-diff",
        *args[1:],
    )


def fix_changed(repo: str, fix: str, head: str, since: float) -> dict[str, dict]:
    """File -> later commit -> how many of the code lines commit FIX added to the file (a pr_lines.CODE file; blank and
    comment lines and whitespace changes aside) that commit changed, for the commits of HEAD's first-parent history
    after FIX that are no merge and were made after SINCE (seconds since the epoch). A line a commit moves, within
    its file or to another file it changes, as it is or renamed, is no change. A file not at HEAD is left out: its
    lines moved or went with it."""
    added = {}
    for p, f in patch_hunks(_patch(repo, "diff", f"{fix}^", fix)).items():
        got = {
            h.new + i: _words(t)
            for h in f["hunks"]
            for i, t in enumerate(h.added)
            if t.strip() and not is_comment(p, t)
        }
        if got and CODE.search(p):
            added[p] = got
    if not added:
        return {}
    at_head = gitops.git(
        repo,
        "-c",
        "core.quotepath=false",
        "ls-tree",
        "-r",
        "--name-only",
        head,
        "--",
        *added,
    ).split("\n")
    lines = {p: v for p, v in added.items() if p in set(at_head)}
    if not lines:
        return {}
    log = _patch(
        repo,
        "log",
        "--first-parent",
        "--diff-merges=first-parent",
        "--reverse",
        "--format=%x00%H %ct %P",
        f"{fix}..{head}",
        "--",
        *lines,
    )
    out: dict[str, dict] = {}
    whole: dict[str, tuple[set, set]] = {}
    for commit in log.split("\0")[1:]:
        top, _, text = commit.partition("\n")
        sha, when, *parents = top.split()
        for path, f in patch_hunks(text).items():
            if path not in lines:
                continue
            lines[path], gone = _follow(lines[path], f["hunks"])
            if not gone or len(parents) != 1 or int(when) <= since:
                continue
            if (
                sha not in whole
            ):  # a line moved to another file of the commit is no change
                whole[sha] = _again(
                    t
                    for g in patch_hunks(_patch(repo, "diff", f"{sha}^", sha)).values()
                    for h in g["hunks"]
                    for t in h.added
                )
            n = sum(1 for t in gone if not _kept(t, whole[sha]))
            if n:
                got = out.setdefault(path, {})
                got[sha] = got.get(sha, 0) + n
    return out


def _seconds(when: str) -> float:
    """An ISO time of GitHub's (2026-01-02T03:04:05Z) in seconds since the epoch; 0 when there is none."""
    try:
        return datetime.datetime.fromisoformat(when.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return 0.0


def undonefixes(repo: str, mb: str, head: str, K: str, data: dict) -> list[dict]:
    """A lead per commit of the PR (MB..HEAD, no merge) that a reply of a resolved thread of DATA (followups.read's)
    names, when a commit made after that reply changed code lines it added (fix_changed), at the first such thread.
    The fix may land in other files than the thread's, and each is followed."""
    commits = [
        c
        for c in gitops.git(repo, "rev-list", "--no-merges", f"{mb}..{head}").split(
            "\n"
        )
        if c
    ]
    out, seen = [], set()
    for t in data.get("threads") or []:
        if not t.get("isResolved") or not t.get("path"):
            continue
        cs = sorted(
            (t.get("comments") or {}).get("nodes") or [],
            key=lambda c: c.get("createdAt") or "",
        )
        for c in cs[1:]:
            for s in SHA.findall(c.get("body") or ""):
                hit = [x for x in commits if x.startswith(s)]
                if len(hit) != 1 or hit[0] in seen:
                    continue
                seen.add(hit[0])
                changed = fix_changed(
                    repo, hit[0], head, _seconds(c.get("createdAt") or "")
                )
                if not changed:
                    continue
                n = sum(sum(v.values()) for v in changed.values())
                where = "; ".join(
                    f"{rel_path(p, K)}: {sum(v.values())} by {', '.join(x[:10] for x in v)}"
                    for p, v in sorted(changed.items())[:3]
                ) + (f"; +{len(changed) - 3} files" if len(changed) > 3 else "")
                who = ((cs[0].get("author") or {}).get("login")) or "a reviewer"
                line = t.get("line") or t.get("originalLine")
                out.append(
                    {
                        "at": rel_path(t["path"], K) + (f":{line}" if line else ""),
                        "what": f"{who}'s resolved thread names {hit[0][:10]} as its fix; commits made after "
                        f"that reply changed {n} of the lines it added ({where})",
                    }
                )
    return out


# check -> (function of the run's context, one item, many items, the pass line)
LINE_CHECKS = {
    "evidence": (
        lambda c: evidence(
            c.repo, c.head, list(c.diff), c.K, *c.meta(), c.v["evidence_rules"]
        ),
        "change without its evidence",
        "changes without their evidence",
        "every change of a kind the repository names comes with the evidence it asks",
    ),
    "evidenceleads": (
        lambda c: evidence(
            c.repo, c.head, list(c.diff), c.K, *c.meta(), c.v["evidence_lead_rules"]
        ),
        "change that may lack its evidence",
        "changes that may lack their evidence",
        "no lead",
    ),
    "prsize": (
        lambda c: prsize(c.repo, c.mb, c.head, c.v["split_owners"]),
        "PR to split",
        "PRs to split",
        "files of no more owners than one review asks",
    ),
    "undonefixes": (
        lambda c: undonefixes(c.repo, c.mb, c.head, c.K, c.threads()),
        "agreed fix changed since",
        "agreed fixes changed since",
        "no agreed fix changed by a later commit",
    ),
}
