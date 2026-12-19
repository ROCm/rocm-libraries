# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Others' items and their rows: every item another reviewer raised on a PR, and every row and finding our last review
left open, has a row with a status in our review's table of prior items (`| Prior item | Status |`).

Items (`items`), from the PR's feedback (`from_github`: followups.read's; `from_files`: a draft's staged pr/ folder):
- each review thread another reviewer opened. The PR's owners, its author and its commits' authors, answer for it, so a
  thread one of them opened is no item; a bot's is none either, but Copilot's is. A thread the same reviewer opened
  again at the same place with the same first line is the same item;
- each numbered finding (`numbered`) of a review or conversation comment of another reviewer, a list that numbers them
  again (a summary at its end) counted once. A review that requests changes and numbers none is an item too, with no
  row of its own: a row that names its reviewer on its day carries it. A review or comment that numbers none and opens
  at a code location (`file.py:12 ...`) is one item for each reviewer and location. Copilot's review bodies (its
  overview) and bots' posts are none; our automated posts (the operator's login, reviewer_name.automated) neither,
  while the operator's hand-written ones count as anyone's;
- each numbered finding of an owner's comment that passes on a review made off the PR (`relayed`): it speaks of a
  review, and links none of the PR's reviews or comments, names none of its reviewers, gives no date of theirs, cites
  none of our findings (N<k>) and answers none of their numbered reviews or comments point by point (as many points as
  one of them has findings).
An item needs a row (`needed`) while it is open (its thread unresolved; its review's changes requested, with no later
approval or dismissal by that reviewer) and, on a follow-up, when it came after our last review. An item keeps the keys
a row that names it would cite (`keys_of`): its code location, by file name and line, its sections and codes, its
number (finding 3 and a row's "#3" or "item 3" of its day); and the files it is on (`files_of`).

Rows (`rows`): each row of the table splits at its semicolons into the reviewers it names (a login of the feedback, or
Copilot; in our own rows too: "Ours N2 + Copilot (11-20)"). The row's first part that names one starts a reviewer's
segment at its first name; a later part starts one where the reviewers it names ("alice", "alice, bob") come before a
date, a count, the colon that starts its gists, a dash or the part's end, a word or two before a date or count allowed
("Copilot review (11-06)"); any other part ("...; Copilot threads") adds gists to the segment before it. Each segment
has the dates it gives ("(11-18)", "(11-06 and 11-14)", "(10-06 → 10-15)"; none: any date) and the items it lists, the
most of: its gists (after the colon, or after its last date or count when it has no colon), split at ";" and at commas
but for a part that goes on the clause before it ("..., so ...", "..., which ..."), a gist with its own ×k listing k;
the code locations it cites (`file.py:12`, `:40`); the labels it names (§B.4, F-03, a range F-01–F-06,
"items 2, 4–5", "#2, #5", "#6–#8"). A segment that states no count lists at least one item, one of each reviewer it
names, one for each day it gives ("(10-29 and again 11-17)") and its labels on each of those days; a segment that counts
("×5", "16 more threads", "three comments", "the other open threads") lists only what it gives.

The rules (`unlisted`), each giving a sentence for what has no row:
- items: each item that needs a row takes one that a row naming its reviewer lists: a row that cites one of its keys
  first, then one that cites one of its files, then a row of its day, of a day off (a time near midnight), with no
  date; a row naming several reviewers lists one item of each of them first. A change request that numbers none needs
  a row naming its reviewer on its day;
- carry: each row of our last review that it did not close (`closed`), and whose status points to none of our findings
  the post names, has a row naming the same reviewers in the post;
- ours: each finding (N<k>) and follow-up (F<k>) our last review left open (`open_labels`) is named again in the post's
  rows, or carried by a row that pointed to it ("row N7").

The post gate runs them all (premises.check, by `check`: the post stops until each has a row); the draft lint runs the
first two on a first-pass draft (`lint`, flags under L-017; our own findings and follow-ups are the verifier's).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import pathlib
import re

from . import reviewer_name

# followups (the feedback reader, and how it reads a comment and its author) is imported at call time, where it is used:
# it imports tickets, which reads control as it loads, and control imports review, which imports this module through
# draft_lint, so an import that starts at control would meet control half loaded.

LESSON = "L-017"  # the draft lint's lesson for the prior rows
HEADER = "| Prior item"  # the table of prior items, by its header line
SHOWN = 6  # the items a sentence names

# A numbered finding opens a line: a labelled one ("Finding 3", "**F-03** —"), a numbered heading ("### 3."), or a
# numbered list item ("3. ", "3) ", "**3.** ") at the line's start (a sub-list's items are a finding's own points).
_LABELLED = re.compile(
    r"^ {0,3}(?:#{1,6} +|[-*+] +)?(?:\*\*)?(?:(?i:finding|issue|item|point|concern|problem|bug|question|suggestion"
    r"|nit) *#? *\d{1,3}\b|[A-Z]{1,2}-\d{1,3}\b)"
)
_HEADING = re.compile(r"^ {0,3}#{1,6} +(?:\*\*)?\d{1,3}[.)] ")
_NUMBERED = re.compile(r"^ ?(?:\*\*)?\d{1,3}[.)](?:\*\*)? +\S")
_FENCE = re.compile(r"^ {0,3}(?:```|~~~)")
# A list item's or heading's number
_NUMBER = re.compile(r"^ {0,3}(?:#{1,6} +)?(?:\*\*)?(\d{1,3})[.)]")
# A comment that opens at a code location
_AT_CODE = re.compile(r"^[\s*_`>-]{0,4}[\w./-]*[\w-]\.[A-Za-z0-9]{1,8}:\d+")
_SPAN = re.compile(r"`([^`\n]{3,})`")  # a code name a finding cites
_MARKUP = re.compile(r"[*_`#>]+")
# An owner's comment that answers a review on the PR: it links one of its reviews or comments, gives a day, or cites
# our findings
_REVIEW = re.compile(r"(?i)\breview")
_LINK = re.compile(r"#(?:pullrequestreview|issuecomment|discussion_r)-?\d+")
_DAY = re.compile(r"\b\d{4}-\d\d-\d\d\b")

# A row's counts, dates, code locations and labels
_TIMES = re.compile(r"×\s?(\d{1,4})")
_WORDS = {
    w: i
    for i, w in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
        "eighteen nineteen twenty".split(),
        2,
    )
}
_NOUNS = (
    r"(?:threads?|comments?|items?|findings?|points?|nits?|suggestions?|questions?|asks?|requests?|replies|concerns?|"
    r"issues?|problems?|gaps?|bugs?|notes?|remarks?)\b"
)
_COUNT = re.compile(
    r"(?i)\b(\d{1,4}|" + "|".join(_WORDS) + r")\s+(?:\S+\s+){0,2}?" + _NOUNS
)
# A count with no number: "other open threads", "earlier rounds' items"
_REST = re.compile(
    r"(?i)\b(?:other|remaining|rest of (?:the|its|their)|earlier|previous|prior|older|further)\s+(?:\S+\s+){0,2}?"
    + _NOUNS
)
# A comma part that goes on the clause before it ("..., so ...", "..., which ...") rather than starting an item
_JOIN = re.compile(
    r"(?i)^\s*(?:so|but|yet|nor|which|who|whose|while|whereas|because|as|then|since|though|although|when|where|if|"
    r"that|unless|until|once|after|before|e\.g\.|i\.e\.|via|with|without|per|plus|including|except|or|and)\b"
)
# ", and c" ends a list of three or more
_LIST_END = re.compile(r"(?i)^\s*(?:and|or)\b")
# A code location: a file name and a line
_LOC = re.compile(r"([\w./-]*[\w-]\.[A-Za-z0-9]{1,8}):(\d+)")
# A code span that names a file
_FILE = re.compile(r"[\w./-]*[\w-]\.[A-Za-z][A-Za-z0-9]{0,7}")
_LETTERS = re.compile(r"[A-Za-z]{2}")
_DATE = re.compile(r"(?<![\w-])(?:\d{4}-)?(\d\d)-(\d\d)(?![\w-])")
_TO = re.compile(r"\s*(?:→|->|–|—|…|\.\.|to|through)\s*")
# A date or count, before the gists of a row with no colon
_MARK = re.compile(r"\([^()]*\d\d-\d\d[^()]*\)|×\s?\d{1,4}")
_REF = re.compile(r"`(?:[^`\s]*[\w-]\.[A-Za-z0-9]{1,8})?:\d+(?:[-–]\d+)?`")
_SECTION = re.compile(r"§[A-Z]{1,2}\.\d{1,3}")
_CODE = re.compile(
    r"(?<![\w-])([A-Z]{1,2})-(\d{1,3})(?:\s*[–-]\s*(?:\1-)?(\d{1,3}))?(?![\w-])"
)
_NUMS = re.compile(
    r"(?i)\b(?:items?|findings?|points?|asks?|questions?|issues?|concerns?|nits?|suggestions?)\s+#?"
    r"(\d{1,3}(?:\s*(?:,|&|and|[–-]|to)\s*#?\d{1,3})*)(?![\w-])"
)
_RANGE = re.compile(r"(\d{1,3})(?:\s*(?:[–-]|to)\s*#?(\d{1,3}))?")
# Findings a row names by number: "#2, #5", "#6–#8"
_HASH = re.compile(r"(?<![\w#&/])#(\d{1,3})(?:\s*[–-]\s*#?(\d{1,3}))?(?![\w-])")
_OURS = re.compile(r"(?i)^\s*(?:ours?|our own)\b")
# Where the reviewers a part of a row names start its segment: between two names of a list ("alice, bob",
# "alice + Copilot"), and after the last, a date, a count, the colon before its gists, a dash or the part's end, or a
# word or two before a date or count ("Copilot review (11-06)", "alice §B.4 (11-06)")
_JOINER = re.compile(r"[`*_]*(?:['’]s)?\s*(?:,|\+|/|&|\band\b)\s*")
_HEAD_END = re.compile(
    r"[`*_]*(?:['’]s)?(?:\s*(?:\(|(?:\d{4}-)?\d\d-\d\d(?![\w-])|×\s?\d|:(?:\s|$)|[—–](?:\s|$)|-\s)|\s*$"
    r"|(?:\s+[^\s(:;]+){1,2}\s*(?:\(\s*(?:\d{4}-)?\d\d-\d\d|×\s?\d))"
)
# Our findings and follow-ups (N3, F2, a range N1–N5), a status pointing to them ("row N7", "rows N5–N7", "→ N1",
# "see N1"), and the words that close one
_OUR_LABEL = re.compile(r"\b([NF])(\d{1,3})\b(?:\s*[–-]\s*\1?(\d{1,3})\b)?")
_OUR_ROW = re.compile(r"[NF]\d{1,3}")
_POINTER = re.compile(
    r"(?:\brows?|\bsee|→|->)\s+(N\d{1,3}(?:\s*(?:[–-]|,|and)\s*N?\d{1,3})*)"
)
_CLOSING = re.compile(
    r"\b(?:FIXED|ADDRESSED|ANSWERED|RESOLVED|APPROVED|DEFERRED|MOOT|RETRACT(?:ED)?|N/A|DONE|VERIFIED|FILED|"
    r"DROPPED)\b|\b[A-Z][A-Z0-9]{1,9}-\d+\b"
)
# The closing words in any case, for a Follow-ups row's words: "F2 retracted last round"
_CLOSING_ANY_CASE = re.compile(_CLOSING.pattern, re.I)
_YELLOW_CLOSING = re.compile(r"\b(?:DEFERRED|MOOT|RETRACT(?:ED)?|N/A)\b")

# The passes of `_fill`: a cited key, a cited file, the same day, a day off, a row or item with no date; then any day
_DAYS = ("key", "file", 0, 1, None)
_ANY_DAY = (*_DAYS, "any")


@dataclasses.dataclass(frozen=True)
class Item:
    """One thing a reviewer raised: who, when (a GitHub time), what it is (for the sentences), whether it is open,
    whether it shares its reviewer's rows (a change request that numbers no findings) rather than needing its own, the
    keys (`keys_of`) a row that names it would cite and the files it is on (`files_of`).
    """

    who: str
    at: str
    what: str
    open: bool = False
    shares: bool = False
    keys: frozenset = frozenset()
    files: frozenset = frozenset()


@dataclasses.dataclass(frozen=True)
class Segment:
    """One reviewer's part of a row: the reviewers it names (canonical: `canon`), its dates ((first, last) MM-DD pairs;
    none: any date), the count it states (None: it counts none; 0: a count with no number, "other threads"), how many
    items it lists, the keys (`keys_of`) and files (`files_of`) it cites, its first cell and its status.
    """

    names: frozenset
    dates: tuple
    stated: int | None
    listed: int
    keys: frozenset
    cell: str
    status: str
    files: frozenset = frozenset()


class ItemsStop(Exception):
    """The items premise failed: its lines, the stop line last."""


# --- primitives -------------------------------------------------------------------------------------------------------


def canon(login: str) -> str:
    """A reviewer as rows name them: Copilot by that name (followups._copilot), anyone else by their login, in lower
    case."""
    from . import followups

    return "copilot" if followups._copilot(login or "") else (login or "").lower()


def _gist(line: str, cut: int = 80) -> str:
    one = " ".join(_MARKUP.sub("", line).split())
    return one if len(one) <= cut else one[: cut - 1] + "…"


def _once(found: list[tuple[str, int | None, set]]) -> list[str]:
    """Findings (gist, number, code names) counted once: where the numbering starts again (a summary list at the end),
    a finding that cites a code name a finding of a later list cites is that finding."""
    lists: list[list] = []
    for f in found:
        if not lists or (
            f[1] is not None
            and lists[-1][-1][1] is not None
            and f[1] <= lists[-1][-1][1]
        ):
            lists.append([])
        lists[-1].append(f)
    out = []
    for i, group in enumerate(lists):
        later = set().union(*(f[2] for g in lists[i + 1 :] for f in g))
        out += [f[0] for f in group if not f[2] & later]
    return out


def numbered(text: str) -> list[str]:
    """The numbered findings of a review or comment, each as its line's gist, outside code blocks and quotes; [] when it
    numbers fewer than two. Labelled findings count first, then numbered headings, then numbered list items: the first
    kind it has two or more of are its findings, each once (`_once`)."""
    from . import followups

    # labelled, headings, list items: [gist, number, code names]
    kinds: tuple[list, list, list] = ([], [], [])
    fence, cur = False, None
    for line in followups._plain(text).splitlines():
        if _FENCE.match(line):
            fence = not fence
            continue
        if fence:
            continue
        kind = (
            0
            if _LABELLED.match(line)
            else 1 if _HEADING.match(line) else 2 if _NUMBERED.match(line) else None
        )
        if kind is None:
            if line.lstrip().startswith("#"):
                cur = None  # a heading ends a finding
            elif cur is not None:
                cur[2] |= set(_SPAN.findall(line))
            continue
        number = _NUMBER.match(line)
        cur = [
            _gist(line),
            int(number[1]) if number else None,
            set(_SPAN.findall(line)),
        ]
        kinds[kind].append(cur)
    found = next((f for f in kinds if len(f) >= 2), [])
    return _once([tuple(f) for f in found])


def _names_rx(names) -> re.Pattern:
    alts = sorted(
        {re.escape(x) for x in names if x} | {"copilot"}, key=len, reverse=True
    )
    return re.compile(r"(?<![\w-])@?(" + "|".join(alts) + r")(?![\w-])", re.I)


def relayed(body: str, at: str, fb: dict) -> bool:
    """Whether an owner's comment, made at `at`, passes on a review made off the PR: it speaks of a review, and neither
    links one of the PR's reviews or comments, names (or @-mentions) one of its reviewers, Copilot or the operator, gives
    the day of one of their reviews or comments, cites our findings (N<k>), nor numbers as many points as one of their
    reviews or comments numbers findings, as an answer to a review on the PR does."""
    from . import followups

    text = followups._plain(body)
    if not _REVIEW.search(text) or _LINK.search(text):
        return False
    owners = {o.lower() for o in fb["owners"]}
    earlier = [
        x
        for x in fb["threads"] + fb["posts"]
        if x["at"] < at and x["who"].lower() not in owners
    ]
    if _names_rx({x["who"] for x in earlier} | {fb.get("me") or ""}).search(text):
        return False
    if {x["at"][:10] for x in earlier} & set(_DAY.findall(text)):
        return False
    if any(m[1] == "N" for m in _OUR_LABEL.finditer(text)):
        return False
    points = len(numbered(body))
    return not (
        points
        and any(
            len(numbered(x["body"])) == points
            for x in earlier
            if "body" in x and not x["bot"]
        )
    )


def _first_line(text: str) -> str:
    from . import followups

    return next((x for x in followups._plain(text).splitlines() if x.strip()), "")[:200]


def items(fb: dict) -> list[Item]:
    """The items of the PR's feedback (`from_github`, `from_files`), oldest first: see the module's docstring."""
    from . import followups

    owners = {o.lower() for o in fb["owners"]}
    out = []
    # A thread opened again by the same reviewer, at the same place with the same words, is the same item: open while
    # one of them is, as new as the newest.
    same: dict[tuple, Item] = {}
    for t in sorted(fb["threads"], key=lambda t: t["at"]):
        who = t["who"]
        if who.lower() in owners or (t["bot"] and canon(who) != "copilot"):
            continue
        first = _first_line(t.get("text") or "")
        keys = frozenset(keys_of(t["where"]) | keys_of(first))
        files = frozenset(files_of(t["where"]) | files_of(first))
        item = Item(
            who,
            t["at"],
            f"thread `{t['where']}`",
            not t["resolved"],
            keys=keys,
            files=files,
        )
        key = (canon(who), t["where"], _gist(first).lower() or t["at"])
        if key in same:
            item = dataclasses.replace(item, open=item.open or same[key].open)
        same[key] = item
    out += same.values()
    # A reviewer's changes requested stand until their next approval or dismissal.
    latest: dict[str, dict] = {}
    for p in sorted(fb["posts"], key=lambda p: p["at"]):
        if p["kind"] == "review" and p["state"] in (
            "APPROVED",
            "CHANGES_REQUESTED",
            "DISMISSED",
        ):
            latest[p["who"].lower()] = p
    at_code: dict[tuple, Item] = {}
    for p in sorted(fb["posts"], key=lambda p: p["at"]):
        who = p["who"]
        if p["bot"] or canon(who) == "copilot":
            continue
        found = numbered(p["body"])
        if who.lower() in owners:
            if found and relayed(p["body"], p["at"], fb):
                out += [
                    Item(
                        who,
                        p["at"],
                        f"finding {i} relayed in a comment: {f}",
                        **_ties(f),
                    )
                    for i, f in enumerate(found, 1)
                ]
            continue
        changes = p["kind"] == "review" and p["state"] == "CHANGES_REQUESTED"
        standing = changes and latest.get(who.lower()) is p
        text = followups._plain(p["body"])
        if found:
            out += [
                Item(
                    who, p["at"], f"{p['kind']} finding {i}: {f}", standing, **_ties(f)
                )
                for i, f in enumerate(found, 1)
            ]
        elif changes:
            out.append(
                Item(
                    who,
                    p["at"],
                    f"changes requested: {_gist(text)}",
                    standing,
                    shares=True,
                )
            )
        elif _AT_CODE.match(_first_line(p["body"])):
            # a finding posted in the conversation, opening at its code location: one item per reviewer and location
            line = _first_line(p["body"])
            where = _LOC.search(line)
            at_code[(canon(who), f"{where[1].rsplit('/', 1)[-1]}:{where[2]}")] = Item(
                who, p["at"], f"{p['kind']} at {_gist(line, 60)}", **_ties(line)
            )
    return sorted(out + list(at_code.values()), key=lambda x: x.at)


def needed(found: list[Item], since: str | None) -> list[Item]:
    """The items that need a row: the open ones, and on a follow-up (`since`: when our last review was made) every one
    raised after it."""
    return [x for x in found if x.open or (since is not None and x.at > since)]


def _split(text: str, sep: str) -> list[str]:
    """TEXT split at each SEP outside code spans and parentheses."""
    out, cur, depth, code = [], [], 0, False
    for ch in text:
        if ch == "`":
            code = not code
        elif not code and ch == "(":
            depth += 1
        elif not code and ch == ")":
            depth = max(0, depth - 1)
        if ch == sep and not code and not depth:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    return out + ["".join(cur)]


def _colon(text: str, start: int) -> int:
    """Where the colon that starts a row's gists is, at or after `start` (one followed by a space or the end, outside
    code spans and parentheses), else -1."""
    depth, code = 0, False
    for i, ch in enumerate(text):
        if ch == "`":
            code = not code
        elif not code and ch == "(":
            depth += 1
        elif not code and ch == ")":
            depth = max(0, depth - 1)
        elif (
            ch == ":"
            and i >= start
            and not code
            and not depth
            and text[i + 1 : i + 2] in ("", " ")
        ):
            return i
    return -1


def _md(month: str, day: str) -> str | None:
    try:
        dt.date(2000, int(month), int(day))
    except ValueError:
        return None
    return f"{month}-{day}"


def dates(text: str) -> tuple:
    """The dates TEXT gives, as (first, last) MM-DD pairs: one day each, or a range ("10-06 → 10-15", "10-19 to 11-03",
    "10-18…10-27"); a full date (2026-11-18) gives its month and day."""
    found = [(m, _md(m[1], m[2])) for m in _DATE.finditer(text)]
    found = [(m, d) for m, d in found if d]
    out, i = [], 0
    while i < len(found):
        (m, lo), nxt = found[i], found[i + 1] if i + 1 < len(found) else None
        if nxt and _TO.fullmatch(text[m.end() : nxt[0].start()]):
            out.append((lo, nxt[1]))
            i += 2
        else:
            out.append((lo, lo))
            i += 1
    return tuple(out)


def _stated(text: str) -> int | None:
    """The count TEXT states: its ×N, else its counts in words ("16 more threads", "three comments"), else 0 for a count
    with no number ("other open threads"); None when it states none."""
    times = [int(x) for x in _TIMES.findall(text)]
    if times:
        return sum(times)
    counts = [
        int(x) if x.isdigit() else _WORDS[x.lower()]
        for x in (m[1] for m in _COUNT.finditer(text))
    ]
    if counts:
        return sum(counts)
    return 0 if _REST.search(text) else None


def _range(a: str, b: str | None) -> range:
    hi = int(b) if b and 0 <= int(b) - int(a) <= 200 else int(a)
    return range(int(a), hi + 1)


def _labels(text: str) -> set[str]:
    out = set(_SECTION.findall(text))
    for m in _CODE.finditer(text):
        out |= {f"{m[1]}-{k}" for k in _range(m[2], m[3])}
    for m in _NUMS.finditer(text):
        for a, b in _RANGE.findall(m[1]):
            out |= {f"#{k}" for k in _range(a, b)}
    for m in _HASH.finditer(text):
        out |= {f"#{k}" for k in _range(m[1], m[2])}
    return out


def labels(text: str) -> int:
    """How many items a text names by label: checklist sections (§B.4), codes (F-03) and numbered items ("items 2, 4",
    "Asks 1–2", "#2, #5"), each of a range (F-01–F-06, "items 1–5", "#6–#8") its own."""
    return len(_labels(text))


def keys_of(text: str) -> set[str]:
    """The keys that tie an item to a row that names it: the code locations TEXT gives, by file name and line
    (`corpus.py:280`), its checklist sections (§B.4), codes (F-03) and numbered items (#3: "items 3–4", "#3"; a finding
    numbered "3." has it), a number tying only within a day (`_fill`)."""
    locs = {f"{m[1].rsplit('/', 1)[-1]}:{m[2]}" for m in _LOC.finditer(text)}
    number = _NUMBER.match(text)
    return locs | _labels(text) | ({f"#{int(number[1])}"} if number else set())


def files_of(text: str) -> set[str]:
    """The files TEXT names, by file name: its code locations' (`corpus.py:280`), its code spans that name one
    (`corpus.py`), or TEXT itself when it is a file's path."""
    found = {m[1] for m in _LOC.finditer(text)} | {
        x for x in _SPAN.findall(text) if _FILE.fullmatch(x)
    }
    if _FILE.fullmatch(text.strip()):
        found.add(text.strip())
    return {x.rsplit("/", 1)[-1] for x in found}


def _ties(text: str) -> dict:
    """An item's keys and files, from the text that raises it."""
    return {"keys": frozenset(keys_of(text)), "files": frozenset(files_of(text))}


def _parts(gist: str) -> list[str]:
    """A row's gist split at its commas into the items it lists: a part that goes on the clause before it ("..., so
    ...", "..., which ...") stays with it, but for the "and" or "or" that ends a list of three or more.
    """
    out: list[str] = []
    pieces = [p for p in _split(gist, ",") if p.strip()]
    for i, p in enumerate(pieces):
        ends_list = i == len(pieces) - 1 and len(pieces) >= 3 and _LIST_END.match(p)
        if out and _JOIN.match(p) and not ends_list:
            out[-1] += "," + p
        else:
            out.append(p)
    return out


def _says(part: str, rx: re.Pattern) -> bool:
    """Whether a part of a row's gists says something of its own: words left once the reviewers it names, its dates,
    counts, labels and code locations are taken out, and it is not our own ("ours", "our N1").
    """
    if _OURS.match(part):
        return False
    rest = part
    for drop in (rx, _DATE, _TIMES, _SECTION, _CODE, _REF, _LOC):
        rest = drop.sub(" ", rest)
    return bool(_LETTERS.search(rest))


def _segment(
    names: set, head: str, gists: list[str], cell: str, status: str, rx: re.Pattern
) -> Segment:
    parts = [p for g in gists for p in _parts(g)]
    counted = [p for p in parts if _stated(p) is not None and not _TIMES.search(p)]
    text = " ".join([head, *gists])
    stated = _stated(head)
    if stated is None and counted:
        stated = _stated(" ".join(counted))
    listed = max(
        sum(
            max(1, sum(int(x) for x in _TIMES.findall(p)))
            for p in parts
            if p not in counted and _says(p, rx)
        ),
        len(set(_REF.findall(text))),
        labels(text),
    )
    if (
        stated is None
    ):  # one item at least, one of each reviewer named, one for each day given, each label on each day
        days = {lo for lo, hi in dates(head) if lo == hi}
        listed = max(listed, 1, len(names), len(days), labels(text) * len(days))
    elif stated == 1:
        listed = max(listed, 1)
    keys, files = frozenset(keys_of(text)), frozenset(files_of(text))
    return Segment(
        frozenset(names), dates(head), stated, listed, keys, cell, status, files
    )


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def table(body: str) -> list[tuple[str, str]]:
    """The table of prior items' rows in BODY (its first one): (first cell, status cell) each."""
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(HEADER):
            out = []
            for row in lines[i + 2 :]:
                if not row.startswith("|"):
                    break
                cells = _cells(row)
                out.append((cells[0], cells[1] if len(cells) > 1 else ""))
            return out
    return []


def _head(part: str, rx: re.Pattern, first: bool) -> re.Match | None:
    """The name a part of a row starts its reviewer's segment at: in the row's first part that names one (`first`), its
    first name; in a later part, the first that, with the names listed after it, comes before a date, a count, the
    colon before its gists, a dash or the part's end (`_HEAD_END`). None: the part starts no segment.
    """
    found = list(rx.finditer(part))
    if first or not found:
        return found[0] if found else None
    for i, m in enumerate(found):
        last = i
        while last + 1 < len(found) and _JOINER.fullmatch(
            part[found[last].end() : found[last + 1].start()]
        ):
            last += 1
        if _HEAD_END.match(part, found[last].end()):
            return m
    return None


def rows(body: str, names) -> list[Segment]:
    """The reviewers' segments of BODY's table of prior items, `names` the logins a row may name (Copilot always): each
    row split at its semicolons, a part whose reviewers head it (`_head`) starting a segment (its head runs to the colon
    that starts its gists, or to its last date or count when it has no colon), any other part adding a gist to the
    segment before it unless it is our own ("our N1–N5")."""
    rx, out = _names_rx(names), []
    for cell, status in table(body):
        segs: list[list] = []
        for part in _split(cell.replace("**", ""), ";"):
            m = _head(part, rx, not segs)
            if not m:
                if segs and not _OURS.match(part):
                    segs[-1][2].append(part)
                continue
            colon = _colon(part, m.end())
            if colon < 0:
                cut = max(
                    (x.end() for x in _MARK.finditer(part, m.end())), default=m.end()
                )
                head, gists = part[m.start() : cut], [part[cut:]]
            else:
                head, gists = part[m.start() : colon], [part[colon + 1 :]]
            names = {
                canon(x[1])
                for x in rx.finditer(part, m.start(), len(part) if colon < 0 else colon)
            }
            segs.append([names, head, gists])
        out += [_segment(*s, cell, status, rx) for s in segs]
    return out


def closed(status: str) -> bool:
    """Whether a row's status closes it: 🟢 or ⚪; a 🟡 that defers it, finds it moot, retracts it or finds it not
    applicable; with no light, a closing word (FIXED, ANSWERED, ...) and no OPEN."""
    s = status.replace("**", "").strip()
    first = s.split("<br>")[0]
    if s.startswith(("🟢", "⚪")):
        return True
    if s.startswith(("🔴", "🟠")):
        return False
    if s.startswith("🟡"):
        return bool(_YELLOW_CLOSING.search(first)) and "OPEN" not in first
    return bool(_CLOSING.search(first)) and "OPEN" not in first


def our_labels(text: str) -> list[str]:
    """Our findings' and follow-ups' labels TEXT names (N3, F2), a range (N1–N5) each of its own."""
    out = []
    for m in _OUR_LABEL.finditer(text):
        a = int(m[2])
        b = int(m[3]) if m[3] and 0 <= int(m[3]) - a <= 200 else a
        out += [f"{m[1]}{k}" for k in range(a, b + 1)]
    return out


def open_labels(body: str) -> list[tuple[str, frozenset, frozenset]]:
    """Our findings and follow-ups that a review of ours (BODY) left open, each as (its label, the labels that name it
    too, the first cells of the rows that point to it): its finding and follow-up rows (| N3 | 🟠 | ...), with the rows
    whose status points to them ("row N3", "rows N5–N7", "→ N3", "see N3"); our own prior rows it did not close
    (`closed`), with the findings their status points to; and the follow-ups its Follow-ups row names with no closing
    word. A label one row leaves open stays open."""
    lines = [_cells(x) for x in body.splitlines() if x.startswith("|")]
    lines = [(c[0].replace("**", ""), c[1] if len(c) > 1 else "") for c in lines]
    pointing: dict[str, set] = {}
    for first, status in lines:
        for lab in _pointed(status):
            pointing.setdefault(lab, set()).add(first)
    opened: dict[str, set] = {}
    for first, status in lines:
        if _OUR_ROW.fullmatch(first):
            opened.setdefault(first, set())
        elif _OURS.match(first) and not closed(status):
            for lab in our_labels(first):
                opened.setdefault(lab, set()).update(_pointed(status))
        elif first.startswith("Follow-ups"):
            for part in re.split(r"<br>|;", status):
                for lab in our_labels(part):
                    if lab.startswith("F") and not _CLOSING_ANY_CASE.search(part):
                        opened.setdefault(lab, set())
    return [
        (lab, frozenset({lab} | also), frozenset(pointing.get(lab, ())))
        for lab, also in sorted(opened.items(), key=lambda x: (x[0][0], int(x[0][1:])))
    ]


def named_labels(body: str) -> set[str]:
    """Our labels the table rows of BODY name, anywhere in a row."""
    return {
        lab
        for line in body.splitlines()
        if line.startswith("|")
        for lab in our_labels(line)
    }


# --- the rules --------------------------------------------------------------------------------------------------------


def _day(md: str) -> int:
    return dt.date(2000, int(md[:2]), int(md[3:])).toordinal()


def _overlap(a: tuple, b: tuple, slack: int) -> bool:
    return any(
        _day(x[0]) - slack <= _day(y[1]) and _day(y[0]) - slack <= _day(x[1])
        for x in a
        for y in b
    )


def _covers(seg: Segment, who: str, day: str) -> bool:
    """Whether a segment names `who` on `day` (a day off counts; a segment with no date, any day)."""
    return canon(who) in seg.names and (
        not seg.dates or _overlap(((day, day),), seg.dates, 1)
    )


def _caps(segs: list[Segment]) -> list[dict]:
    """What the segments list, for `_fill`: a segment that names several reviewers lists one item of each first, when
    it lists as many, then the rest for any of them."""
    out = []
    for s in segs:
        base = {"dates": s.dates, "keys": s.keys, "files": s.files}
        if len(s.names) > 1 and s.listed >= len(s.names):
            out += [
                {**base, "names": frozenset({x}), "left": 1} for x in sorted(s.names)
            ]
            out.append({**base, "names": s.names, "left": s.listed - len(s.names)})
        else:
            out.append({**base, "names": s.names, "left": s.listed})
    return out


def _fill(needs: list[dict], caps: list[dict], passes: tuple) -> None:
    """Take each need's count ("left") from the caps ("left": what they list) of its reviewer, pass by pass: a cap
    citing one of the need's keys ("key") or files ("file"), the same dates (0), a day off (1), a cap or need with no
    date (None), any dates ("any")."""
    for slack in passes:
        for need in needs:
            for cap in caps:
                if need["left"] <= 0:
                    break
                if cap["left"] <= 0 or not need["names"] & cap["names"]:
                    continue
                if slack in ("key", "file"):
                    shared = need[f"{slack}s"] & cap[f"{slack}s"]
                    if not shared:
                        continue
                    dated = need["dates"] and cap["dates"]
                    if (
                        dated
                        and all(k.startswith("#") for k in shared)
                        and not _overlap(need["dates"], cap["dates"], 1)
                    ):
                        continue  # a finding's number ties within its day
                elif slack is None:
                    if need["dates"] and cap["dates"]:
                        continue
                elif slack != "any" and not (
                    need["dates"]
                    and cap["dates"]
                    and _overlap(need["dates"], cap["dates"], slack)
                ):
                    continue
                take = min(need["left"], cap["left"])
                need["left"], cap["left"] = need["left"] - take, cap["left"] - take


def _word(status: str) -> str:
    return " ".join(status.replace("**", "").split("<br>")[0].split()[:3])


def known(fb: dict) -> set[str]:
    """The logins a row may name: every author of the feedback, and its owners."""
    return {x["who"] for x in fb["threads"] + fb["posts"]} | set(fb["owners"])


def _items_rule(segs: list[Segment], want: list[Item]) -> list[str]:
    needs = [
        dict(
            names=frozenset({canon(x.who)}),
            dates=((x.at[5:10],) * 2,),
            keys=x.keys,
            files=x.files,
            left=1,
            i=i,
        )
        for i, x in enumerate(want)
        if not x.shares
    ]
    _fill(needs, _caps(segs), _DAYS)
    missing = {k["i"] for k in needs if k["left"] > 0}
    missing |= {
        i
        for i, x in enumerate(want)
        if x.shares and not any(_covers(s, x.who, x.at[5:10]) for s in segs)
    }
    by_day: dict[tuple, list[int]] = {}
    for i, x in enumerate(want):
        by_day.setdefault((x.who, x.at[5:10]), []).append(i)
    out = []
    for (who, day), idx in by_day.items():
        gone = [want[i] for i in idx if i in missing]
        if not gone:
            continue
        shown = "; ".join(x.what + (" (open)" if x.open else "") for x in gone[:SHOWN])
        more = f"; and {len(gone) - SHOWN} more" if len(gone) > SHOWN else ""
        counts = any(
            _covers(s, who, day) and s.stated is not None and s.listed < (s.stated or 1)
            for s in segs
        )
        hint = (
            "; a row that names them counts items without listing them"
            if counts
            else ""
        )
        out.append(
            f"{who} ({day}): {len(gone)} of {len(idx)} item(s) that need a row have none: {shown}{more}{hint}"
        )
    return out


def _pointed(status: str) -> set[str]:
    """Our findings a row's status points to ("row N7", "rows N5–N7", "→ N1", "see N1")."""
    return {lab for m in _POINTER.finditer(status) for lab in our_labels(m[1])}


def _carry_rule(segs: list[Segment], old: list[Segment], post: str) -> list[str]:
    named = named_labels(post)
    old = [s for s in old if not closed(s.status) and not _pointed(s.status) & named]
    carried = [
        {
            "names": s.names,
            "dates": s.dates,
            "keys": s.keys,
            "files": s.files,
            "left": 1,
        }
        for s in old
    ]
    _fill(
        carried,
        _caps([dataclasses.replace(s, listed=max(s.listed, 1)) for s in segs]),
        _ANY_DAY,
    )
    return [
        f'our last review\'s row "{_gist(s.cell, 70)}" ({_word(s.status)}) has no row in the post'
        for s, c in zip(old, carried)
        if c["left"] > 0
    ]


def _ours_rule(post: str, previous: str) -> list[str]:
    named = named_labels(post)
    firsts = {
        _cells(x)[0].replace("**", "") for x in post.splitlines() if x.startswith("|")
    }
    missing = [
        lab
        for lab, also, cells in open_labels(previous)
        if not (also & named or cells & firsts)
    ]
    return (
        [f"our last review left {', '.join(missing)} open; the post does not name them"]
        if missing
        else []
    )


def unlisted(
    post: str, fb: dict, previous: str, since: str | None, ours: bool = True
) -> list[str]:
    """What POST's table of prior items leaves without a row, one sentence each (none: every item has its row): the
    items of the feedback `fb` that need one (`needed`, `since` our last review's time, None before our first), then the
    rows of our last review (`previous`, "" for none) it left open, then, with `ours`, our findings and follow-ups it
    left open (see the module's docstring)."""
    names = known(fb)
    segs = rows(post, names)
    out = _items_rule(segs, needed(items(fb), since))
    if previous:
        out += _carry_rule(segs, rows(previous, names), post)
        if ours:
            out += _ours_rule(post, previous)
    return out


# --- reading the feedback ---------------------------------------------------------------------------------------------


def _where(t: dict) -> str:
    line = t.get("line") or t.get("originalLine")
    return f"{t.get('path') or '-'}:{line}" if line else t.get("path") or "-"


def from_github(data: dict, me: str = "") -> dict:
    """followups.read's feedback (`data`), shaped for `items`: the owners (author and commits' authors), each thread's
    opener and state, and the reviews and comments, our automated posts (`me`, the operator's login, and
    reviewer_name.automated) left out."""
    from . import followups

    threads = []
    for t in data.get("threads") or []:
        nodes = (t.get("comments") or {}).get("nodes") or []
        if not nodes:
            continue
        first = min(nodes, key=lambda c: c.get("createdAt") or "")
        author = first.get("author") or {}
        who = author.get("login") or "ghost"
        threads.append(
            {
                "who": who,
                "bot": followups._bot(who, author.get("__typename")),
                "at": first.get("createdAt") or "",
                "resolved": bool(t.get("isResolved")),
                "where": _where(t),
                "text": first.get("body") or "",
            }
        )
    posts = [
        {
            "who": r.get("login") or "ghost",
            "bot": followups._bot(r.get("login") or "ghost", r.get("type")),
            "kind": kind,
            "state": r.get("state") or "",
            "at": r.get("at") or "",
            "body": r.get("body") or "",
        }
        for kind, got in (
            ("review", data.get("reviews")),
            ("comment", data.get("comments")),
        )
        for r in got or []
        if not (
            me and r.get("login") == me and reviewer_name.automated(r.get("body") or "")
        )
    ]
    owners = {data.get("author") or ""} | {
        c.get("login") or "" for c in data.get("commits") or []
    }
    return {"owners": owners - {""}, "me": me, "threads": threads, "posts": posts}


def _read(p: pathlib.Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _sections(text: str, head: str) -> list[tuple[re.Match, str]]:
    """The sections of a staged file that start at a line matching HEAD (anchored): (its match, its body)."""
    rx, out = re.compile(head), []
    for line in text.splitlines():
        m = rx.fullmatch(line)
        if m:
            out.append((m, []))
        elif out:
            out[-1][1].append(line)
    return [(m, "\n".join(body)) for m, body in out]


def from_files(pr: pathlib.Path) -> dict:
    """A draft's staged feedback (worker/fetch_pr.py's pr/ folder: meta.md, threads.md, reviews.md, comments.md),
    shaped for `items`. The staging leaves the operator's own reviews, comments and thread comments out, and names the
    author alone. A thread whose heading (`## file:line [OPEN]`) gives no status is open.
    """
    from . import followups

    meta = _read(pr / "meta.md")
    author = re.search(r"^- Author: @?(\S+)", meta, re.M)
    me = re.search(r"^- Operator: @?(\S+)", meta, re.M)
    threads = []
    for m, body in _sections(
        _read(pr / "threads.md"), r"## (\S+:\S+)(?: \[([^\]]+)\])?"
    ):
        comments = _sections(body, r"### @(\S+) \(([^)]+)\)")
        if comments:
            first, text = comments[0]
            threads.append(
                {
                    "who": first[1],
                    "bot": followups._bot(first[1], None),
                    "at": first[2],
                    "resolved": (m[2] or "").startswith("RESOLVED"),
                    "where": m[1],
                    "text": text,
                }
            )
    posts = [
        {
            "who": m[1],
            "bot": followups._bot(m[1], None),
            "kind": "review",
            "state": m[2],
            "at": m[3],
            "body": body,
        }
        for m, body in _sections(
            _read(pr / "reviews.md"), r"## @(\S+) (\w+) at \S+ \(([^)]+)\)"
        )
    ] + [
        {
            "who": m[1],
            "bot": followups._bot(m[1], None),
            "kind": "comment",
            "state": "",
            "at": m[2],
            "body": body,
        }
        for m, body in _sections(_read(pr / "comments.md"), r"## @(\S+) \(([^)]+)\)")
    ]
    return {
        "owners": {author[1]} if author else set(),
        "me": me[1] if me else "",
        "threads": threads,
        "posts": posts,
    }


def staged_ours(text: str) -> tuple[str, str | None]:
    """pr/ours.md (draft_stage.stage_ours): our last review's body and when it was posted or kept unposted; ("", None)
    when none is staged."""
    when = re.search(r"^- (?:Posted|Kept unposted): (\S+)", text, re.M)
    body = text.partition("\n## Review\n")[2]
    return (body, when[1] if when else None) if body.strip() else ("", None)


def read(cfg: dict, st: dict, store, n: int) -> tuple[dict, str, str | None]:
    """PR n's feedback (followups.read, `from_github`), our last review's body (post.our_last_review; "" for none) and
    when it was made (plan.last_review; None before our first)."""
    from . import config, followups, plan, post

    rec = (st.get("prs") or {}).get(str(n)) or {}
    previous = post.our_last_review(cfg, n, rec.get("ours"))[0]
    since = plan.last_review(cfg, st, store, n)[1]
    return (
        from_github(followups.read(cfg, n), config.operator_login(cfg)),
        previous,
        since,
    )


# --- the gate and the lint --------------------------------------------------------------------------------------------


def check(cfg: dict, st: dict, store, n: int, text: str) -> list[str]:
    """The items premise of a post (premises.check): its line when every item has a row (none when no item needs one
    and we have no review before); ItemsStop, the sentences of what has none, then the stop line, otherwise.
    """
    fb, previous, since = read(cfg, st, store, n)
    want = needed(items(fb), since)
    if not want and not previous:
        return []
    missing = unlisted(text, fb, previous, since)
    line = (
        f"== items (rkmon_lib/item_rows.py): {len(want)} item(s) of others need a row, "
        + (
            f"the open ones and those since our last review ({since})"
            if since
            else "the open ones (no review of ours)"
        )
        + ("; our last review's open rows and findings carried" if previous else "")
    )
    if not missing:
        return [line]
    raise ItemsStop(
        line,
        *(f"   {x}" for x in missing),
        f"premise: {len(missing)} of the above have no row with a status: give each item a row of its own, or a gist "
        'of its own in a grouped row ("<login> (<MM-DD>) ×N: a; b; c"), and carry each row and finding our last review '
        "left open: stop",
    )


def lint(ws: pathlib.Path) -> list[tuple[str, str]]:
    """The draft lint's flags for the draft in folder `ws` (review_agent.md, its staged pr/ folder): (LESSON, what) for
    each sentence of `unlisted`, our own findings and follow-ups left to the verifier.
    """
    draft = _read(ws / "review_agent.md")
    if not draft.strip():
        return []
    previous, since = staged_ours(_read(ws / "pr" / "ours.md"))
    return [
        (LESSON, x)
        for x in unlisted(draft, from_files(ws / "pr"), previous, since, ours=False)
    ]
