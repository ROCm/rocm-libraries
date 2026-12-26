# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Claims a review backs with a run, and follow-ups that are the PR's own items, checked on a review's text: the post
(`check`, the post gate's claims premise) and a first-pass draft (`lint`, rk draft-lint).

A review's rows (`rows`): each row of its table of prior items (`| Prior item | Status |`), with its status's first
segment (the light, the status word, a SHA) and its points (each later `<br>` part), and each row of its findings
tables (`| N<k> | <light> | file:line | finding |`, F<k> for a follow-up), with its title and points. The special rows
(Bots / CI, Our checks, Code quality, Reviews and threads, Reviewers, Approvals, Follow-ups) give CI's, our checks' and
the approvals' own state and are left out. Code spans and quotations are names and others' words, not claims; a point
that starts with "fix:" is advice.

A run (`ran`): a mark that names one ("(ran)", "(ran: probe)", "(read: CI logs)", not "(no run)"), a run's result
(✓, ✗, "none failed", "6 of 36 ran"), a mutant sweep's ("2 surviving mutants", "the mutation now fails"), CI's run
("passes in both shards", "the first full run green"; not "CI never ran") or a run the author reports
("author-reported").

The rules (`unbacked`), each giving one sentence for each row or point that breaks it:
- claim (a flag, L-003): a finding, or a point of a prior row's status, that claims an absence (`ABSENCE`: no test,
  untested, lacks a test, no twin, in one language only, no caller, nobody calls it, no longer used, unused, in
  no lane), dismisses (`DISMISSAL`: no defect, by
  design, is allowed, never fires, unreachable), gives a tool's verdict in capitals (`VERDICT`: OVER, FAIL, PASS, ...;
  not a review's) or calls a refusal or a skip a defect (`REFUSAL` and `DEFECT` in one point) has a run in its row (a
  finding) or in the point (a status). No claim of ours: a point that names the row that carries it ("no test: F5",
  "N20 left: ..."), says whose it is ("author-reported", "as the author says") or repeats our last review word for
  word; the points of a status that reports a review (APPROVED, ...) or hands its item to a row ("OPEN, row N3");
- follow-up (a flag, L-595): under a green header, a follow-up row (F<k>) whose file:line names a line the PR adds or
  changes (`changed_lines`: a range names each of its lines; the row's path is a changed file's path or its end) is the
  PR's own item: an N row, with the header below green. A pattern the PR only continues (copies, repeats) and the PR's
  process (a rebase, a landing order, a bump) stay follow-ups, as does an F<k> the verifier's notes keep with its
  reason (`followup: F<k> WHY`);
- closing (a lead, L-111: shown, never a flag; whether a fix needs a run depends on what was fixed, which the text
  often does not tell): a prior row whose status fixes its item (FIXED, ADDRESSED, DONE, VERIFIED) or dismisses it (NOT
  REPRODUCED, NOT AN ISSUE, BY DESIGN, INVALID, FALSE POSITIVE, WON'T FIX and the like) has a run in its status or its
  points. Reading settles what a run cannot show: an item about a text (a document, a comment, the body), the code's
  structure (copies, names, shared helpers), the PR's process, review threads and replies; a status whose points give
  a text as the fix; a point that says the code is gone, that a reviewer decided, or that another row settles it; a row
  our last review closed with the same word (carried).

The post gate (`check`) stops the post on the flags, each sentence then the stop line; the leads are the draft lint's
alone, as a post's leads have no one to act on them. The draft lint (`lint`) gives a first-pass draft's flags and
leads, with the last review (pr/ours.md) and the PR's diff (pr/diff.patch) it was staged with.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re

from . import gitops, item_rows, snapshot
from .hybrid.size import parse_patch

GREEN = "\U0001f7e2"
HEADER = "| Prior item"  # the table of prior items, by its header line
SPECIAL = (
    "Bots / CI",
    "Our checks",
    "Code quality",
    "Reviews and threads",
    "Reviewers",
    "Approvals",
    "Follow-ups",
)
LESSONS = {"closing": "L-111", "claim": "L-003", "follow-up": "L-595"}
FLAGS = (
    "claim",
    "follow-up",
)  # the rules that stop a post; the closing rule's sentences are leads
SHOWN = 70  # characters of a row or point a sentence quotes
# The verifier's notes keep a follow-up on the PR's lines, with its reason: "followup: F3 develop has the same copy"
FOLLOWUP_NOTE = re.compile(r"(?mi)^[ \t>*•-]*follow-?up:[ \t]*(F\d{1,3})[ \t]+\S")

# A run: a mark naming one ("(ran)", "(ran: logs)", "(fu1 run)", "(read: shard log)", not "(no run)"), a run's
# result (✓, ✗, "none failed", "6 of 36 ran", "50 of 50 skip"), or a mutant sweep's result ("7 surviving mutants",
# "kills the mutant", "the `>=` mutation now fails")
RAN = re.compile(
    r"\((?![^()]*\bno (?:run|ran)\b)[^()]*\b(?:ran|run|logs?|sweeps?|CI)\b[^()]*\)|[✓✗]|"
    r"(?i:\bmutants? surviv\w*|\bsurviving mutants?\b|\bmutants? (?:live|lived|killed|caught)\b|"
    r"\bkill(?:s|ed) (?:the |a |its |every |all )?mutants?\b|"
    r"\bmutations? (?:now |still )?(?:fails?|failed|caught|killed|survives?|survived)\b|"
    r"\b(?:none|nothing) failed\b|"
    r"\b\d+ of \d+ (?:[\w-]+ ){0,3}?(?:ran|run|pass(?:es|ed)?|fail(?:s|ed)?|skip(?:s|ped)?)\b)"
)
# CI's run ("cases OK in CI", "both shards pass", "Done in CI", "the first full run green"; not "CI never ran") and
# a run the author reports
CI_RUN = re.compile(
    r"(?i)\b(?:pass(?:es|ed)?|OK|green|ran|done)\b[^;]{0,40}?\b(?:in|on) (?:the |both |all )?(?:[\w-]+ ){0,2}"
    r"(?:CI|shards?|lanes?)\b|"
    r"\b(?:CI|shards?|lanes?)\b[^;]{0,40}?\b(?:pass(?:es|ed)?|ran|green)\b|"
    r"\bruns? (?:is |was |went )?green\b"
)
NEGATED = re.compile(r"(?i)\b(?:never|not|no|without|nothing|none)\b|n't\b")
AUTHOR_RUN = re.compile(r"(?i)\(author[- ]reported\)|\bauthor (?:ran|runs)\b")
SPAN = re.compile(r"`[^`\n]*`")
QUOTE = re.compile(r'"[^"\n]*"|“[^”\n]*”')
BR = re.compile(r"<br\s*/?>", re.I)
CELL = re.compile(r"(?<!\\)\|")
LABEL = re.compile(r"^([NF])\d{1,3}$")
FIX = re.compile(r"(?i)^\s*(?:•\s*)?fix\s*:")
LOCATION = re.compile(r"([^\s`:,;()]+):(\d+)(?:\s*[-–]\s*(\d+))?")

FIXING = re.compile(r"(?i)\b(?:fixed|addressed|done|verified)\b")
# "issue" as a ticket ("no issue ID", "no ISSUE/JIRA key"): not a dismissal
TICKET = r"(?!\s*/|\s+(?:ids?|keys?|numbers?|links?)\b)"
DISMISSING = re.compile(
    r"(?i)\bnot (?:reproduced|reproducible|an? (?:issue|bug|defect|problem|regression))\b|\bno (?:defect|issue|bug|"
    r"problem)\b"
    + TICKET
    + r"|\bcan(?:not|'t) reproduce\b|\bby design\b|\b(?:works )?as intended\b|\binvalid\b|"
    r"\bfalse positive\b|\bdismissed\b|\bwon'?t fix\b|\bnot needed\b|\bdisproved\b"
)
OPEN = re.compile(
    r"\bOPEN\b|\bPARTLY\b|\bPARTIAL(?:LY)?\b|\bDEFERRED\b|(?i:\bmostly\b)"
)
# A document's file name (not a build or a requirements list)
DOC_FILE = r"\.(?:md|rst)\b|(?<!CMakeLists)(?<!requirements)\.txt\b"
# Items settled by reading: a text (a document, a comment, a note), the code's structure (copies, restated values,
# shared helpers) or the PR's process (a rebase, its branch, a landing order, a version bump)
TEXT_ITEM = re.compile(
    r"(?i)\b(?:body|title|description|docstrings?|doxygen|comments?|docs?|document\w*|undocumented|readme|messages?|"
    r"wording|notes?|notices?|attribution|licen[cs]e|typos?|nits?|changelog|spelling|sentences?|paragraphs?|runbook|"
    r"case study|rfcs?)\b|" + DOC_FILE
)
STRUCTURE = re.compile(
    r"(?i)\bcop(?:y|ies|ied)\b|\bduplicat\w*|\btwice\b|\brepeat\w*|\bhomes\b|\bone home\b|\brenam\w*|\bliterals?\b|"
    r"\brestat\w*|\bhard-?coded\b|\bunused\b|\bdead\b|\bshares?\b|\bone helper\b|\bhand-?rolled\b|"
    r"\breus(?:e[sd]?|ing)\b"
)
PROCESS = re.compile(
    r"(?i)\brebas\w*|\b(?:head|git|PR) branch\b|\bbranch(?:'s)? name\b|\b(?:move|rename) the branch\b|"
    r"\bbranch onto\b|\b(?:land(?:ing)?|merge) order\b|\bbump\w*"
)
# A pattern a PR may only continue (L-595): a copy, a repeat, a restated value
PATTERN = re.compile(
    r"(?i)\bcop(?:y|ies)\b|\bduplicat\w*|\brepeat\w*|\btwice\b|\brestat\w*"
)
# A point that gives a text as the fix ("documented as ...", "the header describes ...", "the test comment cites
# ..."); with the others only on the thread's state, the status is settled by reading
TEXT_POINT = re.compile(
    r"(?i)\b(?:body|docstrings?|comments?|docs?|documented|readme|describes?|says|cites?|reworded)\b|"
    + DOC_FILE
)
THREAD_POINT = re.compile(r"(?i)\bthreads?\b|\bresolv\w*")
# A row about review threads or replies (their count, their answers): their state is the platform's, not our claim
THREADS = re.compile(
    r"(?i)^(?:\S+\s+)?(?:\(\d{2}-\d{2}\)\s*)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|all|other|"
    r"remaining)?\s*(?:review\s+)?threads?$"
)
ANSWERS = re.compile(
    r"(?i)\b(?:unanswered|unresolved)\b|\brepl(?:y|ies|ied)\b|\banswer (?:every|each|all)\b"
)
GONE = re.compile(
    r"(?i)\b(?:delete[sd]?|remove[sd]?|drop(?:s|ped)?|gone|revert(?:s|ed)?)\b|\b(?:left|out of|no longer in) the PR\b"
)
DECIDED = re.compile(r"(?i)\b(?:decision|agreed|accepted|approval|approved)\b")
# A row our earlier review closed: "carried", "FIXED earlier", "unchanged since", "this commit leaves them intact",
# "FIXED (holds)", "as at our last round", "the delta reopens none"
CARRIED = re.compile(
    r"(?i)\bcarried\b|\bstill (?:fixed|done|addressed|holds)\b|\bearlier\b|\bpreviously\b|\bintact\b|[,;] unchanged\b|"
    r"\b(?:unchanged|untouched) (?:since|through)\b|\bkeeps? (?:each|every|all|both|the|its) fix(?:es)?\b|\(holds\)|"
    r"\bfix(?:es)? holds?\b|\bour (?:first|last|earlier|previous) round\b|\b(?:reopens?|touches|changes) none\b"
)
# A point that hands the row's evidence to another row ("as N7", "see N9", "was N1", "fixed above")
POINTER = re.compile(
    r"(?i)\b(?:fixed|addressed|closed|settled|covered|answered) (?:above|below)\b|"
    r"(?:\b(?:as|see|per|with|by|in|was)\s+|→\s*)(?:rows?\s+)?[NF]\d{1,3}\b"
)
# A point that names the row that carries its claim: at its end ("no test pins it: F5", "(row N5)", "→ N3",
# ": N20, N22", "untested, N6", ": our N5", ": N2 below"), at the end of its clause ("never ran in CI (N2); ..."), at
# its start ("N20 left 🟡: ...") or before the claim ("misses N1: the guard runs in no CI lane")
POINTS_TO = re.compile(
    r"(?:[:,→(]|\brows?)\s*(?:our\s+)?(?:rows?\s+)?[NF]\d{1,3}(?:\s*(?:[,–-]|and)\s*[NF]?\d{1,3})*"
    r"(?:\s+(?:above|below))?\)?\s*(?:\((?:read|ran)[^()]*\))?\s*\.?\s*$|^\s*(?:our\s+)?[NF]\d{1,3}\b(?![.\d])|"
    r"\b[NF]\d{1,3}:\s|\((?:our\s+)?(?:rows?\s+)?[NF]\d{1,3}(?:\s*(?:,|and)\s*[NF]?\d{1,3})*\)\s*[;,.]"
)
# A status that hands the item to a row of this review ("OPEN, row N13", "OPEN, follow-up F4", "OPEN: N1"): that row
# is checked
HANDED = re.compile(r"(?i)(?:\b(?:rows?|follow-up|see)\s+|:\s*)[NF]\d{1,3}\b")
# A verdict a review gave (another reviewer's re-review, a checklist review): theirs, reported
REVIEWED = re.compile(r"(?i)\b(?:re-?)?reviews?\b")
# The status of a review or an answer: its points report another's words or a review's state, not our claims
REPORTED = re.compile(r"\b(?:APPROVED|CHANGES_REQUESTED|COMMENTED|ANSWERED)\b")
ATTRIBUTED = re.compile(
    r"(?i)\bas the author (?:says|notes|states|reports)\b|\bauthor[- ]reported\b|\bper the author\b|"
    r"\bthe author says\b|\(author\b"
)
ABSENCE = re.compile(
    r"(?i)\bno (?:[\w+#./-]+[ -]){0,3}?(?:tests?|test cases?|sub-?tests?|coverage|goldens?|golden cases?|twins?|"
    r"counterparts?|callers?|call sites?|users?|references?|lanes?|CI (?:lanes?|jobs?|entr(?:y|ies)))\b"
    r"(?! (?:lost|lose|loss|edits?|changes?|diffs?)\b)|\buntested\b|\bnot (?:tested|covered|exercised|called|used|referenced)\b|"
    r"\bnever (?:tested|called|used|read|run|runs|ran|exercised|reached|imported)\b|\bunused\b|\bdead code\b|"
    r"\b(?:nothing|nobody|no one)(?: else)? (?:calls|uses|tests|reads|imports|runs|exercises|covers)\b|"
    r"\b(?:lacks?|lacking|missing|without) (?:an? |any )?(?:[\w+#./-]+[ -]){0,2}?(?:tests?|test cases?|coverage|"
    r"goldens?|callers?)\b|\bno longer (?:tested|covered|exercised|called|used|referenced|run|read|imported)\b|"
    r"\b(?:python|c\+\+)-only\b|"
    r"\bin (?:python|c\+\+) only\b|\bonly in (?:python|c\+\+)\b|"
    r"\bin no (?:[\w+#./-]+ ){0,2}(?:lanes?|jobs?|entr(?:y|ies)|tiers?)\b|\bruns? nowhere\b"
)
DISMISSAL = re.compile(
    r"(?i)\bno (?:defect|bug|issue|problem|regression)\b"
    + TICKET
    + r"|\bnot an? (?:defect|bug|issue|problem|"
    r"regression)\b|"
    r"\bnot reproduc\w*|\bcan(?:not|'t) reproduce\b|\bcan(?:not|'t) (?:happen|fire|occur|trigger)\b|"
    r"\bnever (?:fires?|happens?|triggers?|occurs?)\b|\bunreachable\b|\bharmless\b|\bbenign\b|\bby design\b|"
    r"\bas intended\b|\b(?:is|are) (?:allowed|permitted)\b|\bfalse positive\b"
)
VERDICT = re.compile(
    r"(?<![\w-])(?:OVER|UNDER|PASS(?:ES|ED)?|FAIL(?:S|ED)?|MISMATCH(?:ES)?|TIMEOUT|CRASH(?:ES|ED)?|ERROR)(?![\w-])"
)
REFUSAL = re.compile(
    r"(?i)\brefus\w*|\breject\w*|\bdeclin\w*|\bdisallow\w*|\bskip(?:s|ped|ping)?\b|\bnot admitted\b"
)
DEFECT = re.compile(
    r"(?i)\bdefects?\b|\bbugs?\b|\bwrong(?:ly)?\b|\bincorrect(?:ly)?\b|\bmistaken(?:ly)?\b|\bspurious(?:ly)?\b|"
    r"\b(?:over|too)[- ]?strict\b|\bshould (?:be )?(?:accept|admit|allow|route|run|pass|build|work)\w*"
)


@dataclasses.dataclass
class Row:
    """A row of a review's tables: `kind` "prior" (item: its first cell; status: its status's first segment) or
    "finding" (label: N<k> or F<k>; where: its file:line cell; status: its title); its points after the first.
    """

    kind: str
    item: str
    status: str
    points: list[str]
    where: str = ""


def _cells(line: str) -> list[str]:
    return [c.strip() for c in CELL.split(line.strip().strip("|"))]


def _plain(text: str) -> str:
    """TEXT without code spans, quotations and bold marks: the words a claim is read from."""
    return QUOTE.sub(" ", SPAN.sub(" ", text)).replace("**", "")


def _parts(cell: str) -> tuple[str, list[str]]:
    """A cell's first `<br>` part and its points (each later part, its bullet cut)."""
    parts = [p.strip() for p in BR.split(cell)]
    return parts[0], [re.sub(r"^•\s*", "", p) for p in parts[1:] if p]


def rows(text: str) -> list[Row]:
    """The rows of TEXT's table of prior items (special rows left out) and of its findings tables."""
    out: list[Row] = []
    lines = text.splitlines()
    in_prior = False
    for i, line in enumerate(lines):
        if line.startswith(HEADER):
            in_prior = True
            continue
        if not line.startswith("|"):
            in_prior = False
            continue
        if re.match(r"^\|[\s|:-]+\|$", line):
            continue
        cells = _cells(line)
        if in_prior:
            item = cells[0].replace("**", "").strip()
            if len(cells) < 2 or item.startswith(SPECIAL):
                continue
            first, points = _parts(cells[1])
            out.append(Row("prior", item, first, points))
            continue
        label = cells[0].replace("**", "").strip()
        if LABEL.match(label) and len(cells) >= 4:
            title, points = _parts("|".join(cells[3:]))
            out.append(Row("finding", label, title, points, where=cells[2]))
    return out


def closing_word(status: str) -> str:
    """The word that closes a prior row's status (its first segment): the fixing or dismissing word, upper case; "" for
    an open status (OPEN or PARTLY in it, or a 🔴/🟠 light) or one that neither fixes nor dismisses.
    """
    s = status.replace("**", "").strip()
    if s.startswith(("\U0001f534", "\U0001f7e0")) or OPEN.search(s):
        return ""
    found = [m for m in (DISMISSING.search(s), FIXING.search(s)) if m]
    return min(found, key=lambda m: m.start()).group(0).upper() if found else ""


def ran(text: str) -> bool:
    """Whether TEXT names a run: a run mark (`RAN`), a CI check's result or CI's run (`CI_RUN`, not negated in it or
    just before it in its clause), or a run the author reports (`AUTHOR_RUN`)."""
    if RAN.search(text) or AUTHOR_RUN.search(text):
        return True
    for m in CI_RUN.finditer(text):
        before = re.split(r"[;,.]", text[max(0, m.start() - 20) : m.start()])[-1]
        if not NEGATED.search(before + m.group(0)):
            return True
    return False


def _key(item: str) -> str:
    return " ".join(_plain(item).lower().split())


def _carried(row: Row, word: str, before: list[Row]) -> bool:
    """Whether our last review's table had ROW's item, closed with the same WORD (its first cell the same, or one the
    start of the other, from 20 characters)."""
    key = _key(row.item)
    for old in before:
        if old.kind != "prior" or closing_word(old.status) != word:
            continue
        k = _key(old.item)
        if k == key or (
            min(len(k), len(key)) >= 20 and (k.startswith(key) or key.startswith(k))
        ):
            return True
    return False


def _shown(text: str) -> str:
    s = " ".join(text.replace("**", "").split())
    return s if len(s) <= SHOWN else s[: SHOWN - 1] + "…"


def _claim(text: str, reported: bool = False) -> str:
    """The kind of claim TEXT makes that needs a run, or "". REPORTED: TEXT reports a review, whose verdicts are its
    own."""
    plain = _plain(text)
    for name, rx in (
        ("an absence", ABSENCE),
        ("a dismissal", DISMISSAL),
        ("a tool verdict", VERDICT),
    ):
        if rx is VERDICT and (reported or REVIEWED.search(plain)):
            continue
        m = rx.search(plain)
        if m:
            return f'{name} ("{m.group(0)}")'
    if REFUSAL.search(plain) and DEFECT.search(plain):
        return f'a refusal called a defect ("{REFUSAL.search(plain).group(0)}", "{DEFECT.search(plain).group(0)}")'
    return ""


def _closing_rule(row: Row, before: list[Row]) -> str | None:
    word = closing_word(row.status)
    if (
        not word
        or _carried(row, word, before)
        or REPORTED.search(row.item + " " + row.status)
    ):
        return None
    if CARRIED.search(_plain(" ".join([row.item, row.status, *row.points]))):
        return None
    item = row.item.replace("**", "")
    if (
        TEXT_ITEM.search(item + " " + row.status)
        or STRUCTURE.search(_plain(item))
        or PROCESS.search(_plain(item))
    ):
        return None
    if THREADS.match(" ".join(_plain(item).split())) or ANSWERS.search(_plain(item)):
        return None
    texts = [p.replace("`", "") for p in row.points]
    if any(TEXT_POINT.search(t) for t in texts) and all(
        TEXT_POINT.search(t) or THREAD_POINT.search(t) for t in texts
    ):
        return None
    if any(
        GONE.search(_plain(p)) or DECIDED.search(p) or POINTER.search(p)
        for p in row.points
    ):
        return None
    if any(ran(p) for p in [row.status, *row.points]):
        return None
    return f'prior row "{_shown(row.item)}": {word} with no run (no point marked (ran) shows the fix or the dismissal)'


def _claim_rules(row: Row, said: set[str]) -> list[str]:
    """The claim rule's sentences for ROW; SAID: the texts (titles and points) our last review already gave."""
    out = []
    if row.kind == "finding":
        parts = [row.status] + [p for p in row.points if not FIX.match(p)]
        if _key(row.status) in said or any(ran(p) for p in [row.status, *row.points]):
            return []
        for p in parts:
            what = "" if ATTRIBUTED.search(p) else _claim(p)
            if what:
                out.append(
                    f'{row.item} "{_shown(row.status)}": {what} with no run in the row'
                )
                break
        return out
    if REPORTED.search(row.status) or HANDED.search(row.status):
        return out
    for p in row.points:
        if (
            FIX.match(p)
            or ran(p)
            or POINTS_TO.search(p)
            or ATTRIBUTED.search(p)
            or _key(p) in said
        ):
            continue
        what = _claim(p, reported=bool(REVIEWED.search(_plain(row.item))))
        if what:
            out.append(
                f'prior row "{_shown(row.item)}", point "{_shown(p)}": {what} with no run'
            )
    return out


def _lines_of(where: str) -> list[tuple[str, list[int]]]:
    """The (path, lines) each file:line of a findings row's location cell names."""
    out = []
    for m in LOCATION.finditer(where.replace("`", " ")):
        a = int(m.group(2))
        b = int(m.group(3)) if m.group(3) and 0 <= int(m.group(3)) - a <= 500 else a
        out.append((m.group(1).lstrip("./"), list(range(a, b + 1))))
    return out


def _on_changed(where: str, changed: dict[str, set[int]]) -> str:
    """The first file:line of WHERE that is a line the PR adds or changes, or ""."""
    for path, lines in _lines_of(where):
        for f, got in changed.items():
            if f == path or f.endswith("/" + path):
                hit = [x for x in lines if x in got]
                if hit:
                    return f"{path}:{hit[0]}"
    return ""


def _follow_up_rule(row: Row, changed: dict[str, set[int]]) -> str | None:
    title = _plain(row.status)
    if PATTERN.search(title) or PROCESS.search(title):
        return None
    at = _on_changed(row.where, changed)
    if not at:
        return None
    return (
        f'{row.item} "{_shown(row.status)}": a follow-up on `{at}`, a line the PR changes, under a {GREEN} header (an '
        "item the PR brings is its own finding)"
    )


def _found(
    text: str, previous: str, changed: dict[str, set[int]] | None
) -> list[tuple[str, str, str]]:
    """(rule, label, sentence) for each break of a rule in TEXT; the label is a finding's (N<k>, F<k>), else ""."""
    before = rows(previous) if previous else []
    said = {_key(x) for old in before for x in (old.status, *old.points)}
    green = snapshot.parse_verdict(text) == GREEN
    out: list[tuple[str, str, str]] = []
    for row in rows(text):
        label = row.item if row.kind == "finding" else ""
        if row.kind == "prior":
            why = _closing_rule(row, before)
            if why:
                out.append(("closing", label, why))
        out += [("claim", label, x) for x in _claim_rules(row, said)]
        if label.startswith("F") and green and changed:
            why = _follow_up_rule(row, changed)
            if why:
                out.append(("follow-up", label, why))
    return out


def unbacked(
    text: str, previous: str = "", changed: dict[str, set[int]] | None = None
) -> list[tuple[str, str]]:
    """(rule, sentence) for each row of TEXT that breaks a rule: "closing", "claim", "follow-up". PREVIOUS: our last
    review's body (its closed rows are carried, its words are not claimed again); CHANGED: path -> the lines the PR
    adds or changes (`changed_lines`; None: the follow-up rule is not run)."""
    return [(rule, what) for rule, _, what in _found(text, previous, changed)]


def noted(notes: str) -> set[str]:
    """The follow-ups (F<k>) the verifier's notes keep on the PR's lines, each with its reason (`followup: F<k> WHY`)."""
    return {m.group(1).upper() for m in FOLLOWUP_NOTE.finditer(notes or "")}


def green_follow_ups(text: str) -> bool:
    """Whether TEXT has a green header and a follow-up row (F<k>): the posts the follow-up rule reads."""
    return snapshot.parse_verdict(text) == GREEN and any(
        r.kind == "finding" and r.item.startswith("F") for r in rows(text)
    )


class ClaimsStop(Exception):
    """The claims premise failed: its line, a line for each flag, then the stop line."""


def check(
    text: str,
    previous: str = "",
    changed: dict[str, set[int]] | None = None,
    notes: str = "",
) -> list[str]:
    """The claims premise of a post (premises.claims_premise): no line when the post has no flag and nothing to say,
    else its line, which names the follow-ups the notes keep and says when follow-ups were not checked (a green header
    with follow-ups, no diff); ClaimsStop, that line, a line for each flag (`FLAGS`) and the stop line, when the post
    has any. PREVIOUS: our last review's body; CHANGED: the PR's changed lines (None: follow-ups not checked); NOTES:
    the verifier's notes (`noted`)."""
    keep = noted(notes)
    flags: list[tuple[str, str]] = []
    kept: list[str] = []
    for rule, label, what in _found(text, previous, changed):
        if rule not in FLAGS:
            continue
        if rule == "follow-up" and label in keep:
            kept.append(label)
        else:
            flags.append((rule, what))
    said = []
    if kept:
        said.append(
            f"the notes keep {', '.join(kept)} as {'a follow-up' if len(kept) == 1 else 'follow-ups'} on the PR's "
            "lines"
        )
    if changed is None and green_follow_ups(text):
        said.append("follow-ups not checked (no diff of the PR)")
    line = "== claims (rkmon_lib/claims.py): " + "; ".join(
        [f"{len(flags)} flag(s)" if flags else "no flags", *said]
    )
    if not flags:
        return [line] if said else []
    todo = []
    if any(rule == "claim" for rule, _ in flags):
        todo.append(
            "back each claim with a run in its row (a point marked (ran), a CI result), say whose it is "
            "(author-reported) or drop it (L-003)"
        )
    if any(rule == "follow-up" for rule, _ in flags):
        todo.append(
            f"make each follow-up on the PR's lines an N row, with the header below {GREEN}, or keep it with a "
            "`followup: F<k> WHY` line in the notes (L-595)"
        )
    raise ClaimsStop(
        line,
        *(f"   {what}" for _, what in flags),
        f"premise: {len(flags)} of the above: {'; '.join(todo)}: stop",
    )


def _read(p: pathlib.Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def lint(ws: pathlib.Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The draft lint's flags and leads, (lesson, sentence) each, for the draft in folder `ws` (review_agent.md), with
    our last review (pr/ours.md, item_rows.staged_ours) and the PR's diff (pr/diff.patch; none: follow-ups not
    checked) it was staged with."""
    draft = _read(ws / "review_agent.md")
    if not draft.strip():
        return [], []
    previous = item_rows.staged_ours(_read(ws / "pr" / "ours.md"))[0]
    patch = _read(ws / "pr" / "diff.patch")
    flags: list[tuple[str, str]] = []
    leads: list[tuple[str, str]] = []
    for rule, _, what in _found(
        draft, previous, changed_lines(patch) if patch.strip() else None
    ):
        (flags if rule in FLAGS else leads).append((LESSONS[rule], what))
    return flags, leads


def changed_at(repo: str, base: str, head: str) -> dict[str, set[int]] | None:
    """path -> the lines HEAD adds or changes since its merge base with BASE (`changed_lines`); None when git cannot
    tell."""
    try:
        mb = gitops.git(repo, "merge-base", base, head).strip()
        patch = gitops.git(
            repo,
            "-c",
            "core.quotepath=false",
            "diff",
            "-U0",
            "--no-color",
            "-M",
            mb,
            head,
        )
    except gitops.GitError:
        return None
    return changed_lines(patch)


def changed_lines(patch: str) -> dict[str, set[int]]:
    """path -> the lines (new side) a unified diff adds or changes, with or without context lines."""
    out: dict[str, set[int]] = {}
    for f in parse_patch(patch):
        got = out.setdefault(f["p"], set())
        for h in f["hunks"]:
            line = h["ns"]
            for x in h["lines"]:
                if x.startswith("+"):
                    got.add(line)
                    line += 1
                elif not x.startswith("-"):
                    line += 1
    return {p: s for p, s in out.items() if s}
