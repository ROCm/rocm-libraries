#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Prepare and validate the local human-readable deep-review digest (r<N>/DIGEST.md).

Usage:
  digest.py prepare <evidence dir> <round> [--out FILE]
  digest.py write-empty <evidence dir> <round> [--out FILE]
  digest.py check <evidence dir> <round> [--digest FILE] [--terms FILE]

Exits 1 with concrete failure lines when validation fails.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comments  # noqa: E402
import reviewlib as rl  # noqa: E402

BLOCKING_TIERS = rl.TIERS[:2]
FINDING_ID = r"[A-Z][A-Z0-9]*-\d+"
FINDING_ID_RE = re.compile(rf"(?<![\w-])({FINDING_ID})(?![\w-])")
PROVISIONAL_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]*\d*(?:-f\d+)?-p\d+\b")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# Matches `### <n>. [<Category>] <Title> (<ID>, ...)` headings inside ## P1 / ## P2.
ENTRY_HEADING_RE = re.compile(
    rf"^### (\d+)\.\s+\[([^\]]+)\]\s+(.+?)\s+\((`?{FINDING_ID}`?(?:,\s*`?{FINDING_ID}`?)*)\)\s*$"
)

VAR_LEAK_RE = re.compile(
    r"\$\{?(?:EVIDENCE|SCRATCH|CLONE|REPO|REPO_BASE|HEAD|BASE|HOME|WORKTREE)\b\}?"
)
REPORT_PATH_RE = re.compile(r"\br\d+/(?:lanes|verify|orient|packets)/[\w.-]+\.md\b")
SECRET_AND_PATH_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY")),
    (
        "GitHub token",
        re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr|github_pat)_[A-Za-z0-9_]{20,}"),
    ),
    ("AWS key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]+")),
    (
        "home/scratch path",
        re.compile(
            r"(?<![\w.~-])/(?:home|Users|var/tmp|scratch|nfs|cluster|lustre)/[^\s`'\")>]+"
        ),
    ),
    ("tilde path", re.compile(r"(?<![\w.])~/[^\s`'\")>]+")),
    ("Windows user path", re.compile(r"(?i)\b[A-Z]:[\\/]+Users[\\/]+[^\s`'\")>]+")),
    (
        "internal hostname",
        re.compile(
            r"\b(?:[a-z0-9-]+\.)+(?:local|lan|corp|internal|intranet|intra)\b", re.I
        ),
    ),
    (
        "email address",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?!example\.com\b|users\.noreply\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
    ),
)
BOILERPLATE_PREFIX_RE = re.compile(r"^\s*(?:Actual|Expected)\s*:", re.M)


def read_text(path: Path) -> str:
    if not path.is_file():
        raise rl.Fail(f"missing {path}")
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rl.write(path, text)


def outside_code(text: str) -> str:
    kept, fenced = [], False
    for line in text.splitlines():
        if rl.is_fence(line):
            fenced = not fenced
        elif not fenced:
            kept.append(line)
    return re.sub(r"`[^`\n]*`", "", "\n".join(kept))


def one_line(text: str) -> str:
    return " ".join(str(text).split())


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]


def parse_pipe_table(lines: list[str]) -> list[dict[str, str]]:
    """Extract pipe-table rows from markdown lines that may also contain prose."""
    rows: list[dict[str, str]] = []
    headers: list[str] | None = None
    for raw in lines:
        line = raw.rstrip()
        if "|" not in line:
            headers = None
            continue
        cells = split_row(line)
        if headers is None:
            headers = cells
            continue
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            continue
        if len(cells) < len(headers):
            cells += [""] * (len(headers) - len(cells))
        rows.append(dict(zip(headers, cells)))
    return rows


def optional_pin_fields(round_dir: Path) -> dict[str, str]:
    """Read PIN.md key/value pairs, or {} for published records without PIN.md."""
    pin = round_dir / "PIN.md"
    if not pin.is_file():
        return {}
    out: dict[str, str] = {}
    for line in pin.read_text(encoding="utf-8").splitlines():
        key, sep, val = line.partition(":")
        if sep and key.strip():
            out.setdefault(key.strip(), val.strip())
    return out


def strip_process_refs(text: str) -> str:
    cleaned = comments.strip_fences(text)
    cleaned = PROVISIONAL_ID_RE.sub("", cleaned)
    cleaned = VAR_LEAK_RE.sub("", cleaned)
    cleaned = REPORT_PATH_RE.sub("", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"(?<=\S)[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def unverified_reason(evidence: Path, fid: str) -> str:
    for rp in reversed(rl.round_dirs(evidence)):
        for name in (f"{fid}-2.md", f"{fid}.md"):
            vp = rp / "verify" / name
            if vp.is_file():
                reason = rl.parse_verifier(
                    vp.read_text(encoding="utf-8", errors="replace")
                ).get("Reason", "")
                if reason:
                    return strip_process_refs(reason)
    return ""


def parse_hunk_lines(patch: str) -> set[int]:
    """Return added and context new-side line numbers in a -U3 unified diff."""
    valid: set[int] = set()
    lines = patch.splitlines()
    i = 0
    while i < len(lines):
        m = HUNK_RE.match(lines[i])
        i += 1
        if not m:
            continue
        old = int(m.group(2) if m.group(2) is not None else 1)
        new = int(m.group(4) if m.group(4) is not None else 1)
        n = int(m.group(3))
        while (old > 0 or new > 0) and i < len(lines):
            tag = lines[i][:1]
            i += 1
            if tag == "-":
                old -= 1
            elif tag == "+":
                valid.add(n)
                n += 1
                new -= 1
            elif tag in (" ", ""):
                valid.add(n)
                n += 1
                old -= 1
                new -= 1
    return valid


def check_in_diff_hunk(
    pin: dict[str, str], where: str, cache: dict[str, set[int] | None]
) -> str:
    if comments.BASE_ANCHOR.match(where):
        return "no"
    m = comments.ANCHOR.match(comments.HEAD_ANCHOR.sub(r"\1", where))
    if not m:
        return "no"
    clone, base, head = pin.get("CLONE"), pin.get("BASE"), pin.get("HEAD")
    if not (clone and base and head and Path(clone).exists()):
        return "unknown"
    path, line = m.group(1), int(m.group(2))
    if path not in cache:
        code, out, _ = rl.git(
            clone, "diff", "-U3", "--no-renames", base, head, "--", path
        )
        cache[path] = parse_hunk_lines(out) if code == 0 else None
    valid = cache[path]
    if valid is None:
        return "unknown"
    return "yes" if line in valid else "no"


def load_universe_items(
    evidence: Path, rnd: int
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Return (active universe items, Open questions rows) from LEDGER.md."""
    rd = rl.round_dir(evidence, rnd)
    ledger_path = evidence / "LEDGER.md"
    tables = rl.parse_tables(read_text(ledger_path), "LEDGER.md")
    open_qs = next((t.rows for t in tables if t.title == "Open questions"), [])
    blocks = comments.finding_blocks(evidence)
    pin = optional_pin_fields(rd)
    hunk_cache: dict[str, set[int] | None] = {}

    items: list[dict[str, object]] = []
    for row, tier in comments.selected_rows(tables):
        fid = row["ID"].strip()
        if not fid:
            continue
        status = row["Status"].strip()
        opened_raw = row.get("Round opened", "").strip()
        m_op = re.search(r"(\d+)", opened_raw)
        opened = int(m_op.group(1)) if m_op else rnd
        block = blocks.get(fid, {})
        where = row.get("Where", "").strip()
        items.append(
            {
                "id": fid,
                "tier": tier,
                "kind": row.get("Kind", "").strip(),
                "status": status,
                "verdict": row.get("Verdict", "").strip(),
                "where": where,
                "in_diff": check_in_diff_hunk(pin, where, hunk_cache),
                "claim": strip_process_refs(row.get("Claim", "")),
                "expected": strip_process_refs(block.get("Expected", "")),
                "fix": strip_process_refs(block.get("Fix", "")),
                "unverified_reason": (
                    unverified_reason(evidence, fid) if status == "UNVERIFIED" else ""
                ),
                "round_opened": opened,
                "is_new": opened == rnd,
                "known_open_item": row.get("known-open-item", "").strip(),
            }
        )

    tier_order = {t: i for i, t in enumerate(rl.TIERS)}
    items.sort(
        key=lambda x: (
            tier_order.get(str(x["tier"]), 99),
            not bool(x["is_new"]),
            str(x["id"]),
        )
    )
    return items, open_qs


def extract_report_meta(report_path: Path) -> tuple[str, str, str]:
    if not report_path.is_file():
        return ("", "", "")
    txt = report_path.read_text(encoding="utf-8", errors="replace")
    lines = txt.splitlines()
    title = next((line[2:].strip() for line in lines if line.startswith("# ")), "")
    closure_m = re.search(r"Closure:\s*[^\n]+", txt)
    closure = closure_m.group(0).strip() if closure_m else ""
    verdict = ""
    if "## Verdict" in txt:
        sec = txt.split("## Verdict", 1)[1].split("\n## ", 1)[0].strip()
        first_para = sec.split("\n\n", 1)[0].strip()
        verdict = one_line(first_para)[:400]
    return (title, verdict, closure)


def cmd_prepare(a: argparse.Namespace) -> None:
    evidence = Path(a.evidence).resolve()
    rd = rl.round_dir(evidence, a.round)
    items, open_qs = load_universe_items(evidence, a.round)
    pin = optional_pin_fields(rd)
    title, verdict, closure = extract_report_meta(rd / "REPORT.md")
    prior_digest = evidence / f"r{a.round - 1}" / "DIGEST.md" if a.round > 1 else None
    has_prior = bool(prior_digest and prior_digest.is_file())

    out_path = Path(a.out) if a.out else rd / "digest-input.md"

    by_tier = {t: sum(1 for x in items if x["tier"] == t) for t in rl.TIERS}
    new_cnt = sum(1 for x in items if x["is_new"])
    carried_cnt = len(items) - new_cnt
    unv_cnt = sum(1 for x in items if x["status"] == "UNVERIFIED")

    lines = [
        f"# Digest input — round {a.round}",
        "",
        f"- Target: {pin.get('Change') or title or '(from REPORT.md)'}",
        f"- Repo: {pin.get('Repo', '(unknown)')}",
        f"- Head: `{pin.get('HEAD_SHORT') or pin.get('HEAD', 'unknown')[:12]}`",
        f"- Report title: {title or '(none)'}",
        f"- Verdict: {verdict or '(see REPORT.md)'}",
        f"- {closure or 'Closure: (see REPORT.md)'}",
        f"- Universe: {len(items)} active findings "
        f"({by_tier['BLOCKING']} BLOCKING, {by_tier['IMPORTANT']} IMPORTANT, "
        f"{by_tier['SUGGESTION']} SUGGESTION, {by_tier['FUTURE WORK']} FUTURE WORK; "
        f"{new_cnt} new in r{a.round}, {carried_cnt} carried; {unv_cnt} UNVERIFIED)",
    ]
    if has_prior:
        lines.append(
            f"- Prior digest available: `r{a.round - 1}/DIGEST.md` "
            "(reuse unchanged carried P3 summaries where still accurate)"
        )
    if (rd / "threads.md").is_file():
        t_lines = [
            line
            for line in (rd / "threads.md")
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
            if line.strip()
        ]
        lines.append(
            f"- Open PR threads note: `threads.md` exists ({len(t_lines)} lines); "
            "do not copy logins or comment text into DIGEST.md"
        )
    lines.append("")

    if open_qs:
        lines += ["## Open questions in LEDGER.md", ""]
        for q in open_qs:
            lines.append(
                f"- **{q.get('ID', '?')}**: {one_line(q.get('Question', ''))} "
                f"(Recommendation: {one_line(q.get('Recommendation', 'none'))})"
            )
        lines.append("")

    lines += [
        "## Active findings (exact universe — every ID must appear once in DIGEST.md)",
        "",
    ]
    for it in items:
        origin = (
            f"new in r{a.round}"
            if it["is_new"]
            else f"carried from r{it['round_opened']}"
        )
        lines.append(
            f"### {it['id']} | {it['tier']} | {it['kind']} | {it['status']} | {origin}"
        )
        lines.append(
            f"- Where: {strip_process_refs(str(it['where'])) or '(none)'} "
            f"(in_diff_hunk: {it['in_diff']})"
        )
        lines.append(f"- Claim: {it['claim']}")
        if it["expected"]:
            lines.append(f"- Expected: {one_line(str(it['expected']))[:500]}")
        if it["fix"]:
            lines.append(f"- Fix: {one_line(str(it['fix']))[:500]}")
        if it["unverified_reason"]:
            lines.append(f"- Unverified reason: {it['unverified_reason']}")
        if it["known_open_item"]:
            lines.append(f"- Known open item: {it['known_open_item']}")
        lines.append("")

    write_text(out_path, "\n".join(lines).rstrip() + "\n")
    print(f"out: {out_path}")
    print(
        f"universe: {len(items)} items ({by_tier['BLOCKING']} blocking, "
        f"{by_tier['IMPORTANT']} important, {by_tier['SUGGESTION']} suggestion, "
        f"{by_tier['FUTURE WORK']} future work; {new_cnt} new, {carried_cnt} carried; "
        f"{unv_cnt} unverified)"
    )
    if not items:
        print(
            f"empty: run `digest.py write-empty {evidence} {a.round}` (no agent needed)"
        )


def cmd_write_empty(a: argparse.Namespace) -> None:
    evidence = Path(a.evidence).resolve()
    rd = rl.round_dir(evidence, a.round)
    items, open_qs = load_universe_items(evidence, a.round)
    if items:
        raise rl.Fail(
            f"round {a.round} has {len(items)} active findings; "
            "use the DIGEST agent instead of write-empty"
        )
    pin = optional_pin_fields(rd)
    title, verdict, closure = extract_report_meta(rd / "REPORT.md")
    head = pin.get("HEAD_SHORT") or pin.get("HEAD", "")[:12] or "unknown"
    target = pin.get("Change") or title or f"round {a.round}"
    out_path = Path(a.out) if a.out else rd / "DIGEST.md"

    lines = [
        f"# Review digest: {target} (round {a.round}, `{head}`)",
        "",
        f"**Verdict:** {verdict or 'No open findings.'}",
        f"**Status:** {closure or 'Closure: CLOSED'}",
        "**Findings:** 0 active findings in `LEDGER.md`.",
        "",
        "No open or unverified findings remain for this round. Nothing was posted to GitHub.",
        "",
    ]
    if open_qs:
        lines += ["## Decisions & open items", ""]
        for q in open_qs:
            lines.append(f"- **{q.get('ID', '?')}**: {one_line(q.get('Question', ''))}")
        lines.append("")
    lines += [
        "## Disposition map",
        "",
        "| Finding | Tier | Status | Bucket | Entry |",
        "|---|---|---|---|---|",
        "",
    ]
    write_text(out_path, "\n".join(lines))
    print(f"wrote empty digest: {out_path}")


def parse_digest(text: str) -> dict[str, object]:
    section = "header"
    entries: list[dict[str, object]] = []
    cur_entry: dict[str, object] | None = None
    section_lines: dict[str, list[str]] = {}
    fenced = False

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        if rl.is_fence(line):
            fenced = not fenced
        if not fenced and line.startswith("## "):
            heading = line[3:].strip()
            low = heading.lower()
            if low.startswith("p1"):
                section = "P1"
            elif low.startswith("p2"):
                section = "P2"
            elif low.startswith("p3"):
                section = "P3"
            elif low.startswith("disposition"):
                section = "DISPOSITION"
            elif low.startswith("decisions"):
                section = "DECISIONS"
            elif low.startswith("next steps"):
                section = "NEXT"
            else:
                section = f"OTHER:{heading}"
            cur_entry = None
            section_lines.setdefault(section, [])
            continue
        if not fenced and line.startswith("### ") and section in ("P1", "P2"):
            m = ENTRY_HEADING_RE.match(line)
            if not m:
                raise rl.Fail(
                    f"DIGEST.md line {lineno}: `{line}` does not match "
                    "`### <n>. [<Category>] <Title> (<ID>, ...)`"
                )
            ids = [tok.strip("` ") for tok in m.group(4).split(",") if tok.strip("` ")]
            cur_entry = {
                "lineno": lineno,
                "n": int(m.group(1)),
                "bucket": section,
                "tag": m.group(2).strip(),
                "title": m.group(3).strip(),
                "ids": ids,
                "heading": line,
                "body": [],
            }
            entries.append(cur_entry)
            continue
        if cur_entry is not None:
            cur_entry["body"].append(line)  # type: ignore[union-attr]
        else:
            section_lines.setdefault(section, []).append(line)

    return {
        "entries": entries,
        "p3_rows": parse_pipe_table(section_lines.get("P3", [])),
        "disp_rows": parse_pipe_table(section_lines.get("DISPOSITION", [])),
        "has_disposition": "DISPOSITION" in section_lines,
    }


def load_terms(terms_arg: str | None, pin: dict[str, str]) -> list[str]:
    path_str = terms_arg
    if not path_str:
        lt = pin.get("Leak terms", "")
        if lt and lt.lower() != "absent":
            candidate = Path(re.split(r"\s+\(|;", lt)[0].strip())
            if candidate.is_file():
                path_str = str(candidate)
    if not path_str:
        return []
    p = Path(path_str)
    if not p.is_file():
        raise rl.Fail(f"missing terms file: {p}")
    return [
        line.strip()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def cmd_check(a: argparse.Namespace) -> None:
    evidence = Path(a.evidence).resolve()
    rd = rl.round_dir(evidence, a.round)
    items, _ = load_universe_items(evidence, a.round)
    pin = optional_pin_fields(rd)
    digest_path = Path(a.digest) if a.digest else rd / "DIGEST.md"
    text = read_text(digest_path)
    parsed = parse_digest(text)

    universe = {str(x["id"]): x for x in items}
    entries: list[dict[str, object]] = parsed["entries"]  # type: ignore[assignment]
    p3_rows: list[dict[str, str]] = parsed["p3_rows"]  # type: ignore[assignment]
    disp_rows: list[dict[str, str]] = parsed["disp_rows"]  # type: ignore[assignment]
    errs: list[str] = []

    if not parsed["has_disposition"]:
        errs.append("missing `## Disposition map` section")

    seen_p2 = False
    placed_in_entries: dict[str, list[tuple[int, str]]] = {}
    for idx, e in enumerate(entries, 1):
        n = int(e["n"])  # type: ignore[arg-type]
        bucket = str(e["bucket"])
        if n != idx:
            errs.append(
                f"entry {n} (line {e['lineno']}) is out of sequence; expected {idx}"
            )
        if bucket == "P2":
            seen_p2 = True
        elif bucket == "P1" and seen_p2:
            errs.append(f"entry {n} is P1 after a P2 entry; put all P1 entries first")
        body_text = "\n".join(e["body"]).strip()  # type: ignore[arg-type]
        if not body_text:
            errs.append(f"entry {n} has an empty body")
        if BOILERPLATE_PREFIX_RE.search(outside_code(body_text)):
            errs.append(
                f"entry {n} contains raw `Actual:`/`Expected:` boilerplate; rewrite in plain English"
            )
        bare_body = outside_code(body_text)
        for m in FINDING_ID_RE.finditer(bare_body):
            if m.group(1) in universe:
                errs.append(
                    f"entry {n} mentions finding ID {m.group(1)} in prose body outside backticks"
                )
        for fid in e["ids"]:  # type: ignore[attr-defined]
            if fid not in universe:
                errs.append(
                    f"entry {n} cites {fid}, which is not an active universe finding"
                )
            else:
                placed_in_entries.setdefault(fid, []).append((n, bucket))
                item = universe[fid]
                if item["status"] == "UNVERIFIED":
                    combined = f"{e['heading']}\n{body_text}".lower()
                    if "unverified" not in combined:
                        errs.append(
                            f"entry {n} covers UNVERIFIED finding {fid} without labeling it UNVERIFIED"
                        )

    placed_in_p3: dict[str, int] = {}
    for row in p3_rows:
        raw_id = row.get("ID") or row.get("Finding") or ""
        fid = re.sub(r"[*`]", "", raw_id).strip()
        if not fid:
            continue
        if fid not in universe:
            errs.append(
                f"P3 table lists {fid}, which is not an active universe finding"
            )
            continue
        placed_in_p3[fid] = placed_in_p3.get(fid, 0) + 1
        reason = (row.get("Why P3") or row.get("Reason") or "").strip()
        if not reason or re.fullmatch(r"(?i)nits?\.?", reason):
            errs.append(f"P3 row {fid} has an empty or bare-nit reason")
        if universe[fid]["status"] == "UNVERIFIED":
            if "unverified" not in " ".join(row.values()).lower():
                errs.append(f"P3 row {fid} is UNVERIFIED without an UNVERIFIED label")

    disp_seen: dict[str, str] = {}
    for row in disp_rows:
        raw_id = row.get("Finding") or row.get("ID") or ""
        fid = re.sub(r"[*`]", "", raw_id).strip()
        if not fid:
            continue
        if fid in disp_seen:
            errs.append(f"Disposition map lists {fid} more than once")
            continue
        if fid not in universe:
            errs.append(
                f"Disposition map lists {fid}, which is not an active universe finding"
            )
            continue
        bucket = re.sub(r"[*`]", "", row.get("Bucket", "")).strip().upper()
        if bucket not in ("P1", "P2", "P3"):
            errs.append(
                f"Disposition map row {fid} has invalid Bucket `{bucket}` (expected P1, P2, or P3)"
            )
        disp_seen[fid] = bucket

    for fid, item in universe.items():
        tier = str(item["tier"])
        in_e = placed_in_entries.get(fid, [])
        in_p3 = placed_in_p3.get(fid, 0)
        total_places = len(in_e) + in_p3
        if total_places == 0:
            errs.append(
                f"missing finding {fid} ({tier}): must appear in a P1/P2 entry or the P3 table"
            )
        elif total_places > 1:
            errs.append(
                f"finding {fid} appears {total_places} times across P1/P2/P3; list each finding once"
            )
        if fid not in disp_seen:
            errs.append(f"finding {fid} is missing from `## Disposition map`")
        else:
            actual_bucket = in_e[0][1] if in_e else ("P3" if in_p3 else "")
            if actual_bucket and disp_seen[fid] != actual_bucket:
                errs.append(
                    f"Disposition map puts {fid} in {disp_seen[fid]}, but content puts it in {actual_bucket}"
                )
            if tier == "BLOCKING" and disp_seen[fid] != "P1":
                errs.append(
                    f"BLOCKING finding {fid} placed in {disp_seen[fid]}; BLOCKING must stay in P1"
                )
            if tier == "IMPORTANT" and disp_seen[fid] == "P3":
                errs.append(
                    f"IMPORTANT finding {fid} placed in P3; IMPORTANT must stay in P1 or P2"
                )

    prov_m = PROVISIONAL_ID_RE.search(text)
    if prov_m:
        errs.append(f"DIGEST.md contains provisional ID `{prov_m.group(0)}`")
    var_m = VAR_LEAK_RE.search(text)
    if var_m:
        errs.append(f"DIGEST.md contains internal variable `{var_m.group(0)}`")
    rpath_m = REPORT_PATH_RE.search(text)
    if rpath_m:
        errs.append(f"DIGEST.md cites internal report path `{rpath_m.group(0)}`")
    for label, rx in SECRET_AND_PATH_RULES:
        m = rx.search(text)
        if m:
            errs.append(f"DIGEST.md matched leak rule ({label}): `{m.group(0)[:60]}`")
    for token in (str(evidence), str(evidence.resolve())):
        if token and token in text:
            errs.append("DIGEST.md contains the absolute evidence directory path")
            break
    terms = load_terms(a.terms, pin)
    low_text = text.lower()
    for term in terms:
        if term.lower() in low_text:
            errs.append("DIGEST.md contains a denied term from the leak terms file")
            break

    if errs:
        raise rl.Fail("\n".join(errs))

    print(
        f"check: ok, {len(entries)} P1/P2 entries + {len(p3_rows)} P3 rows "
        f"covering {len(universe)} findings"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser(
        "prepare", help="Write digest-input.md from LEDGER.md and round outputs"
    )
    s.add_argument("evidence")
    s.add_argument("round", type=int)
    s.add_argument(
        "--out", help="Output path (default: <evidence>/r<N>/digest-input.md)"
    )
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser(
        "write-empty", help="Write DIGEST.md directly when 0 active findings exist"
    )
    s.add_argument("evidence")
    s.add_argument("round", type=int)
    s.add_argument("--out", help="Output path (default: <evidence>/r<N>/DIGEST.md)")
    s.set_defaults(fn=cmd_write_empty)

    s = sub.add_parser(
        "check",
        help="Validate DIGEST.md coverage, tier floors, format, and leak safety",
    )
    s.add_argument("evidence")
    s.add_argument("round", type=int)
    s.add_argument(
        "--digest", help="Path to DIGEST.md (default: <evidence>/r<N>/DIGEST.md)"
    )
    s.add_argument(
        "--terms",
        help="Private terms file (defaults to PIN.md Leak terms when present)",
    )
    s.set_defaults(fn=cmd_check)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except rl.Fail as e:
        print(f"digest.py {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
