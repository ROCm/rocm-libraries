#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LEDGER.md, ID-MAP.md and gate bookkeeping for a deep review.

Usage: ledger.py <seed|ids|coverage|verdicts|mlines|counts> <evidence dir> <round>
       ledger.py seed <evidence dir> <round> [--lane NAME=<status text>]...
       ledger.py cluster <evidence dir> <round> <kept ID> <duplicate ID>...
       ledger.py set <evidence dir> <round> <ID> <FIXED@sha|ACCEPTED-RISK|OPEN> [--class C] [--note TEXT]
       ledger.py link <evidence dir> <round> (--from posted.tsv | <comment URL> <ID>[,<ID>...])

Each subcommand reads `<evidence>/r<round>/` and `<evidence>/LEDGER.md` and exits 1 with a
one-line reason on failure. Rows are only ever updated or appended, never deleted.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import partition  # noqa: E402
import reviewlib as rl  # noqa: E402

COVERAGE_COLS = ["File", "Lines", "Owner lane", "Read depth", "Tests reaching it"]
FINDING_COLS = [
    "ID",
    "Tier",
    "Kind",
    "Status",
    "Verdict",
    "Claim",
    "Where",
    "Evidence",
    "Round opened",
    "Round closed",
    "known-open-item",
]
LANE_COLS = ["Lane", "Status", "Report", "STOP"]
DECISION_COLS = ["Round", "Question", "Decision", "Findings affected"]
QUESTION_COLS = ["ID", "Question", "Options", "Recommendation"]
IDMAP_COLS = ["Lane / provisional", "Final ID", "SUPERSEDED-BY"]
THREAD_COLS = [
    "Thread URL",
    "Finding",
    "Opened by",
    "State",
    "Last reply",
    "Round seen",
]
# The web URL of a review comment (REST `html_url`), the key of a thread: never the API URL.
COMMENT_URL = re.compile(r"https://[^/\s]+/[^/\s]+/[^/\s]+/pull/\d+#discussion_r\d+")
# A deferred backlog item ID (`UNFILED` when offline/skipped, or a store/tracker ID).
DEFERRED_STATUS = re.compile(r"^DEFERRED:(?:UNFILED|[A-Za-z0-9][A-Za-z0-9._-]{0,63})$")
M_OWNERS = {1: "TESTQ", 2: "TESTB", 3: "TESTQ", 4: "AUTH", 5: "AUTH"}
BLOCKING_TIERS = ("BLOCKING", "IMPORTANT")
FINDINGS_DOC = Path(__file__).resolve().parent.parent / "findings.md"
# A design finding is capped here (policy.md *Design findings*).
DESIGN_KIND = "design"
DESIGN_MAX_TIER = "IMPORTANT"


def known_kinds():
    """The Kind values findings.md lists on the `Kind:` line of the finding block."""
    for line in FINDINGS_DOC.read_text(encoding="utf-8").splitlines():
        if line.startswith("Kind:"):
            return [k.strip() for k in line[len("Kind:") :].split("|")]
    raise rl.Fail(f"no Kind line in {FINDINGS_DOC.name}")


def is_design(kind):
    return kind.strip().casefold() == DESIGN_KIND


def tier_exceeds_design_cap(tier):
    return rl.TIERS.index(tier) < rl.TIERS.index(DESIGN_MAX_TIER)


def ledger_path(evidence):
    return Path(evidence) / "LEDGER.md"


def load_ledger(evidence):
    path = ledger_path(evidence)
    if not path.is_file():
        raise rl.Fail(f"missing {path}; run seed")
    return rl.parse_tables(path.read_text(encoding="utf-8"), "LEDGER.md")


def save_ledger(evidence, tables):
    rl.write(ledger_path(evidence), rl.render_tables(tables))


def collapse(text):
    return " ".join(text.split())


CLAIM_CAP = 200


def cap(text, limit=CLAIM_CAP):
    """collapse(text) cut at the last word boundary within `limit` characters, with `…`."""
    text = collapse(text)
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def claim_of(actual):
    """The ledger Claim of a finding's `Actual`: collapsed to one line, cut after its first
    sentence (a `.`, `?` or `!` followed by a space), capped at CLAIM_CAP characters."""
    return cap(re.split(r"(?<=[.?!])\s", collapse(actual), maxsplit=1)[0])


def report_order(path):
    """Sort key: a lane's report, then its follow-ups in numeric order (`AUTH`, `AUTH-f1`,
    `AUTH-f2`), so the last report of a lane is its newest."""
    lane, _, follow = path.stem.partition("-f")
    return (lane, int(follow) if follow.isdigit() else 0, path.stem)


def read_reports(rp, pattern="lanes/*.md"):
    return [
        (p.stem, p.read_text(encoding="utf-8"))
        for p in sorted(rp.glob(pattern), key=report_order)
    ]


def require_flat(rp):
    """Fail when a lane or verify report sits below a nested `r<k>/` of the round directory
    (a lane that wrote to a relative path)."""
    nested = sorted(
        str(p.relative_to(rp.parent))
        for sub in rp.glob("r[0-9]*")
        if sub.is_dir()
        for pattern in ("lanes/*.md", "verify/*.md")
        for p in sub.rglob(pattern)
    )
    if nested:
        more = f" (+{len(nested) - 1} more)" if len(nested) > 1 else ""
        raise rl.Fail(f"report below a nested r<k>/ directory: {nested[0]}{more}")


def cmd_seed(a):
    """Create LEDGER.md (round 1) or append this round's Coverage and Lanes tables
    (round 2+), from owners.tsv, numstat.txt and packets/. One Coverage row per changed
    file (Read depth `pending`, Tests `-`); one Lanes row per packet (`Ran`) and per
    `--lane NAME=<status text>`."""
    rp = rl.round_dir(a.evidence, a.round)
    pin_round = rl.pin_value(rp, "Round")
    if pin_round not in (None, str(a.round)):
        raise rl.Fail(f"PIN.md Round is {pin_round}, not {a.round}")
    for name in ("owners.tsv", "numstat.txt"):
        if not (rp / name).is_file():
            raise rl.Fail(f"missing {rp / name}")
    owners = dict(
        reversed(line.split("\t", 1))
        for line in (rp / "owners.tsv").read_text(encoding="utf-8").splitlines()
        if "\t" in line
    )
    cov = rl.Table(f"Coverage (round {a.round})", COVERAGE_COLS)
    for line in (rp / "numstat.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        added, deleted, path = line.split("\t", 2)
        lines = 0 if added == "-" else int(added) + int(deleted)
        cov.add(
            **{
                "File": path,
                "Lines": lines,
                "Owner lane": owners.get(path, "-"),
                "Read depth": "pending",
                "Tests reaching it": "-",
            }
        )
    lanes = {p.stem: "Ran" for p in sorted(rp.glob("packets/*.md"))}
    for item in a.lane:
        name, sep, status = item.partition("=")
        if not sep:
            raise rl.Fail(f"--lane needs NAME=<status text>: {item}")
        lanes[name] = status
    lane_table = rl.Table(f"Lanes (round {a.round})", LANE_COLS)
    for name, status in lanes.items():
        report = f"r{a.round}/lanes/{name}.md" if status == "Ran" else ""
        lane_table.add(**{"Lane": name, "Status": status, "Report": report})
    if ledger_path(a.evidence).is_file():
        tables = load_ledger(a.evidence)
        if any(t.title == cov.title for t in tables):
            raise rl.Fail(f"round {a.round} is already seeded")
        tables += [cov, lane_table]
    else:
        tables = [
            cov,
            rl.Table("Findings", FINDING_COLS),
            lane_table,
            rl.Table("Decisions", DECISION_COLS),
            rl.Table("Open questions", QUESTION_COLS),
        ]
    threads_table(tables)
    save_ledger(a.evidence, tables)
    print(
        f"seeded round {a.round}: {len(cov.rows)} files, {len(lane_table.rows)} lanes"
    )


def cmd_ids(a):
    """Assign final `<LANE>-<n>` IDs (lane digits dropped, so all CORR<k> share CORR-<n>)
    to the provisional IDs in lanes/*.md and verify/VER<batch>.md, continuing each prefix's
    counter in LEDGER.md; write ID-MAP.md; add a candidate row per new finding. IDs already
    in an existing ID-MAP.md keep their value; a SUPERSEDED-BY entry there sets the row's
    status. Fails when a report is nested below `r<k>/`, holds a finding block it cannot
    parse (reviewlib.unparsed_blocks), has `ID:` lines but no Findings section, cites a provisional ID in its Findings section that
    no report of the round parsed (a merged agent's other lanes included; cite earlier
    rounds by final ID), reports a provisional ID not of the form `<LANE>-p<n>` (`<LANE>`
    is capitals and an optional number) or a finding whose Tier is missing or not one of
    the four tiers, a Kind that is not in findings.md (compared case-insensitively), or a
    `design` finding above IMPORTANT.
    """
    rp = rl.round_dir(a.evidence, a.round)
    require_flat(rp)
    kinds = {k.casefold() for k in known_kinds()}
    tables = load_ledger(a.evidence)
    ft = rl.find_table(tables, "Findings")
    map_path = rp / "ID-MAP.md"
    old = (
        rl.parse_tables(map_path.read_text(encoding="utf-8"), "ID-MAP.md")[0].rows
        if map_path.is_file()
        else []
    )
    mapping = {r["Lane / provisional"].rsplit("/", 1)[-1]: r for r in old}
    counters = {}

    def note(final):
        m = re.fullmatch(r"(.+)-(\d+)", final)
        if m:
            counters[m.group(1)] = max(counters.get(m.group(1), 0), int(m.group(2)))

    for r in ft.rows:
        note(r["ID"])
    for r in old:
        note(r["Final ID"])
    reported = {}
    unparsed = []
    tokens = []
    for path in rl.lane_files(rp):
        text = path.read_text(encoding="utf-8")
        if rl.unparsed_blocks(text):
            unparsed.append(path.name)
        sections = rl.split_sections(text)
        if "Findings" not in sections and any(
            rl.ID_LINE.match(line) for line in text.splitlines()
        ):
            raise rl.Fail(
                f"{path.name}: has `ID:` lines but no Findings section: put the "
                "findings under a `## Findings` heading"
            )
        findings = sections.get("Findings", "")
        tokens += [
            (path.name, t) for t in set(partition.PROVISIONAL_ID.findall(findings))
        ]
        for f in rl.parse_findings(text):
            prov = f["ID"]
            if f.get("Tier") not in rl.TIERS:
                raise rl.Fail(
                    f"{path.name}: {prov}: Tier '{f.get('Tier', '')}' is not one of "
                    + ", ".join(rl.TIERS)
                )
            kind = f.get("Kind", "")
            if kind.strip().casefold() not in kinds:
                raise rl.Fail(
                    f"{path.name}: {prov}: Kind '{kind}' is not one of "
                    + ", ".join(known_kinds())
                )
            if is_design(kind) and tier_exceeds_design_cap(f["Tier"]):
                raise rl.Fail(
                    f"{path.name}: {prov}: a design finding is at most "
                    f"{DESIGN_MAX_TIER}, not {f['Tier']}; prove a blocking concern "
                    "as a defect"
                )
            m = re.fullmatch(r"([A-Z]+\d*)-p(\d+)", prov)
            if not m:
                raise rl.Fail(
                    f"{path.name}: bad provisional ID {prov}: write <LANE>-p<n>; a "
                    "follow-up continues its lane's p<n>, never <LANE>-f<k>-p<n>"
                )
            if prov in reported:
                raise rl.Fail(f"provisional ID {prov} reported twice")
            reported[prov] = (path.stem, f, re.sub(r"\d+$", "", m.group(1)))
    if unparsed:
        raise rl.Fail(
            f"unparsed finding blocks in {', '.join(unparsed)}: write each finding as "
            "plain labelled lines starting at column 0, ID: first (no bullet, bold or "
            "partial fence)"
        )
    lost = sorted(
        f"{name}: {t}" for name, t in tokens if t not in reported and t not in mapping
    )
    if lost:
        raise rl.Fail(
            f"provisional IDs no report parsed: {', '.join(lost)}: write each finding "
            "as plain labelled lines starting at column 0; cite earlier rounds by final ID"
        )
    for prov, (stem, f, prefix) in sorted(reported.items(), key=lambda kv: kv[1][0]):
        if prov not in mapping:
            counters[prefix] = counters.get(prefix, 0) + 1
            mapping[prov] = {
                "Lane / provisional": f"{stem}/{prov}",
                "Final ID": f"{prefix}-{counters[prefix]}",
                "SUPERSEDED-BY": "",
            }
    rows = {r["ID"]: r for r in ft.rows}
    added = 0
    for prov, m in mapping.items():
        final = m["Final ID"]
        if final not in rows and prov in reported:
            f = reported[prov][1]
            known = re.search(
                r"understated: known-open-item (K\d+)", " ".join(f.values())
            )
            tier = f.get("Tier", "")
            ft.add(
                **{
                    "ID": final,
                    "Tier": f"{tier} -> {tier}",
                    "Kind": f.get("Kind", ""),
                    "Claim": claim_of(f.get("Actual", "")),
                    "Where": collapse(f.get("Where", "")),
                    "Evidence": collapse(f.get("Proof", "")),
                    "Round opened": a.round,
                    "known-open-item": known.group(1) if known else "",
                }
            )
            rows[final] = ft.rows[-1]
            added += 1
        if m["SUPERSEDED-BY"] and final in rows:
            rows[final]["Status"] = f"SUPERSEDED-BY:{m['SUPERSEDED-BY']}"
    idmap = rl.Table(
        "ID-MAP",
        IDMAP_COLS,
        [{c: m.get(c, "") for c in IDMAP_COLS} for m in mapping.values()],
    )
    rl.write(map_path, rl.render_tables([idmap]))
    save_ledger(a.evidence, tables)
    print(f"ids: {len(mapping)} mapped, {added} rows added")


def cmd_cluster(a):
    """Supersede duplicate findings of this round by one kept finding: set each duplicate's
    SUPERSEDED-BY cell in ID-MAP.md to the kept ID, repoint ID-MAP cells and ledger statuses
    that point at a duplicate, then run `ids` to apply them. Fails when a duplicate is not a
    final ID of this round's ID-MAP.md, the kept ID is unknown, itself superseded or among
    the duplicates."""
    rp = rl.round_dir(a.evidence, a.round)
    map_path = rp / "ID-MAP.md"
    if not map_path.is_file():
        raise rl.Fail(f"missing {map_path}; run ledger.py ids")
    idmap = rl.parse_tables(map_path.read_text(encoding="utf-8"), "ID-MAP.md")[0]
    by_final = {r["Final ID"]: r for r in idmap.rows}
    tables = load_ledger(a.evidence)
    findings = rl.find_table(tables, "Findings").rows
    status = {r["ID"]: r["Status"] for r in findings}
    dups = set(a.dups)
    if a.keep in dups:
        raise rl.Fail(f"{a.keep} is both kept and a duplicate")
    if a.keep not in by_final and a.keep not in status:
        raise rl.Fail(f"unknown ID {a.keep}")
    if by_final.get(a.keep, {}).get("SUPERSEDED-BY") or status.get(
        a.keep, ""
    ).startswith("SUPERSEDED-BY"):
        raise rl.Fail(f"{a.keep} is itself superseded; keep the finding it points at")
    unknown = sorted(dups - by_final.keys())
    if unknown:
        raise rl.Fail(f"not a final ID of r{a.round}/ID-MAP.md: {', '.join(unknown)}")
    for r in idmap.rows:
        if r["Final ID"] in dups or r["SUPERSEDED-BY"] in dups:
            r["SUPERSEDED-BY"] = a.keep
    pointers = {f"SUPERSEDED-BY:{d}" for d in dups}
    for r in findings:
        if r["Status"] in pointers:
            r["Status"] = f"SUPERSEDED-BY:{a.keep}"
    rl.write(map_path, rl.render_tables([idmap]))
    save_ledger(a.evidence, tables)
    print(f"cluster: {', '.join(sorted(dups))} superseded by {a.keep}")
    cmd_ids(a)


def cmd_coverage(a):
    """Copy each owner lane's read depth and tests (lane report Coverage rows) into this
    round's Coverage rows. Reports paths still `pending`, and an `ignored:` line with the
    reason for an owner lane's row that names a pending file by a path suffix or groups
    files with braces or globs; other paths a lane lists that are not changed files are
    ignored silently. Fails when a report is nested below `r<k>/` or an owner lane's row
    for a changed file has a depth other than full, diff-only or sampled."""
    rp = rl.round_dir(a.evidence, a.round)
    require_flat(rp)
    tables = load_ledger(a.evidence)
    cov = rl.find_table(tables, f"Coverage (round {a.round})")
    rows = {r["File"]: r for r in cov.rows}
    reports = read_reports(rp)
    own_reports = {stem for stem, _ in reports}
    owners = {r["Owner lane"] for r in cov.rows}
    updated, bad, unmatched = 0, [], []
    for stem, text in reports:
        lane = re.sub(r"-f\d+$", "", stem)
        for path, depth, tests in rl.coverage_rows(text):
            row = rows.get(path)
            if not row:
                if lane in owners:
                    unmatched.append((stem, path))
                continue
            if not (row["Owner lane"] == lane or row["Owner lane"] not in own_reports):
                continue
            if depth not in rl.READ_DEPTHS:
                bad.append(f"{stem}: {path}: read depth '{depth}'")
                continue
            row["Read depth"], row["Tests reaching it"] = depth, tests
            updated += 1
    save_ledger(a.evidence, tables)
    pending = [r["File"] for r in cov.rows if r["Read depth"] == "pending"]
    print(f"coverage: {updated} rows copied, {len(pending)} pending")
    for path in pending:
        print(f"pending: {path}")
    for stem, cell in unmatched:
        if re.search(r"[{}*?]", cell):
            print(f"ignored: {stem}: {cell} (one row per file: no braces or globs)")
            continue
        hits = [p for p in pending if p.endswith("/" + cell)]
        if len(hits) == 1:
            print(f"ignored: {stem}: {cell} (did you mean {hits[0]}?)")
    for reason in bad:
        print(f"non-conforming: {reason}")
    if bad:
        raise rl.Fail(f"{len(bad)} non-conforming Coverage rows")


def crosses(reported, final):
    return (reported in BLOCKING_TIERS) != (final in BLOCKING_TIERS)


def read_verify(path, fid):
    """The verifier block of path, or a reason string when it does not conform."""
    v = rl.parse_verifier(path.read_text(encoding="utf-8"))
    if v.get("ID") != fid:
        return f"{path.name}: ID is not {fid}"
    if v.get("Verdict") not in rl.VERDICTS:
        return f"{path.name}: bad Verdict"
    if v.get("Tier") not in rl.TIERS:
        return f"{path.name}: bad Tier"
    if v["Verdict"] == "PARTIAL" and not v.get("Claim"):
        return f"{path.name}: PARTIAL without Claim"
    return v


def cmd_verdicts(a):
    """Set verdict, status, final tier and (PARTIAL) the verifier's narrowed claim on each
    ledger row that has verify/<ID>.md; a verify/<ID>-2.md that differs from the first
    replaces it. Lists candidates without a verify file and findings that still need a
    second verifier (REFUTED at BLOCKING/IMPORTANT, or a final tier across the
    IMPORTANT/SUGGESTION line from the reported tier; PARTIAL keeping its side does not).
    Exits 1 when any finding is listed as missing or needing a second verifier, or a verify
    file does not conform.
    """
    rp = rl.round_dir(a.evidence, a.round)
    tables = load_ledger(a.evidence)
    ft = rl.find_table(tables, "Findings")
    bad, updated, pending = [], 0, 0
    for row in ft.rows:
        status, fid = row["Status"], row["ID"]
        if (
            status.startswith(("SUPERSEDED-BY", "FIXED", "DEFERRED:"))
            or status == "ACCEPTED-RISK"
        ):
            continue
        first_path = rp / "verify" / f"{fid}.md"
        if not first_path.is_file():
            if not row["Verdict"]:
                print(f"missing: {fid}")
                pending += 1
            continue
        vs = [read_verify(first_path, fid)]
        second_path = rp / "verify" / f"{fid}-2.md"
        if second_path.is_file():
            vs.append(read_verify(second_path, fid))
        if any(isinstance(v, str) for v in vs):
            bad += [v for v in vs if isinstance(v, str)]
            continue
        first, final = vs[0], vs[-1]
        reported = rl.tier_pair(row["Tier"])[0]
        if is_design(row["Kind"]):
            over = [v for v in vs if tier_exceeds_design_cap(v["Tier"])]
            if over:
                bad.append(
                    f"{fid}: a design finding is at most {DESIGN_MAX_TIER}, not "
                    f"{over[0]['Tier']}; file a blocking concern as a VER defect "
                    "with its own proof"
                )
                continue
        if len(vs) == 1:
            why = None
            if first["Verdict"] == "REFUTED" and reported in BLOCKING_TIERS:
                why = f"REFUTED {reported}"
            elif crosses(reported, first["Tier"]):
                why = f"tier {reported} -> {first['Tier']}"
            if why:
                print(f"second verifier needed: {fid} ({why})")
                pending += 1
        row["Verdict"] = final["Verdict"]
        row["Status"] = (
            final["Verdict"]
            if final["Verdict"] in ("REFUTED", "UNVERIFIED")
            else "OPEN"
        )
        row["Tier"] = f"{reported} -> {final['Tier']}"
        if final["Verdict"] == "PARTIAL":
            row["Claim"] = collapse(final["Claim"])
        if final.get("Needs human decision"):
            print(f"needs-decision: {fid}: {collapse(final['Needs human decision'])}")
        updated += 1
    save_ledger(a.evidence, tables)
    print(f"verdicts: {updated} rows updated")
    for reason in bad:
        print(f"non-conforming: {reason}")
    if bad:
        raise rl.Fail(f"{len(bad)} non-conforming verify files")
    if pending:
        raise rl.Fail(
            f"{pending} findings missing a verdict or needing a second verifier"
        )


def cmd_mlines(a):
    """Collect each lane's `M<n>:` lines (the last one per rule wins). Prints one line per
    rule; each FAIL and UNVERIFIED also prints an `ORCH process` filing line. A rule whose
    owner lane (M1/M3 TESTQ, M2 TESTB, M4/M5 AUTH) returned only `N/A:` is a vacuous
    PASS; any other rule with no line is missing and the command exits 1."""
    rp = rl.round_dir(a.evidence, a.round)
    found, kinds = {}, {}
    for stem, text in read_reports(rp):
        kinds[re.sub(r"-f\d+$", "", stem)] = rl.report_kind(text)
        for n, status, evidence in rl.parse_mlines(text):
            found[n] = (stem, status, evidence)
    missing = 0
    for n in sorted(M_OWNERS):
        owner = M_OWNERS[n]
        if n in found:
            stem, status, evidence = found[n]
            print(f"M{n} {status} ({stem}) {evidence}".rstrip())
            if status == "FAIL":
                print(f"file ORCH process BLOCKING: M{n} FAIL: {evidence}")
            elif status == "UNVERIFIED":
                print(
                    f"file ORCH process (tier per policy M-rules): M{n} UNVERIFIED: {evidence}"
                )
        elif kinds.get(owner) == "NA":
            print(f"M{n} PASS ({owner} N/A, vacuous)")
        else:
            missing += 1
            print(
                f"missing: M{n} ({owner}: "
                + ("no M-line" if owner in kinds else "no report")
                + ")"
            )
    if missing:
        raise rl.Fail(f"{missing} M-lines missing")


def cmd_counts(a):
    """Per final tier: OPEN, UNVERIFIED, candidate (no verdict), REFUTED and other closed
    rows; rows with a known-open-item; and the SKILL.md Completion check: Closure is OPEN
    while a BLOCKING or IMPORTANT row is OPEN, UNVERIFIED or a candidate, or this round's
    Lanes table has a FAILED lane or a STOP, or a question waits: every Open questions row
    and every Decisions row with an empty Decision cell. An answered question is moved from
    Open questions into Decisions."""
    tables = load_ledger(a.evidence)
    ft = rl.find_table(tables, "Findings")
    counts = {t: {} for t in rl.TIERS}
    waits = []
    for r in ft.rows:
        final = rl.tier_pair(r["Tier"])[1]
        key = {
            "": "candidate",
            "OPEN": "OPEN",
            "UNVERIFIED": "UNVERIFIED",
            "REFUTED": "REFUTED",
        }.get(r["Status"], "closed")
        counts.setdefault(final, {})
        counts[final][key] = counts[final].get(key, 0) + 1
        if key in ("candidate", "OPEN", "UNVERIFIED") and final in BLOCKING_TIERS:
            waits.append(f"{r['ID']} ({final} {key})")
        if r["known-open-item"]:
            print(
                f"known-open-item: {r['ID']} {r['known-open-item']} ({r['Status'] or 'candidate'})"
            )
    for tier, c in counts.items():
        print(
            f"{tier}: "
            + " ".join(
                f"{k} {c.get(k, 0)}"
                for k in ("OPEN", "UNVERIFIED", "candidate", "REFUTED", "closed")
            )
        )
    waits += [
        f"question {r['ID']}" for r in rl.find_table(tables, "Open questions").rows
    ]
    waits += [
        f"decision {r['Question']}"
        for r in rl.find_table(tables, "Decisions").rows
        if not r["Decision"].strip()
    ]
    for t in tables:
        if t.title == f"Lanes (round {a.round})":
            waits += [
                f"lane {r['Lane']} ({r['STOP'] and 'STOP' or r['Status']})"
                for r in t.rows
                if r["Status"].startswith("FAILED") or r["STOP"]
            ]
    print("Closure: " + ("OPEN; waiting: " + ", ".join(waits) if waits else "CLOSED"))


def cmd_set(a):
    """Set one finding's status by hand: `FIXED@<sha>` (needs --class, the evidence class of
    the proof that it no longer holds), `ACCEPTED-RISK` (needs --note, the human decision;
    also appends a Decisions row), `DEFERRED:<ID>` (including `DEFERRED:UNFILED`; closes a
    non-blocking finding routed to the deferred backlog, requires --note for IMPORTANT and
    rejects BLOCKING) or `OPEN` (reopen a closed row and clear its verdict, so `verdicts`
    lists it as missing until it is re-verified). Sets or clears the row's Round closed.
    `verdicts` never touches FIXED, ACCEPTED-RISK or DEFERRED rows."""
    status = a.status
    is_deferred = bool(DEFERRED_STATUS.fullmatch(status))
    if (
        status != "OPEN"
        and status != "ACCEPTED-RISK"
        and not is_deferred
        and not re.fullmatch(r"FIXED@[0-9a-f]{7,40}", status)
    ):
        raise rl.Fail(
            f"status must be FIXED@<sha>, ACCEPTED-RISK, DEFERRED:<ID> or OPEN: {status}"
        )
    if status.startswith("FIXED") and a.evidence_class not in (
        "rerun",
        "text-read",
        "not-exercised",
    ):
        raise rl.Fail("FIXED needs --class rerun|text-read|not-exercised")
    if status == "ACCEPTED-RISK" and not a.note:
        raise rl.Fail("ACCEPTED-RISK needs --note with the human decision")
    tables = load_ledger(a.evidence)
    rows = [r for r in rl.find_table(tables, "Findings").rows if r["ID"] == a.id]
    if not rows:
        raise rl.Fail(f"no finding row {a.id}")
    row = rows[0]
    final_tier = rl.tier_pair(row["Tier"])[1]
    if is_deferred:
        if final_tier == "BLOCKING":
            raise rl.Fail(
                f"{a.id}: BLOCKING findings cannot be DEFERRED; fix or record ACCEPTED-RISK"
            )
        if final_tier == "IMPORTANT" and not a.note:
            raise rl.Fail(
                f"{a.id}: DEFERRED on an IMPORTANT finding needs --note with the human decision"
            )
    row["Status"] = status
    row["Round closed"] = "" if status == "OPEN" else str(a.round)
    if status == "OPEN":
        row["Verdict"] = (
            ""  # `verdicts` then lists it as `missing:` until a verifier files a new verdict
        )
    if status.startswith("FIXED"):
        row["Evidence"] = collapse(f"{a.evidence_class}: {a.note or row['Evidence']}")
    if status == "ACCEPTED-RISK":
        rl.find_table(tables, "Decisions").add(
            **{
                "Round": a.round,
                "Question": f"Accept the risk of {a.id}?",
                "Decision": collapse(a.note),
                "Findings affected": a.id,
            }
        )
    elif is_deferred and final_tier == "IMPORTANT":
        rl.find_table(tables, "Decisions").add(
            **{
                "Round": a.round,
                "Question": f"Defer {a.id} ({status})?",
                "Decision": collapse(a.note),
                "Findings affected": a.id,
            }
        )
    save_ledger(a.evidence, tables)
    print(f"{a.id}: {status}")


def threads_table(tables):
    """The Threads table of a ledger, appended when an older ledger lacks it."""
    for t in tables:
        if t.title == "Threads":
            return t
    t = rl.Table("Threads", THREAD_COLS)
    tables.append(t)
    return t


def read_posted(path):
    """(URL, [ID, ...]) per line of a posted.tsv: `<comment URL><TAB><ID>[,<ID>...]`."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        url, sep, ids = line.partition("\t")
        found = [i.strip() for i in ids.split(",") if i.strip()]
        if not sep or not found:
            raise rl.Fail(f"{path} line {n}: expected <comment URL><TAB><ID>[,<ID>...]")
        out.append((url.strip(), found))
    return out


def cmd_link(a):
    """Link posted comments to findings: one Threads row (Opened by `review`, State and
    Last reply empty, Round seen <round>) per (comment URL, final ID). Takes a posted.tsv
    (`--from`) or one `<URL> <ID>[,<ID>...]`. Re-linking adds no row. Fails, writing
    nothing, on a URL that is not a web comment URL (`.../pull/<N>#discussion_r<id>`, never
    the API URL) or an ID that is not a Findings row, naming each."""
    if a.source:
        if a.url or a.ids:
            raise rl.Fail("give --from <posted.tsv> or <URL> <ID>, not both")
        pairs = read_posted(a.source)
    elif a.url and a.ids:
        pairs = [(a.url, [i for i in a.ids.split(",") if i])]
    else:
        raise rl.Fail("give --from <posted.tsv> or <URL> <ID>")
    tables = load_ledger(a.evidence)
    known = {r["ID"] for r in rl.find_table(tables, "Findings").rows}
    bad_urls = sorted({u for u, _ in pairs if not COMMENT_URL.fullmatch(u)})
    if bad_urls:
        raise rl.Fail(
            "not a web comment URL (.../pull/<N>#discussion_r<id>): "
            + ", ".join(bad_urls)
        )
    unknown = sorted({i for _, ids in pairs for i in ids if i not in known})
    if unknown:
        raise rl.Fail("not in the ledger: " + ", ".join(unknown))
    threads = threads_table(tables)
    have = {(r["Thread URL"], r["Finding"]) for r in threads.rows}
    added = 0
    for url, ids in pairs:
        for fid in ids:
            if (url, fid) not in have:
                have.add((url, fid))
                threads.add(
                    **{
                        "Thread URL": url,
                        "Finding": fid,
                        "Opened by": "review",
                        "Round seen": a.round,
                    }
                )
                added += 1
    save_ledger(a.evidence, tables)
    print(f"link: {added} rows added, {len(pairs)} comments")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("seed", cmd_seed),
        ("ids", cmd_ids),
        ("cluster", cmd_cluster),
        ("coverage", cmd_coverage),
        ("verdicts", cmd_verdicts),
        ("mlines", cmd_mlines),
        ("counts", cmd_counts),
        ("set", cmd_set),
        ("link", cmd_link),
    ):
        s = sub.add_parser(name, help=fn.__doc__.split("\n\n")[0].split(". ")[0])
        s.add_argument("evidence")
        s.add_argument("round", type=int)
        if name == "seed":
            s.add_argument("--lane", action="append", default=[], metavar="NAME=STATUS")
        if name == "set":
            s.add_argument("id")
            s.add_argument("status")
            s.add_argument("--class", dest="evidence_class")
            s.add_argument("--note", default="")
        if name == "link":
            s.add_argument("--from", dest="source", metavar="POSTED_TSV")
            s.add_argument("url", nargs="?")
            s.add_argument("ids", nargs="?", metavar="ID")
        if name == "cluster":
            s.add_argument("keep")
            s.add_argument("dups", nargs="+", metavar="dup")
        s.set_defaults(fn=fn)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except rl.Fail as e:
        print(f"ledger.py {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
