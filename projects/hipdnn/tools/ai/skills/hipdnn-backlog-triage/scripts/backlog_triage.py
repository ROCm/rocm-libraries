#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Scan, group and close deferred hipdnn-deep-review intake items for weekly triage.

Usage: backlog_triage.py scan --kb DIR --repo DIR [--ref REF] [--expire-days N]
                         [--evidence-dirs DIR [DIR ...]] [--merged-prs PR[,PR...]] [--json]
       backlog_triage.py brief --kb DIR --repo DIR [--ref REF] [--expire-days N]
                         [--evidence-dirs DIR [DIR ...]] [--merged-prs PR[,PR...]] [--out FILE]
       backlog_triage.py close --kb DIR --ids ID[,ID...]
                         --resolution promoted|resolved-on-develop|expired|wont-do
                         [--jira KEY] [--steward NAME] [--budget-tag TAG] [--note TEXT]
                         [--dry-run] [--force]

Exits 1 with a one-line reason on failure.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

INTAKE_SUBDIR = "deferred-intake"
MAX_BLOCK_ITEMS = 5
SHIFT_LEFT_THRESHOLD = 3
RESOLUTIONS = ("promoted", "resolved-on-develop", "expired", "wont-do")
RISK_PRIORITY = {"cross-project": 0, "defect": 1, "test-gap": 2, "hygiene": 3}
GPU_AREA_PREFIXES = ("provider-", "integration-tests", "miopen-")
UNFILED_ROW_RE = re.compile(
    r"^\|\s*([A-Z][A-Z0-9]*-\d+)\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*DEFERRED:UNFILED\s*\|"
)


class Fail(Exception):
    """A user-facing failure; the CLI prints it and exits 1."""


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path: Path, data: dict) -> None:
    write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Fail(f"invalid JSON in {path}: {e}") from e


def git_run(repo: Path, *args: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def intake_dirs(kb: Path) -> tuple[Path, Path, Path]:
    root = kb / INTAKE_SUBDIR
    return root / "items", root / "sightings", root / "closed"


def parse_date(value: str) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(value[: len(fmt) + 2].strip(), fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def pr_is_merged(
    repo: Path, ref: str, pr_num: str | None, override_merged: set[str]
) -> bool | None:
    if not pr_num:
        return None
    if pr_num in override_merged:
        return True
    code, out, _ = git_run(
        repo, "log", ref, "--oneline", "--grep", f"#{pr_num}", "-n", "1"
    )
    if code != 0:
        return None
    return bool(out.strip())


def file_line_count_at_ref(repo: Path, ref: str, rel_path: str) -> int | None:
    code, out, _ = git_run(repo, "show", f"{ref}:{rel_path}")
    if code != 0:
        return None
    return out.count("\n") + (0 if out.endswith("\n") or not out else 1)


def check_item_freshness(
    repo: Path,
    ref: str,
    item: dict,
    merged_cache: dict[str, bool | None],
    override_merged: set[str],
) -> tuple[str, list[str]]:
    paths = item.get("paths", [])
    pr_num = item.get("source_pr")
    if pr_num and pr_num not in merged_cache:
        merged_cache[pr_num] = pr_is_merged(repo, ref, pr_num, override_merged)
    is_merged = merged_cache.get(pr_num) if pr_num else None

    if not paths:
        return ("waiting-on-source-PR" if is_merged is False else "still-present"), []

    present = 0
    missing = 0
    drifted = 0
    notes: list[str] = []

    for entry in paths:
        pt = entry["path"]
        l1 = entry.get("line_start")
        l2 = entry.get("line_end") or l1
        nlines = file_line_count_at_ref(repo, ref, pt)
        if nlines is None:
            missing += 1
            notes.append(f"missing:{pt}")
        elif l2 is not None and l2 > nlines:
            drifted += 1
            notes.append(f"line-drifted:{pt}({l2}>{nlines})")
        else:
            present += 1

    if missing > 0 and is_merged is False:
        return "waiting-on-source-PR", notes
    if missing == len(paths):
        return "file-missing", notes
    if drifted > 0 or missing > 0:
        return "drifted", notes
    return "still-present", notes


def lane_prefix(finding_id: str) -> str:
    return finding_id.split("-", 1)[0] if "-" in finding_id else finding_id


def suggest_ci_tier(areas: list[str], risk_class: str) -> str:
    if risk_class == "hygiene":
        return "quick (CPU-only)"
    if risk_class == "cross-project" or any(
        a.startswith(GPU_AREA_PREFIXES) for a in areas
    ):
        return "standard/external (GPU + superbuild)"
    return "quick (CPU/host)"


def scan_unfiled_ledgers(evidence_dirs: list[str]) -> list[dict]:
    found: list[dict] = []
    for raw in evidence_dirs:
        root = Path(raw)
        if not root.exists():
            continue
        candidates = (
            [root]
            if root.is_file() and root.name == "LEDGER.md"
            else sorted(root.rglob("LEDGER.md"))
        )
        for ledger in candidates:
            for line in ledger.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                m = UNFILED_ROW_RE.match(line)
                if m:
                    found.append(
                        {
                            "ledger": str(ledger),
                            "finding_id": m.group(1).strip(),
                            "tier": m.group(2).strip(),
                            "kind": m.group(3).strip(),
                        }
                    )
    return found


def build_scan(
    kb: Path,
    repo: Path,
    ref: str = "HEAD",
    expire_days: int = 30,
    evidence_dirs: list[str] | None = None,
    override_merged: set[str] | None = None,
    now: datetime | None = None,
) -> dict:
    kb = kb.resolve()
    repo = repo.resolve()
    if not (repo / ".git").exists():
        code, _, err = git_run(repo, "rev-parse", "--git-dir")
        if code != 0:
            raise Fail(f"not a git repository: {repo} ({err.strip()})")
    code, ref_sha, err = git_run(repo, "rev-parse", "--short=12", ref)
    if code != 0:
        raise Fail(f"cannot resolve ref '{ref}' in {repo}: {err.strip()}")
    ref_sha = ref_sha.strip()

    items_dir, sightings_dir, closed_dir = intake_dirs(kb)
    closed_ids = (
        {p.stem for p in closed_dir.glob("*.json")} if closed_dir.is_dir() else set()
    )
    now = now or datetime.now(timezone.utc)
    override_merged = override_merged or set()
    merged_cache: dict[str, bool | None] = {}

    open_records: list[dict] = []
    if items_dir.is_dir():
        for p in sorted(items_dir.glob("*.json")):
            if p.stem in closed_ids:
                continue
            item = read_json(p)
            iid = p.stem
            s_files = (
                sorted(sightings_dir.glob(f"{iid}__*.json"))
                if sightings_dir.is_dir()
                else []
            )
            sightings = [read_json(sf) for sf in s_files]
            seen_count = 1 + len(sightings)

            # Determine latest sighting date for expiry calculation.
            dates = [
                d
                for d in [
                    parse_date(item.get("created_at", "") or item.get("date", "")),
                    *(parse_date(s.get("sighted_at", "")) for s in sightings),
                ]
                if d is not None
            ]
            latest = max(dates) if dates else now
            age_days = max(0, (now - latest).days)
            expired = age_days >= expire_days

            freshness, fresh_notes = check_item_freshness(
                repo, ref, item, merged_cache, override_merged
            )
            source_prs = sorted(
                {
                    str(x)
                    for x in [
                        item.get("source_pr"),
                        *(s.get("source_pr") for s in sightings),
                    ]
                    if x
                }
            )
            open_records.append(
                {
                    "item_id": iid,
                    "finding_id": item.get("finding_id", ""),
                    "lane": lane_prefix(item.get("finding_id", "")),
                    "tier": item.get("tier", ""),
                    "kind": item.get("kind", ""),
                    "risk_class": item.get("risk_class", "hygiene"),
                    "areas": item.get("areas", ["unclassified"]),
                    "cross_area": bool(item.get("cross_area", False)),
                    "claim": item.get("claim", ""),
                    "where": item.get("where", ""),
                    "paths": item.get("paths", []),
                    "seen_count": seen_count,
                    "source_prs": source_prs,
                    "age_days": age_days,
                    "expired": expired,
                    "freshness": freshness,
                    "freshness_notes": fresh_notes,
                }
            )

    # Shift-left recurring pattern detection (>= SHIFT_LEFT_THRESHOLD total sightings).
    pattern_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for rec in open_records:
        primary_area = rec["areas"][0] if rec["areas"] else "unclassified"
        pattern_groups[(primary_area, rec["kind"], rec["lane"])].append(rec)

    shift_left: list[dict] = []
    for (area, kind, lane), recs in sorted(pattern_groups.items()):
        total_sightings = sum(r["seen_count"] for r in recs)
        if total_sightings >= SHIFT_LEFT_THRESHOLD:
            shift_left.append(
                {
                    "area": area,
                    "kind": kind,
                    "lane": lane,
                    "total_sightings": total_sightings,
                    "item_ids": [r["item_id"] for r in recs],
                    "sample_claims": [r["claim"] for r in recs[:3]],
                }
            )
    shift_left.sort(key=lambda x: -x["total_sightings"])

    # Partition open items by disposition bucket.
    stale_candidates = [
        r for r in open_records if r["freshness"] == "file-missing" or r["expired"]
    ]
    held_unmerged = [
        r
        for r in open_records
        if r["freshness"] == "waiting-on-source-PR" and not r["expired"]
    ]
    actionable = [
        r
        for r in open_records
        if r["freshness"] in ("still-present", "drifted") and not r["expired"]
    ]

    # Group actionable items into single-risk-tier, <= MAX_BLOCK_ITEMS candidate blocks.
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in actionable:
        area_key = (
            "+".join(rec["areas"])
            if rec["risk_class"] == "cross-project"
            else (rec["areas"][0] if rec["areas"] else "unclassified")
        )
        grouped[(area_key, rec["risk_class"])].append(rec)

    blocks: list[dict] = []
    for (area_key, risk_class), recs in grouped.items():
        recs.sort(key=lambda r: (-r["seen_count"], r["item_id"]))
        for i in range(0, len(recs), MAX_BLOCK_ITEMS):
            chunk = recs[i : i + MAX_BLOCK_ITEMS]
            all_areas = sorted({a for r in chunk for a in r["areas"]})
            blocks.append(
                {
                    "area_key": area_key,
                    "areas": all_areas,
                    "risk_class": risk_class,
                    "ci_tier": suggest_ci_tier(all_areas, risk_class),
                    "needs_cross_owner_signoff": risk_class == "cross-project"
                    or len(all_areas) > 1,
                    "max_seen": max(r["seen_count"] for r in chunk),
                    "total_sightings": sum(r["seen_count"] for r in chunk),
                    "item_ids": [r["item_id"] for r in chunk],
                    "items": chunk,
                }
            )

    blocks.sort(
        key=lambda b: (
            -b["max_seen"],
            RISK_PRIORITY.get(b["risk_class"], 9),
            -b["total_sightings"],
            b["area_key"],
        )
    )
    for idx, b in enumerate(blocks, 1):
        b["rank"] = idx

    unfiled = scan_unfiled_ledgers(evidence_dirs or [])

    return {
        "kb": str(kb),
        "repo": str(repo),
        "ref": ref,
        "ref_sha": ref_sha,
        "expire_days": expire_days,
        "counts": {
            "open_total": len(open_records),
            "actionable": len(actionable),
            "candidate_blocks": len(blocks),
            "shift_left": len(shift_left),
            "held_waiting_on_pr": len(held_unmerged),
            "stale_or_expired": len(stale_candidates),
            "unfiled_ledger_rows": len(unfiled),
        },
        "stale_or_expired": stale_candidates,
        "shift_left": shift_left,
        "blocks": blocks,
        "held_waiting_on_pr": held_unmerged,
        "unfiled_ledger_rows": unfiled,
    }


def render_brief(scan: dict) -> str:
    c = scan["counts"]
    lines = [
        f"# Weekly Deferred-Backlog Triage Brief ({scan['ref']} @ `{scan['ref_sha']}`)",
        "",
        f"- **Open intake items:** {c['open_total']} "
        f"({c['actionable']} actionable → {c['candidate_blocks']} candidate block(s), "
        f"{c['shift_left']} shift-left candidate(s), "
        f"{c['held_waiting_on_pr']} held `waiting-on-source-PR`, "
        f"{c['stale_or_expired']} stale/expired, "
        f"{c['unfiled_ledger_rows']} `DEFERRED:UNFILED`)",
        f"- **Policy reminder:** ≤{MAX_BLOCK_ITEMS} items / ≤500–600 LOC per block, single risk tier, "
        "10–15% debt budget & 1–2 active block WIP cap (auto-skip promotions if full).",
        "",
    ]

    lines.append("## 1. Auto-Close Candidates (`file-missing` / Expired)")
    if not scan["stale_or_expired"]:
        lines.append("- None.")
    else:
        for r in scan["stale_or_expired"]:
            why = "expired" if r["expired"] else r["freshness"]
            lines.append(
                f"- `{r['item_id']}` ({why}, age={r['age_days']}d, seen={r['seen_count']}): {r['claim']}"
            )
    lines.append("")

    lines.append(
        f"## 2. Shift-Left CI / Lint Gate Candidates (≥{SHIFT_LEFT_THRESHOLD}× Recurrence)"
    )
    if not scan["shift_left"]:
        lines.append("- None.")
    else:
        for s in scan["shift_left"]:
            lines.append(
                f"- **{s['area']} / `{s['lane']}` `{s['kind']}`** "
                f"(sightings={s['total_sightings']}, items={', '.join(s['item_ids'])}): "
                f"{s['sample_claims'][0]}"
            )
    lines.append("")

    lines.append("## 3. Ranked Candidate Work Blocks (Promote-Only to Main Jira)")
    if not scan["blocks"]:
        lines.append("- None.")
    else:
        lines.append(
            "| Rank | Areas | Risk Tier | CI Tier | Max Seen | Items | Cross-Owner Sign-Off |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for b in scan["blocks"]:
            signoff = "Yes" if b["needs_cross_owner_signoff"] else "No"
            lines.append(
                f"| {b['rank']} | {', '.join(b['areas'])} | `{b['risk_class']}` | "
                f"{b['ci_tier']} | {b['max_seen']} | {len(b['items'])} (`{', '.join(b['item_ids'])}`) | {signoff} |"
            )
        lines.append("")
        for b in scan["blocks"]:
            lines.append(
                f"### Block {b['rank']}: {', '.join(b['areas'])} (`{b['risk_class']}`, {b['ci_tier']})"
            )
            lines.append(
                "- **Plain-English impact:** *(summarize customer/reliability/CI consequence before sync)*"
            )
            for r in b["items"]:
                prs = ", ".join(f"#{p}" for p in r["source_prs"]) or "local"
                drift = " *(re-anchor: drifted)*" if r["freshness"] == "drifted" else ""
                lines.append(
                    f"- `{r['item_id']}` (seen={r['seen_count']}, PRs: {prs}, `{r['kind']}`){drift}: {r['claim']}"
                )
            lines.append("")

    lines.append("## 4. Held — `waiting-on-source-PR` (Do Not Assign Yet)")
    if not scan["held_waiting_on_pr"]:
        lines.append("- None.")
    else:
        for r in scan["held_waiting_on_pr"]:
            prs = ", ".join(f"#{p}" for p in r["source_prs"]) or "unmerged"
            lines.append(
                f"- `{r['item_id']}` (PR {prs}, seen={r['seen_count']}): {r['claim']}"
            )
    lines.append("")

    if scan["unfiled_ledger_rows"]:
        lines.append("## 5. Surfaced `DEFERRED:UNFILED` Ledger Rows")
        for u in scan["unfiled_ledger_rows"]:
            lines.append(
                f"- `{u['finding_id']}` ({u['tier']}, `{u['kind']}`) in `{u['ledger']}`"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def cmd_scan(a) -> None:
    merged = {x.strip().lstrip("#") for x in a.merged_prs.split(",") if x.strip()}
    scan = build_scan(
        Path(a.kb),
        Path(a.repo),
        ref=a.ref,
        expire_days=a.expire_days,
        evidence_dirs=a.evidence_dirs,
        override_merged=merged,
    )
    if a.json:
        print(json.dumps(scan, indent=2))
        return
    c = scan["counts"]
    print(
        f"scan ({scan['ref']}@{scan['ref_sha']}): "
        f"open={c['open_total']} actionable={c['actionable']} blocks={c['candidate_blocks']} "
        f"shift_left={c['shift_left']} waiting_pr={c['held_waiting_on_pr']} "
        f"stale_expired={c['stale_or_expired']} unfiled={c['unfiled_ledger_rows']}"
    )


def cmd_brief(a) -> None:
    merged = {x.strip().lstrip("#") for x in a.merged_prs.split(",") if x.strip()}
    scan = build_scan(
        Path(a.kb),
        Path(a.repo),
        ref=a.ref,
        expire_days=a.expire_days,
        evidence_dirs=a.evidence_dirs,
        override_merged=merged,
    )
    text = render_brief(scan)
    if a.out:
        write_text(Path(a.out), text)
        print(f"brief: wrote {a.out}")
    else:
        print(text, end="")


def cmd_close(a) -> None:
    kb = Path(a.kb).resolve()
    items_dir, _, closed_dir = intake_dirs(kb)
    if a.resolution not in RESOLUTIONS:
        raise Fail(f"resolution must be one of {', '.join(RESOLUTIONS)}")
    if a.resolution == "promoted" and not a.jira:
        raise Fail("--resolution promoted requires --jira <JIRA-KEY>")
    ids = [i.strip() for i in a.ids.split(",") if i.strip()]
    if not ids:
        raise Fail("no item IDs supplied")

    missing = [iid for iid in ids if not (items_dir / f"{iid}.json").is_file()]
    if missing:
        raise Fail(f"unknown intake item ID(s): {', '.join(missing)}")
    already = [
        iid for iid in ids if (closed_dir / f"{iid}.json").is_file() and not a.force
    ]
    if already:
        raise Fail(f"already closed (pass --force to overwrite): {', '.join(already)}")

    closed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for iid in ids:
        dest = closed_dir / f"{iid}.json"
        record = {
            "item_id": iid,
            "resolution": a.resolution,
            "jira": a.jira,
            "steward": a.steward,
            "budget_tag": a.budget_tag,
            "note": a.note,
            "closed_at": closed_at,
        }
        mode = "DRY-RUN " if a.dry_run else ""
        print(
            f"{mode}close {iid} -> {a.resolution}" + (f" ({a.jira})" if a.jira else "")
        )
        if not a.dry_run:
            write_json(dest, record)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, fn in (("scan", cmd_scan), ("brief", cmd_brief)):
        s = sub.add_parser(name, help=f"{name} open deferred-intake items")
        s.add_argument("--kb", required=True)
        s.add_argument("--repo", required=True)
        s.add_argument("--ref", default="HEAD")
        s.add_argument("--expire-days", type=int, default=30)
        s.add_argument("--evidence-dirs", nargs="*", default=[])
        s.add_argument("--merged-prs", default="")
        if name == "scan":
            s.add_argument("--json", action="store_true")
        else:
            s.add_argument("--out", default="")
        s.set_defaults(fn=fn)

    s_cl = sub.add_parser("close", help="Record append-only promotion or closure")
    s_cl.add_argument("--kb", required=True)
    s_cl.add_argument("--ids", required=True)
    s_cl.add_argument("--resolution", required=True, choices=RESOLUTIONS)
    s_cl.add_argument("--jira", default="")
    s_cl.add_argument("--steward", default="")
    s_cl.add_argument("--budget-tag", default="")
    s_cl.add_argument("--note", default="")
    s_cl.add_argument("--dry-run", action="store_true")
    s_cl.add_argument("--force", action="store_true")
    s_cl.set_defaults(fn=cmd_close)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except Fail as e:
        print(f"backlog_triage.py {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
