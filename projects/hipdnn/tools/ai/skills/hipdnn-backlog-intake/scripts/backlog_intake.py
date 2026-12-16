#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Extract and record deferred hipdnn-deep-review findings in a shared KB intake store.

Usage: backlog_intake.py check-store <kb dir>
       backlog_intake.py extract <evidence dir> <round> [--kb DIR] [--deep-review DIR] [--json]
       backlog_intake.py commit <evidence dir> <round> --kb DIR [--ids ID[,ID...]]
                         [--dry-run] [--offline-fallback] [--update-ledger]
                         [--skip-sweep-check] [--deep-review DIR]
       backlog_intake.py preflight --kb DIR --paths PATH [PATH ...] [--json]

Exits 1 with a one-line reason on failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parents[2]
SIBLING = "hipdnn-deep-review"
INTAKE_SUBDIR = "deferred-intake"

PATH_RE = re.compile(
    r"(?:\$BASE:|\$HEAD:)?((?:projects|dnn-providers|shared|\.github|cmake|tools)"
    r"/[A-Za-z0-9_./+-]+?)(?::(\d+)(?:-(\d+))?)?(?=[\s,;)\]`'\"]|$)"
)
SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_:]{2,63})(?:\(\))?`")
PR_NUM_RE = re.compile(r"(?:/pull/|#|\bpr)(\d+)\b", re.IGNORECASE)
TMP_FALLBACK_RE = re.compile(r"hipdnn-review-knowledge-", re.IGNORECASE)


class Fail(Exception):
    """A user-facing failure; the CLI prints it and exits 1."""


def deep_review_scripts(explicit: str | None = None) -> Path:
    base = Path(explicit) if explicit else SKILLS_DIR / SIBLING
    scripts = base / "scripts"
    if not (scripts / "reviewlib.py").is_file():
        raise Fail(
            f"sibling skill '{SIBLING}' not found at {base}; install it alongside this skill "
            "or pass --deep-review <dir>"
        )
    return scripts


def load_deep_review(explicit: str | None = None):
    scripts = deep_review_scripts(explicit)
    sdir = str(scripts)
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    import comments as dr_comments  # noqa: E402
    import ledger as dr_ledger  # noqa: E402
    import partition as dr_partition  # noqa: E402
    import reviewlib as rl  # noqa: E402

    return rl, dr_partition, dr_ledger, dr_comments


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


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


def validate_kb_store(kb: Path) -> Path:
    kb = kb.resolve()
    if not kb.is_dir():
        raise Fail(f"knowledge base directory does not exist: {kb}")
    if TMP_FALLBACK_RE.search(kb.name):
        raise Fail(
            f"refusing ephemeral local fallback knowledge dir ({kb}); pass a shared git-backed KB checkout"
        )
    code, top, err = git_run(kb, "rev-parse", "--show-toplevel")
    if code != 0:
        raise Fail(
            f"{kb} is not a git repository ({err.strip()}); refusing non-shared store"
        )
    code, remotes, _ = git_run(kb, "remote")
    if code != 0 or not remotes.strip():
        raise Fail(
            f"{kb} has no configured git remote; refusing local-only knowledge dir"
        )
    return Path(top.strip()).resolve()


def intake_dirs(kb: Path) -> tuple[Path, Path, Path]:
    root = kb / INTAKE_SUBDIR
    return root / "items", root / "sightings", root / "closed"


def parse_pin_kv(pin_path: Path) -> dict[str, str]:
    if not pin_path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in pin_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            key = k.strip()
            if key and not key.startswith("#"):
                out[key] = v.strip()
    return out


def extract_paths(where: str) -> list[dict]:
    cleaned = where.replace("`", "")
    seen: set[tuple[str, int | None, int | None]] = set()
    out: list[dict] = []
    for m in PATH_RE.finditer(cleaned):
        path = m.group(1)
        l1 = int(m.group(2)) if m.group(2) else None
        l2 = int(m.group(3)) if m.group(3) else None
        key = (path, l1, l2)
        if key not in seen:
            seen.add(key)
            out.append({"path": path, "line_start": l1, "line_end": l2})
    return out


def extract_symbols(where: str, actual: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in (where, actual):
        for m in SYMBOL_RE.finditer(text):
            sym = m.group(1)
            if sym not in seen and "/" not in sym and not sym.isupper():
                seen.add(sym)
                found.append(sym)
    return found[:8]


def top_component(path: str) -> str:
    parts = path.split("/")
    if len(parts) >= 2 and parts[0] in ("projects", "dnn-providers", "shared"):
        return f"{parts[0]}/{parts[1]}"
    return parts[0] if parts else "root"


def classify_risk(kind: str, paths: list[dict]) -> str:
    components = {top_component(p["path"]) for p in paths}
    if len(components) > 1:
        return "cross-project"
    k = kind.strip().casefold()
    if k == "defect":
        return "defect"
    if k == "test-gap":
        return "test-gap"
    return "hygiene"


def normalize_token(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().casefold())


def make_item_id(date_str: str, areas: list[str], primary_path: str, claim: str) -> str:
    digest = hashlib.sha256(
        f"{','.join(areas)}|{primary_path}|{normalize_token(claim)[:120]}".encode(
            "utf-8"
        )
    ).hexdigest()[:8]
    compact_date = date_str.replace("-", "")
    return f"{compact_date}-{digest}"


def sanitize_key(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return cleaned[:48] or "review"


def extract_pr_number(change: str, evidence: Path) -> str | None:
    for src in (change, evidence.name, evidence.parent.name):
        m = PR_NUM_RE.search(src)
        if m:
            return m.group(1)
    return None


def load_open_items(kb: Path) -> dict[str, dict]:
    items_dir, _, closed_dir = intake_dirs(kb)
    if not items_dir.is_dir():
        return {}
    closed_ids = (
        {p.stem for p in closed_dir.glob("*.json")} if closed_dir.is_dir() else set()
    )
    out: dict[str, dict] = {}
    for p in sorted(items_dir.glob("*.json")):
        if p.stem in closed_ids:
            continue
        out[p.stem] = read_json(p)
    return out


def find_existing_match(candidate: dict, open_items: dict[str, dict]) -> str | None:
    cand_paths = {p["path"] for p in candidate["paths"]}
    cand_syms = set(candidate["symbols"])
    cand_claim = normalize_token(candidate["claim"])[:100]
    for iid, existing in open_items.items():
        ex_paths = {p["path"] for p in existing.get("paths", [])}
        ex_syms = set(existing.get("symbols", []))
        if cand_paths and (cand_paths & ex_paths):
            # Same file + overlapping symbol, or same file + same kind & similar claim.
            if cand_syms and (cand_syms & ex_syms):
                return iid
            ex_claim = normalize_token(existing.get("claim", ""))[:100]
            if (
                existing.get("kind") == candidate["kind"]
                and cand_claim
                and cand_claim[:50] == ex_claim[:50]
            ):
                return iid
    return None


def extract_candidates(
    evidence: Path,
    round_num: int,
    kb: Path | None = None,
    deep_review: str | None = None,
) -> dict:
    rl, dr_partition, dr_ledger, dr_comments = load_deep_review(deep_review)
    ev = evidence.resolve()
    ledger_file = ev / "LEDGER.md"
    if not ledger_file.is_file():
        raise Fail(f"missing {ledger_file}")
    tables = rl.parse_tables(ledger_file.read_text(encoding="utf-8"), "LEDGER.md")
    findings_tbl = next((t for t in tables if t.title == "Findings"), None)
    if findings_tbl is None:
        return {
            "skipped": True,
            "reason": "non-standard ledger without a '## Findings' table",
            "eligible": [],
            "dropped_suggestions": 0,
            "blocked_higher_tier": 0,
        }

    rp = ev / f"r{round_num}"
    pin = parse_pin_kv(rp / "PIN.md")
    blocks = dr_comments.finding_blocks(ev) if rp.is_dir() else {}
    open_items = load_open_items(kb) if kb and kb.is_dir() else {}

    pinned = pin.get("Pinned", "")
    date_str = (
        pinned[:10]
        if re.match(r"^\d{4}-\d{2}-\d{2}", pinned)
        else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    )
    change = pin.get("Change", ev.name)
    source_pr = extract_pr_number(change, ev)
    source_key = sanitize_key(
        pin.get("KEY", f"pr{source_pr}" if source_pr else ev.name)
    )

    eligible: list[dict] = []
    dropped_suggestions = 0
    blocked_higher = 0

    for row in findings_tbl.rows:
        fid = row.get("ID", "").strip()
        _, ftier = rl.tier_pair(row.get("Tier", ""))
        kind = row.get("Kind", "").strip()
        status = row.get("Status", "").strip()
        st_upper = status.upper()
        if (
            st_upper.startswith(("FIXED", "SUPERSEDED-BY", "DEFERRED:"))
            or st_upper == "REFUTED"
            or not st_upper
        ):
            continue

        if ftier == "SUGGESTION":
            dropped_suggestions += 1
            continue
        if ftier == "BLOCKING":
            blocked_higher += 1
            continue
        if ftier == "IMPORTANT" and st_upper != "ACCEPTED-RISK":
            blocked_higher += 1
            continue
        if ftier == "FUTURE WORK" and st_upper not in (
            "OPEN",
            "UNVERIFIED",
            "ACCEPTED-RISK",
        ):
            continue

        block = blocks.get(fid, {})
        where = (block.get("Where") or row.get("Where") or "").strip()
        actual = (block.get("Actual") or row.get("Claim") or "").strip()
        expected = (block.get("Expected") or "").strip()
        fix = (block.get("Fix") or "").strip()
        claim = row.get("Claim", "").strip() or dr_ledger.claim_of(actual)

        paths = extract_paths(where)
        areas = (
            sorted({dr_partition.area_of(p["path"]) for p in paths})
            if paths
            else ["unclassified"]
        )
        symbols = extract_symbols(where, actual)
        risk_class = classify_risk(kind, paths)
        primary_path = paths[0]["path"] if paths else ""
        item_id = make_item_id(date_str, areas, primary_path, claim)

        candidate = {
            "finding_id": fid,
            "item_id": item_id,
            "tier": ftier,
            "kind": kind,
            "status": status,
            "verdict": row.get("Verdict", "").strip(),
            "risk_class": risk_class,
            "areas": areas,
            "cross_area": len(areas) > 1,
            "paths": paths,
            "symbols": symbols,
            "where": where,
            "claim": claim,
            "expected": expected,
            "actual": actual,
            "fix": fix,
            "evidence": row.get("Evidence", "").strip(),
            "source_pr": source_pr,
            "source_key": source_key,
            "source_change": change,
            "base_sha": pin.get("BASE", ""),
            "head_sha": pin.get("HEAD", ""),
            "repo": pin.get("Repo", ""),
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "date": date_str,
        }
        match_id = find_existing_match(candidate, open_items)
        candidate["match_id"] = match_id
        candidate["action"] = f"SIGHTING:{match_id}" if match_id else "NEW"
        eligible.append(candidate)

    return {
        "skipped": False,
        "evidence": str(ev),
        "round": round_num,
        "source_pr": source_pr,
        "source_key": source_key,
        "eligible": eligible,
        "dropped_suggestions": dropped_suggestions,
        "blocked_higher_tier": blocked_higher,
    }


def cmd_check_store(a) -> None:
    top = validate_kb_store(Path(a.kb))
    print(
        f"ok: shared KB git repo at {top} (store: {Path(a.kb).resolve() / INTAKE_SUBDIR})"
    )


def cmd_extract(a) -> None:
    kb = Path(a.kb).resolve() if a.kb else None
    result = extract_candidates(
        Path(a.evidence), a.round, kb=kb, deep_review=a.deep_review
    )
    if a.json:
        print(json.dumps(result, indent=2))
        return
    if result["skipped"]:
        print(f"skipped: {result['reason']}")
        return
    print(
        f"extract: {len(result['eligible'])} eligible, "
        f"{result['dropped_suggestions']} SUGGESTION dropped, "
        f"{result['blocked_higher_tier']} in-flight BLOCKING/IMPORTANT excluded"
    )
    if not result["eligible"]:
        return
    print("| ID | Tier | Risk | Areas | Action | Claim |")
    print("|---|---|---|---|---|---|")
    for item in result["eligible"]:
        claim_one = " ".join(item["claim"].split())[:100].replace("|", "\\|")
        print(
            f"| {item['finding_id']} | {item['tier']} | {item['risk_class']} | "
            f"{', '.join(item['areas'])} | {item['action']} | {claim_one} |"
        )


def check_sweep_if_present(
    evidence: Path, round_num: int, deep_review: str | None
) -> None:
    rp = evidence / f"r{round_num}"
    if not (rp / "PIN.md").is_file():
        return
    _, _, _, dr_comments = load_deep_review(deep_review)
    rc = dr_comments.main(["check-sweep", str(evidence), str(round_num)])
    if rc != 0:
        raise Fail(
            f"LEAK-sweep check failed for {evidence} round {round_num}; run the LEAK sweep before intake"
        )


def cmd_commit(a) -> None:
    ev = Path(a.evidence).resolve()
    kb = Path(a.kb).resolve()
    _, _, dr_ledger, _ = load_deep_review(a.deep_review)

    offline = False
    try:
        validate_kb_store(kb)
    except Fail as e:
        if not a.offline_fallback:
            raise
        offline = True
        print(f"offline-fallback: {e}", file=sys.stderr)

    result = extract_candidates(
        ev, a.round, kb=None if offline else kb, deep_review=a.deep_review
    )
    if result["skipped"]:
        print(f"skipped: {result['reason']}")
        return

    selected = result["eligible"]
    if a.ids:
        want = {i.strip() for i in a.ids.split(",") if i.strip()}
        have = {c["finding_id"] for c in selected}
        missing = sorted(want - have)
        if missing:
            raise Fail(f"requested IDs not eligible for deferral: {', '.join(missing)}")
        selected = [c for c in selected if c["finding_id"] in want]

    if not selected:
        print("commit: 0 eligible items selected; nothing to write")
        return

    if not offline and not a.skip_sweep_check:
        check_sweep_if_present(ev, a.round, a.deep_review)

    items_dir, sightings_dir, _ = intake_dirs(kb)
    planned: list[tuple[dict, str, Path | None]] = []
    for cand in selected:
        if offline:
            planned.append((cand, "DEFERRED:UNFILED", None))
        elif cand["match_id"]:
            target_id = cand["match_id"]
            sfile = (
                sightings_dir
                / f"{target_id}__{cand['source_key']}_{cand['finding_id']}.json"
            )
            planned.append((cand, f"DEFERRED:{target_id}", sfile))
        else:
            target_id = cand["item_id"]
            ifile = items_dir / f"{target_id}.json"
            if ifile.exists():
                sfile = (
                    sightings_dir
                    / f"{target_id}__{cand['source_key']}_{cand['finding_id']}.json"
                )
                planned.append((cand, f"DEFERRED:{target_id}", sfile))
            else:
                planned.append((cand, f"DEFERRED:{target_id}", ifile))

    for cand, status, dest in planned:
        mode = "DRY-RUN " if a.dry_run else ""
        if dest is None:
            print(f"{mode}{cand['finding_id']} -> {status} (offline fallback)")
        elif dest.parent == sightings_dir:
            print(
                f"{mode}{cand['finding_id']} -> SIGHTING {dest.relative_to(kb).as_posix()} ({status})"
            )
        else:
            print(
                f"{mode}{cand['finding_id']} -> NEW {dest.relative_to(kb).as_posix()} ({status})"
            )

    if a.dry_run:
        return

    for cand, status, dest in planned:
        if dest is not None:
            if dest.parent == sightings_dir:
                payload = {
                    "item_id": status.split(":", 1)[1],
                    "finding_id": cand["finding_id"],
                    "source_pr": cand["source_pr"],
                    "source_key": cand["source_key"],
                    "source_change": cand["source_change"],
                    "base_sha": cand["base_sha"],
                    "head_sha": cand["head_sha"],
                    "where": cand["where"],
                    "claim": cand["claim"],
                    "sighted_at": cand["created_at"],
                }
                write_json(dest, payload)
            else:
                payload = {
                    k: v for k, v in cand.items() if k not in ("match_id", "action")
                }
                write_json(dest, payload)

        if a.update_ledger:
            set_args = ["set", str(ev), str(a.round), cand["finding_id"], status]
            if cand["tier"] == "IMPORTANT":
                set_args += [
                    "--note",
                    f"Deferred ACCEPTED-RISK finding to backlog intake ({status})",
                ]
            rc = dr_ledger.main(set_args)
            if rc != 0:
                raise Fail(f"failed to update LEDGER.md for {cand['finding_id']}")

    print(f"commit: recorded {len(planned)} deferred item(s)")


def path_matches(query: str, target: str) -> bool:
    q = query.strip().lstrip("./").replace("\\", "/")
    t = target.strip().lstrip("./").replace("\\", "/")
    if not q or not t:
        return False
    if q == t:
        return True
    if t.startswith(q.rstrip("/") + "/") or q.startswith(t.rstrip("/") + "/"):
        return True
    return Path(q).name == Path(t).name and Path(q).parent.name == Path(t).parent.name


def cmd_preflight(a) -> None:
    kb = Path(a.kb).resolve()
    items_dir, sightings_dir, closed_dir = intake_dirs(kb)
    queries = a.paths

    closed_map: dict[str, dict] = {}
    if closed_dir.is_dir():
        for p in sorted(closed_dir.glob("*.json")):
            closed_map[p.stem] = read_json(p)

    hits: list[dict] = []
    if items_dir.is_dir():
        for p in sorted(items_dir.glob("*.json")):
            item = read_json(p)
            iid = p.stem
            closed = closed_map.get(iid)
            if closed and closed.get("resolution") != "promoted":
                continue
            item_paths = [entry["path"] for entry in item.get("paths", [])]
            matched = [
                ip for ip in item_paths if any(path_matches(q, ip) for q in queries)
            ]
            if not matched:
                continue
            sightings = (
                len(list(sightings_dir.glob(f"{iid}__*.json")))
                if sightings_dir.is_dir()
                else 0
            )
            hits.append(
                {
                    "item_id": iid,
                    "state": "IN-FLIGHT PROMOTED" if closed else "OPEN INTAKE",
                    "jira": closed.get("jira", "") if closed else "",
                    "steward": closed.get("steward", "") if closed else "",
                    "risk_class": item.get("risk_class", ""),
                    "seen_count": 1 + sightings,
                    "matched_paths": matched,
                    "claim": item.get("claim", ""),
                }
            )

    if a.json:
        print(json.dumps({"queries": queries, "hits": hits}, indent=2))
        return
    if not hits:
        print(f"preflight: clear ({len(queries)} path(s) checked, 0 collisions)")
        return
    print(f"preflight: {len(hits)} collision(s) found")
    for h in hits:
        tag = f"{h['state']} ({h['jira']})" if h["jira"] else h["state"]
        print(
            f"  - [{tag}] {h['item_id']} (seen={h['seen_count']}, {h['risk_class']}): "
            f"{h['claim']} [{', '.join(h['matched_paths'])}]"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s_cs = sub.add_parser("check-store", help="Verify shared KB git store")
    s_cs.add_argument("kb")
    s_cs.set_defaults(fn=cmd_check_store)

    s_ex = sub.add_parser("extract", help="Extract eligible deferred findings")
    s_ex.add_argument("evidence")
    s_ex.add_argument("round", type=int)
    s_ex.add_argument("--kb")
    s_ex.add_argument("--deep-review")
    s_ex.add_argument("--json", action="store_true")
    s_ex.set_defaults(fn=cmd_extract)

    s_cm = sub.add_parser(
        "commit", help="Write approved intake items and update LEDGER.md"
    )
    s_cm.add_argument("evidence")
    s_cm.add_argument("round", type=int)
    s_cm.add_argument("--kb", required=True)
    s_cm.add_argument("--ids", default="")
    s_cm.add_argument("--dry-run", action="store_true")
    s_cm.add_argument("--offline-fallback", action="store_true")
    s_cm.add_argument("--update-ledger", action="store_true")
    s_cm.add_argument("--skip-sweep-check", action="store_true")
    s_cm.add_argument("--deep-review")
    s_cm.set_defaults(fn=cmd_commit)

    s_pf = sub.add_parser("preflight", help="Check paths against queued/in-flight work")
    s_pf.add_argument("--kb", required=True)
    s_pf.add_argument("--paths", nargs="+", required=True)
    s_pf.add_argument("--json", action="store_true")
    s_pf.set_defaults(fn=cmd_preflight)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except Fail as e:
        print(f"backlog_intake.py {args.cmd}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
