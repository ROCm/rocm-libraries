# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-backlog-triage skill's backlog_triage.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

TOOLS_AI = Path(__file__).resolve().parent.parent
TRIAGE_SCRIPT = (
    TOOLS_AI / "skills" / "hipdnn-backlog-triage" / "scripts" / "backlog_triage.py"
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def triage():
    return _load(TRIAGE_SCRIPT, "hipdnn_backlog_triage")


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

    f1 = repo / "projects/hipdnn/test_sdk/Ref.hpp"
    f1.parent.mkdir(parents=True, exist_ok=True)
    f1.write_text("\n".join(f"line {i}" for i in range(1, 51)) + "\n", encoding="utf-8")

    f2 = repo / "projects/hipdnn/tools/CMakeLists.txt"
    f2.parent.mkdir(parents=True, exist_ok=True)
    f2.write_text("add_test(foo)\n" * 10, encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "feat: merged work (#17509) (#17392)"],
        cwd=repo,
        check=True,
    )
    return repo


def _write_item(kb: Path, item_id: str, data: dict) -> None:
    p = kb / "deferred-intake" / "items" / f"{item_id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _write_sighting(
    kb: Path, item_id: str, suffix: str, pr: str, sighted_at: str
) -> None:
    p = kb / "deferred-intake" / "sightings" / f"{item_id}__{suffix}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({"item_id": item_id, "source_pr": pr, "sighted_at": sighted_at}),
        encoding="utf-8",
    )


def test_scan_classifies_freshness_waiting_pr_expiry_shift_left_and_blocks(
    triage, tmp_path
):
    repo = _init_repo(tmp_path)
    kb = tmp_path / "kb"
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Still-present defect with 2 sightings (seen=3 -> also hits shift-left!).
    _write_item(
        kb,
        "20261210-aaaa1111",
        {
            "finding_id": "TIER-1",
            "tier": "IMPORTANT",
            "kind": "source-claim",
            "risk_class": "hygiene",
            "areas": ["tooling"],
            "claim": "tools/ai/tests pytests not registered in CTest",
            "paths": [
                {
                    "path": "projects/hipdnn/tools/CMakeLists.txt",
                    "line_start": 2,
                    "line_end": 5,
                }
            ],
            "source_pr": "17392",
            "created_at": "2026-12-10T10:00:00Z",
        },
    )
    _write_sighting(kb, "20261210-aaaa1111", "pr17451", "17451", "2026-12-11T10:00:00Z")
    _write_sighting(kb, "20261210-aaaa1111", "pr17471", "17471", "2026-12-12T10:00:00Z")

    # 2. Waiting-on-source-PR: file absent on develop AND PR #17620 is NOT merged.
    _write_item(
        kb,
        "20261211-bbbb2222",
        {
            "finding_id": "APPL-1",
            "tier": "FUTURE WORK",
            "kind": "defect",
            "risk_class": "defect",
            "areas": ["provider-hip-kernel-provider"],
            "claim": "Unmerged jitkc launch geometry hazard",
            "paths": [
                {
                    "path": "dnn-providers/hip-kernel-provider/jitkc/src/api.cpp",
                    "line_start": 10,
                    "line_end": 20,
                }
            ],
            "source_pr": "17620",
            "created_at": "2026-12-11T10:00:00Z",
        },
    )

    # 3. File-missing on MERGED PR #17509 -> resolved-on-develop candidate.
    _write_item(
        kb,
        "20261211-cccc3333",
        {
            "finding_id": "TIER-1",
            "tier": "IMPORTANT",
            "kind": "source-claim",
            "risk_class": "hygiene",
            "areas": ["miopen-test"],
            "claim": "Old test file removed after merge",
            "paths": [
                {
                    "path": "projects/miopen/test/removed.cpp",
                    "line_start": 1,
                    "line_end": 5,
                }
            ],
            "source_pr": "17509",
            "created_at": "2026-12-11T10:00:00Z",
        },
    )

    # 4. Drifted line range on existing file (line 99 > 50 lines) + defect risk tier.
    _write_item(
        kb,
        "20261212-dddd4444",
        {
            "finding_id": "CORR-2",
            "tier": "FUTURE WORK",
            "kind": "defect",
            "risk_class": "defect",
            "areas": ["test-sdk"],
            "claim": "CpuFpReference rounding edge case",
            "paths": [
                {
                    "path": "projects/hipdnn/test_sdk/Ref.hpp",
                    "line_start": 90,
                    "line_end": 99,
                }
            ],
            "source_pr": "17392",
            "created_at": "2026-12-12T10:00:00Z",
        },
    )

    # 5. Expired item (>30 days old).
    _write_item(
        kb,
        "20261101-eeee5555",
        {
            "finding_id": "DUP-1",
            "tier": "FUTURE WORK",
            "kind": "design",
            "risk_class": "hygiene",
            "areas": ["test-sdk"],
            "claim": "Old untouched refactor note",
            "paths": [
                {
                    "path": "projects/hipdnn/test_sdk/Ref.hpp",
                    "line_start": 1,
                    "line_end": 5,
                }
            ],
            "source_pr": "17392",
            "created_at": "2026-11-01T10:00:00Z",
        },
    )

    # Unfiled ledger row surfaced during scan.
    ev = tmp_path / "ev"
    ev.mkdir()
    (ev / "LEDGER.md").write_text(
        "## Findings\n\n"
        "| ID | Tier | Kind | Status | Verdict |\n"
        "|---|---|---|---|---|\n"
        "| CORR-9 | FUTURE WORK -> FUTURE WORK | defect | DEFERRED:UNFILED | CONFIRMED |\n",
        encoding="utf-8",
    )

    scan = triage.build_scan(
        kb, repo, ref="HEAD", expire_days=30, evidence_dirs=[str(ev)], now=now
    )
    assert scan["counts"]["open_total"] == 5
    assert [r["item_id"] for r in scan["held_waiting_on_pr"]] == ["20261211-bbbb2222"]
    stale_ids = {r["item_id"] for r in scan["stale_or_expired"]}
    assert stale_ids == {"20261211-cccc3333", "20261101-eeee5555"}
    assert len(scan["shift_left"]) == 1
    assert scan["shift_left"][0]["total_sightings"] == 3
    # Blocks keep risk tiers separated and rank seen=3 ahead of seen=1.
    assert len(scan["blocks"]) == 2
    assert scan["blocks"][0]["item_ids"] == ["20261210-aaaa1111"]
    assert scan["blocks"][0]["ci_tier"] == "quick (CPU-only)"
    assert scan["blocks"][1]["item_ids"] == ["20261212-dddd4444"]
    assert scan["blocks"][1]["items"][0]["freshness"] == "drifted"
    assert len(scan["unfiled_ledger_rows"]) == 1
    assert scan["unfiled_ledger_rows"][0]["finding_id"] == "CORR-9"

    brief = triage.render_brief(scan)
    assert "Shift-Left CI / Lint Gate Candidates" in brief
    assert "waiting-on-source-PR" in brief
    assert "DEFERRED:UNFILED" in brief


def test_scan_splits_large_group_at_five_items(triage, tmp_path):
    repo = _init_repo(tmp_path)
    kb = tmp_path / "kb"
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    for i in range(7):
        _write_item(
            kb,
            f"20261215-0000000{i}",
            {
                "finding_id": f"CORR-{i+1}",
                "tier": "FUTURE WORK",
                "kind": "defect",
                "risk_class": "defect",
                "areas": ["test-sdk"],
                "claim": f"Defect {i}",
                "paths": [
                    {
                        "path": "projects/hipdnn/test_sdk/Ref.hpp",
                        "line_start": 1,
                        "line_end": 2,
                    }
                ],
                "source_pr": "17392",
                "created_at": "2026-12-15T10:00:00Z",
            },
        )
    scan = triage.build_scan(kb, repo, ref="HEAD", now=now)
    sizes = sorted(len(b["items"]) for b in scan["blocks"])
    assert sizes == [2, 5]


def test_close_writes_append_only_record_and_enforces_jira_on_promoted(
    triage, tmp_path
):
    kb = tmp_path / "kb"
    _write_item(
        kb,
        "20261215-a7c30001",
        {"finding_id": "CORR-1", "claim": "Bug", "paths": []},
    )
    # Promoted without --jira fails.
    assert (
        triage.main(
            [
                "close",
                "--kb",
                str(kb),
                "--ids",
                "20261215-a7c30001",
                "--resolution",
                "promoted",
            ]
        )
        == 1
    )
    # Dry-run writes nothing.
    assert (
        triage.main(
            [
                "close",
                "--kb",
                str(kb),
                "--ids",
                "20261215-a7c30001",
                "--resolution",
                "promoted",
                "--jira",
                "HIPDNN-4920",
                "--dry-run",
            ]
        )
        == 0
    )
    assert not (kb / "deferred-intake" / "closed" / "20261215-a7c30001.json").exists()

    # Live promotion writes closed/<id>.json and refuses duplicate close without --force.
    assert (
        triage.main(
            [
                "close",
                "--kb",
                str(kb),
                "--ids",
                "20261215-a7c30001",
                "--resolution",
                "promoted",
                "--jira",
                "HIPDNN-4920",
                "--steward",
                "alice",
                "--budget-tag",
                "tech-debt-10pct",
            ]
        )
        == 0
    )
    closed_file = kb / "deferred-intake" / "closed" / "20261215-a7c30001.json"
    record = json.loads(closed_file.read_text(encoding="utf-8"))
    assert record["jira"] == "HIPDNN-4920" and record["steward"] == "alice"
    assert (
        triage.main(
            [
                "close",
                "--kb",
                str(kb),
                "--ids",
                "20261215-a7c30001",
                "--resolution",
                "expired",
            ]
        )
        == 1
    )
