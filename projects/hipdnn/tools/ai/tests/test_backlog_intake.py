# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-backlog-intake skill's backlog_intake.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_AI = Path(__file__).resolve().parent.parent
INTAKE_SCRIPT = (
    TOOLS_AI / "skills" / "hipdnn-backlog-intake" / "scripts" / "backlog_intake.py"
)
DEEP_REVIEW_DIR = TOOLS_AI / "skills" / "hipdnn-deep-review"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def intake():
    return _load(INTAKE_SCRIPT, "hipdnn_backlog_intake")


def _init_kb_repo(tmp_path: Path, with_remote: bool = True) -> Path:
    kb = tmp_path / "kb"
    kb.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=kb, check=True)
    if with_remote:
        subprocess.run(
            ["git", "remote", "add", "origin", "https://example.invalid/kb.git"],
            cwd=kb,
            check=True,
        )
    return kb


def _write_evidence(
    root: Path,
    *,
    pr_num: str = "18101",
    rows: list[str] | None = None,
    lane_body: str = "",
    non_standard: bool = False,
) -> Path:
    ev = root / f"pr{pr_num}"
    lanes = ev / "r1" / "lanes"
    lanes.mkdir(parents=True)
    if non_standard:
        (ev / "LEDGER.md").write_text(
            "## Ledger: pr17710\n\n| ID | Summary |\n|---|---|\n| X-1 | custom |\n",
            encoding="utf-8",
        )
        return ev

    (ev / "r1" / "PIN.md").write_text(
        f"Change: https://github.com/ROCm/rocm-libraries/pull/{pr_num}\n"
        f"KEY: pr{pr_num}\n"
        "Repo: ROCm/rocm-libraries\n"
        "BASE: 111111111111\n"
        "HEAD: 222222222222\n"
        "Pinned: 2026-12-15T10:00:00Z\n",
        encoding="utf-8",
    )
    if lane_body:
        (lanes / "CORR1.md").write_text(lane_body, encoding="utf-8")
        (ev / "r1" / "ID-MAP.md").write_text(
            "## ID-MAP\n\n"
            "| Lane / provisional | Final ID | SUPERSEDED-BY |\n"
            "|---|---|---|\n"
            "| CORR1/CORR1-p1 | CORR-1 | |\n"
            "| CORR1/CORR1-p2 | CORR-2 | |\n",
            encoding="utf-8",
        )

    default_rows = rows or [
        "| CORR-1 | FUTURE WORK -> FUTURE WORK | defect | OPEN | CONFIRMED | Short ledger claim | projects/hipdnn/test_sdk/include/hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp:42 | read | 1 | | |",
        "| CORR-2 | IMPORTANT -> IMPORTANT | defect | ACCEPTED-RISK | CONFIRMED | Deferred important cross-project bug | projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp:2508, dnn-providers/hip-kernel-provider/src/compilation/KpackKernelLoader.cpp:23 | read | 1 | 1 | |",
        "| CORR-3 | SUGGESTION -> SUGGESTION | design | OPEN | CONFIRMED | Rename helper | projects/hipdnn/backend/src/Foo.cpp:10 | read | 1 | | |",
        "| CORR-4 | BLOCKING -> BLOCKING | defect | OPEN | CONFIRMED | Must fix before merge | projects/hipdnn/backend/src/Foo.cpp:20 | repro | 1 | | |",
        "| CORR-5 | IMPORTANT -> IMPORTANT | defect | OPEN | CONFIRMED | Still open important | projects/hipdnn/backend/src/Foo.cpp:30 | repro | 1 | | |",
        "| CORR-6 | FUTURE WORK -> FUTURE WORK | defect | FIXED@abcdef1 | CONFIRMED | Already fixed | projects/hipdnn/backend/src/Foo.cpp:40 | rerun | 1 | 1 | |",
    ]
    ledger_md = (
        "## Findings\n\n"
        "| ID | Tier | Kind | Status | Verdict | Claim | Where | Evidence | Round opened | Round closed | known-open-item |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(default_rows)
        + "\n\n## Decisions\n\n"
        "| Round | Question | Decision | Findings affected |\n"
        "|---|---|---|---|\n"
    )
    (ev / "LEDGER.md").write_text(ledger_md, encoding="utf-8")
    return ev


def test_check_store_accepts_remote_git_and_rejects_local_or_tmp(intake, tmp_path):
    kb = _init_kb_repo(tmp_path, with_remote=True)
    assert intake.main(["check-store", str(kb)]) == 0

    local_only = tmp_path / "local_only"
    local_only.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=local_only, check=True)
    assert intake.main(["check-store", str(local_only)]) == 1

    tmp_fallback = tmp_path / "hipdnn-review-knowledge-alice"
    tmp_fallback.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tmp_fallback, check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://example.invalid/kb.git"],
        cwd=tmp_fallback,
        check=True,
    )
    assert intake.main(["check-store", str(tmp_fallback)]) == 1


def test_extract_filters_tiers_reads_full_lane_blocks_and_skips_nonstandard(
    intake, tmp_path, capsys
):
    lane = (
        "# CORR1 (round 1, 222222222222)\n\n## Findings\n\n"
        "ID:        CORR1-p1\n"
        "Kind:      defect\n"
        "Tier:      FUTURE WORK\n"
        "Where:     projects/hipdnn/test_sdk/include/hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp:42-58 (`validateForwardShapes`)\n"
        "Expected:  Reject invalid head dim.\n"
        "Actual:    Full untruncated explanation from lane report with `validateForwardShapes` details beyond 200 chars.\n"
        "Proof:     Read at HEAD.\n"
        "Fix:       Check head_dim > 0.\n\n"
        "## Coverage\n\n## Checked, no finding\n\n## Handoffs\n\n## Approval requests\n"
    )
    ev = _write_evidence(tmp_path, lane_body=lane)
    assert (
        intake.main(
            [
                "extract",
                str(ev),
                "1",
                "--deep-review",
                str(DEEP_REVIEW_DIR),
                "--json",
            ]
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert not data["skipped"]
    assert data["dropped_suggestions"] == 1
    assert data["blocked_higher_tier"] == 2
    ids = [e["finding_id"] for e in data["eligible"]]
    assert ids == ["CORR-1", "CORR-2"]
    c1, c2 = data["eligible"]
    assert "Full untruncated explanation" in c1["actual"]
    assert "validateForwardShapes" in c1["symbols"]
    assert c1["areas"] == ["test-sdk"] and c1["risk_class"] == "defect"
    assert c2["risk_class"] == "cross-project" and c2["cross_area"]

    non_std = _write_evidence(tmp_path, pr_num="17710", non_standard=True)
    assert (
        intake.main(
            [
                "extract",
                str(non_std),
                "1",
                "--deep-review",
                str(DEEP_REVIEW_DIR),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["skipped"] is True


def test_commit_append_only_sighting_dry_run_and_ledger_update(intake, tmp_path):
    kb = _init_kb_repo(tmp_path, with_remote=True)
    ev_a = _write_evidence(tmp_path, pr_num="18101")
    ev_b = _write_evidence(tmp_path, pr_num="18104")

    # Dry-run writes nothing.
    assert (
        intake.main(
            [
                "commit",
                str(ev_a),
                "1",
                "--kb",
                str(kb),
                "--dry-run",
                "--skip-sweep-check",
                "--deep-review",
                str(DEEP_REVIEW_DIR),
            ]
        )
        == 0
    )
    assert not (kb / "deferred-intake").exists()

    # Live commit from Dev A writes items/<id>.json and updates LEDGER.md.
    assert (
        intake.main(
            [
                "commit",
                str(ev_a),
                "1",
                "--kb",
                str(kb),
                "--update-ledger",
                "--skip-sweep-check",
                "--deep-review",
                str(DEEP_REVIEW_DIR),
            ]
        )
        == 0
    )
    items = sorted((kb / "deferred-intake" / "items").glob("*.json"))
    assert len(items) == 2
    before_bytes = {p.name: p.read_bytes() for p in items}
    ledger_a = (ev_a / "LEDGER.md").read_text(encoding="utf-8")
    assert "DEFERRED:" in ledger_a

    # Live commit from Dev B on same findings appends sightings/ and NEVER mutates items/.
    assert (
        intake.main(
            [
                "commit",
                str(ev_b),
                "1",
                "--kb",
                str(kb),
                "--update-ledger",
                "--skip-sweep-check",
                "--deep-review",
                str(DEEP_REVIEW_DIR),
            ]
        )
        == 0
    )
    assert {p.name: p.read_bytes() for p in items} == before_bytes
    sightings = sorted((kb / "deferred-intake" / "sightings").glob("*.json"))
    assert len(sightings) == 2


def test_commit_offline_fallback_marks_unfiled(intake, tmp_path):
    no_remote = _init_kb_repo(tmp_path, with_remote=False)
    ev = _write_evidence(tmp_path, pr_num="18105")
    assert (
        intake.main(
            [
                "commit",
                str(ev),
                "1",
                "--kb",
                str(no_remote),
                "--offline-fallback",
                "--update-ledger",
                "--deep-review",
                str(DEEP_REVIEW_DIR),
            ]
        )
        == 0
    )
    ledger_txt = (ev / "LEDGER.md").read_text(encoding="utf-8")
    assert "DEFERRED:UNFILED" in ledger_txt


def test_preflight_catches_open_and_promoted_and_ignores_resolved(
    intake, tmp_path, capsys
):
    kb = _init_kb_repo(tmp_path, with_remote=True)
    ev = _write_evidence(tmp_path, pr_num="18101")
    assert (
        intake.main(
            [
                "commit",
                str(ev),
                "1",
                "--kb",
                str(kb),
                "--skip-sweep-check",
                "--deep-review",
                str(DEEP_REVIEW_DIR),
            ]
        )
        == 0
    )
    items = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((kb / "deferred-intake" / "items").glob("*.json"))
    }
    promoted_id = next(
        iid
        for iid, d in items.items()
        if any("CpuFpReferenceSdpa.hpp" in e["path"] for e in d["paths"])
    )
    resolved_id = next(iid for iid in items if iid != promoted_id)
    closed_dir = kb / "deferred-intake" / "closed"
    closed_dir.mkdir(parents=True, exist_ok=True)
    (closed_dir / f"{promoted_id}.json").write_text(
        json.dumps(
            {"item_id": promoted_id, "resolution": "promoted", "jira": "HIPDNN-4920"}
        ),
        encoding="utf-8",
    )
    (closed_dir / f"{resolved_id}.json").write_text(
        json.dumps({"item_id": resolved_id, "resolution": "resolved-on-develop"}),
        encoding="utf-8",
    )

    capsys.readouterr()
    assert (
        intake.main(
            [
                "preflight",
                "--kb",
                str(kb),
                "--paths",
                "projects/hipdnn/test_sdk/include/hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp",
                "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp",
                "--json",
            ]
        )
        == 0
    )
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert len(hits) == 1
    assert hits[0]["item_id"] == promoted_id
    assert hits[0]["state"] == "IN-FLIGHT PROMOTED"
    assert hits[0]["jira"] == "HIPDNN-4920"
