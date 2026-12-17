# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for hipdnn-deep-review's scripts/digest.py."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = (
    Path(__file__).resolve().parent.parent / "skills" / "hipdnn-deep-review" / "scripts"
)


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(
            "deep_review_digest", SCRIPTS / "digest.py"
        )
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


def git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "HOME": str(repo),
    }
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def make_evidence(
    tmp_path: Path,
    rows: list[tuple[str, str, str, str, str, str, str]],
    *,
    round_num: int = 1,
    include_open_questions: bool = True,
) -> Path:
    """Create a minimal evidence tree with LEDGER.md, ID-MAP.md, lanes, verify, and REPORT.md.

    rows: (id, tier_cell, kind, status, verdict, where, round_opened)
    """
    ev = tmp_path / "ev"
    rd = ev / f"r{round_num}"
    (rd / "lanes").mkdir(parents=True)
    (rd / "verify").mkdir(parents=True)

    ledger_rows = []
    idmap_rows = []
    lane_blocks = []
    for i, (fid, tier, kind, status, verdict, where, opened) in enumerate(rows, 1):
        claim = f"Claim for {fid}."
        ledger_rows.append(
            f"| {fid} | {tier} | {kind} | {status} | {verdict} | {claim} | {where} | proof | {opened} |  |  |"
        )
        prov = f"CORR1-p{i}"
        idmap_rows.append(f"| CORR1/{prov} | {fid} |  |")
        lane_blocks.append(
            f"ID: {prov}\nKind: {kind}\nTier: {tier.split('->')[-1].strip()}\n"
            f"Where: {where}\nExpected: expected contract for {fid}\nActual: {claim}\n"
            f"Proof: read code\nFix: smallest fix for {fid}\n"
        )
        if status == "UNVERIFIED":
            (rd / "verify" / f"{fid}.md").write_text(
                f"ID: {fid}\nVerdict: UNVERIFIED\nTier: {tier.split('->')[-1].strip()}\n"
                f"Reason: GPU run awaiting approval\nProof: none\nNot established: device execution\n",
                encoding="utf-8",
            )

    ledger_text = (
        "## Findings\n\n"
        "| ID | Tier | Kind | Status | Verdict | Claim | Where | Evidence | Round opened | Round closed | known-open-item |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(ledger_rows)
        + "\n"
    )
    if include_open_questions:
        ledger_text += (
            "\n## Open questions\n\n"
            "| ID | Question | Options | Recommendation |\n"
            "|---|---|---|---|\n"
            "| Q1 | Approve GPU run? | Yes / No | Yes |\n"
        )
    (ev / "LEDGER.md").write_text(ledger_text, encoding="utf-8")
    (rd / "ID-MAP.md").write_text(
        "## ID-MAP\n\n| Lane / provisional | Final ID | SUPERSEDED-BY |\n|---|---|---|\n"
        + "\n".join(idmap_rows)
        + "\n",
        encoding="utf-8",
    )
    (rd / "lanes" / "CORR1.md").write_text(
        f"# CORR1 (round {round_num}, abcdef123456)\n\n## Findings\n\n"
        + "\n".join(lane_blocks)
        + "\n## Coverage\n",
        encoding="utf-8",
    )
    (rd / "REPORT.md").write_text(
        "# Review of ROCm/rocm-libraries#999: Demo PR\n"
        "Commit abcdef123456 on develop.\n\n"
        "## Verdict\n"
        "CHANGES REQUESTED, risk 3. Closure: OPEN; waiting: CORR-1, TESTB-1, question Q1\n",
        encoding="utf-8",
    )
    return ev


VALID_DIGEST = """# Review digest: ROCm/rocm-libraries#999 (round 1, `abcdef123456`)

**Verdict:** CHANGES REQUESTED, risk 3. Closure: OPEN.
**Findings:** 4 active (1 blocking, 1 important, 1 suggestion, 1 future work) -> 2 P1, 0 P2, 1 P3

> Every active finding from `LEDGER.md` is accounted for below. Nothing was posted to GitHub.

## P1 — Fix before merge

### 1. [Code] Fix wrong rank check order (index guard) and update doc — `src/a.cpp:10` (`CORR-1`, `DOCS-1`)

The rank check runs before the index check and returns the wrong error code on invalid input, and the guide text repeats the old order. Move the rank check after the index check and update the guide sentence.

### 2. [Process / CI] [UNVERIFIED] Backward validation paths have no executed test (`TESTB-1`)

No test currently exercises the backward validation branches, so deleting those checks goes undetected. Add backward negative test cases and run them on a GPU to confirm. **Unverified:** GPU run awaiting approval.

## P3 — Lower priority / defer

| ID | Tier | Location | Summary | Why P3 |
|---|---|---|---|---|
| `DUP-1` | FUTURE WORK | `src/b.cpp:20` | Helper loop repeats existing code | Pre-existing duplication outside core fix scope |

## Decisions & open items

- **Q1:** Approve GPU run? (Recommendation: Yes)

## Disposition map

| Finding | Tier | Status | Bucket | Entry |
|---|---|---|---|---|
| `CORR-1` | BLOCKING | OPEN | P1 | #1 |
| `DOCS-1` | SUGGESTION | OPEN | P1 | #1 (merged) |
| `TESTB-1` | IMPORTANT | UNVERIFIED | P1 | #2 |
| `DUP-1` | FUTURE WORK | OPEN | P3 | P3 table |
"""


def sample_rows():
    return [
        (
            "CORR-1",
            "BLOCKING -> BLOCKING",
            "defect",
            "OPEN",
            "CONFIRMED",
            "src/a.cpp:10",
            "1",
        ),
        (
            "TESTB-1",
            "IMPORTANT -> IMPORTANT",
            "test-gap",
            "UNVERIFIED",
            "UNVERIFIED",
            "src/a.cpp:50",
            "1",
        ),
        (
            "DOCS-1",
            "SUGGESTION -> SUGGESTION",
            "source-claim",
            "OPEN",
            "CONFIRMED",
            "docs/g.md:4",
            "1",
        ),
        (
            "DUP-1",
            "FUTURE WORK -> FUTURE WORK",
            "defect",
            "OPEN",
            "CONFIRMED",
            "src/b.cpp:20",
            "1",
        ),
        (
            "AUTH-1",
            "IMPORTANT -> IMPORTANT",
            "process",
            "REFUTED",
            "REFUTED",
            "PR body",
            "1",
        ),
        (
            "CORR-2",
            "BLOCKING -> BLOCKING",
            "defect",
            "FIXED@1234567",
            "CONFIRMED",
            "src/c.cpp:1",
            "1",
        ),
        (
            "DUP-2",
            "SUGGESTION -> SUGGESTION",
            "defect",
            "UNVERIFIED",
            "UNVERIFIED",
            "src/d.cpp:2",
            "1",
        ),
    ]


def test_prepare_selects_exact_universe_and_metadata(mod, tmp_path, capsys):
    ev = make_evidence(tmp_path, sample_rows())
    out_file = tmp_path / "scratch" / "digest-input.md"
    assert mod.main(["prepare", str(ev), "1", "--out", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert (
        "universe: 4 items (1 blocking, 1 important, 1 suggestion, 1 future work; "
        "4 new, 0 carried; 1 unverified)"
    ) in out
    packet = out_file.read_text(encoding="utf-8")
    for fid in ("CORR-1", "TESTB-1", "DOCS-1", "DUP-1"):
        assert f"### {fid} |" in packet
    for excluded in ("AUTH-1", "CORR-2", "DUP-2"):
        assert f"### {excluded} |" not in packet
    assert "GPU run awaiting approval" in packet
    assert "Approve GPU run?" in packet


def test_prepare_checks_u3_diff_hunk_when_pin_present(mod, tmp_path):
    repo = tmp_path / "clone"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "a.txt").write_text(
        "".join(f"L{i}\n" for i in range(1, 21)), encoding="utf-8"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    lines = [f"L{i}\n" for i in range(1, 21)]
    lines[4] = "CHANGED5\n"
    (repo / "a.txt").write_text("".join(lines), encoding="utf-8")
    git(repo, "commit", "-qam", "head")
    head = git(repo, "rev-parse", "HEAD")

    ev = make_evidence(
        tmp_path,
        [
            (
                "CORR-1",
                "BLOCKING -> BLOCKING",
                "defect",
                "OPEN",
                "CONFIRMED",
                "$HEAD:a.txt:7",
                "1",
            ),
            (
                "CORR-2",
                "IMPORTANT -> IMPORTANT",
                "defect",
                "OPEN",
                "CONFIRMED",
                "a.txt:19",
                "1",
            ),
            (
                "CORR-3",
                "IMPORTANT -> IMPORTANT",
                "defect",
                "OPEN",
                "CONFIRMED",
                "$BASE:a.txt:5",
                "1",
            ),
        ],
        include_open_questions=False,
    )
    (ev / "r1" / "PIN.md").write_text(
        f"Round: 1\nCLONE: {repo}\nBASE: {base}\nHEAD: {head}\n", encoding="utf-8"
    )
    assert mod.main(["prepare", str(ev), "1"]) == 0
    packet = (ev / "r1" / "digest-input.md").read_text(encoding="utf-8")
    assert "a.txt:7 (in_diff_hunk: yes)" in packet
    assert "a.txt:19 (in_diff_hunk: no)" in packet
    assert "a.txt:5 (in_diff_hunk: no)" in packet


def test_valid_digest_passes_check(mod, tmp_path, capsys):
    ev = make_evidence(tmp_path, sample_rows())
    (ev / "r1" / "DIGEST.md").write_text(VALID_DIGEST, encoding="utf-8")
    assert mod.main(["check", str(ev), "1"]) == 0
    out = capsys.readouterr().out
    assert "check: ok, 2 P1/P2 entries + 1 P3 rows covering 4 findings" in out


def test_write_empty_and_check_zero_findings(mod, tmp_path, capsys):
    ev = make_evidence(
        tmp_path,
        [
            (
                "CORR-1",
                "BLOCKING -> BLOCKING",
                "defect",
                "FIXED@1234567",
                "CONFIRMED",
                "src/a.cpp:1",
                "1",
            )
        ],
    )
    assert mod.main(["write-empty", str(ev), "1"]) == 0
    assert mod.main(["check", str(ev), "1"]) == 0
    out = capsys.readouterr().out
    assert "check: ok, 0 P1/P2 entries + 0 P3 rows covering 0 findings" in out


@pytest.mark.parametrize(
    ("mutator", "expected_err"),
    [
        (
            lambda txt: txt.replace(
                "| `DUP-1` | FUTURE WORK | OPEN | P3 | P3 table |\n", ""
            ),
            "finding DUP-1 is missing from `## Disposition map`",
        ),
        (
            lambda txt: txt.replace("(`CORR-1`, `DOCS-1`)", "(`CORR-1`)"),
            "missing finding DOCS-1",
        ),
        (
            lambda txt: txt.replace(
                "`CORR-1` | BLOCKING | OPEN | P1", "`CORR-1` | BLOCKING | OPEN | P2"
            ),
            "Disposition map puts CORR-1 in P2",
        ),
        (
            lambda txt: txt.replace("[UNVERIFIED] ", "").replace(
                " **Unverified:** GPU run awaiting approval.", ""
            ),
            "covers UNVERIFIED finding TESTB-1 without labeling it UNVERIFIED",
        ),
        (
            lambda txt: txt.replace(
                "The rank check runs", "Actual: The rank check runs"
            ),
            "contains raw `Actual:`/`Expected:` boilerplate",
        ),
        (
            lambda txt: txt.replace(
                "Move the rank check", "CORR-1 asks to move the rank check"
            ),
            "mentions finding ID CORR-1 in prose body outside backticks",
        ),
        (
            lambda txt: txt.replace(
                "Move the rank check", "See CORR1-p1 and move the rank check"
            ),
            "contains provisional ID `CORR1-p1`",
        ),
        (
            lambda txt: txt.replace(
                "Move the rank check", "See $EVIDENCE/r1/lanes/CORR1.md and move it"
            ),
            "contains internal variable `$EVIDENCE`",
        ),
        (
            lambda txt: txt.replace(
                "Move the rank check", "Read /home/alice/repo/a.cpp and move it"
            ),
            "matched leak rule (home/scratch path)",
        ),
        (
            lambda txt: txt.replace(
                "Pre-existing duplication outside core fix scope", "nit"
            ),
            "P3 row DUP-1 has an empty or bare-nit reason",
        ),
    ],
)
def test_check_catches_contract_and_leak_violations(
    mod, tmp_path, capsys, mutator, expected_err
):
    ev = make_evidence(tmp_path, sample_rows())
    (ev / "r1" / "DIGEST.md").write_text(mutator(VALID_DIGEST), encoding="utf-8")
    assert mod.main(["check", str(ev), "1"]) == 1
    err = capsys.readouterr().err
    assert expected_err in err


def test_check_rejects_blocking_demoted_to_p2_and_important_in_p3(
    mod, tmp_path, capsys
):
    ev = make_evidence(tmp_path, sample_rows())
    demoted = """# Review digest: #999 (round 1, `abcdef123456`)

## P2 — High value, low effort

### 1. [Code] Fix rank order (`CORR-1`, `DOCS-1`)

Move the rank check after the index check and update the guide text.

## P3 — Lower priority / defer

| ID | Tier | Location | Summary | Why P3 |
|---|---|---|---|---|
| `TESTB-1` | IMPORTANT | `src/a.cpp:50` | Unverified backward test gap | Waiting on GPU run |
| `DUP-1` | FUTURE WORK | `src/b.cpp:20` | Helper loop repeats code | Pre-existing duplication |

## Disposition map

| Finding | Tier | Status | Bucket | Entry |
|---|---|---|---|---|
| `CORR-1` | BLOCKING | OPEN | P2 | #1 |
| `DOCS-1` | SUGGESTION | OPEN | P2 | #1 (merged) |
| `TESTB-1` | IMPORTANT | UNVERIFIED | P3 | P3 table |
| `DUP-1` | FUTURE WORK | OPEN | P3 | P3 table |
"""
    (ev / "r1" / "DIGEST.md").write_text(demoted, encoding="utf-8")
    assert mod.main(["check", str(ev), "1"]) == 1
    err = capsys.readouterr().err
    assert "BLOCKING finding CORR-1 placed in P2" in err
    assert "IMPORTANT finding TESTB-1 placed in P3" in err


def test_check_enforces_private_terms_from_flag_and_pin(mod, tmp_path, capsys):
    ev = make_evidence(tmp_path, sample_rows())
    terms = tmp_path / "terms.txt"
    terms.write_text("SecretClusterName\n", encoding="utf-8")
    (ev / "r1" / "DIGEST.md").write_text(
        VALID_DIGEST.replace(
            "GPU run awaiting approval", "Run on SecretClusterName awaiting approval"
        ),
        encoding="utf-8",
    )
    assert mod.main(["check", str(ev), "1", "--terms", str(terms)]) == 1
    assert "denied term" in capsys.readouterr().err

    (ev / "r1" / "PIN.md").write_text(
        f"Round: 1\nLeak terms: {terms} (local)\n", encoding="utf-8"
    )
    assert mod.main(["check", str(ev), "1"]) == 1
    assert "denied term" in capsys.readouterr().err
