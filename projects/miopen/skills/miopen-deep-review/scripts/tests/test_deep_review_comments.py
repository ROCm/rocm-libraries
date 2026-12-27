# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the miopen-deep-review skill's comments.py (hunk anchoring)."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent


def _load(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(
            f"deep_review_{name}", SCRIPTS / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def comments():
    return _load("comments")


@pytest.fixture(scope="module")
def rl():
    return _load("reviewlib")


def git(repo, *args):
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


@pytest.fixture
def repo(tmp_path):
    """BASE has a.txt with lines L1..L10; HEAD rewrites L5, deletes L8 and appends N11, N12."""
    path = tmp_path / "clone"
    path.mkdir()
    git(path, "init", "-q")
    (path / "a.txt").write_text("".join(f"L{i}\n" for i in range(1, 11)))
    git(path, "add", ".")
    git(path, "commit", "-qm", "base")
    base = git(path, "rev-parse", "HEAD")
    lines = [f"L{i}\n" for i in range(1, 11)]
    lines[4] = "NEW5\n"
    del lines[7]
    (path / "a.txt").write_text("".join(lines) + "N11\nN12\n")
    git(path, "commit", "-qam", "head")
    return path, base, git(path, "rev-parse", "HEAD")


def finding(prov, tier, where, actual, kind="defect"):
    return (
        f"ID: {prov}\nKind: {kind}\nTier: {tier}\nWhere: {where}\nExpected: the contract\n"
        f"Actual: {actual}\nProof: p\nFix: smallest fix\n"
    )


ROW = "| {id} | {t} -> {t} | {kind} | {status} |  | {claim} | {where} | e | 1 |  |  |"


def build(tmp_path, repo, specs, questions=()):
    """Build evidence with finding specs and `(ID, question, options, recommendation)` rows."""
    path, base, head = repo
    ev = tmp_path / "ev"
    (ev / "r1" / "lanes").mkdir(parents=True)
    (ev / "r1" / "PIN.md").write_text(
        f"Round: 1\nCLONE: {path}\nBASE: {base}\nHEAD: {head}\n"
    )
    rows, idmap, blocks = [], [], []
    for i, (fid, tier, where, actual, status, kind) in enumerate(specs, 1):
        prov = f"CORR1-p{i}"
        blocks.append(finding(prov, tier, where, actual, kind))
        idmap.append(f"| CORR1/{prov} | {fid} |  |")
        rows.append(
            ROW.format(
                id=fid,
                t=tier,
                kind=kind,
                status=status,
                claim=actual.split("\n")[0],
                where=where,
            )
        )
    finding_cols = "| ID | Tier | Kind | Status | Verdict | Claim | Where | Evidence | Round opened | Round closed | known-open-item |"
    question_cols = "| ID | Question | Options | Recommendation |"
    question_rows = "\n".join(
        f"| {qid} | {question} | {options} | {recommendation} |"
        for qid, question, options, recommendation in questions
    )
    (ev / "LEDGER.md").write_text(
        "## Findings\n\n"
        + finding_cols
        + "\n"
        + "|---|" * 11
        + "\n"
        + "\n".join(rows)
        + "\n\n## Open questions\n\n"
        + question_cols
        + "\n"
        + "|---|" * 4
        + "\n"
        + question_rows
        + "\n"
    )
    (ev / "r1" / "ID-MAP.md").write_text(
        "## ID-MAP\n\n| Lane / provisional | Final ID | SUPERSEDED-BY |\n|---|---|---|\n"
        + "\n".join(idmap)
        + "\n"
    )
    (ev / "r1" / "lanes" / "CORR1.md").write_text(
        "# CORR1 (round 1, abc)\n\n## Findings\n\n"
        + "\n".join(blocks)
        + "\n## Coverage\n"
    )
    return ev


def draft(comments, ev):
    assert comments.main(["draft", str(ev), "1"]) == 0
    return (ev / "r1" / "COMMENTS.md").read_text()


def test_anchor_inside_hunk_is_inline_and_outside_or_removed_is_general(
    comments, repo, tmp_path
):
    ev = build(
        tmp_path,
        repo,
        [
            (
                "CORR-1",
                "BLOCKING",
                "`a.txt:5`",
                "Rewritten line is wrong.",
                "OPEN",
                "defect",
            ),
            (
                "CORR-2",
                "IMPORTANT",
                "a.txt:11, a.txt:2",
                "Appended line is wrong.",
                "OPEN",
                "defect",
            ),
            (
                "CORR-3",
                "IMPORTANT",
                "a.txt:2",
                "Untouched line is wrong.",
                "OPEN",
                "defect",
            ),
            (
                "CORR-4",
                "BLOCKING",
                "$BASE:a.txt:8",
                "Removed line mattered.",
                "OPEN",
                "defect",
            ),
            (
                "CORR-5",
                "IMPORTANT",
                "a.txt:7",
                "Line next to a pure deletion.",
                "OPEN",
                "defect",
            ),
        ],
    )
    out = draft(comments, ev)
    inline, general = out.split("## General")
    assert (
        "### a.txt:5 (CORR-1, BLOCKING)" in inline
        and "### a.txt:11 (CORR-2, IMPORTANT)" in inline
    )
    assert "Fix: smallest fix" in inline and "Expected: the contract" in inline
    for fid in ("CORR-3", "CORR-4", "CORR-5"):
        assert f"({fid}, " in general and f"({fid}, " not in inline
    assert "Removed line mattered." in general


def test_open_and_unverified_blocking_findings_are_drafted_suggestions_one_per_finding(
    comments, repo, tmp_path
):
    ev = build(
        tmp_path,
        repo,
        [
            ("CORR-1", "BLOCKING", "a.txt:5", "closed one.", "FIXED@abc", "defect"),
            (
                "CORR-2",
                "IMPORTANT",
                "a.txt:5",
                "unverified one.",
                "UNVERIFIED",
                "defect",
            ),
            ("CORR-3", "SUGGESTION", "a.txt:5", "rename it.", "OPEN", "source-claim"),
            (
                "CORR-4",
                "SUGGESTION",
                "a.txt:11",
                "rename that too.",
                "OPEN",
                "source-claim",
            ),
            ("CORR-5", "FUTURE WORK", "a.txt:1", "extract helper.", "OPEN", "process"),
            ("CORR-6", "SUGGESTION", "a.txt:5", "unverified nit.", "UNVERIFIED", "x"),
            ("CORR-7", "BLOCKING", "a.txt:2", "no verifier file.", "UNVERIFIED", "x"),
        ],
    )
    (ev / "r1" / "verify").mkdir()
    (ev / "r1" / "verify" / "CORR-2.md").write_text(
        "ID: CORR-2\nVerdict: UNVERIFIED\nTier: IMPORTANT\nClaim:\n"
        "Reason: the runner was\n  offline. Retry later.\nProof: p\n"
    )
    out = draft(comments, ev)
    assert (
        "### a.txt:5 (CORR-2, IMPORTANT) (UNVERIFIED: the runner was offline. Retry later.)"
        in out
    )
    assert (
        "(CORR-7, BLOCKING; not in a changed hunk) (UNVERIFIED): no verifier file."
        in out
    )
    assert out.count("###") == 1
    assert "CORR-1" not in out and "CORR-6" not in out
    general = out.split("## General", 1)[1].splitlines()
    groups = [line for line in general if line.startswith("**")]
    assert groups == ["**SUGGESTION: source-claim**", "**FUTURE WORK: process**"]
    lower = general[general.index(groups[0]) :]
    items = [line for line in lower if line.startswith("- ")]
    assert [item.split(" ")[2] for item in items] == [
        "(CORR-3):",
        "(CORR-4):",
        "(CORR-5):",
    ]
    assert "rename it." in items[0] and "rename that too." in items[1]


def test_universe_exports_final_tiers_and_carried_fixes_without_pin(
    comments, repo, tmp_path, capsys
):
    ev = build(
        tmp_path,
        repo,
        [
            (
                "CORR-1",
                "SUGGESTION",
                "$HEAD:a.txt:5",
                "narrowed.",
                "UNVERIFIED",
                "defect",
            ),
            ("CORR-2", "FUTURE WORK", "a.txt:2", "later.", "OPEN", "process"),
            ("CORR-3", "IMPORTANT", "a.txt:2", "downgraded.", "UNVERIFIED", "defect"),
            ("CORR-4", "BLOCKING", "a.txt:5", "not posted.", "REFUTED", "defect"),
            (
                "CORR-5",
                "IMPORTANT",
                "a.txt:2",
                "replaced.",
                "SUPERSEDED-BY:CORR-1",
                "defect",
            ),
        ],
    )
    path = ev / "LEDGER.md"
    original = (
        path.read_text()
        .replace("SUGGESTION -> SUGGESTION", "SUGGESTION -> IMPORTANT")
        .replace("IMPORTANT -> IMPORTANT", "IMPORTANT -> SUGGESTION")
    )
    path.write_text(original)
    (ev / "r1" / "PIN.md").unlink()
    (ev / "r2").mkdir()  # no PIN.md or ID-MAP.md in a published round
    map_path = ev / "r1" / "ID-MAP.md"
    map_path.write_text(
        map_path.read_text().replace("| CORR1/CORR1-p2 | CORR-2 |  |\n", "")
    )

    assert comments.main(["universe", str(ev), "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in result] == ["CORR-1", "CORR-2"]
    assert result[0] == {
        "id": "CORR-1",
        "tier": "IMPORTANT",
        "kind": "defect",
        "status": "UNVERIFIED",
        "where": "$HEAD:a.txt:5",
        "claim": "narrowed.",
        "evidence": "e",
        "fix": "smallest fix",
        "lane": "CORR",
    }
    assert result[1]["fix"] == ""
    assert not list((ev / "r2").iterdir())
    assert path.read_text() == original


def test_open_questions_are_drafted_and_exported_for_comment_handoff(
    comments, repo, tmp_path, capsys
):
    ev = build(
        tmp_path,
        repo,
        [],
        questions=[
            (
                "Q1",
                "Keep QuickNhwc/GPU_Conv in quick?",
                "move to standard, accept in quick",
                "move to standard because it compiles a kernel",
            )
        ],
    )

    out = draft(comments, ev)
    assert "**Decision needed**" in out
    assert (
        "- QUESTION-1: Keep QuickNhwc/GPU_Conv in quick? "
        "Options: move to standard, accept in quick. "
        "Recommendation: move to standard because it compiles a kernel."
    ) in out
    capsys.readouterr()

    assert comments.main(["universe", str(ev), "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == [
        {
            "id": "QUESTION-1",
            "tier": "",
            "kind": "decision",
            "status": "OPEN",
            "where": "",
            "claim": "Keep QuickNhwc/GPU_Conv in quick?",
            "evidence": "",
            "fix": (
                "Options: move to standard, accept in quick. "
                "Recommendation: move to standard because it compiles a kernel."
            ),
            "lane": "QUESTION",
        }
    ]


def test_universe_rejects_older_round_after_ledger_advances(
    comments, repo, tmp_path, capsys
):
    ev = build(
        tmp_path,
        repo,
        [("CORR-1", "BLOCKING", "a.txt:5", "old claim.", "OPEN", "defect")],
    )
    (ev / "r9").mkdir()
    assert comments.main(["universe", str(ev), "9"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["claim"] == "old claim."

    (ev / "r10").mkdir()  # Published without PIN.md or ID-MAP.md.
    path = ev / "LEDGER.md"
    path.write_text(path.read_text().replace("old claim.", "current claim."))

    assert comments.main(["universe", str(ev), "9"]) == 1
    stale = capsys.readouterr()
    assert stale.out == ""
    assert "r9 is not the latest round; use r10" in stale.err

    assert comments.main(["universe", str(ev), "10"]) == 0
    current = capsys.readouterr()
    assert current.err == ""
    assert json.loads(current.out)[0]["claim"] == "current claim."


def test_draft_needs_the_rounds_id_map(comments, repo, tmp_path, capsys):
    ev = build(
        tmp_path, repo, [("CORR-1", "BLOCKING", "a.txt:5", "x.", "OPEN", "defect")]
    )
    (ev / "r1" / "ID-MAP.md").unlink()
    assert comments.main(["draft", str(ev), "1"]) == 1
    assert "ID-MAP.md" in capsys.readouterr().err
    assert not (ev / "r1" / "COMMENTS.md").exists()


def test_pasted_actual_has_no_code_fences(comments, repo, tmp_path):
    ev = build(
        tmp_path,
        repo,
        [
            (
                "CORR-1",
                "BLOCKING",
                "a.txt:5",
                "Fails on:\n```cpp\nint x = f();\n```\nso it crashes.",
                "OPEN",
                "defect",
            )
        ],
    )
    out = draft(comments, ev)
    assert "```" not in out
    assert "int x = f();" in out and "so it crashes." in out


def test_partial_verdict_pastes_the_narrowed_claim(comments, repo, tmp_path):
    ev = build(
        tmp_path,
        repo,
        [("CORR-1", "IMPORTANT", "a.txt:5", "Broad claim.", "OPEN", "defect")],
    )
    ledger = (
        (ev / "LEDGER.md")
        .read_text()
        .replace("|  | Broad claim.", "| PARTIAL | Narrow claim.")
    )
    (ev / "LEDGER.md").write_text(ledger)
    out = draft(comments, ev)
    assert "Actual: Narrow claim." in out and "Broad claim." not in out


def test_missing_pin_values_fail_with_reason(comments, repo, tmp_path, capsys):
    ev = build(tmp_path, repo, [])
    (ev / "r1" / "PIN.md").write_text("Round: 1\n")
    assert comments.main(["draft", str(ev), "1"]) == 1
    assert "PIN.md lacks" in capsys.readouterr().err


def test_write_is_utf8_lf_and_atomic(rl, tmp_path):
    target = tmp_path / "LEDGER.md"
    rl.write(target, "a \u2192 b \u201c\u201d\nsecond\n")
    assert target.read_bytes() == "a \u2192 b \u201c\u201d\nsecond\n".encode("utf-8")
    with pytest.raises(UnicodeEncodeError):
        rl.write(target, "\ud800")
    assert target.read_text(encoding="utf-8").startswith("a \u2192")
    assert [p.name for p in tmp_path.iterdir()] == ["LEDGER.md"]


def test_run_decodes_utf8_and_replaces_invalid_bytes(rl):
    code = "import sys; sys.stdout.buffer.write(b'\\xe2\\x80\\x9d \\xff')"
    rc, out, _ = rl.run([sys.executable, "-c", code])
    assert rc == 0 and out == "\u201d \ufffd"


def test_round_dirs_sort_numerically(rl, tmp_path):
    for name in ("r1", "r2", "r10", "r3x", "rx", "notes"):
        (tmp_path / name).mkdir()
    assert [p.name for p in rl.round_dirs(tmp_path)] == ["r1", "r2", "r10"]


def test_draft_holds_no_head_variable_provisional_id_or_evidence_path(
    comments, repo, tmp_path
):
    ev = build(
        tmp_path,
        repo,
        [
            (
                "CORR-1",
                "BLOCKING",
                "$HEAD:a.txt:5",
                "Wrong at $HEAD:a.txt:5, as CORR1-p9 shows (see $EVIDENCE/r1/lanes/CORR1.md).",
                "OPEN",
                "defect",
            ),
            (
                "CORR-2",
                "IMPORTANT",
                "$BASE:a.txt:8",
                "Removed line mattered ($BASE:a.txt:8, CORR1-p2).",
                "OPEN",
                "defect",
            ),
        ],
    )
    out = draft(comments, ev)
    assert "### a.txt:5 (CORR-1, BLOCKING)" in out
    assert "a.txt:5" in out and "Removed line mattered" in out
    for banned in ("$HEAD", "$BASE", "$EVIDENCE", "-p9", "-p2", "CORR1"):
        assert banned not in out


def sweep_round(tmp_path, sweep_text="Sweep: clean\n"):
    """A round whose sweep input files all exist and are older than the sweep file."""
    ev = tmp_path / "ev"
    r1 = ev / "r1"
    know = tmp_path / "know" / "k-r1"
    for d in (r1 / "lanes", r1 / "orient", r1 / "verify", know):
        d.mkdir(parents=True)
    (r1 / "PIN.md").write_text(f"KEY: k\nKNOWLEDGE: {tmp_path / 'know'}\n")
    inputs = [
        r1 / "REPORT.md",
        r1 / "COMMENTS.md",
        r1 / "CONTEXT.md",
        ev / "LEDGER.md",
        r1 / "orient" / "a.md",
        r1 / "verify" / "CORR-1.md",
        know / "CONTEXT.md",
    ]
    for p in inputs:
        p.write_text("x\n")
        os.utime(p, (1_000_000, 1_000_000))
    sweep = r1 / "lanes" / "LEAK-sweep.md"
    sweep.write_text(sweep_text)
    os.utime(sweep, (2_000_000, 2_000_000))
    return ev, inputs


def test_check_sweep_passes_when_clean_and_newer_than_every_input(comments, tmp_path):
    ev, _ = sweep_round(tmp_path)
    assert comments.main(["check-sweep", str(ev), "1"]) == 0


@pytest.mark.parametrize("which", [0, 3, 4, 5, 6])
def test_check_sweep_fails_when_any_input_is_edited_after_the_sweep(
    comments, tmp_path, capsys, which
):
    ev, inputs = sweep_round(tmp_path)
    os.utime(inputs[which], (3_000_000, 3_000_000))
    assert comments.main(["check-sweep", str(ev), "1"]) == 1
    assert "stale" in capsys.readouterr().err


def test_check_sweep_fails_when_not_clean(comments, tmp_path, capsys):
    ev, _ = sweep_round(tmp_path, "a.md:3\n")
    assert comments.main(["check-sweep", str(ev), "1"]) == 1
    assert "Sweep: clean" in capsys.readouterr().err


def test_draft_keeps_prose_that_only_resembles_process_references(
    comments, repo, tmp_path
):
    ev = build(
        tmp_path,
        repo,
        [
            (
                "CORR-1",
                "BLOCKING",
                "a.txt:5",
                "Requires ROCm-p5 toolchain; projects/x/lanes/drift.md: broken.",
                "OPEN",
                "defect",
            ),
        ],
    )
    out = draft(comments, ev)
    assert (
        "Requires ROCm-p5 toolchain" in out
        and "projects/x/lanes/drift.md: broken" in out
    )


def test_general_removed_content_item_has_one_removed_anchor(comments, repo, tmp_path):
    ev = build(
        tmp_path,
        repo,
        [
            (
                "CORR-1",
                "IMPORTANT",
                "$BASE:a.txt:8, a.txt:2",
                "Removed line mattered.",
                "OPEN",
                "defect",
            ),
        ],
    )
    general = draft(comments, ev).split("## General")[1]
    assert "- a.txt:8 (removed) (CORR-1," in general and "a.txt:2" not in general


def test_draft_appends_hybrid_github_links_in_pr_mode_only(comments, repo, tmp_path):
    _, _, head = repo
    repo_url = "https://github.com/example/repo"
    pr_url = f"{repo_url}/pull/42"
    rows = [
        ("CORR-1", "BLOCKING", "a.txt:5", "In-hunk bug.", "OPEN", "defect"),
        ("CORR-2", "IMPORTANT", "a.txt:2", "Out-of-hunk bug.", "OPEN", "defect"),
        ("CORR-3", "SUGGESTION", "./a.txt:5", "In-hunk suggestion.", "OPEN", "defect"),
        ("CORR-4", "FUTURE WORK", "a.txt:1", "Out-of-hunk future.", "OPEN", "defect"),
        ("CORR-5", "IMPORTANT", "$BASE:a.txt:8", "Removed line bug.", "OPEN", "defect"),
    ]
    ev_pr = build(tmp_path / "pr", repo, rows)
    pin_pr = ev_pr / "r1" / "PIN.md"
    pin_pr.write_text(f"Change: {pr_url}/files\n" + pin_pr.read_text())
    out_pr = draft(comments, ev_pr)
    digest = hashlib.sha256(b"a.txt").hexdigest()
    assert f"### a.txt:5 ([diff]({pr_url}/files#diff-{digest}R5))" in out_pr
    assert f"- a.txt:2 ([file]({repo_url}/blob/{head}/a.txt#L2))" in out_pr
    assert f"- ./a.txt:5 ([diff]({pr_url}/files#diff-{digest}R5))" in out_pr
    assert f"- a.txt:1 ([file]({repo_url}/blob/{head}/a.txt#L1))" in out_pr
    assert "- a.txt:8 (removed) (CORR-5," in out_pr

    ev_local = build(tmp_path / "local", repo, rows)
    pin_local = ev_local / "r1" / "PIN.md"
    pin_local.write_text("Change: branch:users/dev/feat\n" + pin_local.read_text())
    out_local = draft(comments, ev_local)
    assert "https://github.com/" not in out_local
    assert "([diff]" not in out_local and "([file]" not in out_local


def test_pr_anchor_link_edge_cases(comments):
    pr_url = "https://github.com/example/repo/pull/42"
    assert comments.pr_anchor_link(pr_url, "", "a.txt", 2, False) == ""
    assert (
        comments.pr_anchor_link(pr_url, "deadbeef", "./dir/a#1.txt", 7, False)
        == " ([file](https://github.com/example/repo/blob/deadbeef/dir/a%231.txt#L7))"
    )
