# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Consistency tests for the hipdnn-deep-review execution-contract and capture-coverage rules:
the EXEC lane's query-preparation class, call inventory, handle-creation hazards and TESTB
handoff, TESTB's Execution state dimension, TESTQ's Capture harness section, the policy's
execution-state axis and W-FLAG limit, and AUTH's capture-evidence rule.

Each check is anchored on rule keywords inside the section that owns the rule, never on a
whole row or sentence, so rewording a rule passes and dropping it fails."""

import re
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parent.parent / "skills" / "hipdnn-deep-review"
EXEC = SKILL / "lanes" / "execution-contract.md"


def section(path: Path, *headings: str) -> list[str]:
    """The lines under `## <heading>` for each name, up to the next `## ` heading."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for heading in headings:
        assert f"## {heading}" in lines, f"{path.name} has no `## {heading}`"
        start = lines.index(f"## {heading}") + 1
        end = next(
            (i for i in range(start, len(lines)) if lines[i].startswith("## ")),
            len(lines),
        )
        out += lines[start:end]
    return out


def flat(lines) -> str:
    """Lines joined with whitespace collapsed, so a keyword wrapped across lines matches."""
    return " ".join(" ".join(lines).split())


def blocks(lines: list[str], opener: re.Pattern) -> list[str]:
    """Each block that starts at a line matching `opener` and runs through its indented
    continuation lines, flattened."""
    out: list[list[str]] = []
    current = None
    for line in lines:
        if opener.match(line):
            current = [line]
            out.append(current)
        elif current is not None and line.startswith(" ") and line.strip():
            current.append(line)
        else:
            current = None
    return [flat(b) for b in out]


BULLET = re.compile(r"- ")
STEP = re.compile(r"\d+\. ")


def method_step(n: int) -> str:
    steps = [b for b in blocks(section(EXEC, "Method"), STEP) if b.startswith(f"{n}. ")]
    assert len(steps) == 1, f"Method step {n}: {len(steps)} blocks"
    return steps[0]


def hazard_row(cls: str) -> str:
    rows = [
        ln for ln in section(EXEC, "Hazard classes") if ln.startswith(f"| `{cls}` |")
    ]
    assert len(rows) == 1, f"hazard class `{cls}`: {len(rows)} rows"
    return rows[0]


def test_query_prep_is_a_hazard_class():
    # catches: the `query-prep` class dropped, so preparation reached from an applicability,
    # knob or workspace query has no class to be filed under
    hazard_row("query-prep")


def test_query_prep_is_tiered_important():
    # catches: the `query-prep` Severity row dropped or moved off `IMPORTANT`
    assert any(
        "`query-prep`" in ln and "`IMPORTANT`" in ln
        for ln in section(EXEC, "Severity")
        if ln.startswith("|")
    )


@pytest.mark.parametrize(
    "family", ["hiprtc", "hipModule", "hipblasLt", "rocblas_", "miopen"]
)
def test_call_inventory_covers_compile_load_and_library_calls(family):
    # catches: the inventory extension dropped from Method step 1, so a `hiprtc*`,
    # `hipModule*`, hipBLASLt, rocBLAS or MIOpen call the change adds is never listed
    assert family in method_step(1)


@pytest.mark.parametrize("keyword", ["handle create", "legacy", "exit", "abort"])
def test_cross_thread_covers_handle_creation(keyword):
    # catches: the handle-creation carve-out dropped from the `cross-thread` row, so a legacy-
    # or null-stream sync, per-handle scratch or process termination at handle create passes
    assert keyword in hazard_row("cross-thread")


def test_missing_capture_tests_hand_off_to_the_execution_state_dimension():
    # catches: the old handoff line (`- Missing capture tests: `TESTB`.`) restored, which
    # names no dimension, so TESTB is never told which execution states to check
    handoffs = section(EXEC, "Handoffs")
    assert any(
        b.startswith("- Missing capture tests: `TESTB` *Execution state* dimension")
        for b in blocks(handoffs, BULLET)
    )


def test_test_breadth_has_the_execution_state_dimension():
    # catches: the Execution state dimension EXEC hands off to dropped or renamed in TESTB
    dims = section(SKILL / "lanes" / "test-breadth.md", "Dimensions")
    assert any(ln.startswith("- **Execution state.**") for ln in dims)


def test_test_quality_has_the_capture_harness_section():
    # catches: the Capture harness section the TESTQ packet points to dropped or renamed
    text = (SKILL / "lanes" / "test-quality.md").read_text(encoding="utf-8")
    assert "## Capture harness" in text.splitlines()


def test_review_rules_count_a_capture_run_only_for_the_states_it_ran():
    # catches: the execution-state axis dropped from policy.md Review rules, so a warm capture
    # run is credited as cold, restored-plan or every-capture-mode coverage
    keywords = ("execution state", "cold", "warm", "restored", "capture mode")
    assert any(
        all(k in b.lower() for k in keywords)
        for b in blocks(section(SKILL / "policy.md", "Review rules"), BULLET)
    )


def test_w_flag_cannot_waive_execution_state_coverage():
    # catches: the W-FLAG limit dropped, so a safe-default flag waives the capture tests of an
    # engine that reports SUPPORTS_GRAPH_CAPTURE
    rules = section(SKILL / "policy.md", "Review rules", "M-rules")
    assert any(
        "`W-FLAG` cannot waive execution-state coverage" in b
        and "SUPPORTS_GRAPH_CAPTURE" in b
        for b in blocks(rules, BULLET)
    )


def test_borrowed_capture_logs_credit_only_the_states_they_show():
    # catches: AUTH crediting a CI or author capture log that shows neither the capture mode
    # nor whether the captured execute was the plan's first, or a warm-only log as cold
    text = (SKILL / "lanes" / "author-testing.md").read_text(encoding="utf-8")
    paragraphs = [flat(p.splitlines()).lower() for p in text.split("\n\n")]
    assert any(
        "warm coverage only" in p and "first execute" in p and "capture mode" in p
        for p in paragraphs
    )
