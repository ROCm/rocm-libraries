# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's xt_state.py."""

import importlib.util
from fractions import Fraction
from pathlib import Path

import pytest

_FX = Path(__file__).resolve().parent / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)


@pytest.fixture(scope="module")
def xt():
    return fx.load_xt("xt_state")


def cov_text(rows, enumeration="complete"):
    out = [
        f"enumeration: {enumeration}",
        "",
        "| item | section | expected | edge | error |",
        "|---|---|---|---|---|",
    ]
    out += [f"| {i} | {s} | {e} | {g} | {r} |" for i, s, e, g, r in rows]
    return "\n".join(out) + "\n"


def one(state):
    return f"gfx942={state}"


LEDGER_HEAD = "| id | title | severity | reachable | lane | status | arches | introduced | window | test | known-ref |\n|---|---|---|---|---|---|---|---|---|---|---|\n"


def ledger_text(*rows):
    return LEDGER_HEAD + "".join(
        f"| {i} | t | High | yes | A1 | {status} | gfx942:OPEN@abc | - | - | {test} | - |\n"
        for i, status, test in rows
    )


def carried(xt, state, ledger=(), decisions=()):
    cov = xt.parse_coverage(
        cov_text([("row", "A1.1", one(state), one("open"), one("open"))])
    )
    out = xt.carry_over(cov, xt.parse_ledger(ledger_text(*ledger)), list(decisions))
    return out.rows[0].expected["gfx942"], out


# ---- carry-over -----------------------------------------------------------------


@pytest.mark.parametrize(
    "state,ledger,decisions,want",
    [
        ("open", (), (), "open"),
        ("probe:t1", (), (), "probe:t1"),
        ("pending:job7", (), (), "open"),
        ("N/A:no engine", (), (), "N/A:no engine"),
        (
            "issue:Issue_A1_01_x",
            [("XT-001", "OPEN", "Issue_A1_01_x")],
            (),
            "known:XT-001",
        ),
        ("issue:Issue_A1_01_x", (), (), "open"),
        ("known:XT-001", [("XT-001", "OPEN", "t")], (), "known:XT-001"),
        ("known:XT-001", [("XT-001", "FIXED@abc123", "t")], (), "open"),
        ("known:XT-009", [("XT-001", "OPEN", "t")], (), "open"),
        ("known:external-note", (), (), "known:external-note"),
        ("decision:d1", (), [], "decision:d1"),
        (
            "decision:d1",
            (),
            [{"id": "d1", "ruling": "", "question": "q"}],
            "decision:d1",
        ),
        (
            "decision:d1",
            (),
            [{"id": "d1", "ruling": "use cuDNN", "question": "q"}],
            "open",
        ),
    ],
)
def test_carry_over_cell_states(xt, state, ledger, decisions, want):
    got, _ = carried(xt, state, ledger, decisions)
    assert got == want


def test_carry_over_promoted_vs_unpromoted_draft(xt):
    ledger = [("XT-002", "OPEN", "Issue_A1_02_y")]
    assert carried(xt, "issue:Issue_A1_02_y", ledger)[0] == "known:XT-002"
    assert carried(xt, "issue:Issue_A1_03_z", ledger)[0] == "open"


def test_carry_over_is_partial_and_strips_focus_tags(xt):
    cov = xt.parse_coverage(
        cov_text(
            [("[focus] conv fwd", "A1.1", one("probe:a"), one("open"), one("open"))]
        )
    )
    out = xt.carry_over(cov, [], [])
    assert out.enumeration == "partial"
    assert out.rows[0].item == "conv fwd" and not out.rows[0].focus
    assert out.rows[0].section == "A1.1"


def test_carry_over_cli_roundtrip(xt, tmp_path, capsys):
    (tmp_path / "c.md").write_text(
        cov_text([("[focus] r", "A1.1", one("pending:j"), one("open"), one("open"))])
    )
    (tmp_path / "l.md").write_text(ledger_text())
    assert (
        xt.main(
            ["carryover", str(tmp_path / "c.md"), "--ledger", str(tmp_path / "l.md")]
        )
        == 0
    )
    out = xt.parse_coverage(capsys.readouterr().out)
    assert out.enumeration == "partial" and out.rows[0].item == "r"
    assert out.rows[0].expected == {"gfx942": "open"}


def test_carry_over_cli_ignores_missing_ledger_and_decisions(xt, tmp_path, capsys):
    (tmp_path / "c.md").write_text(
        cov_text(
            [
                ("r1", "A1.1", one("issue:Draft1"), one("open"), one("open")),
                ("r2", "A1.2", one("decision:d1"), one("open"), one("open")),
            ]
        )
    )
    assert (
        xt.main(
            [
                "carryover",
                str(tmp_path / "c.md"),
                "--ledger",
                str(tmp_path / "missing-ledger.md"),
                "--decisions",
                str(tmp_path / "missing-decisions.md"),
            ]
        )
        == 0
    )
    out = xt.parse_coverage(capsys.readouterr().out)
    assert out.rows[0].expected == {"gfx942": "open"}
    assert out.rows[1].expected == {"gfx942": "decision:d1"}


# ---- focus seeding ----------------------------------------------------------------


def test_seed_focus_reopens_carried_probe_and_keeps_protected_cells(xt):
    cov = xt.parse_coverage(
        cov_text(
            [
                (
                    "conv fwd",
                    "A1.1",
                    "gfx942=probe:a;gfx950=known:XT-001",
                    "gfx942=N/A:none",
                    "gfx942=decision:d1;gfx950=issue:x",
                ),
                ("other", "A1.2", one("probe:b"), one("probe:b"), one("probe:b")),
            ],
            enumeration="partial",
        )
    )
    reopened, added = xt.seed_focus(cov, ["conv fwd"], ["gfx942", "gfx950"])
    assert (reopened, added) == (1, 0)
    row = cov.rows[0]
    assert row.focus and row.item == "[focus] conv fwd"
    assert row.expected == {"gfx942": "open", "gfx950": "known:XT-001"}
    assert row.edge == {"gfx942": "N/A:none"}
    assert row.error == {"gfx942": "decision:d1", "gfx950": "open"}
    assert cov.rows[1].expected == {"gfx942": "probe:b"}


def test_seed_focus_adds_open_row_for_unmatched_item(xt):
    cov = xt.parse_coverage(
        cov_text([("a", "A1.1", one("probe:a"), one("probe:a"), one("probe:a"))])
    )
    assert xt.seed_focus(cov, ["new entry point"], ["gfx942", "gfx950"]) == (0, 1)
    row = cov.rows[-1]
    assert row.item == "[focus] new entry point"
    assert row.expected == {"gfx942": "open", "gfx950": "open"}


def test_seed_focus_cli(xt, tmp_path, capsys):
    cov = tmp_path / "COVERAGE.md"
    cov.write_text(
        cov_text(
            [("r1", "A1.1", one("probe:a"), one("probe:a"), one("probe:a"))], "partial"
        )
    )
    focus = tmp_path / "focus.md"
    focus.write_text(
        "## A1\nadjust: +1 changed surface\n- r1\n- brand new\n\n## A2\n- other\n"
    )
    assert xt.main(["seed-focus", str(cov), str(focus), "A1"]) == 0
    assert "reopened 1, added 1" in capsys.readouterr().out
    out = xt.parse_coverage(cov.read_text())
    assert [r.item for r in out.rows] == ["[focus] r1", "[focus] brand new"]
    assert out.rows[1].expected == {"gfx942": "open"}


# ---- coverage cells ----------------------------------------------------------------


def test_mixed_cell_is_not_closed(xt):
    cell = xt.parse_cell("gfx942=probe:x;gfx950=open")
    assert cell == {"gfx942": "probe:x", "gfx950": "open"}
    assert not xt.cell_closed(cell)
    assert not xt.cell_closed(xt.parse_cell("gfx942=pending:j1"))
    assert xt.cell_closed(xt.parse_cell("gfx942=probe:x;gfx950=N/A:absent"))
    assert xt.cell_closed(xt.parse_cell("host=issue:d"))


@pytest.mark.parametrize(
    "bad",
    ["open", "gfx942=", "gfx942=bogus", "gfx942=open;gfx942=open", "gfx942=probe:"],
)
def test_bad_cells_rejected(xt, bad):
    with pytest.raises(xt.XtError):
        xt.parse_cell(bad)


def test_lane_closed_rule(xt):
    done = cov_text([("r", "A1.1", one("probe:a"), one("known:XT-001"), one("N/A:x"))])
    assert xt.lane_closed(xt.parse_coverage(done))
    assert not xt.lane_closed(None)
    assert not xt.lane_closed(xt.parse_coverage(done.replace("complete", "partial")))
    mixed = cov_text(
        [("r", "A1.1", "gfx942=probe:x;gfx950=open", one("probe:a"), one("probe:a"))]
    )
    assert not xt.lane_closed(xt.parse_coverage(mixed))


def test_coverage_counts_and_roundtrip(xt):
    text = cov_text(
        [
            ("[focus] f", "A1.1", one("open"), one("probe:a"), one("probe:a")),
            ("p", "A1.2", one("probe:a"), one("probe:a"), one("probe:a")),
            (
                "k",
                "A1.3",
                one("known:XT-001"),
                one("known:XT-001"),
                one("known:XT-001"),
            ),
            ("n", "A1.4", one("N/A:x"), one("N/A:x"), one("N/A:x")),
        ]
    )
    cov = xt.parse_coverage(text)
    assert xt.coverage_counts(cov) == {
        "open": 1,
        "closed": 1,
        "known": 1,
        "na": 1,
        "focus_open": 1,
    }
    assert xt.parse_coverage(xt.write_coverage(cov)) == cov


def test_coverage_vs_sections_completeness(xt):
    cov = xt.parse_coverage(
        cov_text(
            [
                ("r", "A1.1", one("open"), one("open"), one("open")),
                ("s", "A1.2", *[one("N/A:z")] * 3),
            ]
        )
    )
    assert xt.missing_sections(cov, ["A1.1", "A1.2"]) == []
    assert xt.missing_sections(cov, ["A1.1", "A1.2", "A1.3"]) == ["A1.3"]


def test_coverage_requires_enumeration_header(xt):
    with pytest.raises(xt.XtError, match="enumeration"):
        xt.parse_coverage(
            "| item | section | expected | edge | error |\n|---|---|---|---|---|\n"
        )


# ---- lane briefs ----------------------------------------------------------------------


def test_parse_lane_brief_checklist(xt, tmp_path):
    p = fx.write_lane_brief(tmp_path / "A1.md", "A1", kind="black-box-api", sections=3)
    brief = xt.parse_lane_brief(p)
    assert brief.sections == ["A1.1", "A1.2", "A1.3"]
    fm = brief.frontmatter
    assert (
        fm["risk"] == 3
        and fm["paths"] == ["projects/example/**"]
        and len(fm["start"]) == 2
    )
    assert xt.lane_kind(fm["kind"]) == "black-box"


@pytest.mark.parametrize(
    "key", ["id", "kind", "risk", "paths", "start", "checklist-source"]
)
def test_lane_brief_missing_key_rejected(xt, tmp_path, key):
    lines = fx.lane_brief_text("A1").splitlines()
    p = tmp_path / "A1.md"
    drop = (f"{key}:", "  - ") if key == "paths" else (f"{key}:",)
    p.write_text("\n".join(ln for ln in lines if not ln.startswith(drop)))
    with pytest.raises(xt.XtError, match=key):
        xt.parse_lane_brief(p)


def test_lane_brief_checklist_ids_must_match_lane(xt, tmp_path):
    p = tmp_path / "A1.md"
    p.write_text(fx.lane_brief_text("A1").replace("### A1.2", "### B9.2"))
    with pytest.raises(xt.XtError, match="unique"):
        xt.parse_lane_brief(p)


def test_hazard_sections_from_both_matrix_orientations(xt, tmp_path):
    hz = fx.write_hazard_dir(tmp_path / "hz")
    first = fx.write_lane_brief(
        tmp_path / "FA.md",
        "FA",
        kind="white-box-fuzz",
        source="hazard-knowledge",
        provider="miopen-provider",
    )
    ids = xt.parse_lane_brief(first, hazard_dir=hz).sections
    assert ids == [
        f"FA.{p}.{e}"
        for p in fx.PROPERTY_IDS
        for e in ("alpha-engine", "beta-engine-x2")
    ]
    second = fx.write_lane_brief(
        tmp_path / "FB.md",
        "FB",
        kind="white-box-fuzz",
        source="hazard-knowledge",
        provider="hip-kernel-provider",
    )
    ids = xt.parse_lane_brief(second, hazard_dir=hz).sections
    assert ids == [
        f"FB.{p}.{e}"
        for p in fx.PROPERTY_IDS
        for e in ("gamma-kernel-family", "delta-fused")
    ]
    assert len(ids) == 6


def test_operation_support_sections_match_provider_by_link_path(xt, tmp_path):
    ops = fx.write_operation_support(tmp_path / "OperationSupport.md")
    a = fx.write_lane_brief(
        tmp_path / "FA.md",
        "FA",
        kind="white-box-fuzz",
        source="hazard-knowledge",
        provider="miopen-provider",
    )
    b = fx.write_lane_brief(
        tmp_path / "FB.md",
        "FB",
        kind="white-box-fuzz",
        source="hazard-knowledge",
        provider="hipblaslt-provider",
    )
    assert xt.parse_lane_brief(a, operation_support=ops).sections == [
        "FA.widget-operations",
        "FA.gadget-operations",
    ]
    assert xt.parse_lane_brief(b, operation_support=ops).sections == [
        "FB.stand-alone-sprocket"
    ]


def test_operation_support_sections_exclude_deeper_nested_bullets(xt, tmp_path):
    ops = tmp_path / "OperationSupport.md"
    ops.write_text(
        "### Available Plugins\n\n"
        "- **[HKP](../../../dnn-providers/hip-kernel-provider/README.md)**\n"
        "  - Engine Alpha\n"
        "    - Sub-condition one\n"
        "      - Deep condition two\n"
        "  - Engine Beta\n",
        encoding="utf-8",
    )
    assert xt._plugin_bullets(ops, "hip-kernel-provider") == [
        "Engine Alpha",
        "Engine Beta",
    ]


def test_fuzz_lane_without_inputs_or_provider_is_an_error(xt, tmp_path):
    p = fx.write_lane_brief(
        tmp_path / "FA.md",
        "FA",
        kind="white-box-fuzz",
        source="hazard-knowledge",
        provider="miopen-provider",
    )
    with pytest.raises(xt.XtError, match="needs a hazard directory"):
        xt.parse_lane_brief(p)
    q = fx.write_lane_brief(
        tmp_path / "FC.md", "FC", kind="white-box-fuzz", source="hazard-knowledge"
    )
    with pytest.raises(xt.XtError, match="provider"):
        xt.parse_lane_brief(q, hazard_dir=fx.write_hazard_dir(tmp_path / "hz"))


# ---- PIN.md, focus.md, lanes, runners ------------------------------------------------


def test_pin_roundtrip_with_lanes_and_runners(xt):
    pin = {
        "head": "0123456789abcdef0123",
        "since": "none",
        "black-box": "3",
        "lanes": "A1,O2,-C1",
        "runners": ["rA run.sh --arch gfx942", "rB run.sh --arch gfx950"],
        "describe": ["rA arch=gfx942 approval=per-cycle"],
        "known": ["k1.md", "k2.md"],
        "evidence": "/tmp/ev: x",
    }
    text = xt.write_pin(pin)
    assert text.splitlines()[0] == "head: 0123456789abcdef0123"
    assert xt.parse_pin(text) == pin
    assert xt.parse_pin("Agents: 7\n")["agents"] == "7"
    with pytest.raises(xt.XtError):
        xt.parse_pin("head: a\nhead: b\n")


def test_lanes_and_runner_parsing(xt):
    assert xt.parse_lanes("A1, A2,-O3") == (["A1", "A2"], ["O3"])
    default = ["A1", "A2", "O3"]
    assert xt.resolve_lane_set(default, "") == default
    assert xt.resolve_lane_set(default, "-O3") == ["A1", "A2"]
    assert xt.resolve_lane_set(default, "C1,A1") == ["C1", "A1"]
    assert xt.resolve_lane_set(default, "C1,-C1") == []
    r = xt.parse_runner("alpha-gfx942 alpha-runner.sh --arch gfx942")
    assert r.name == "alpha-gfx942" and r.argv == [
        "alpha-runner.sh",
        "--arch",
        "gfx942",
    ]
    with pytest.raises(xt.XtError):
        xt.parse_runner("lonely")


def test_focus_roundtrip(xt):
    text = "## A1\nadjust: +1 new surface\n- conv fwd\n- env var X\n\n## O2\nadjust: 0\n- matmul\n\n## C1\nadjust: -1 untouched\n"
    focus = xt.parse_focus(text)
    assert focus["A1"].adjust == 1 and focus["A1"].items == ["conv fwd", "env var X"]
    assert (
        focus["O2"].adjust == 0 and focus["C1"].adjust == -1 and focus["C1"].items == []
    )
    assert xt.parse_focus(xt.write_focus(focus)) == focus
    with pytest.raises(xt.XtError, match="reason"):
        xt.parse_focus("## A1\nadjust: +1\n")


# ---- STATE.tsv and the other tables ---------------------------------------------------


def test_state_roundtrip_with_credit_lines(xt):
    text = fx.state_text(
        [
            ("A1", "black-box", "testing", "ag1", "2026-01-01T10:00:00Z", 2),
            ("C1", "white-box", "idle", "", "", 0),
        ],
        {"black-box": "4/3", "white-box": "1"},
    )
    st = xt.parse_state(text)
    assert st.credit == {"black-box": Fraction(4, 3), "white-box": Fraction(1)}
    assert (
        st.row("A1")["agent"] == "ag1"
        and st.row("C1")["agent"] == ""
        and st.row("A1")["waves"] == 1
    )
    assert xt.parse_state(xt.write_state(st)) == st
    assert xt.write_state(st) == text


def test_state_rejects_bad_values(xt):
    with pytest.raises(xt.XtError, match="state"):
        xt.parse_state(fx.state_text([("A1", "black-box", "weird", "", "", 0)]))
    with pytest.raises(xt.XtError, match="kind"):
        xt.parse_state(fx.state_text([("A1", "black-box-api", "idle", "", "", 0)]))


def test_tables_ledger_decisions_envelope_progress_outcomes(xt):
    ledger = xt.parse_ledger(ledger_text(("XT-001", "OPEN", "Issue_A1_01_x")))
    assert ledger[0]["test"] == "Issue_A1_01_x"
    assert xt.parse_ledger(xt.write_ledger(ledger)) == ledger
    arches = xt.parse_arches("gfx942:OPEN@abc,gfx950:NOT-RUN skip@def")
    assert arches[0] == ("gfx942", "OPEN", "", "abc") and arches[1].reason == "skip"
    dec = xt.parse_decisions(
        "| id | question | ruling | grounding | lanes |\n|---|---|---|---|---|\n| d1 | q | yes | src | A1 |\n| d2 | q | - | - | A1 |\n"
    )
    assert (
        xt.decision_answered(dec, "d1")
        and not xt.decision_answered(dec, "d2")
        and not xt.decision_answered(dec, "d3")
    )
    env = xt.parse_envelope(
        "| runner | approved | walltime | at_once | tester_share | orch_share | tester_used | orch_used |\n|---|---|---|---|---|---|---|---|\n| r | 8 | 4h | 2 | 4 | 4 | 1 | 0 |\n"
    )
    assert (
        env[0]["tester_used"] == 1 and xt.parse_envelope(xt.write_envelope(env)) == env
    )
    prog = xt.parse_progress(
        "draft\trunner\tvariant\tstate\tjob\tupdated\nd\tr\tdefault\tqueued\t-\t2026-01-01T00:00:00Z\n"
    )
    assert prog[0]["job"] == "" and xt.parse_progress(xt.write_progress(prog)) == prog
    out = xt.parse_outcomes("A1/t1\tabc\tgfx942\tdefault\tFAIL\t1.5\tlog.txt\n")
    assert out[0]["outcome"] == "FAIL" and xt.split_test(out[0]["test"]) == ("A1", "t1")
    with pytest.raises(xt.XtError):
        xt.split_test("noslash")


# ---- STATUS and resume -----------------------------------------------------------------


@pytest.mark.parametrize(
    "line,ok",
    [
        ("cycle 0 host-check", True),
        ("cycle 0 regress", True),
        ("cycle 1 testing wave 2", True),
        ("cycle 1 testing", False),
        ("cycle 1 awaiting-user wave 1", False),
        ("cycle 1 install", False),
        ("cycle 0 testing wave 1", False),
        ("cycle x pin", False),
    ],
)
def test_status_parsing(xt, line, ok):
    if ok:
        st = xt.parse_status(line)
        assert xt.format_status(st) == line + "\n"
    else:
        with pytest.raises(xt.XtError):
            xt.parse_status(line)


def all_status_lines(xt):
    lines = [f"cycle 0 {p}" for p in xt.SETUP_PHASES]
    for p in xt.CYCLE_PHASES:
        lines.append(f"cycle 2 {p}" + (" wave 1" if p in xt.WAVE_PHASES else ""))
    return lines


def test_every_status_phase_yields_a_next_action(xt, tmp_path):
    lines = all_status_lines(xt)
    assert len(lines) == len(xt.SETUP_PHASES) + len(xt.CYCLE_PHASES)
    for i, line in enumerate(lines):
        run = fx.make_run_dir(
            tmp_path / str(i), line, state_rows=[("A1", "black-box", "idle", "", "", 0)]
        )
        r = xt.resume(run, live=())
        assert r["action"] and r["detail"], line
        assert r["status"] == line


def test_resume_setup_actions(xt, tmp_path):
    def act(status, **kw):
        return xt.resume(
            fx.make_run_dir(tmp_path / status.replace(" ", "_"), status, **kw)
        )["action"]

    assert act("cycle 0 host-check") == "host-check"
    assert act("cycle 0 awaiting-envelope", envelope=False) == "request-envelope"
    assert act("cycle 0 awaiting-envelope") == "advance"
    assert act("cycle 0 install") == "install"
    assert act("cycle 1 closed") == "none"
    assert act("cycle 1 awaiting-user") == "ask-user"


def test_resume_testing_branches(xt, tmp_path):
    soon, late = "2026-01-01T10:00:00Z", "2026-01-01T09:00:00Z"
    now = xt.parse_time("2026-01-01T09:30:00Z")

    def go(name, rows, live=(), status="cycle 1 testing wave 2"):
        return xt.resume(
            fx.make_run_dir(tmp_path / name, status, state_rows=rows),
            live=live,
            now=now,
        )

    r = go("alloc", [("A1", "black-box", "idle", "", "", 1)])
    assert r["action"] == "allocate"
    r = go("worked", [("A1", "black-box", "idle", "", "", 2)])
    assert r["action"] == "begin-gate"
    r = go("live", [("A1", "black-box", "testing", "ag1", soon, 2)], live=["ag1"])
    assert r["action"] == "wait-testers" and r["overrun"] == []
    # An agent id missing from --live is an overrun even before its deadline.
    r = go("dead", [("A1", "black-box", "testing", "ag1", soon, 2)], live=["other"])
    assert r["action"] == "handle-overrun" and r["overrun"] == ["A1 agent-not-live"]
    r = go("nolive", [("A1", "black-box", "testing", "ag1", soon, 2)])
    assert r["overrun"] == ["A1 agent-not-live"]
    # Still live, deadline 09:00 + 15 min grace is before 09:30.
    r = go("late", [("A1", "black-box", "testing", "ag1", late, 2)], live=["ag1"])
    assert r["action"] == "handle-overrun" and r["overrun"] == ["A1 past-deadline"]
    r = go("marked", [("A1", "black-box", "overrun", "-", "", 2)])
    assert r["overrun"] == ["A1 marked"]


def test_resume_grace_comes_from_pin(xt, tmp_path):
    now = xt.parse_time("2026-01-01T09:30:00Z")
    rows = [("A1", "black-box", "testing", "ag1", "2026-01-01T09:00:00Z", 2)]
    run = fx.make_run_dir(
        tmp_path, "cycle 1 testing wave 2", state_rows=rows, grace="45 min"
    )
    assert xt.resume(run, live=["ag1"], now=now)["overrun"] == []


def test_resume_gating_uses_progress_and_queue(xt, tmp_path):
    rows = [("A1", "black-box", "idle", "", "", 1)]
    run = fx.make_run_dir(
        tmp_path / "a",
        "cycle 1 gating wave 1",
        state_rows=rows,
        progress=[("d1", "running"), ("d2", "reconciled")],
        queue_rows=["queued", "done"],
    )
    r = xt.resume(run)
    assert (
        r["action"] == "continue-gate" and r["gate_open"] == 1 and r["queue_open"] == 1
    )
    run = fx.make_run_dir(
        tmp_path / "b",
        "cycle 1 gating wave 1",
        state_rows=rows,
        progress=[("d1", "reconciled")],
    )
    assert xt.resume(run)["action"] == "finish-gate"


def test_resume_cli_output_and_live_flag(xt, tmp_path, capsys):
    rows = [("A1", "black-box", "testing", "ag1", "2026-01-01T10:00:00Z", 1)]
    run = fx.make_run_dir(tmp_path, "cycle 1 testing wave 1", state_rows=rows)
    assert (
        xt.main(
            [
                "resume",
                str(run),
                "--live",
                "ag1",
                "--live",
                "ag2",
                "--now",
                "2026-01-01T09:00:00Z",
            ]
        )
        == 0
    )
    out = dict(ln.split(": ", 1) for ln in capsys.readouterr().out.splitlines())
    assert out["action"] == "wait-testers" and out["status"] == "cycle 1 testing wave 1"
    assert xt.main(["resume", str(run), "--now", "2026-01-01T09:00:00Z"]) == 0
    assert "overrun: A1 agent-not-live" in capsys.readouterr().out


# ---- command-line error convention --------------------------------------------------------


@pytest.mark.parametrize(
    "argv,needle",
    [
        (["resume", "{tmp}/nope"], "xt_state.py resume: cannot read STATUS"),
        (["carryover", "{tmp}/nope.md"], "xt_state.py carryover: cannot read coverage"),
        (
            ["seed-focus", "{tmp}/c.md", "{tmp}/f.md", "A9"],
            "xt_state.py seed-focus: no `## A9` section",
        ),
    ],
)
def test_error_format_on_stderr(xt, tmp_path, capsys, argv, needle):
    (tmp_path / "c.md").write_text(cov_text([]))
    (tmp_path / "f.md").write_text("## A1\n- x\n")
    assert xt.main([a.format(tmp=tmp_path) for a in argv]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    err = captured.err.strip()
    assert err.startswith(needle) and "\n" not in err


def test_atomic_write_replaces_file(xt, tmp_path):
    p = tmp_path / "d" / "f.txt"
    xt.atomic_write(p, "one\n")
    xt.atomic_write(p, "two\n")
    assert p.read_text() == "two\n" and [x.name for x in p.parent.iterdir()] == [
        "f.txt"
    ]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Issue_A1_01_x.Engine_a", True),
        ("Issue_A1_01_x.Engine_b", True),
        ("test_Issue_A1_01_x", True),
        ("test_Issue_A1_01_x[a]", True),
        ("test_Issue_A1_01_x[dtype-b]", True),
        ("Issue_A1_01_x2.Case", False),
        ("Issue_A1_01_x", False),
        ("test_Issue_A1_01_xy", False),
        ("test_Issue_A1_01_x_more", False),
        ("xtest_Issue_A1_01_x", False),
        ("Alpha.One", False),
        (
            "Issue_A1_01_x.listing",
            True,
        ),  # gtest listing failure of the draft's executable
        ("test_Issue_A1_01_x.collect", True),  # pytest collection failure of its file
        ("build", True),  # the lane did not build
        ("Issue_A1_01_x2.listing", False),
        ("test_Issue_A1_01_xy.collect", False),
        ("other.collect", False),
    ],
)
def test_draft_matches_suite_or_test_function(xt, name, expected):
    assert xt.draft_matches("Issue_A1_01_x", name) is expected


# ---- run-wide waves, allocation vs recording, tester return -----------------------------


def resume_of(xt, tmp_path, name, status, rows, live=(), now="2026-01-01T09:30:00Z"):
    run = fx.make_run_dir(tmp_path / name, status, state_rows=rows)
    return xt.resume(run, live=live, now=xt.parse_time(now))


def test_resume_advance_names_the_next_wave_of_the_whole_run(xt, tmp_path):
    rows = [
        ("A1", "black-box", "idle", "", "", 2),
        ("A2", "black-box", "idle", "", "", 1),
    ]
    r = resume_of(xt, tmp_path, "c2", "cycle 2 awaiting-envelope", rows)
    assert r["action"] == "advance"
    assert "testing wave 3" in r["detail"] and "wave 1" not in r["detail"]
    r = resume_of(xt, tmp_path, "c0", "cycle 0 awaiting-envelope", rows)
    assert r["detail"].endswith("cycle 0 install")


def test_resume_allocates_the_first_wave_of_a_later_cycle(xt, tmp_path):
    """Cycle 1 worked waves 1 and 2; cycle 2 starts at wave 3 and nothing is begun yet."""
    rows = [("A1", "black-box", "idle", "", "", 2)]
    r = resume_of(xt, tmp_path, "alloc", "cycle 2 testing wave 3", rows)
    assert r["action"] == "allocate" and "--wave 3" in r["detail"]
    r = resume_of(xt, tmp_path, "done", "cycle 2 testing wave 2", rows)
    assert r["action"] == "begin-gate"


def test_resume_triage_names_the_next_wave(xt, tmp_path):
    rows = [("A1", "black-box", "idle", "", "", 3)]
    r = resume_of(xt, tmp_path, "t", "cycle 2 triage wave 3", rows)
    assert r["action"] == "triage" and "testing wave 4" in r["detail"]


def test_resume_tells_allocated_from_recorded_from_returned(xt, tmp_path):
    """allocate -> record -> tester returns, with a crash possible between any two."""
    deadline = "2026-01-01T10:00:00Z"
    allocated = [
        ("A1", "black-box", "testing", "", "", 3),
        ("A2", "black-box", "idle", "", "", 2),
    ]
    r = resume_of(xt, tmp_path, "alloc", "cycle 2 testing wave 3", allocated)
    assert r["action"] == "spawn-testers" and r["overrun"] == []
    assert (
        "A1" in r["detail"] and "A2" not in r["detail"] and "lane-state" in r["detail"]
    )
    recorded = [("A1", "black-box", "testing", "ag1", deadline, 3), allocated[1]]
    r = resume_of(xt, tmp_path, "rec", "cycle 2 testing wave 3", recorded, live=["ag1"])
    assert r["action"] == "wait-testers" and r["overrun"] == []
    half = [
        ("A1", "black-box", "testing", "ag1", deadline, 3),
        ("A2", "black-box", "testing", "", "", 3),
    ]
    r = resume_of(xt, tmp_path, "half", "cycle 2 testing wave 3", half, live=["ag1"])
    assert (
        r["action"] == "spawn-testers"
        and "A2" in r["detail"]
        and "A1" not in r["detail"]
    )
    returned = [("A1", "black-box", "idle", "", "", 3), allocated[1]]
    r = resume_of(xt, tmp_path, "back", "cycle 2 testing wave 3", returned)
    assert r["action"] == "begin-gate" and r["overrun"] == []


def test_a_testing_lane_without_an_agent_is_an_overrun_once_gating(xt, tmp_path):
    rows = [("A1", "black-box", "testing", "", "", 3)]
    r = resume_of(xt, tmp_path, "g", "cycle 2 gating wave 3", rows)
    assert r["action"] == "handle-overrun" and r["overrun"] == ["A1 no-agent"]


# ---- runner output and the digest -----------------------------------------------------------


def test_describe_line_from_runner_output(xt):
    text = (
        "arch: gfx942\nvariants: default,asan,tsan\napproval: per-cycle\n"
        "limits: jobs-at-once=2 walltime=04:00:00\nlatency: async\nnoise\n\nempty:\n"
    )
    line = xt.describe_line("alpha", text)
    assert line == (
        "alpha arch=gfx942 variants=default,asan,tsan approval=per-cycle "
        "limits=jobs-at-once=2,walltime=04:00:00 latency=async"
    )
    pin = xt.parse_pin(f"describe: {line}\n")
    got = xt.describe_map(pin)["alpha"]
    assert got["approval"] == "per-cycle" and got["arch"] == "gfx942"
    assert got["limits"] == "jobs-at-once=2,walltime=04:00:00"


def test_parse_runner_list(xt):
    text = "j1\nj2 running name-x\n\n  j3 done\n"
    assert xt.parse_runner_list(text) == [("j1", ""), ("j2", "running"), ("j3", "done")]
    assert xt.parse_runner_list("") == []
    for bad in ("../x", ".hidden", "a/b running"):
        with pytest.raises(xt.XtError, match="no usable job id"):
            xt.parse_runner_list(bad)


def test_digest_parse_rejects_bad_values(xt):
    row = {
        "lane": "A1",
        "kind": "black-box",
        "tier": "high",
        "score": 3,
        "commits": 1,
        "prs": "",
    }
    assert xt.parse_digest(xt.write_digest([row]))[0]["score"] == 3
    for field, value in (("tier", "top"), ("kind", "grey-box"), ("score", "many")):
        text = xt.write_digest([{**row, field: value}])
        with pytest.raises(xt.XtError, match="digest.md A1"):
            xt.parse_digest(text)


def test_runs_and_candidates_columns(xt):
    assert xt.RUNS_COLS[0] == "run" and xt.CANDIDATE_COLS == [
        "lane",
        "entry_point",
        "observation",
        "arch",
    ]


def test_parse_runner_unclosed_quote_exits_with_xterror(xt, tmp_path, capsys):
    run = fx.make_run_dir(
        tmp_path,
        "cycle 0 awaiting-envelope",
        runners=('alpha "unclosed',),
    )
    assert xt.main(["resume", str(run)]) == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    err = cap.err.strip()
    assert err.startswith("xt_state.py resume: runner ") and "\n" not in err
