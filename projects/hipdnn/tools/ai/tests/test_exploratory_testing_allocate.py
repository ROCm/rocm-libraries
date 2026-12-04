# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's xt_allocate.py."""

import importlib.util
from fractions import Fraction
from pathlib import Path

import pytest

_FX = Path(__file__).resolve().parent / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

COV_HEAD = "| item | section | expected | edge | error |\n|---|---|---|---|---|\n"
COVERAGE = {
    # focus row open on every lane, enumeration still partial
    "focus": "enumeration: partial\n\n"
    + COV_HEAD
    + "| [focus] entry | X.1 | gfx942=open | gfx942=open | gfx942=open |\n",
    "closed": "enumeration: complete\n\n"
    + COV_HEAD
    + "| item | X.1 | gfx942=probe:a | gfx942=probe:b | gfx942=probe:c |\n",
    "partial-closed": "enumeration: partial\n\n"
    + COV_HEAD
    + "| item | X.1 | gfx942=probe:a | gfx942=probe:b | gfx942=probe:c |\n",
    "mixed-cell": "enumeration: complete\n\n"
    + COV_HEAD
    + "| item | X.1 | gfx942=probe:x;gfx950=open | gfx942=probe:b;gfx950=probe:b | gfx942=N/A:no;gfx950=N/A:no |\n",
    "open": "enumeration: complete\n\n"
    + COV_HEAD
    + "| item | X.1 | gfx942=open | gfx942=probe:b | gfx942=probe:c |\n",
}


@pytest.fixture(scope="module")
def al():
    return fx.load_xt("xt_allocate")


@pytest.fixture(scope="module")
def sc(al):
    """The module that writes `scope/digest.md` (xt_state)."""
    return al.xt_state


@pytest.fixture(scope="module")
def xs(al):
    return al.xt_state


def lane(lane_id, brief_kind, risk, tier, score, cov="focus"):
    return {
        "id": lane_id,
        "kind": brief_kind,
        "risk": risk,
        "tier": tier,
        "score": score,
        "cov": cov,
    }


def make_run(
    tmp_path,
    sc,
    lanes,
    black_box=3,
    white_box=3,
    share=None,
    agents=None,
    lanes_pin=None,
):
    """Briefs, a run directory with PIN.md, scope/digest.md and per-lane COVERAGE.md."""
    briefs = tmp_path / "briefs"
    briefs.mkdir()
    run = tmp_path / "run"
    (run / "scope").mkdir(parents=True)
    rows = []
    for ln in lanes:
        fx.write_lane_brief(
            briefs / f"{ln['id']}.md", ln["id"], kind=ln["kind"], risk=ln["risk"]
        )
        rows.append(
            {
                "lane": ln["id"],
                "kind": "black-box" if ln["kind"].startswith("black") else "white-box",
                "tier": ln["tier"],
                "score": ln["score"],
                "commits": 0,
                "prs": "",
            }
        )
        if ln["cov"]:
            d = run / "lanes" / ln["id"]
            d.mkdir(parents=True)
            (d / "COVERAGE.md").write_text(COVERAGE[ln["cov"]])
    (run / "scope" / "digest.md").write_text(sc.write_digest(rows))
    pin = [
        "head: 0123456789abcdef",
        f"black-box: {black_box}",
        f"white-box: {white_box}",
    ]
    if share:
        pin.append(f"focus-share: {share}")
    if agents:
        pin.append(f"agents: {agents}")
    if lanes_pin is not None:
        pin.append(f"lanes: {lanes_pin}")
    (run / "PIN.md").write_text("\n".join(pin) + "\n")
    return run, briefs


def call(al, capsys, *argv):
    rc = al.main([str(a) for a in argv])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def release(al, run):
    """Return every `testing` lane to `idle`, as the orchestrator does once testers return."""
    path = run / "STATE.tsv"
    if path.exists():
        st = state(al.xt_state, run)
        for r in st.rows:
            if r["state"] == "testing":
                r["state"], r["agent"], r["deadline"] = "idle", "", ""
        path.write_text(al.xt_state.write_state(st))


def init(al, capsys, run, briefs, *extra):
    rc, out, err = call(al, capsys, "init", run, "--briefs", briefs, *extra)
    assert rc == 0, err
    return out


def wave(al, capsys, run, briefs, *extra):
    release(al, run)
    rc, out, err = call(al, capsys, "wave", run, "--briefs", briefs, *extra)
    assert rc == 0, err
    allocs = [ln.split()[1:] for ln in out.splitlines() if ln.startswith("alloc:")]
    return allocs, out


def state(xs, run):
    return xs.parse_state((run / "STATE.tsv").read_text())


# init


def test_init_rows_tiers_and_counts(al, sc, xs, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path,
        sc,
        [
            lane("A1", "black-box-api", 1, "high", 90),
            lane("O1", "black-box-ops", 2, "none", 0, cov="open"),
            lane("C1", "white-box", 3, "low", 5, cov=None),
            lane("F1", "white-box-fuzz", 4, "med", 40, cov="closed"),
        ],
    )
    (run / "scope" / "focus.md").write_text(
        "## C1\nadjust: +1 changed engine\n- knob\n## A1\nadjust: -1 only docs\n"
    )
    init(al, capsys, run, briefs)
    st = state(xs, run)
    by = {r["lane"]: r for r in st.rows}
    assert [r["lane"] for r in st.rows] == ["A1", "C1", "F1", "O1"]  # brief file order
    assert (by["A1"]["kind"], by["A1"]["tier"], by["A1"]["quota_left"]) == (
        "black-box",
        "med",
        2,
    )
    assert (by["C1"]["tier"], by["C1"]["quota_left"]) == ("med", 2)
    assert (by["F1"]["kind"], by["F1"]["state"]) == ("white-box", "closed")
    assert (by["O1"]["open"], by["O1"]["state"], by["O1"]["quota_left"]) == (
        1,
        "idle",
        0,
    )
    assert by["A1"]["focus_open"] == 1 and by["A1"]["open"] == 1
    assert by["C1"]["open"] == 0  # no COVERAGE.md: counts stay 0, lane still open
    assert st.credit == {"black-box": 0, "white-box": 0}
    assert al.xt_state.write_state(st) == (run / "STATE.tsv").read_text()


def test_init_refuses_existing_state_and_bad_digest(al, sc, tmp_path, capsys):
    run, briefs = make_run(tmp_path, sc, [lane("A1", "black-box-api", 1, "high", 9)])
    init(al, capsys, run, briefs)
    rc, out, err = call(al, capsys, "init", run, "--briefs", briefs)
    assert rc == 1 and out == ""
    assert err.startswith("xt_allocate.py init: ") and "exists" in err
    init(al, capsys, run, briefs, "--force")


def test_bare_lane_ids_restrict_state_rows_and_allocation(al, sc, xs, tmp_path, capsys):
    lanes = [
        lane(f"W{i}", "white-box", i, t, s)
        for i, (t, s) in enumerate(
            [("high", 9), ("med", 5), ("low", 2), ("none", 0)], 1
        )
    ]
    run, briefs = make_run(
        tmp_path, sc, lanes, white_box=4, black_box=0, lanes_pin="W2,W4"
    )
    init(al, capsys, run, briefs)
    assert [r["lane"] for r in state(xs, run).rows] == ["W2", "W4"]
    allocs, _ = wave(al, capsys, run, briefs)
    assert {a[2] for a in allocs} <= {"W2", "W4"}
    assert {a[2] for a in allocs} == {"W2", "W4"}


def test_exclusion_removes_lane_from_default_set(al, sc, xs, tmp_path, capsys):
    lanes = [
        lane("A1", "black-box-api", 1, "high", 9),
        lane("A2", "black-box-api", 2, "low", 1),
    ]
    lanes.append(lane("T1", "optional", 9, "none", 0))
    run, briefs = make_run(tmp_path, sc, lanes, lanes_pin="-A2")
    init(al, capsys, run, briefs)
    assert [r["lane"] for r in state(xs, run).rows] == [
        "A1"
    ]  # optional not in default set


def test_init_digest_missing_a_lane(al, sc, tmp_path, capsys):
    run, briefs = make_run(tmp_path, sc, [lane("A1", "black-box-api", 1, "high", 9)])
    fx.write_lane_brief(briefs / "A2.md", "A2", kind="black-box-api")
    rc, _, err = call(al, capsys, "init", run, "--briefs", briefs)
    assert rc == 1
    assert err == "xt_allocate.py init: digest.md has no row for lane(s) A2\n"


# slots, credit and rotation


def test_shrink_slots(al):
    s = al.shrink_slots
    assert s({"black-box": 3, "white-box": 3}, None) == {"black-box": 3, "white-box": 3}
    assert s({"black-box": 3, "white-box": 3}, 6) == {"black-box": 3, "white-box": 3}
    assert s({"black-box": 3, "white-box": 3}, 5) == {"black-box": 3, "white-box": 2}
    assert s({"black-box": 3, "white-box": 3}, 4) == {"black-box": 2, "white-box": 2}
    assert s({"black-box": 5, "white-box": 1}, 4) == {"black-box": 3, "white-box": 1}


def kind_lanes(prefix, kind, spec):
    return [lane(f"{prefix}{i}", kind, i, t, sc_) for i, (t, sc_) in enumerate(spec, 1)]


def test_three_slots_give_two_focus_and_one_rotation_to_lowest_tier(
    al, sc, xs, tmp_path, capsys
):
    lanes = kind_lanes(
        "W",
        "white-box",
        [("high", 90), ("high", 80), ("med", 50), ("low", 20), ("none", 0)],
    )
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=3)
    init(al, capsys, run, briefs)
    for _ in range(3):
        allocs, out = wave(al, capsys, run, briefs)
        assert [a[:2] for a in allocs] == [
            ["white-box", "focus"],
            ["white-box", "focus"],
            ["white-box", "rotation"],
        ]
        assert sorted(a[2] for a in allocs[:2]) == ["W1", "W2"]
        assert allocs[2][2] == "W5"  # the lowest tier not given focus
    st = state(xs, run)
    assert st.credit["white-box"] == 0
    assert st.row("W1")["quota_left"] == 0 and st.row("W2")["quota_left"] == 0
    assert st.row("W5")["waves"] == 3 and st.row("W5")["last_wave"] == 3
    allocs, _ = wave(al, capsys, run, briefs)  # high lanes spent: focus moves down
    assert {a[2] for a in allocs if a[1] == "focus"} == {"W3", "W4"}


def test_focus_waves_follow_tier_quota_3_2_1(al, sc, xs, tmp_path, capsys):
    """One slot and share 1: every wave is a focus wave, high first, then med, then low."""
    lanes = kind_lanes("W", "white-box", [("high", 90), ("med", 50), ("low", 20)])
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=1, share="1")
    init(al, capsys, run, briefs)
    order = []
    for _ in range(6):
        allocs, _ = wave(al, capsys, run, briefs)
        assert allocs[0][1] == "focus"
        order.append(allocs[0][2])
    assert order == ["W1"] * 3 + ["W2"] * 2 + ["W3"]
    st = state(xs, run)
    assert [(r["waves"], r["quota_left"]) for r in st.rows] == [(3, 0), (2, 0), (1, 0)]


def test_three_slots_consume_quota_3_2_1(al, sc, xs, tmp_path, capsys):
    lanes = kind_lanes("W", "white-box", [("high", 90), ("med", 50), ("low", 20)])
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=3)
    init(al, capsys, run, briefs)
    assert [r["quota_left"] for r in state(xs, run).rows] == [3, 2, 1]
    for expected in ([2, 1, 0], [1, 0, 0], [0, 0, 0]):
        wave(al, capsys, run, briefs)
        assert [r["quota_left"] for r in state(xs, run).rows] == expected
    assert [r["waves"] for r in state(xs, run).rows] == [3, 3, 3]  # rotation goes on


def test_one_slot_default_share_two_of_three_waves_focus(al, sc, xs, tmp_path, capsys):
    lanes = kind_lanes("W", "white-box", [("high", 90), ("none", 0)])
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=1)
    init(al, capsys, run, briefs)
    roles, credits = [], []
    for _ in range(6):
        allocs, out = wave(al, capsys, run, briefs)
        roles.append(allocs[0][1])
        credits.append(state(xs, run).credit["white-box"])
    # focus in 2 of every 3 waves while the lane's quota (3) lasts; wave 6 finds it spent
    assert roles == ["rotation", "focus", "focus", "rotation", "focus", "rotation"]
    assert credits == [Fraction(2, 3), Fraction(1, 3), 0] * 2


def test_phase6_expected_allocation_per_kind(al, sc, xs, tmp_path, capsys):
    """1 slot per kind, focus-share 2/3, credit 0: rotation, focus, focus."""
    lanes = [
        lane("A1", "black-box-api", 1, "high", 90),
        lane("A2", "black-box-ops", 2, "none", 0),
        lane("C1", "white-box", 1, "med", 30),
        lane("C2", "white-box", 2, "none", 0),
    ]
    run, briefs = make_run(tmp_path, sc, lanes, black_box=1, white_box=1, share="2/3")
    init(al, capsys, run, briefs)
    expected = [
        ("rotation", "A2", "C2", "2/3"),
        ("focus", "A1", "C1", "1/3"),
        ("focus", "A1", "C1", "0"),
    ]
    for n, (role, bb, wb, credit) in enumerate(expected, 1):
        allocs, out = wave(al, capsys, run, briefs)
        assert allocs == [["black-box", role, bb], ["white-box", role, wb]], n
        assert f"wave: {n}" in out
        assert (
            f"credit: black-box {credit}" in out
            and f"credit: white-box {credit}" in out
        )
    st = state(xs, run)
    assert (st.row("A1")["waves"], st.row("A2")["waves"]) == (2, 1)
    assert (st.row("C1")["waves"], st.row("C2")["waves"]) == (2, 1)
    assert st.credit == {"black-box": 0, "white-box": 0}
    assert st.row("A1")["last_wave"] == 3 and st.row("A2")["last_wave"] == 1
    text = (run / "STATE.tsv").read_text()
    assert "# credit black-box 0\n" in text and "# credit white-box 0\n" in text


def lane_row(lane_id, tier="high", quota=3, focus_open=1, score=1, waves=0, risk=1):
    return {"lane": lane_id, "kind": "white-box", "tier": tier, "score": score,
            "quota_left": quota, "focus_open": focus_open, "waves": waves,
            "state": "idle", "risk": risk, "is_open": True}  # fmt: skip


def test_credit_grant_and_cap(al):
    rows = [lane_row(f"W{i}") for i in range(4)]
    # 1 slot: credit 1 + 2/3 -> grant floor = 1, 2/3 left
    _, credit = al.plan_wave(
        rows, {"white-box": 1}, Fraction(2, 3), {"white-box": Fraction(1)}
    )
    assert credit["white-box"] == Fraction(2, 3)
    # 3 slots: grant is at most slots - 1; what is left is capped at the slot count
    picks, credit = al.plan_wave(
        rows, {"white-box": 3}, Fraction(2, 3), {"white-box": Fraction(4)}
    )
    assert [r for _, r, _ in picks] == ["focus", "focus", "rotation"]
    assert credit["white-box"] == 3


def test_focus_order_tier_then_quota_then_score(al):
    def row(lane_id, tier, quota, score):
        return {"lane": lane_id, "kind": "white-box", "tier": tier, "score": score,
                "quota_left": quota, "focus_open": 1, "waves": 0, "state": "idle",
                "risk": 1, "is_open": True}  # fmt: skip

    rows = [
        row("a", "med", 2, 99),
        row("b", "high", 1, 5),
        row("c", "high", 3, 1),
        row("d", "high", 3, 7),
    ]
    picks, _ = al.plan_wave(rows, {"white-box": 4}, Fraction(1), {})
    focus = [lane_id for _, role, lane_id in picks if role == "focus"]
    assert focus == [
        "d",
        "c",
        "b",
    ]  # 3 focus slots: high/quota 3 by score, then quota 1
    assert picks[-1] == ("white-box", "rotation", "a")


def test_rotation_orders_by_tier_waves_then_risk(al):
    def row(lane_id, tier, waves, risk):
        return {"lane": lane_id, "kind": "white-box", "tier": tier, "score": 1,
                "quota_left": 0, "focus_open": 0, "waves": waves, "state": "idle",
                "risk": risk, "is_open": True}  # fmt: skip

    rows = [
        row("hi", "high", 0, 1),
        row("low-w2", "low", 2, 1),
        row("low-w1-r5", "low", 1, 5),
        row("low-w1-r2", "low", 1, 2),
        row("none-w9", "none", 9, 9),
    ]
    picks, _ = al.plan_wave(rows, {"white-box": 5}, Fraction(2, 3), {})
    assert [lane_id for _, _, lane_id in picks] == [
        "none-w9", "low-w1-r2", "low-w1-r5", "low-w2", "hi",
    ]  # fmt: skip


# open / closed, overrun


def test_closed_lane_is_skipped_and_partial_without_open_cell_is_open(
    al, sc, xs, tmp_path, capsys
):
    lanes = [
        lane("W1", "white-box", 1, "none", 0, cov="closed"),
        lane("W2", "white-box", 2, "none", 0, cov="partial-closed"),
        lane("W3", "white-box", 3, "none", 0, cov="mixed-cell"),
        lane("W4", "white-box", 4, "none", 0, cov=None),
    ]
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=4)
    init(al, capsys, run, briefs)
    allocs, _ = wave(al, capsys, run, briefs)
    assert sorted(a[2] for a in allocs) == ["W2", "W3", "W4"]
    st = state(xs, run)
    assert st.row("W1")["state"] == "closed" and st.row("W1")["waves"] == 0
    assert st.row("W2")["state"] == "testing" and st.row("W2")["open"] == 0
    assert st.row("W3")["state"] == "testing" and st.row("W3")["open"] == 1


def test_lane_reopened_by_coverage_leaves_closed_state(al, sc, xs, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path,
        sc,
        [lane("W1", "white-box", 1, "none", 0, cov="closed")],
        black_box=0,
        white_box=1,
    )
    init(al, capsys, run, briefs)
    assert state(xs, run).row("W1")["state"] == "closed"
    (run / "lanes" / "W1" / "COVERAGE.md").write_text(COVERAGE["open"])
    allocs, _ = wave(al, capsys, run, briefs)
    assert allocs == [["white-box", "rotation", "W1"]]
    assert state(xs, run).row("W1")["state"] == "testing"


def test_overrun_lane_is_not_allocated(al, sc, xs, tmp_path, capsys):
    lanes = [
        lane("W1", "white-box", 1, "high", 90),
        lane("W2", "white-box", 2, "none", 0),
    ]
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=2)
    init(al, capsys, run, briefs)
    st = state(xs, run)
    st.row("W1")["state"] = "overrun"
    (run / "STATE.tsv").write_text(xs.write_state(st))
    allocs, _ = wave(al, capsys, run, briefs)
    assert [a[2] for a in allocs] == ["W2"]
    st = state(xs, run)
    assert st.row("W1")["state"] == "overrun" and st.row("W1")["waves"] == 0


def test_agents_cap_shrinks_slots_and_reports_it(al, sc, xs, tmp_path, capsys):
    lanes = kind_lanes("A", "black-box-api", [("none", 0)] * 3) + kind_lanes(
        "W", "white-box", [("none", 0)] * 3
    )
    run, briefs = make_run(tmp_path, sc, lanes, black_box=3, white_box=3, agents=5)
    init(al, capsys, run, briefs)
    allocs, out = wave(al, capsys, run, briefs)
    assert len([a for a in allocs if a[0] == "black-box"]) == 3
    assert len([a for a in allocs if a[0] == "white-box"]) == 2
    assert "slots: white-box 2 requested 3 shrunk" in out
    assert "slots: black-box 3 requested 3\n" in out


def test_fewer_open_lanes_than_slots(al, sc, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "none", 0)], black_box=0, white_box=3
    )
    init(al, capsys, run, briefs)
    allocs, _ = wave(al, capsys, run, briefs)
    assert allocs == [["white-box", "rotation", "W1"]]


def test_general_sweep_rotates_by_risk(al, sc, tmp_path, capsys):
    lanes = kind_lanes("W", "white-box", [("none", 0)] * 3)
    lanes[0]["risk"], lanes[1]["risk"], lanes[2]["risk"] = 3, 1, 2
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=1, share="0")
    init(al, capsys, run, briefs)
    order = [wave(al, capsys, run, briefs)[0][0][2] for _ in range(4)]
    assert order == ["W2", "W3", "W1", "W2"]  # fewest waves, then risk


# commands and errors


def test_dry_run_does_not_write(al, sc, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)], black_box=0, white_box=1
    )
    init(al, capsys, run, briefs)
    before = (run / "STATE.tsv").read_text()
    allocs, out = wave(al, capsys, run, briefs, "--dry-run")
    assert allocs and (run / "STATE.tsv").read_text() == before


def test_wave_already_allocated_and_explicit_number(al, sc, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)], black_box=0, white_box=1
    )
    init(al, capsys, run, briefs)
    wave(al, capsys, run, briefs, "--wave", "4")
    rc, out, err = call(al, capsys, "wave", run, "--briefs", briefs, "--wave", "4")
    assert rc == 1 and out == ""
    assert err == "xt_allocate.py wave: wave 4 is already allocated (last wave is 4)\n"
    _, out = wave(al, capsys, run, briefs)
    assert "wave: 5" in out


def test_errors_use_script_cmd_prefix(al, sc, tmp_path, capsys):
    run, briefs = make_run(tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)])
    rc, out, err = call(al, capsys, "wave", run, "--briefs", briefs)
    assert (rc, out) == (1, "")
    assert err.startswith("xt_allocate.py wave: cannot read STATE.tsv")
    (run / "PIN.md").write_text("head: abc\nblack-box: many\n")
    init(al, capsys, run, briefs)
    rc, _, err = call(al, capsys, "wave", run, "--briefs", briefs)
    assert rc == 1
    assert err == "xt_allocate.py wave: PIN.md: black-box: not an integer: 'many'\n"


def test_bad_pin_share(al, sc, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)], share="lots"
    )
    init(al, capsys, run, briefs)
    rc, _, err = call(al, capsys, "wave", run, "--briefs", briefs)
    assert rc == 1 and err.startswith("xt_allocate.py wave: PIN.md: bad focus-share")


# lane state, expand and wave numbering

DEADLINE = "2026-01-01T10:00:00Z"


def lane_state(al, capsys, run, lane_id, new_state, *extra):
    return call(al, capsys, "lane-state", run, lane_id, new_state, *extra)


def test_wave_marks_allocated_lanes_testing_without_an_agent(
    al, sc, xs, tmp_path, capsys
):
    lanes = [
        lane("W1", "white-box", 1, "high", 9),
        lane("W2", "white-box", 2, "none", 0),
    ]
    run, briefs = make_run(tmp_path, sc, lanes, black_box=0, white_box=1)
    init(al, capsys, run, briefs)
    allocs, _ = wave(al, capsys, run, briefs)
    picked = allocs[0][2]
    row = state(xs, run).row(picked)
    assert (row["state"], row["agent"], row["deadline"]) == ("testing", "", "")
    other = state(xs, run).row("W1" if picked == "W2" else "W2")
    assert other["state"] == "idle"
    rc, out, err = call(al, capsys, "wave", run, "--briefs", briefs)
    assert rc == 1 and out == ""
    assert (
        err
        == f"xt_allocate.py wave: lane(s) still testing: {picked}; return them first\n"
    )


def test_lane_state_records_testing_and_returns_the_lane_to_idle(
    al, sc, xs, tmp_path, capsys
):
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)], black_box=0, white_box=1
    )
    init(al, capsys, run, briefs)
    wave(al, capsys, run, briefs)
    rc, out, err = lane_state(
        al, capsys, run, "W1", "testing", "--agent", "agent-7", "--deadline", DEADLINE
    )
    assert (rc, out) == (0, "lane: W1 testing\n"), err
    row = state(xs, run).row("W1")
    assert (row["state"], row["agent"], row["deadline"]) == (
        "testing",
        "agent-7",
        DEADLINE,
    )
    rc, out, err = lane_state(al, capsys, run, "W1", "idle")
    assert (rc, out) == (0, "lane: W1 idle\n"), err
    row = state(xs, run).row("W1")
    assert (row["state"], row["agent"], row["deadline"]) == ("idle", "", "")
    assert row["last_wave"] == 1 and row["waves"] == 1  # allocation survives the return


def test_lane_state_overrun_keeps_the_agent_until_the_lane_is_reset(
    al, sc, xs, tmp_path, capsys
):
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)], black_box=0, white_box=1
    )
    init(al, capsys, run, briefs)
    wave(al, capsys, run, briefs)
    lane_state(
        al, capsys, run, "W1", "testing", "--agent", "a1", "--deadline", DEADLINE
    )
    assert lane_state(al, capsys, run, "W1", "overrun")[0] == 0
    assert state(xs, run).row("W1")["agent"] == "a1"
    rc, _, err = lane_state(
        al, capsys, run, "W1", "testing", "--agent", "a2", "--deadline", DEADLINE
    )
    assert rc == 1 and err == (
        "xt_allocate.py lane-state: lane W1 is overrun; it cannot become testing\n"
    )
    assert lane_state(al, capsys, run, "W1", "idle")[0] == 0
    assert state(xs, run).row("W1")["agent"] == ""


def test_lane_state_errors(al, sc, xs, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)], black_box=0, white_box=1
    )
    init(al, capsys, run, briefs)
    rc, _, err = lane_state(al, capsys, run, "W9", "idle")
    assert (
        rc == 1
        and err == "xt_allocate.py lane-state: STATE.tsv has no row for lane W9\n"
    )
    rc, _, err = lane_state(al, capsys, run, "W1", "testing", "--agent", "a1")
    assert rc == 1 and "needs --agent and --deadline" in err
    rc, _, err = lane_state(
        al, capsys, run, "W1", "testing", "--agent", "a1", "--deadline", "soon"
    )
    assert rc == 1 and "bad UTC time" in err
    rc, _, err = lane_state(al, capsys, run, "W1", "idle", "--agent", "a1")
    assert rc == 1 and "takes no --agent or --deadline" in err
    assert state(xs, run).row("W1")["state"] == "idle"


def test_add_lane_has_tier_none_quota_zero_and_leaves_other_rows_alone(
    al, sc, xs, tmp_path, capsys
):
    lanes = [
        lane("W1", "white-box", 1, "high", 90),
        lane("W2", "white-box", 2, "med", 50),
        lane("W3", "white-box", 3, "none", 0, cov="open"),
    ]
    run, briefs = make_run(
        tmp_path, sc, lanes, black_box=0, white_box=2, lanes_pin="W1,W2"
    )
    init(al, capsys, run, briefs)
    before = state(xs, run)
    rc, _, err = call(al, capsys, "add-lane", run, "W9", "--briefs", briefs)
    assert rc == 1 and "W9: no lane brief" in err
    rc, out, err = call(al, capsys, "add-lane", run, "W3", "--briefs", briefs)
    assert (rc, out) == (0, "lane: W3 white-box none quota 0\n"), err
    after = state(xs, run)
    assert after.rows[:2] == before.rows
    new = after.row("W3")
    assert (new["tier"], new["quota_left"], new["score"], new["state"]) == (
        "none",
        0,
        0,
        "idle",
    )
    assert new["open"] == 1  # counts come from its COVERAGE.md
    assert "lanes: W1,W2,W3\n" in (run / "PIN.md").read_text()
    rc, _, err = call(al, capsys, "add-lane", run, "W3", "--briefs", briefs)
    assert rc == 1 and "already has a row" in err
    allocs, _ = wave(al, capsys, run, briefs)
    assert allocs == [["white-box", "focus", "W1"], ["white-box", "rotation", "W3"]]


def test_waves_are_numbered_across_the_whole_run(al, sc, xs, tmp_path, capsys):
    """Cycle 2's first wave is wave 3 when cycle 1 worked two: `--wave 1` is refused."""
    run, briefs = make_run(
        tmp_path, sc, [lane("W1", "white-box", 1, "high", 9)], black_box=0, white_box=1
    )
    init(al, capsys, run, briefs)
    wave(al, capsys, run, briefs)
    wave(al, capsys, run, briefs)
    rc, out, err = call(al, capsys, "wave", run, "--briefs", briefs, "--wave", "1")
    assert (rc, out) == (1, "")
    assert err == "xt_allocate.py wave: wave 1 is already allocated (last wave is 2)\n"
    _, out = wave(al, capsys, run, briefs, "--wave", "3")
    assert "wave: 3" in out
    assert state(xs, run).row("W1")["last_wave"] == 3


@pytest.mark.parametrize(
    "lanes_pin, want",
    [(None, "lanes: W1,W2,W3,W4\n"), ("-W2", "lanes: W1,W3,W4\n")],
)
def test_add_lane_keeps_the_default_set_when_lanes_is_empty_or_exclusions_only(
    al, sc, xs, tmp_path, capsys, lanes_pin, want
):
    lanes = [
        lane("W1", "white-box", 1, "high", 90),
        lane("W2", "white-box", 2, "med", 50),
        lane("W3", "white-box", 3, "low", 10),
        lane("W4", "optional", 4, "none", 0, cov="open"),
    ]
    run, briefs = make_run(
        tmp_path, sc, lanes, black_box=0, white_box=2, lanes_pin=lanes_pin
    )
    init(al, capsys, run, briefs)
    rc, _, err = call(al, capsys, "add-lane", run, "W4", "--briefs", briefs)
    assert rc == 0, err
    pin = (run / "PIN.md").read_text()
    assert want in pin and pin.count("lanes:") == 1
    assert state(xs, run).row("W4")["tier"] == "none"
    wave(al, capsys, run, briefs)  # the whole set is still allocatable


def test_wave_rejects_non_integer_agents(al, sc, tmp_path, capsys):
    run, briefs = make_run(
        tmp_path,
        sc,
        [lane("W1", "white-box", 1, "high", 9)],
        black_box=0,
        white_box=1,
        agents="two",
    )
    init(al, capsys, run, briefs)
    rc, out, err = call(al, capsys, "wave", run, "--briefs", briefs)
    assert (rc, out) == (1, "")
    assert err == "xt_allocate.py wave: PIN.md: bad agents 'two'\n"


def test_add_lane_replaces_capitalized_lanes_key(al, sc, xs, tmp_path, capsys):
    lanes = [
        lane("W1", "white-box", 1, "high", 90),
        lane("W2", "white-box", 2, "none", 0, cov="open"),
    ]
    run, briefs = make_run(
        tmp_path, sc, lanes, black_box=0, white_box=1, lanes_pin="W1"
    )
    init(al, capsys, run, briefs)
    pin_path = run / "PIN.md"
    pin_path.write_text(pin_path.read_text().replace("lanes: W1", "Lanes: W1"))
    rc, _, err = call(al, capsys, "add-lane", run, "W2", "--briefs", briefs)
    assert rc == 0, err
    pin_text = pin_path.read_text()
    assert "lanes: W1,W2\n" in pin_text and "Lanes:" not in pin_text
    assert xs.parse_pin(pin_text)["lanes"] == "W1,W2"
