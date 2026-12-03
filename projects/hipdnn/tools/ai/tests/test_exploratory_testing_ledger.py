# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's xt_ledger.py."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

_FX = Path(__file__).resolve().parent / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

DATE = "2026-01-02"


@pytest.fixture(scope="module")
def xl():
    return fx.load_xt("xt_ledger")


@pytest.fixture(scope="module")
def xs():
    return fx.load_xt("xt_state")


def git(repo, *args):
    return subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def commit(repo, name):
    (repo / name).write_text(name, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-m", name)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    """c1 -> c2 -> c3 on main, and `side`, a commit on c1 that does not contain c2."""
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    c1 = commit(r, "a")
    c2 = commit(r, "b")
    c3 = commit(r, "c")
    git(r, "checkout", "-q", "-b", "side", c1)
    side = commit(r, "d")
    return r, c1, c2, c3, side


def add_entry(
    xl, ledger, lane="A1", test="Issue_A1_01_x", arches=("gfx942",), head="a" * 12
):
    argv = [
        "add",
        str(ledger),
        "--title",
        "t",
        "--severity",
        "High",
        "--reachable",
        "yes",
        "--lane",
        lane,
        "--test",
        test,
        "--head",
        head,
    ]
    for a in arches:
        argv += ["--arch", a]
    assert xl.main(argv) == 0


def outcome_name(test):
    """`<lane>/<draft>` is the draft's single gtest case; `.`, `test_` and `build` names are kept."""
    lane, _, name = test.partition("/")
    keep = "." in name or name.startswith("test_") or name == "build"
    return test if keep else f"{lane}/{name}.Case"


def outcomes(tmp_path, rows, name="outcomes.tsv"):
    """rows: (test, arch, outcome[, variant])."""
    p = tmp_path / name
    lines = [
        "\t".join(
            [
                outcome_name(t),
                "head",
                arch,
                v[0] if v else "default",
                outcome,
                "1.0",
                "log",
            ]
        )
        for t, arch, outcome, *v in rows
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def update(xl, ledger, out, head, repo=None):
    argv = ["update", str(ledger), str(out), "--head", head]
    if repo:
        argv += ["--repo", str(repo)]
    return xl.main(argv)


def row(xs, ledger, i=0):
    return xs.parse_ledger(Path(ledger).read_text(encoding="utf-8"))[i]


H1, H2 = "1" * 40, "2" * 40


@pytest.mark.parametrize("outcome", ["SKIP", "ERROR"])
def test_skip_and_error_never_yield_fixed(xl, xs, tmp_path, outcome):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    assert (
        update(
            xl,
            ledger,
            outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", outcome)]),
            H1,
        )
        == 0
    )
    r = row(xs, ledger)
    assert r["status"] == "UNCONFIRMED"
    assert r["arches"] == f"gfx942:NOT-RUN {outcome.lower()}@{H1[:12]}"


def test_pass_and_skip_on_entry_open_on_both_is_unconfirmed(xl, xs, tmp_path, capsys):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger, arches=("gfx942", "gfx950"))
    capsys.readouterr()
    out = outcomes(
        tmp_path,
        [
            ("A1/Issue_A1_01_x", "gfx942", "PASS"),
            ("A1/Issue_A1_01_x", "gfx950", "SKIP"),
        ],
    )
    assert update(xl, ledger, out, H1) == 0
    r = row(xs, ledger)
    assert r["status"] == "UNCONFIRMED"
    assert xs.parse_arches(r["arches"])[0].state == "PASS"
    assert capsys.readouterr().out == "XT-001\tOPEN\tUNCONFIRMED\n"
    # The skipped arch passing in a later run at a later head closes the entry.
    out2 = outcomes(
        tmp_path,
        [
            ("A1/Issue_A1_01_x", "gfx942", "PASS"),
            ("A1/Issue_A1_01_x", "gfx950", "PASS"),
        ],
        "o2.tsv",
    )
    assert update(xl, ledger, out2, H2) == 0
    assert row(xs, ledger)["status"] == f"FIXED@{H2[:12]}"


def test_fail_keeps_entry_open_and_beats_pass_across_variants(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    out = outcomes(
        tmp_path,
        [
            ("A1/Issue_A1_01_x", "gfx942", "PASS", "default"),
            ("A1/Issue_A1_01_x", "gfx942", "FAIL", "asan"),
        ],
    )
    update(xl, ledger, out, H1)
    r = row(xs, ledger)
    assert r["status"] == "OPEN" and r["arches"] == f"gfx942:OPEN@{H1[:12]}"


def test_pass_on_an_arch_the_entry_never_failed_on_is_ignored(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    update(xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx950", "PASS")]), H1)
    r = row(xs, ledger)
    # The only failing arch was not run in the newest run, so the entry is unconfirmed.
    assert r["arches"] == "gfx942:OPEN@" + "a" * 12 and r["status"] == "UNCONFIRMED"


def test_outcomes_join_on_lane_and_name(xl, xs, tmp_path, capsys):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger, lane="A1", test="Issue_A1_01_x")
    add_entry(xl, ledger, lane="A2", test="Issue_A1_01_x")
    capsys.readouterr()
    update(xl, ledger, outcomes(tmp_path, [("A2/Issue_A1_01_x", "gfx942", "PASS")]), H1)
    assert [r["status"] for r in xs.parse_ledger(ledger.read_text())] == [
        "OPEN",
        f"FIXED@{H1[:12]}",
    ]
    assert capsys.readouterr().out == f"XT-002\tOPEN\tFIXED@{H1[:12]}\n"


def test_fixed_reopens_on_fail_only_at_a_descendant_head(xl, xs, tmp_path, repo):
    r, c1, c2, c3, side = repo
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    update(
        xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "PASS")]), c2, r
    )
    assert row(xs, ledger)["status"] == f"FIXED@{c2[:12]}"
    # A head without the fix (c1 is an ancestor, `side` a sibling): outcome recorded, summary kept.
    for head in (c1, side):
        update(
            xl,
            ledger,
            outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "FAIL")], "o.tsv"),
            head,
            r,
        )
        got = row(xs, ledger)
        assert got["status"] == f"FIXED@{c2[:12]}"
        assert got["arches"] == f"gfx942:OPEN@{head[:12]}"
    # A descendant of the fixing head reopens it.
    update(
        xl,
        ledger,
        outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "FAIL")], "o.tsv"),
        c3,
        r,
    )
    assert row(xs, ledger)["status"] == "OPEN"


def test_fixed_entry_is_not_downgraded_by_a_skip(xl, xs, tmp_path, repo):
    r, c1, c2, c3, _ = repo
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    update(
        xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "PASS")]), c2, r
    )
    update(
        xl,
        ledger,
        outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "SKIP")], "o.tsv"),
        c3,
        r,
    )
    assert row(xs, ledger)["status"] == f"FIXED@{c2[:12]}"


def test_unknown_ancestor_commit_is_an_error(xl, tmp_path, repo, capsys):
    r, c1, c2, c3, side = repo
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    update(
        xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "PASS")]), c2, r
    )
    capsys.readouterr()
    rc = update(
        xl,
        ledger,
        outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "FAIL")], "o.tsv"),
        c3,
        tmp_path,
    )
    assert rc == 1
    assert capsys.readouterr().err.startswith("xt_ledger.py update: ")


def test_known_blackbox_lacks_introduced_and_window(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    rows = xs.parse_ledger(ledger.read_text())
    rows[0]["introduced"], rows[0]["window"] = "deadbeef (#12)", "inside"
    ledger.write_text(xs.write_ledger(rows), encoding="utf-8")
    out = tmp_path / "run" / "known-blackbox.md"
    assert xl.main(["known-blackbox", str(ledger), str(out)]) == 0
    text = out.read_text()
    header = [c.strip() for c in text.splitlines()[0].strip("|").split("|")]
    assert header == [c for c in xs.LEDGER_COLS if c not in ("introduced", "window")]
    assert "introduced" not in text and "window" not in text
    assert "deadbeef" not in text and "inside" not in text
    assert "Issue_A1_01_x" in text


def test_ids_continue_across_runs(xl, tmp_path, capsys):
    ledger = tmp_path / "LEDGER.md"
    assert xl.main(["next-id", str(ledger)]) == 0
    add_entry(xl, ledger)
    add_entry(xl, ledger, test="Issue_A1_02_y")
    capsys.readouterr()
    assert xl.main(["next-id", str(ledger)]) == 0
    assert capsys.readouterr().out == "XT-003\n"
    # A later run starts from the same global ledger; issue files also reserve ids.
    (tmp_path / "issues").mkdir()
    (tmp_path / "issues" / "XT-007.md").write_text("x")
    assert xl.main(["next-id", str(ledger)]) == 0
    assert capsys.readouterr().out == "XT-008\n"


def test_add_without_failing_arch_is_pending_device(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger, arches=())
    r = row(xs, ledger)
    assert (r["status"], r["arches"]) == ("PENDING-DEVICE", "")


def test_run_ids_at_the_same_head_and_day_differ(xl, tmp_path, capsys, monkeypatch):
    head = "0123456789abcdef0123"
    ids = []
    for _ in range(3):
        assert (
            xl.main(["run-id", str(tmp_path), "--head", head, "--date", "20260101"])
            == 0
        )
        rid = capsys.readouterr().out.strip()
        ids.append(rid)
        (tmp_path / "runs" / rid).mkdir(parents=True)
    assert ids == [
        "20260101-0123456789ab-1",
        "20260101-0123456789ab-2",
        "20260101-0123456789ab-3",
    ]
    assert (
        xl.main(["run-id", str(tmp_path), "--head", head, "--date", "2026-01-02"]) == 0
    )
    assert capsys.readouterr().out.strip() == "20260102-0123456789ab-1"
    monkeypatch.setenv("XT_TODAY", "20260101")
    assert xl.main(["run-id", str(tmp_path), "--head", head]) == 0
    assert capsys.readouterr().out.strip() == "20260101-0123456789ab-4"


def test_runs_append_writes_header_once(xl, xs, tmp_path):
    runs = tmp_path / "RUNS.tsv"
    for n in ("1", "2"):
        assert (
            xl.main(
                [
                    "runs-append",
                    str(runs),
                    "--run",
                    f"r{n}",
                    "--head",
                    "abc",
                    "--date",
                    "20260101",
                    "--cycles",
                    n,
                    "--lanes-worked",
                    "A1,C8b",
                    "--findings",
                    "0",
                ]
            )
            == 0
        )
    rows = xs.parse_tsv(runs.read_text(), xs.RUNS_COLS)
    assert [r["run"] for r in rows] == ["r1", "r2"]
    assert rows[0]["since"] == "" and rows[0]["date"] == "2026-01-01"
    assert runs.read_text().count("run\thead") == 1


@pytest.mark.parametrize(
    "argv, cmd",
    [
        (["update", "{l}", "{missing}", "--head", "abc1234"], "update"),
        (["run-id", "{d}", "--head", "zz", "--date", "20260101"], "run-id"),
        (["run-id", "{d}", "--head", "abc1234", "--date", "tomorrow"], "run-id"),
    ],
)
def test_errors_use_the_script_cmd_msg_format(xl, tmp_path, capsys, argv, cmd):
    sub = {
        "{l}": str(tmp_path / "L.md"),
        "{missing}": str(tmp_path / "none.tsv"),
        "{d}": str(tmp_path),
    }
    assert xl.main([sub.get(x, x) for x in argv]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"xt_ledger.py {cmd}: ") and err.count("\n") == 1


def test_gtest_suite_cases_combine_fail_over_pass(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger, arches=("gfx942",))
    out = outcomes(
        tmp_path,
        [
            ("A1/Issue_A1_01_x.Engine_a", "gfx942", "PASS"),
            ("A1/Issue_A1_01_x.Engine_b", "gfx942", "FAIL"),
        ],
    )
    update(xl, ledger, out, H1)
    r = row(xs, ledger)
    assert r["status"] == "OPEN" and r["arches"] == f"gfx942:OPEN@{H1[:12]}"


def test_pytest_parameter_ids_combine(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    out = outcomes(
        tmp_path,
        [
            ("A1/test_Issue_A1_01_x[a]", "gfx942", "PASS"),
            ("A1/test_Issue_A1_01_x[b]", "gfx942", "FAIL"),
        ],
    )
    update(xl, ledger, out, H1)
    assert row(xs, ledger)["status"] == "OPEN"
    out = outcomes(
        tmp_path,
        [
            ("A1/test_Issue_A1_01_x[a]", "gfx942", "PASS"),
            ("A1/test_Issue_A1_01_x[b]", "gfx942", "SKIP"),
        ],
        "o2.tsv",
    )
    update(xl, ledger, out, H2)
    assert row(xs, ledger)["arches"] == f"gfx942:PASS@{H2[:12]}"


@pytest.mark.parametrize(
    "name",
    [
        "Issue_A1_01_x2.Case",
        "Issue_A1_01_xy.a",
        "xIssue_A1_01_x.a",
        "test_Issue_A1_01_xy",
        "test_Issue_A1_01_xy[a]",
        "test_Issue_A1_01_x_more",
    ],
)
def test_names_sharing_only_a_prefix_do_not_match(xl, xs, tmp_path, name):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    out = outcomes(tmp_path, [(f"A1/{name}", "gfx942", "PASS")])
    assert update(xl, ledger, out, H1) == 0
    r = row(xs, ledger)
    assert r["status"] == "OPEN" and r["arches"] == "gfx942:OPEN@" + "a" * 12


def test_suite_named_outcomes_move_entry_to_fixed_then_open(xl, xs, tmp_path, repo):
    r, _, c2, c3, _ = repo
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    fixed = outcomes(tmp_path, [("A1/Issue_A1_01_x.Engine_a", "gfx942", "PASS")])
    update(xl, ledger, fixed, c2, r)
    assert row(xs, ledger)["status"] == f"FIXED@{c2[:12]}"
    failing = outcomes(
        tmp_path, [("A1/Issue_A1_01_x.Engine_a", "gfx942", "FAIL")], "o2.tsv"
    )
    update(xl, ledger, failing, c3, r)
    assert row(xs, ledger)["status"] == "OPEN"


# two runners, one head: the summary does not depend on the order of the updates
def test_summary_stays_open_when_the_other_runner_passes_in_either_order(
    xl, xs, tmp_path
):
    fail_942 = outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "FAIL")], "r942.tsv")
    pass_950 = outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx950", "PASS")], "r950.tsv")
    results = []
    for n, order in enumerate(((fail_942, pass_950), (pass_950, fail_942))):
        ledger = tmp_path / f"LEDGER{n}.md"
        add_entry(xl, ledger, arches=("gfx942", "gfx950"))
        for out in order:
            assert update(xl, ledger, out, H1) == 0
        results.append((row(xs, ledger)["status"], row(xs, ledger)["arches"]))
    h = H1[:12]
    assert results == [("OPEN", f"gfx942:OPEN@{h},gfx950:PASS@{h}")] * 2


def test_a_pass_on_another_arch_keeps_an_arch_open_at_this_head(xl, xs, tmp_path):
    """The entry lists only the failing arch; a later runner's PASS elsewhere changes nothing."""
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger, arches=("gfx942",))
    update(xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "FAIL")]), H1)
    other = outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx950", "PASS")], "o2.tsv")
    assert update(xl, ledger, other, H1) == 0
    r = row(xs, ledger)
    assert (r["status"], r["arches"]) == ("OPEN", f"gfx942:OPEN@{H1[:12]}")


# ERROR rows that are not test cases join the draft's entry
@pytest.mark.parametrize(
    "name",
    ["Issue_A1_01_x.listing", "test_Issue_A1_01_x.collect", "build"],
)
def test_listing_collect_and_build_errors_make_the_arch_not_run(xl, xs, tmp_path, name):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    out = outcomes(tmp_path, [(f"A1/{name}", "gfx942", "ERROR")])
    assert update(xl, ledger, out, H1) == 0
    r = row(xs, ledger)
    assert r["status"] == "UNCONFIRMED"
    assert r["arches"] == f"gfx942:NOT-RUN error@{H1[:12]}"


@pytest.mark.parametrize("first", ["FAIL", "PASS"])
def test_a_lane_error_keeps_an_outcome_recorded_at_the_same_head(
    xl, xs, tmp_path, first
):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    update(xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", first)]), H1)
    before = row(xs, ledger)
    for name in ("build", "Issue_A1_01_x.listing", "test_Issue_A1_01_x.collect"):
        out = outcomes(tmp_path, [(f"A1/{name}", "gfx942", "ERROR")], "o2.tsv")
        assert update(xl, ledger, out, H1) == 0
        assert row(xs, ledger) == before
    assert before["arches"].startswith(
        f"gfx942:{'OPEN' if first == 'FAIL' else 'PASS'}"
    )


def test_a_lane_error_at_a_new_head_still_gives_not_run(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    update(xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "FAIL")]), H1)
    out = outcomes(tmp_path, [("A1/build", "gfx942", "ERROR")], "o2.tsv")
    update(xl, ledger, out, H2)
    assert row(xs, ledger)["arches"] == f"gfx942:NOT-RUN error@{H2[:12]}"


def test_a_build_error_reaches_every_draft_of_its_lane_only(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger, lane="A1", test="Issue_A1_01_x")
    add_entry(xl, ledger, lane="A1", test="Issue_A1_02_y")
    add_entry(xl, ledger, lane="A2", test="Issue_A2_01_z")
    out = outcomes(tmp_path, [("A1/build", "gfx942", "ERROR")])
    assert update(xl, ledger, out, H1) == 0
    rows = xs.parse_ledger(ledger.read_text())
    assert [r["status"] for r in rows] == ["UNCONFIRMED", "UNCONFIRMED", "OPEN"]


def test_a_build_error_on_a_fixed_entry_records_the_arch_and_keeps_fixed(
    xl, xs, tmp_path, repo
):
    r, _, c2, c3, _ = repo
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    update(
        xl, ledger, outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "PASS")]), c2, r
    )
    out = outcomes(tmp_path, [("A1/build", "gfx942", "ERROR")], "o2.tsv")
    assert update(xl, ledger, out, c3, r) == 0
    got = row(xs, ledger)
    assert got["status"] == f"FIXED@{c2[:12]}"
    assert got["arches"] == f"gfx942:NOT-RUN error@{c3[:12]}"


def test_a_build_error_beats_a_pass_of_the_same_arch_but_not_a_fail(xl, xs, tmp_path):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger)
    out = outcomes(
        tmp_path,
        [("A1/build", "gfx942", "ERROR"), ("A1/Issue_A1_01_x", "gfx942", "PASS")],
    )
    update(xl, ledger, out, H1)
    assert row(xs, ledger)["arches"] == f"gfx942:NOT-RUN error@{H1[:12]}"
    out = outcomes(
        tmp_path,
        [("A1/build", "gfx942", "ERROR"), ("A1/Issue_A1_01_x", "gfx942", "FAIL")],
        "o2.tsv",
    )
    update(xl, ledger, out, H2)
    assert row(xs, ledger)["status"] == "OPEN"


def test_update_takes_several_outcome_files_and_never_writes_a_transient_status(
    xl, xs, tmp_path, capsys
):
    ledger = tmp_path / "LEDGER.md"
    add_entry(xl, ledger, arches=("gfx942", "gfx950"))
    capsys.readouterr()
    p942 = outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx942", "PASS")], "p942.tsv")
    p950 = outcomes(tmp_path, [("A1/Issue_A1_01_x", "gfx950", "PASS")], "p950.tsv")
    assert xl.main(["update", str(ledger), str(p942), str(p950), "--head", H1]) == 0
    h = H1[:12]
    assert capsys.readouterr().out == f"XT-001\tOPEN\tFIXED@{h}\n"
    assert row(xs, ledger)["arches"] == f"gfx942:PASS@{h},gfx950:PASS@{h}"
    # one file keeps working
    other = tmp_path / "LEDGER2.md"
    add_entry(xl, other, arches=("gfx942", "gfx950"))
    assert update(xl, other, p942, H1) == 0
    assert row(xs, other)["status"] == "UNCONFIRMED"
