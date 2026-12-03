# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's xt_gate.py."""

import importlib.util
import stat
import sys
from pathlib import Path

import pytest

_FX = Path(__file__).resolve().parent / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

NOW = "2026-01-01T10:00:00Z"
LIST_RUNNER = f"""#!{sys.executable}
import sys
from pathlib import Path
if sys.argv[1:3] == ["--arch", "gfx942"] and sys.argv[3] == "list":
    print(Path(__file__).with_name("listing").read_text(), end="")
else:
    sys.exit(2)
"""


@pytest.fixture(scope="module")
def xg():
    return fx.load_xt("xt_gate")


@pytest.fixture(scope="module")
def xs():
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


def full_rows(a="gfx942=open", b="gfx942=open"):
    return [
        ("item one", "A1.1", a, "gfx942=open", "gfx942=open"),
        ("item two", "A1.2", b, "gfx942=open", "gfx942=open"),
    ]


@pytest.fixture
def env(tmp_path):
    """A run directory in `cycle 1 gating wave 1`, a lanes dir with brief A1 (sections A1.1, A1.2)."""
    run = fx.make_run_dir(tmp_path, "cycle 1 gating wave 1")
    lanes = tmp_path / "catalog"
    fx.write_lane_brief(lanes / "A1.md", "A1", sections=2)
    (run / "lanes" / "A1" / "drafts").mkdir(parents=True)
    return run, lanes


def write_cov(run, rows, enumeration="complete"):
    (run / "lanes" / "A1" / "COVERAGE.md").write_text(
        cov_text(rows, enumeration), encoding="utf-8"
    )


def gate(xg, *argv):
    return xg.main([str(a) for a in argv])


def draft(run, name, test=True, notes=True):
    d = run / "lanes" / "A1" / "drafts"
    (d / f"{name}.md").write_text("# draft\n")
    if test:
        (d / f"{name}.cpp").write_text("// test\n")
    if notes:
        (run / "lanes" / "A1" / "NOTES.md").write_text(
            "- 2026-01-01T00:00:00Z item: ok\n"
        )


# checklist completeness
def test_complete_enumeration_must_name_every_checklist_section(xg, env, capsys):
    run, lanes = env
    write_cov(run, full_rows()[:1])
    assert gate(xg, "coverage", run, "A1", "--lanes-dir", lanes) == 1
    err = capsys.readouterr().err
    assert (
        err
        == "xt_gate.py coverage: A1 COVERAGE.md is `enumeration: complete` but names no row for: A1.2\n"
    )
    write_cov(run, full_rows()[:1], "partial")
    assert gate(xg, "coverage", run, "A1", "--lanes-dir", lanes) == 0
    assert "missing: 1" in capsys.readouterr().out
    write_cov(run, full_rows())
    assert gate(xg, "coverage", run, "A1", "--lanes-dir", lanes) == 0
    assert capsys.readouterr().out == "enumeration: complete sections: 2 missing: 0\n"


def test_na_row_counts_as_naming_its_section(xg, env):
    run, lanes = env
    write_cov(
        run,
        [
            full_rows()[0],
            (
                "n/a item",
                "A1.2",
                "gfx942=N/A:not applicable",
                "gfx942=N/A:x",
                "gfx942=N/A:x",
            ),
        ],
    )
    assert gate(xg, "coverage", run, "A1", "--lanes-dir", lanes) == 0


def test_fuzzer_lane_sections_come_from_hazard_dir(xg, tmp_path, capsys):
    hz = fx.write_hazard_dir(tmp_path / "hazard")
    lanes = tmp_path / "catalog"
    fx.write_lane_brief(
        lanes / "F1.md",
        "F1",
        kind="white-box-fuzz",
        source="hazard-knowledge",
        provider="miopen-provider",
    )
    run = fx.make_run_dir(tmp_path, "cycle 1 gating wave 1")
    (run / "lanes" / "F1").mkdir(parents=True)
    (run / "lanes" / "F1" / "COVERAGE.md").write_text(
        cov_text(
            [
                (
                    "x",
                    "F1.widget-dtype.alpha-engine",
                    "gfx942=open",
                    "gfx942=open",
                    "gfx942=open",
                )
            ]
        ),
        encoding="utf-8",
    )
    assert (
        gate(xg, "coverage", run, "F1", "--lanes-dir", lanes, "--hazard-dir", hz) == 1
    )
    assert "F1.widget-dims.beta-engine-x2" in capsys.readouterr().err


# checkpoint
def test_checkpoint_ok_and_each_failure(xg, xs, env, capsys):
    run, lanes = env
    base = ["checkpoint", run, "A1", "--lanes-dir", lanes]
    write_cov(run, full_rows(a="gfx942=issue:Issue_A1_01_x"))
    assert gate(xg, *base) == 1  # no NOTES.md, draft and test missing
    err = capsys.readouterr().err
    assert err.startswith("xt_gate.py checkpoint: ") and "no NOTES.md" in err
    assert "issue:Issue_A1_01_x: draft file Issue_A1_01_x.md is missing" in err
    draft(run, "Issue_A1_01_x", test=False)
    assert gate(xg, *base) == 1
    assert (
        "test Issue_A1_01_x.cpp or test_Issue_A1_01_x.py is missing"
        in capsys.readouterr().err
    )
    draft(run, "Issue_A1_01_x")
    assert gate(xg, *base) == 0
    assert capsys.readouterr().out == "ok\n"
    # A pending cell needs its job under c<N>/jobs/.
    write_cov(run, full_rows(a="gfx942=pending:job-9"))
    assert gate(xg, *base) == 1
    assert "pending:job-9 has no job" in capsys.readouterr().err
    (run / "c1" / "jobs" / "job-9").mkdir(parents=True)
    assert gate(xg, *base) == 0


def test_checkpoint_reports_incomplete_enumeration(xg, env, capsys):
    run, lanes = env
    write_cov(run, full_rows()[:1])
    draft(run, "Issue_A1_01_x")
    assert gate(xg, "checkpoint", run, "A1", "--lanes-dir", lanes) == 1
    assert "names no row for: A1.2" in capsys.readouterr().err


# draft readiness
def test_draft_is_ready_only_with_issue_cell_draft_and_test(xg, env, capsys):
    run, lanes = env
    write_cov(
        run,
        full_rows(
            a="gfx942=issue:Issue_A1_01_ready", b="gfx942=issue:Issue_A1_02_notest"
        ),
    )
    draft(run, "Issue_A1_01_ready")
    draft(run, "Issue_A1_02_notest", test=False)
    draft(run, "Issue_A1_03_unmarked")
    (run / "lanes" / "A1" / "drafts" / "Issue_A1_04_nofile").write_text(
        ""
    )  # a test without any cell or draft
    assert gate(xg, "drafts", run, "A1") == 0
    got = [ln.split("\t") for ln in capsys.readouterr().out.splitlines()]
    assert got == [
        ["Issue_A1_01_ready", "ready", "-"],
        [
            "Issue_A1_02_notest",
            "not-ready",
            "test Issue_A1_02_notest.cpp or test_Issue_A1_02_notest.py is missing",
        ],
        [
            "Issue_A1_03_unmarked",
            "not-ready",
            "no coverage cell says issue:Issue_A1_03_unmarked",
        ],
    ]


# draft disposition
def test_dispose_pass_opens_the_arch_and_adds_a_candidate(xg, xs, env):
    run, _ = env
    write_cov(
        run,
        [
            (
                "item one",
                "A1.1",
                "gfx942=issue:D1;gfx950=issue:D1",
                "gfx942=open",
                "gfx942=open",
            )
        ],
        "partial",
    )
    args = [
        "dispose",
        run,
        "A1",
        "D1",
        "--outcome",
        "pass",
        "--arch",
        "gfx942",
        "--entry-point",
        "Graph::build",
        "--observation",
        "builds and runs clean",
    ]
    assert gate(xg, *args) == 0
    cov = xs.parse_coverage((run / "lanes" / "A1" / "COVERAGE.md").read_text())
    assert cov.rows[0].expected == {"gfx942": "open", "gfx950": "issue:D1"}
    rows = xs.parse_table((run / "CANDIDATES.md").read_text(), xs.CANDIDATE_COLS)
    assert rows == [
        {
            "lane": "A1",
            "entry_point": "Graph::build",
            "observation": "builds and runs clean",
            "arch": "gfx942",
        }
    ]
    assert (
        gate(
            xg,
            "dispose",
            run,
            "A1",
            "D1",
            "--outcome",
            "pass",
            "--arch",
            "gfx950",
            "--entry-point",
            "Graph::build",
            "--observation",
            "also clean",
        )
        == 0
    )
    assert (
        len(xs.parse_table((run / "CANDIDATES.md").read_text(), xs.CANDIDATE_COLS)) == 2
    )


def test_dispose_keeps_draft_files_until_last_issue_cell_is_resolved(xg, env):
    run, lanes = env
    (run / "lanes" / "A1" / "NOTES.md").write_text("- probe\n")
    write_cov(
        run, full_rows(a="gfx942=issue:Issue_A1_01_d1;gfx950=issue:Issue_A1_01_d1")
    )
    draft(run, "Issue_A1_01_d1")
    drafts_dir = run / "lanes" / "A1" / "drafts"
    disposed_dir = run / "lanes" / "A1" / "disposed"
    assert (
        gate(
            xg,
            "dispose",
            run,
            "A1",
            "Issue_A1_01_d1",
            "--outcome",
            "pass",
            "--arch",
            "gfx942",
            "--entry-point",
            "Graph::build",
            "--observation",
            "clean on gfx942",
        )
        == 0
    )
    assert (drafts_dir / "Issue_A1_01_d1.md").exists()
    assert (drafts_dir / "Issue_A1_01_d1.cpp").exists()
    assert not disposed_dir.exists()
    assert gate(xg, "checkpoint", run, "A1", "--lanes-dir", lanes) == 0
    assert (
        gate(
            xg,
            "dispose",
            run,
            "A1",
            "Issue_A1_01_d1",
            "--outcome",
            "pass",
            "--arch",
            "gfx950",
            "--entry-point",
            "Graph::build",
            "--observation",
            "clean on gfx950",
        )
        == 0
    )
    assert not (drafts_dir / "Issue_A1_01_d1.md").exists()
    assert not (drafts_dir / "Issue_A1_01_d1.cpp").exists()
    assert (disposed_dir / "Issue_A1_01_d1.md").exists()
    assert (disposed_dir / "Issue_A1_01_d1.cpp").exists()


def test_dispose_duplicate_marks_known_and_bad_assertion_notes(xg, xs, env):
    run, _ = env
    write_cov(
        run,
        [
            ("a", "A1.1", "gfx942=issue:D1", "gfx942=open", "gfx942=open"),
            ("b", "A1.2", "gfx942=issue:D2", "gfx942=open", "gfx942=open"),
        ],
    )
    assert (
        gate(
            xg, "dispose", run, "A1", "D1", "--outcome", "duplicate", "--ref", "XT-004"
        )
        == 0
    )
    assert (
        gate(
            xg,
            "dispose",
            run,
            "A1",
            "D2",
            "--outcome",
            "bad-assertion",
            "--note",
            "asserts the wrong rounding",
            "--now",
            NOW,
        )
        == 0
    )
    cov = xs.parse_coverage((run / "lanes" / "A1" / "COVERAGE.md").read_text())
    assert cov.rows[0].expected == {"gfx942": "known:XT-004"}
    assert cov.rows[1].expected == {"gfx942": "open"}
    assert (
        run / "lanes" / "A1" / "NOTES.md"
    ).read_text() == f"- {NOW} D2: bad assertion: asserts the wrong rounding\n"
    assert not (run / "CANDIDATES.md").exists()


@pytest.mark.parametrize(
    "args, msg",
    [
        (
            ["--outcome", "pass", "--arch", "gfx942"],
            "`pass` needs --arch, --entry-point and --observation",
        ),
        (["--outcome", "duplicate"], "`duplicate` needs --ref"),
        (["--outcome", "bad-assertion"], "`bad-assertion` needs --note"),
        (
            ["--outcome", "duplicate", "--ref", "r", "--arch", "gfx950"],
            "no `issue:D9` cell in A1 COVERAGE.md on gfx950",
        ),
    ],
)
def test_dispose_argument_errors(xg, env, capsys, args, msg):
    run, _ = env
    write_cov(run, [("a", "A1.1", "gfx942=issue:D9", "gfx942=open", "gfx942=open")])
    assert gate(xg, "dispose", run, "A1", "D9", *args) == 1
    assert capsys.readouterr().err == f"xt_gate.py dispose: {msg}\n"


# gate/progress.tsv
def test_progress_upserts_rows_by_draft_runner_variant(xg, xs, env):
    run, _ = env
    for state, job in (("queued", None), ("running", "j1"), ("done", None)):
        argv = ["progress", run, "D1", "alpha", "default", state, "--now", NOW]
        assert gate(xg, *argv, *(["--job", job] if job else [])) == 0
    assert gate(xg, "progress", run, "D1", "alpha", "asan", "queued", "--now", NOW) == 0
    rows = xs.parse_progress((run / "c1" / "gate" / "progress.tsv").read_text())
    assert [(r["variant"], r["state"], r["job"], r["updated"]) for r in rows] == [
        ("default", "done", "j1", NOW),
        ("asan", "queued", "", NOW),
    ]


def test_progress_rejects_an_unknown_state(xg, env, capsys):
    run, _ = env
    assert gate(xg, "progress", run, "D1", "alpha", "default", "finished") == 1
    assert capsys.readouterr().err.startswith(
        "xt_gate.py progress: state 'finished' is not one of queued"
    )


# list vs jobs/ reconciliation
@pytest.fixture
def listing(tmp_path):
    d = tmp_path / "lister"
    d.mkdir()
    exe = d / "runner"
    exe.write_text(LIST_RUNNER, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def reconcile_run(tmp_path, listing, recorded=("j1",), progress=()):
    run = fx.make_run_dir(
        tmp_path,
        "cycle 1 gating wave 1",
        runners=(f"alpha {listing} --arch gfx942",),
        progress=progress,
    )
    for job in recorded:
        (run / "c1" / "jobs" / job).mkdir(parents=True)
        (run / "c1" / "jobs" / job / "JOB").write_text("runner: alpha\nstate: done\n")
    return run


def test_reconcile_reports_a_job_submitted_outside_the_wrapper(
    xg, tmp_path, listing, capsys
):
    run = reconcile_run(tmp_path, listing)
    (listing.parent / "listing").write_text("j1\nj9\n")
    assert gate(xg, "reconcile", run, "alpha") == 1
    cap = capsys.readouterr()
    assert cap.out == "unlisted: j9\n"
    assert (
        cap.err
        == "xt_gate.py reconcile: 1 job(s) listed by alpha were not submitted through xt_runner.py\n"
    )


def test_reconcile_marks_done_rows_reconciled_when_clean(
    xg, xs, tmp_path, listing, capsys
):
    run = reconcile_run(tmp_path, listing, progress=(("D1", "done"), ("D2", "running")))
    (listing.parent / "listing").write_text("")
    assert gate(xg, "reconcile", run, "alpha", "--now", NOW) == 0
    assert capsys.readouterr().out == "unreported: j1\nok\n"
    rows = xs.parse_progress((run / "c1" / "gate" / "progress.tsv").read_text())
    assert [(r["draft"], r["state"]) for r in rows] == [
        ("D1", "reconciled"),
        ("D2", "running"),
    ]
    assert rows[0]["updated"] == NOW


def test_reconcile_leaves_progress_alone_when_a_foreign_job_exists(
    xg, xs, tmp_path, listing
):
    run = reconcile_run(tmp_path, listing, progress=(("D1", "done"),))
    (listing.parent / "listing").write_text("j1 extra-column\nj2\n")
    assert gate(xg, "reconcile", run, "alpha") == 1
    assert (
        xs.parse_progress((run / "c1" / "gate" / "progress.tsv").read_text())[0][
            "state"
        ]
        == "done"
    )


def test_errors_use_the_script_cmd_msg_format(xg, tmp_path, capsys):
    run = fx.make_run_dir(tmp_path, "cycle 1 gating wave 1")
    assert gate(xg, "drafts", run, "A1") == 1
    err = capsys.readouterr().err
    assert err.startswith("xt_gate.py drafts: ") and err.count("\n") == 1


def test_only_real_test_files_are_the_draft_test(xg, env):
    """`<draft>.cpp` (gtest suite) and `test_<draft>.py` (pytest function) only."""
    run, _ = env
    d = run / "lanes" / "A1" / "drafts"
    assert xg.draft_test(d, "Issue_A1_01_x") is None
    (d / "helper.py").write_text("")
    (d / "test_Issue_A1_01_xy.py").write_text("")
    for stray in ("Issue_A1_01_x.py", "Issue_A1_01_x.txt", "Issue_A1_01_x", "x.cpp"):
        (d / stray).write_text("")
    assert xg.draft_test(d, "Issue_A1_01_x") is None
    (d / "test_Issue_A1_01_x.py").write_text("")
    assert xg.draft_test(d, "Issue_A1_01_x").name == "test_Issue_A1_01_x.py"
    (d / "Issue_A1_01_x.cpp").write_text("")
    assert xg.draft_test(d, "Issue_A1_01_x").name == "Issue_A1_01_x.cpp"


def test_a_stray_file_does_not_make_a_draft_ready(xg, env, capsys):
    run, _ = env
    write_cov(run, full_rows(a="gfx942=issue:Issue_A1_01_x"))
    draft(run, "Issue_A1_01_x", test=False)
    (run / "lanes" / "A1" / "drafts" / "Issue_A1_01_x.py").write_text("")
    assert gate(xg, "drafts", run, "A1") == 0
    assert capsys.readouterr().out.split("\t")[1] == "not-ready"


def test_checkpoint_finds_a_pending_job_of_an_earlier_cycle(xg, env, capsys):
    run, lanes = env
    draft(run, "Issue_A1_01_x")  # NOTES.md
    write_cov(run, full_rows(a="gfx942=pending:job-9"))
    (run / "c1" / "jobs" / "job-9").mkdir(parents=True)
    (run / "STATUS").write_text("cycle 2 gating wave 3\n")
    assert gate(xg, "checkpoint", run, "A1", "--lanes-dir", lanes) == 0
    assert capsys.readouterr().out == "ok\n"
    write_cov(run, full_rows(a="gfx942=pending:job-8"))
    assert gate(xg, "checkpoint", run, "A1", "--lanes-dir", lanes) == 1
    assert "pending:job-8 has no job" in capsys.readouterr().err


def write_job(run, job, cycle=1, share="tester", state="running", lanes="A1"):
    d = run / f"c{cycle}" / "jobs" / job
    d.mkdir(parents=True, exist_ok=True)
    text = f"runner: alpha\nshare: {share}\nstate: {state}\n"
    if lanes:
        text += f"lanes: {lanes}\n"
    (d / "JOB").write_text(text, encoding="utf-8")


def test_checkpoint_reports_a_tester_job_no_pending_cell_names(xg, env, capsys):
    run, lanes = env
    draft(run, "Issue_A1_01_x")  # NOTES.md
    write_cov(run, full_rows())
    write_job(run, "job-7")
    assert gate(xg, "checkpoint", run, "A1", "--lanes-dir", lanes) == 1
    cap = capsys.readouterr()
    assert cap.out == "unmarked: job-7\n"
    assert "1 tester job(s) of A1 are named by no `pending:` cell" in cap.err


@pytest.mark.parametrize(
    "kw, cell",
    [
        ({}, "gfx942=pending:job-7"),  # the lane's checkpoint accounts for it
        ({"state": "fetched"}, "gfx942=open"),  # already collected
        ({"share": "orchestrator"}, "gfx942=open"),  # the gate's own job
        ({"lanes": "B2"}, "gfx942=open"),  # another lane's job
    ],
)
def test_checkpoint_passes_over_an_accounted_for_job(xg, env, capsys, kw, cell):
    run, lanes = env
    draft(run, "Issue_A1_01_x")  # NOTES.md
    write_cov(run, full_rows(a=cell))
    write_job(run, "job-7", **kw)
    assert gate(xg, "checkpoint", run, "A1", "--lanes-dir", lanes) == 0
    assert capsys.readouterr().out == "ok\n"


# verdict
OUTCOME_ROWS = [
    ("A1/D1.CaseA", "gfx942", "PASS"),
    ("A1/D1.CaseB", "gfx942", "SKIP"),
    ("A1/D1.listing", "gfx950", "ERROR"),
    ("A1/D12.CaseA", "gfx950", "FAIL"),  # another draft
    ("A1/test_D3.collect", "gfx942", "ERROR"),
    ("A1/build", "gfx908", "ERROR"),  # the lane did not build there
    ("B1/build", "gfx942", "ERROR"),  # another lane
]


def write_outcomes(path, rows=OUTCOME_ROWS):
    path.write_text(
        "".join(f"{t}\thead\t{a}\tdefault\t{o}\t0.1\tlog\n" for t, a, o in rows)
    )
    return path


def test_verdict_joins_listing_collect_and_build_rows_to_the_draft(
    xg, tmp_path, capsys
):
    out = write_outcomes(tmp_path / "outcomes.tsv")
    expected = {
        "D1": "gfx908\tERROR\ngfx942\tPASS\ngfx950\tERROR\n",
        "D3": "gfx908\tERROR\ngfx942\tERROR\n",
        "D12": "gfx908\tERROR\ngfx950\tFAIL\n",
    }
    for draft_name, want in expected.items():
        assert gate(xg, "verdict", "A1", draft_name, out) == 0
        assert capsys.readouterr().out == want, draft_name
    assert gate(xg, "verdict", "C1", "D1", out) == 0
    assert capsys.readouterr().out == "none\n"


# ERROR and SKIP dispositions
def queue(xg, run, draft_name, state, *extra):
    argv = ["progress", run, draft_name, "alpha", "default", state, *extra]
    assert gate(xg, *argv, "--now", NOW) == 0


def dispose_args(run, outcome, draft_name="D1", arch="gfx942"):
    return [
        "dispose",
        run,
        "A1",
        draft_name,
        "--outcome",
        outcome,
        "--arch",
        arch,
        "--entry-point",
        "Graph::build",
        "--observation",
        "no result",
    ]


def test_progress_retry_after_reconciled_appends_a_row_and_counts_an_attempt(
    xg, xs, env
):
    run, _ = env
    path = run / "c1" / "gate" / "progress.tsv"
    queue(xg, run, "D1", "queued")
    queue(xg, run, "D1", "running", "--job", "j1")
    queue(xg, run, "D1", "done")
    assert xg.attempts(run, "D1") == 1
    queue(xg, run, "D1", "reconciled")
    queue(xg, run, "D1", "queued")  # the retry at the next gate
    rows = xs.parse_progress(path.read_text())
    assert [(r["state"], r["job"]) for r in rows] == [
        ("reconciled", "j1"),
        ("queued", ""),
    ]
    assert xg.attempts(run, "D1") == 2
    queue(xg, run, "D1", "running", "--job", "j2")  # updates the newest row only
    rows = xs.parse_progress(path.read_text())
    assert [(r["state"], r["job"]) for r in rows] == [
        ("reconciled", "j1"),
        ("running", "j2"),
    ]


def test_attempts_count_across_cycles_per_runner_and_variant(xg, env):
    run, _ = env
    queue(xg, run, "D1", "queued", "--cycle", "1")
    assert (
        gate(xg, "progress", run, "D1", "beta", "default", "queued", "--cycle", "1")
        == 0
    )
    assert xg.attempts(run, "D1") == 1  # two runners, one attempt
    queue(xg, run, "D1", "queued", "--cycle", "2")
    assert xg.attempts(run, "D1") == 2
    assert xg.attempts(run, "D2") == 0


def test_one_job_spanning_a_cycle_boundary_is_one_attempt(xg, env):
    run, _ = env
    queue(xg, run, "D1", "queued", "--cycle", "1")
    queue(xg, run, "D1", "running", "--job", "j1", "--cycle", "1")
    queue(xg, run, "D1", "done", "--job", "j1", "--cycle", "2")  # new row in c2
    assert xg.attempts(run, "D1") == 1
    queue(xg, run, "D1", "queued", "--cycle", "2")
    queue(xg, run, "D1", "running", "--job", "j2", "--cycle", "2")
    assert xg.attempts(run, "D1") == 2


def test_a_first_error_keeps_the_draft_pending_for_one_retry(xg, xs, env, capsys):
    run, _ = env
    write_cov(run, [("a", "A1.1", "gfx942=issue:D1", "gfx942=open", "gfx942=open")])
    queue(xg, run, "D1", "queued")
    capsys.readouterr()
    assert gate(xg, *dispose_args(run, "error")) == 0
    assert capsys.readouterr().out.startswith("pending: D1 attempt 1 of 2")
    cov = xs.parse_coverage((run / "lanes" / "A1" / "COVERAGE.md").read_text())
    assert cov.rows[0].expected == {"gfx942": "issue:D1"}
    assert not (run / "CANDIDATES.md").exists()


def test_a_second_error_adds_a_not_confirmed_candidate_and_reopens_the_cell(
    xg, xs, env, capsys
):
    run, _ = env
    write_cov(run, [("a", "A1.1", "gfx942=issue:D1", "gfx942=open", "gfx942=open")])
    queue(xg, run, "D1", "queued", "--cycle", "1")
    queue(xg, run, "D1", "queued", "--cycle", "2")  # the retry, a cycle later
    capsys.readouterr()
    assert gate(xg, *dispose_args(run, "error")) == 0
    assert capsys.readouterr().out == "error: 1 cell(s) of D1\n"
    cov = xs.parse_coverage((run / "lanes" / "A1" / "COVERAGE.md").read_text())
    assert cov.rows[0].expected == {"gfx942": "open"}
    rows = xs.parse_table((run / "CANDIDATES.md").read_text(), xs.CANDIDATE_COLS)
    assert rows == [
        {
            "lane": "A1",
            "entry_point": "Graph::build",
            "observation": "not confirmed: no result",
            "arch": "gfx942",
        }
    ]


def test_all_skip_adds_a_candidate_at_once_without_a_retry(xg, xs, env, capsys):
    run, _ = env
    write_cov(run, [("a", "A1.1", "gfx942=issue:D1", "gfx942=open", "gfx942=open")])
    assert gate(xg, *dispose_args(run, "skip")) == 0
    assert capsys.readouterr().out == "skip: 1 cell(s) of D1\n"
    cov = xs.parse_coverage((run / "lanes" / "A1" / "COVERAGE.md").read_text())
    assert cov.rows[0].expected == {"gfx942": "open"}
    rows = xs.parse_table((run / "CANDIDATES.md").read_text(), xs.CANDIDATE_COLS)
    assert [r["observation"] for r in rows] == ["not confirmed: no result"]


@pytest.mark.parametrize("outcome", ["skip", "error"])
def test_skip_and_error_need_the_candidate_arguments(xg, env, capsys, outcome):
    run, _ = env
    write_cov(run, [("a", "A1.1", "gfx942=issue:D1", "gfx942=open", "gfx942=open")])
    assert gate(xg, "dispose", run, "A1", "D1", "--outcome", outcome) == 1
    assert capsys.readouterr().err == (
        f"xt_gate.py dispose: `{outcome}` needs --arch, --entry-point and --observation\n"
    )


# reconcile across cycles
def test_reconcile_sees_jobs_recorded_in_earlier_cycles(xg, tmp_path, listing, capsys):
    run = fx.make_run_dir(
        tmp_path,
        "cycle 2 gating wave 3",
        runners=(f"alpha {listing} --arch gfx942",),
    )
    for cycle, job in ((1, "prep-1"), (1, "j1"), (2, "j2")):
        d = run / f"c{cycle}" / "jobs" / job
        d.mkdir(parents=True)
        (d / "JOB").write_text("runner: alpha\nstate: done\n")
    (listing.parent / "listing").write_text("prep-1 done\nj1 running\nj2 done\n")
    assert gate(xg, "reconcile", run, "alpha", "--now", NOW) == 0
    assert capsys.readouterr().out == "ok\n"
    (listing.parent / "listing").write_text("prep-1\nj1\nj2\nj7\n")
    assert gate(xg, "reconcile", run, "alpha") == 1
    assert capsys.readouterr().out == "unlisted: j7\n"


# probe cells need an executed config
def fetched_job(run, job, rows, submitted, cycle=1, lanes="A1"):
    """A fetched job whose `outcomes.tsv` holds rows (test, arch, outcome)."""
    write_job(run, job, cycle=cycle, state="fetched", lanes=lanes)
    d = run / f"c{cycle}" / "jobs" / job
    with (d / "JOB").open("a", encoding="utf-8") as f:
        f.write(f"submitted: {submitted}\n")
    (d / "outcomes.tsv").write_text(outcome_tsv(rows), encoding="utf-8")


def outcome_tsv(rows):
    return "".join(f"{t}\thead\t{a}\tdefault\t{o}\t1.0\tlog\n" for t, a, o in rows)


def probe_row(state="gfx942=probe:Probe.All"):
    return [("item one", "A1.1", state, "gfx942=open", "gfx942=open")]


def test_an_all_declined_probe_cell_fails_coverage_and_an_executed_one_passes(
    xg, env, capsys
):
    run, lanes = env
    write_cov(run, probe_row() + full_rows()[1:], "partial")
    fetched_job(run, "j1", [("A1/Probe.All", "gfx942", "SKIP")], "2026-01-01T01:00:00Z")
    assert gate(xg, "coverage", run, "A1", "--lanes-dir", lanes) == 1
    cap = capsys.readouterr()
    assert cap.out == (
        "item one gfx942 probe:Probe.All: latest outcome is SKIP, no config executed on gfx942\n"
    )
    assert "1 probe cell(s) rest on a SKIP" in cap.err
    assert gate(xg, "checkpoint", run, "A1", "--lanes-dir", lanes) == 1
    assert "item one gfx942 probe:Probe.All" in capsys.readouterr().out
    # a later job in which a config executed supersedes the SKIP
    fetched_job(run, "j2", [("A1/Probe.All", "gfx942", "PASS")], "2026-01-01T02:00:00Z")
    assert gate(xg, "coverage", run, "A1", "--lanes-dir", lanes) == 0
    assert capsys.readouterr().out.startswith("enumeration: partial")


def test_skip_check_ignores_host_cells_other_lanes_and_cells_without_outcome(
    xg, env, capsys
):
    run, lanes = env
    rows = [
        ("host probe", "A1.1", "host=probe:Host.One", "gfx950=probe:Probe.New", "-"),
        ("dev probe", "A1.2", "gfx942=probe:Probe.Other", "gfx942=open", "gfx942=open"),
    ]
    write_cov(
        run, [(i, s, e, g, r if r != "-" else "gfx942=open") for i, s, e, g, r in rows]
    )
    fetched_job(
        run,
        "j1",
        [("A1/Host.One", "host", "SKIP"), ("A1/Probe.Other", "gfx942", "PASS")],
        "2026-01-01T01:00:00Z",
    )
    fetched_job(
        run,
        "j2",
        [("A1/Probe.Other", "gfx942", "SKIP")],
        "2026-01-01T02:00:00Z",
        lanes="B2",
    )
    assert gate(xg, "coverage", run, "A1", "--lanes-dir", lanes) == 0


# reconcile artifact
def test_reconcile_writes_its_result_to_the_cycle_gate_dir(xg, tmp_path, listing):
    run = reconcile_run(tmp_path, listing)
    out = run / "c1" / "gate" / "reconcile-alpha.txt"
    (listing.parent / "listing").write_text("")
    assert gate(xg, "reconcile", run, "alpha") == 0
    assert out.read_text() == "unreported: j1\nok\n"
    (listing.parent / "listing").write_text("j1\nj9\n")
    assert gate(xg, "reconcile", run, "alpha") == 1
    assert out.read_text() == "unlisted: j9\n"


# dispose moves the draft
def test_dispose_moves_the_drafts_files_and_leaves_promoted_drafts(xg, env):
    run, _ = env
    write_cov(
        run,
        [("item one", "A1.1", "gfx942=issue:D1", "gfx942=issue:D2", "gfx942=open")],
        "partial",
    )
    drafts = run / "lanes" / "A1" / "drafts"
    for name in (
        "D1.md",
        "D1.cpp",
        "test_D1.py",
        "D1.helper.py",
        "D2.md",
        "D2.cpp",
        "D10.md",
    ):
        (drafts / name).write_text("x\n")
    assert gate(xg, *dispose_args(run, "pass")) == 0
    moved = run / "lanes" / "A1" / "disposed"
    assert sorted(p.name for p in moved.iterdir()) == [
        "D1.cpp",
        "D1.helper.py",
        "D1.md",
        "test_D1.py",
    ]
    assert sorted(p.name for p in drafts.iterdir()) == ["D10.md", "D2.cpp", "D2.md"]


def test_a_pending_error_leaves_the_draft_in_place(xg, env):
    run, _ = env
    write_cov(
        run,
        [("item one", "A1.1", "gfx942=issue:D1", "gfx942=open", "gfx942=open")],
        "partial",
    )
    draft(run, "D1")
    assert gate(xg, *dispose_args(run, "error")) == 0
    assert (run / "lanes" / "A1" / "drafts" / "D1.md").exists()
    assert not (run / "lanes" / "A1" / "disposed").exists()


# reopen-changed
@pytest.fixture
def reopen_env(tmp_path, env, xs):
    run, _ = env
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    (earlier / "c1" / "jobs").mkdir(parents=True)
    fetched_job(
        earlier,
        "e1",
        [
            ("A1/Probe.Same", "gfx942", "PASS"),
            ("A1/Probe.Moves", "gfx942", "PASS"),
            ("A1/Probe.Same", "gfx950", "PASS"),
        ],
        "2025-12-01T01:00:00Z",
    )
    write_cov(
        run,
        [
            (
                "item one",
                "A1.1",
                "gfx942=probe:Probe.Same;gfx950=probe:Probe.Same",
                "gfx942=probe:Probe.Moves",
                "gfx942=known:XT-001",
            ),
            ("item two", "A1.2", "gfx942=N/A:x", "gfx942=open", "gfx942=open"),
        ],
    )
    return run, earlier


def read_cov_rows(xs, run):
    cov = xs.parse_coverage((run / "lanes" / "A1" / "COVERAGE.md").read_text())
    return cov.rows


def test_reopen_changed_reopens_a_changed_probe_and_keeps_an_unchanged_one(
    xg, xs, reopen_env, tmp_path, capsys
):
    run, earlier = reopen_env
    new = tmp_path / "new.tsv"
    new.write_text(
        outcome_tsv(
            [
                ("A1/Probe.Same", "gfx942", "PASS"),
                ("A1/Probe.Moves", "gfx942", "FAIL"),
                ("A1/Probe.Same", "gfx950", "PASS"),
            ]
        )
    )
    assert gate(xg, "reopen-changed", run, "A1", "--earlier", earlier, new) == 0
    assert capsys.readouterr().out == (
        "reopened: item one gfx942 probe:Probe.Moves: PASS -> FAIL\n"
    )
    rows = read_cov_rows(xs, run)
    assert rows[0].expected == {
        "gfx942": "probe:Probe.Same",
        "gfx950": "probe:Probe.Same",
    }
    assert rows[0].edge == {"gfx942": "open"}
    assert rows[0].error == {"gfx942": "known:XT-001"}


def test_reopen_changed_reads_several_files_and_a_skip_is_a_change(
    xg, xs, reopen_env, tmp_path, capsys
):
    run, earlier = reopen_env
    a, b = tmp_path / "a.tsv", tmp_path / "b.tsv"
    a.write_text(outcome_tsv([("A1/Probe.Same", "gfx942", "PASS")]))
    b.write_text(outcome_tsv([("A1/Probe.Same", "gfx950", "SKIP")]))
    assert gate(xg, "reopen-changed", run, "A1", "--earlier", earlier, a, b) == 0
    assert capsys.readouterr().out == (
        "reopened: item one gfx950 probe:Probe.Same: PASS -> SKIP\n"
    )
    assert read_cov_rows(xs, run)[0].expected["gfx950"] == "open"


@pytest.mark.parametrize(
    "name", ["build", "Issue_A1_01_x.listing", "test_Issue_A1_01_x.collect"]
)
def test_reopen_changed_reopens_every_probe_of_the_lane_on_a_lane_error(
    xg, xs, reopen_env, tmp_path, capsys, name
):
    run, earlier = reopen_env
    new = tmp_path / "new.tsv"
    new.write_text(outcome_tsv([(f"A1/{name}", "gfx942", "ERROR")]))
    assert gate(xg, "reopen-changed", run, "A1", "--earlier", earlier, new) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [
        ln.split(":")[0] + ":" + ln.split(":")[1].split(" probe")[0] for ln in lines
    ] == [
        "reopened: item one gfx942",
        "reopened: item one gfx942",
    ]
    rows = read_cov_rows(xs, run)
    assert rows[0].expected == {"gfx942": "open", "gfx950": "probe:Probe.Same"}
    assert rows[0].edge == {"gfx942": "open"}
    assert rows[0].error == {"gfx942": "known:XT-001"}
