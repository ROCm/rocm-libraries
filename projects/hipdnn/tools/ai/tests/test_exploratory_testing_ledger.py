# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's standalone xt_ledger.py."""

import importlib.util
import json
import multiprocessing
import subprocess
from pathlib import Path

import pytest

SCRIPTS = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-exploratory-testing"
    / "scripts"
)
H1, H2 = "1" * 40, "2" * 40


def load_xl():
    spec = importlib.util.spec_from_file_location("xt_ledger", SCRIPTS / "xt_ledger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def xl():
    return load_xl()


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
    """c1 -> c2 -> c3 on main, and `side` off c1."""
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
    xl,
    ledger,
    lane="WB_HKP",
    test="Issue_WB_HKP_01_x",
    arches=("gfx942",),
    head="a" * 12,
    status=None,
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
    if status is not None:
        argv += ["--status", status]
    for a in arches:
        argv += ["--arch", a]
    assert xl.main(argv) == 0


def outcome_name(test):
    lane, _, name = test.partition("/")
    keep = "." in name or name.startswith("test_") or name == "build"
    return test if keep else f"{lane}/{name}.Case"


def outcomes(tmp_path, rows, name="outcomes.tsv"):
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


def entry(ledger, i=0):
    return json.loads(Path(ledger).read_text(encoding="utf-8"))["entries"][i]


def entries(ledger):
    return json.loads(Path(ledger).read_text(encoding="utf-8"))["entries"]


def test_add_renders_ledger_md_with_header_and_respects_status_rules(xl, tmp_path):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger, arches=("gfx942",))
    e0 = entry(ledger, 0)
    assert e0["id"] == "XT-001"
    assert e0["component"] == ""
    assert e0["review_verdict"] == ""
    assert e0["review_note"] == ""
    assert e0["status"] == "OPEN"
    assert e0["arches"] == [
        {"arch": "gfx942", "state": "OPEN", "reason": "", "head": "a" * 12}
    ]

    add_entry(xl, ledger, test="Issue_WB_HKP_02_y", arches=())
    assert entry(ledger, 1)["status"] == "PENDING-DEVICE"
    assert entry(ledger, 1)["arches"] == []

    add_entry(
        xl,
        ledger,
        test="Issue_WB_HKP_03_z",
        arches=("gfx950",),
        status="UNVERIFIED",
    )
    assert entry(ledger, 2)["status"] == "UNVERIFIED"
    assert entry(ledger, 2)["arches"] == [
        {"arch": "gfx950", "state": "NOT-RUN", "reason": "", "head": "a" * 12}
    ]

    md = (tmp_path / "LEDGER.md").read_text(encoding="utf-8")
    assert md.startswith(
        "<!-- Generated from ledger.json — do not edit by hand -->\n\n"
    )
    assert "XT-001" in md and "XT-002" in md and "XT-003" in md


def test_ids_continue_across_ledger_and_issues_dir(xl, tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    add_entry(xl, ledger, test="Issue_WB_HKP_02_y")
    (tmp_path / "issues").mkdir()
    (tmp_path / "issues" / "XT-007.md").write_text("x", encoding="utf-8")
    capsys.readouterr()
    add_entry(xl, ledger, test="Issue_WB_HKP_03_z")
    assert capsys.readouterr().out == "XT-008\n"


@pytest.mark.parametrize("outcome", ["SKIP", "ERROR"])
def test_skip_and_error_never_yield_fixed(xl, tmp_path, outcome):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    assert (
        update(
            xl,
            ledger,
            outcomes(tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", outcome)]),
            H1,
        )
        == 0
    )
    r = entry(ledger)
    assert r["status"] == "UNCONFIRMED"
    assert r["arches"] == [
        {
            "arch": "gfx942",
            "state": "NOT-RUN",
            "reason": outcome.lower(),
            "head": H1[:12],
        }
    ]


def test_pass_and_skip_transitions_to_unconfirmed_then_fixed(xl, tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger, arches=("gfx942", "gfx950"))
    capsys.readouterr()
    out = outcomes(
        tmp_path,
        [
            ("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "PASS"),
            ("WB_HKP/Issue_WB_HKP_01_x", "gfx950", "SKIP"),
        ],
    )
    assert update(xl, ledger, out, H1) == 0
    r = entry(ledger)
    assert r["status"] == "UNCONFIRMED"
    assert r["arches"][0]["state"] == "PASS"
    assert capsys.readouterr().out == "XT-001\tOPEN\tUNCONFIRMED\n"

    out2 = outcomes(
        tmp_path,
        [
            ("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "PASS"),
            ("WB_HKP/Issue_WB_HKP_01_x", "gfx950", "PASS"),
        ],
        "o2.tsv",
    )
    assert update(xl, ledger, out2, H2) == 0
    assert entry(ledger)["status"] == f"FIXED@{H2[:12]}"


def test_fail_beats_pass_across_variants(xl, tmp_path):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    out = outcomes(
        tmp_path,
        [
            ("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "PASS", "default"),
            ("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "FAIL", "asan"),
        ],
    )
    assert update(xl, ledger, out, H1) == 0
    r = entry(ledger)
    assert r["status"] == "OPEN"
    assert r["arches"] == [
        {"arch": "gfx942", "state": "OPEN", "reason": "", "head": H1[:12]}
    ]


def test_fixed_reopens_on_fail_only_at_descendant_head(xl, tmp_path, repo):
    r, c1, c2, c3, side = repo
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    assert (
        update(
            xl,
            ledger,
            outcomes(tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "PASS")]),
            c2,
            r,
        )
        == 0
    )
    assert entry(ledger)["status"] == f"FIXED@{c2[:12]}"
    for head in (c1, side):
        assert (
            update(
                xl,
                ledger,
                outcomes(
                    tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "FAIL")], "o.tsv"
                ),
                head,
                r,
            )
            == 0
        )
        got = entry(ledger)
        assert got["status"] == f"FIXED@{c2[:12]}"
        assert got["arches"] == [
            {"arch": "gfx942", "state": "OPEN", "reason": "", "head": head[:12]}
        ]
    assert (
        update(
            xl,
            ledger,
            outcomes(
                tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "FAIL")], "o.tsv"
            ),
            c3,
            r,
        )
        == 0
    )
    assert entry(ledger)["status"] == "OPEN"


def test_unknown_ancestor_commit_is_error(xl, tmp_path, repo, capsys):
    r, _, c2, c3, _ = repo
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    update(
        xl,
        ledger,
        outcomes(tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "PASS")]),
        c2,
        r,
    )
    capsys.readouterr()
    rc = update(
        xl,
        ledger,
        outcomes(tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "FAIL")], "o.tsv"),
        c3,
        tmp_path,
    )
    assert rc == 1
    assert capsys.readouterr().err.startswith("xt_ledger.py update: ")


def test_multi_runner_order_independence(xl, tmp_path):
    fail_942 = outcomes(
        tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "FAIL")], "r942.tsv"
    )
    pass_950 = outcomes(
        tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx950", "PASS")], "r950.tsv"
    )
    results = []
    for n, order in enumerate(((fail_942, pass_950), (pass_950, fail_942))):
        ledger = tmp_path / f"run{n}" / "ledger.json"
        add_entry(xl, ledger, arches=("gfx942", "gfx950"))
        assert (
            xl.main(["update", str(ledger), str(order[0]), str(order[1]), "--head", H1])
            == 0
        )
        results.append((entry(ledger)["status"], entry(ledger)["arches"]))
    assert results[0] == results[1]
    assert results[0][0] == "OPEN"


@pytest.mark.parametrize("first", ["FAIL", "PASS"])
def test_lane_level_error_preserves_outcome_at_same_head(xl, tmp_path, first):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    update(
        xl,
        ledger,
        outcomes(tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", first)]),
        H1,
    )
    before = entry(ledger)
    for name in (
        "build",
        "Issue_WB_HKP_01_x.listing",
        "test_Issue_WB_HKP_01_x.collect",
    ):
        out = outcomes(tmp_path, [(f"WB_HKP/{name}", "gfx942", "ERROR")], "o2.tsv")
        assert update(xl, ledger, out, H1) == 0
        assert entry(ledger) == before


def test_set_triage_updates_introduced_and_window_and_rerenders(xl, tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    capsys.readouterr()
    assert (
        xl.main(
            [
                "update",
                str(ledger),
                "--set-triage",
                "XT-001",
                "--introduced",
                "deadbeef",
                "--window",
                "inside",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == "XT-001\tdeadbeef\tinside\n"
    assert entry(ledger)["introduced"] == "deadbeef"
    assert entry(ledger)["window"] == "inside"
    md = (tmp_path / "LEDGER.md").read_text(encoding="utf-8")
    assert "deadbeef" in md and "inside" in md


def test_render_known_blackbox_strips_introduced_and_window(xl, tmp_path):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    assert (
        xl.main(
            [
                "update",
                str(ledger),
                "--set-triage",
                "XT-001",
                "--introduced",
                "deadbeef",
                "--window",
                "inside",
            ]
        )
        == 0
    )
    kb = tmp_path / "run" / "known-blackbox.md"
    assert xl.main(["render", str(ledger), "--known-blackbox", str(kb)]) == 0
    text = kb.read_text(encoding="utf-8")
    assert text.startswith(
        "<!-- Generated from ledger.json — do not edit by hand -->\n\n"
    )
    assert "introduced" not in text and "window" not in text
    assert "deadbeef" not in text and "inside" not in text
    assert "Issue_WB_HKP_01_x" in text


def test_verdict_combines_worst_first_and_prints_none(xl, tmp_path, capsys):
    out = outcomes(
        tmp_path,
        [
            ("WB_HKP/D1.a", "gfx942", "PASS"),
            ("WB_HKP/D1.b", "gfx942", "SKIP"),
            ("WB_HKP/D1.listing", "gfx950", "ERROR"),
            ("WB_HKP/D12.a", "gfx950", "FAIL"),
            ("WB_HKP/build", "gfx908", "ERROR"),
        ],
    )
    assert xl.main(["verdict", "WB_HKP", "D1", str(out)]) == 0
    assert capsys.readouterr().out == "gfx908\tERROR\ngfx942\tPASS\ngfx950\tERROR\n"
    assert xl.main(["verdict", "BB_Ops_Spatial", "D1", str(out)]) == 0
    assert capsys.readouterr().out == "none\n"


def test_diff_outcomes_chronological_and_surfaces_lane_errors(xl, tmp_path, capsys):
    prev = tmp_path / "prev-run"
    for job, submitted, rows in [
        (
            "job-old",
            "2026-01-01T08:00:00Z",
            [
                ("WB_HKP/Probe.A", "gfx942", "PASS"),
                ("WB_HKP/Probe.B", "gfx942", "PASS"),
            ],
        ),
        (
            "job-new",
            "2026-01-01T09:00:00Z",
            [("WB_HKP/Probe.A", "gfx942", "FAIL")],
        ),
    ]:
        jdir = prev / "c1" / "jobs" / job
        jdir.mkdir(parents=True)
        (jdir / "job.json").write_text(
            json.dumps({"schema_version": 2, "submitted": submitted}), encoding="utf-8"
        )
        outcomes(jdir, rows)

    cur = outcomes(
        tmp_path,
        [
            ("WB_HKP/Probe.A", "gfx942", "PASS"),  # FAIL (latest) -> PASS
            ("WB_HKP/Probe.B", "gfx942", "PASS"),  # unchanged
            ("WB_HKP/Probe.New", "gfx942", "PASS"),  # brand new PASS (not printed)
            ("WB_HKP/build", "gfx950", "ERROR"),  # lane-level ERROR (printed with NONE)
        ],
        "cur.tsv",
    )
    assert xl.main(["diff-outcomes", "--earlier-run", str(prev), str(cur)]) == 0
    assert capsys.readouterr().out == (
        "WB_HKP\tgfx942\tProbe.A\tFAIL\tPASS\n" "WB_HKP\tgfx950\tbuild\tNONE\tERROR\n"
    )


def test_run_id_and_runs_append(xl, tmp_path, capsys, monkeypatch):
    head = "0123456789abcdef0123"
    assert xl.main(["run-id", str(tmp_path), "--head", head, "--date", "20260101"]) == 0
    rid = capsys.readouterr().out.strip()
    assert rid == "20260101-0123456789ab-1"
    (tmp_path / "runs" / rid).mkdir(parents=True)
    monkeypatch.setenv("XT_TODAY", "2026-01-01")
    assert xl.main(["run-id", str(tmp_path), "--head", head]) == 0
    assert capsys.readouterr().out.strip() == "20260101-0123456789ab-2"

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
                    "WB_HKP",
                    "--findings",
                    "0",
                ]
            )
            == 0
        )
    text = runs.read_text(encoding="utf-8")
    assert text.count("run\thead") == 1
    assert "r1\tabc\t-\t-\t2026-01-01\t1\tWB_HKP\t0" in text
    assert "r2\tabc\t-\t-\t2026-01-01\t2\tWB_HKP\t0" in text


def _add_in_child(xl, ledger, idx, barrier, results):
    barrier.wait()
    results.put(
        xl.main(
            [
                "add",
                str(ledger),
                "--title",
                f"issue-{idx}",
                "--severity",
                "High",
                "--reachable",
                "yes",
                "--lane",
                "WB_HKP",
                "--test",
                f"Issue_WB_HKP_{idx:02d}_x",
                "--head",
                H1,
            ]
        )
    )


def test_concurrent_ledger_add_allocates_unique_ids(xl, tmp_path):
    ledger = tmp_path / "ledger.json"
    ctx = multiprocessing.get_context("fork")
    n = 6
    barrier, results = ctx.Barrier(n), ctx.Queue()
    procs = [
        ctx.Process(target=_add_in_child, args=(xl, ledger, i, barrier, results))
        for i in range(n)
    ]
    for p in procs:
        p.start()
    codes = [results.get(timeout=60) for _ in procs]
    for p in procs:
        p.join(timeout=60)
    assert codes == [0] * n
    ids = [e["id"] for e in entries(ledger)]
    assert sorted(ids) == [f"XT-{i:03d}" for i in range(1, n + 1)]


def test_sequential_two_call_multi_runner_update_order_independent(xl, tmp_path):
    fail_942 = outcomes(
        tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "FAIL")], "r942.tsv"
    )
    pass_950 = outcomes(
        tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx950", "PASS")], "r950.tsv"
    )
    results = []
    for n, order in enumerate(((fail_942, pass_950), (pass_950, fail_942))):
        ledger = tmp_path / f"seq{n}" / "ledger.json"
        add_entry(xl, ledger, arches=("gfx942", "gfx950"))
        assert update(xl, ledger, order[0], H1) == 0
        assert update(xl, ledger, order[1], H1) == 0
        results.append((entry(ledger)["status"], entry(ledger)["arches"]))
    assert results[0] == results[1]
    assert results[0][0] == "OPEN"


def test_render_and_update_on_missing_ledger_json(xl, tmp_path, capsys):
    ledger = tmp_path / "missing" / "ledger.json"
    md = tmp_path / "missing" / "LEDGER.md"
    kb = tmp_path / "missing" / "known-blackbox.md"
    assert (
        xl.main(["render", str(ledger), "--md", str(md), "--known-blackbox", str(kb)])
        == 0
    )
    assert not ledger.exists()
    assert md.read_text(encoding="utf-8").startswith(
        "<!-- Generated from ledger.json — do not edit by hand -->\n\n| id |"
    )
    assert kb.read_text(encoding="utf-8").startswith(
        "<!-- Generated from ledger.json — do not edit by hand -->\n\n| id |"
    )
    assert "introduced" not in kb.read_text(encoding="utf-8")

    out = outcomes(tmp_path, [("WB_HKP/Issue_WB_HKP_01_x", "gfx942", "PASS")])
    assert update(xl, tmp_path / "empty" / "ledger.json", out, H1) == 0
    assert capsys.readouterr().out == ""


def test_diff_outcomes_missing_earlier_run_exits_1(xl, tmp_path, capsys):
    cur = outcomes(tmp_path, [("WB_HKP/Probe.A", "gfx942", "PASS")])
    assert (
        xl.main(
            ["diff-outcomes", "--earlier-run", str(tmp_path / "no-such-run"), str(cur)]
        )
        == 1
    )
    assert capsys.readouterr().err.startswith("xt_ledger.py diff-outcomes: ")


def test_add_deduplicates_arches_and_newline_leaves_ledger_uncorrupted(
    xl, tmp_path, capsys
):
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger, arches=("gfx942", "gfx942", "gfx950"))
    assert [a["arch"] for a in entry(ledger)["arches"]] == ["gfx942", "gfx950"]
    before = ledger.read_text(encoding="utf-8")

    assert (
        xl.main(
            [
                "add",
                str(ledger),
                "--title",
                "bad\ntitle",
                "--severity",
                "High",
                "--reachable",
                "yes",
                "--lane",
                "WB_HKP",
                "--test",
                "Issue_WB_HKP_02_y",
                "--head",
                H1,
            ]
        )
        == 1
    )
    assert "newline" in capsys.readouterr().err
    assert ledger.read_text(encoding="utf-8") == before


def test_pytest_draft_verdict_and_update_formats(xl, tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    add_entry(
        xl,
        ledger,
        "WB_HKP",
        "Issue_WB_HKP_01_py",
        arches=["gfx942"],
    )
    add_entry(
        xl,
        ledger,
        "WB_HKP",
        "Issue_WB_HKP_02_param",
        arches=["gfx942"],
    )
    out = outcomes(
        tmp_path,
        [
            ("WB_HKP/test_Issue_WB_HKP_01_py", "gfx942", "PASS"),
            ("WB_HKP/test_Issue_WB_HKP_02_param[a]", "gfx942", "PASS"),
            ("WB_HKP/test_Issue_WB_HKP_02_param[b]", "gfx942", "FAIL"),
        ],
    )
    capsys.readouterr()
    assert xl.main(["verdict", "WB_HKP", "Issue_WB_HKP_01_py", str(out)]) == 0
    assert capsys.readouterr().out == "gfx942\tPASS\n"
    assert xl.main(["verdict", "WB_HKP", "Issue_WB_HKP_02_param", str(out)]) == 0
    assert capsys.readouterr().out == "gfx942\tFAIL\n"

    assert update(xl, ledger, out, H1) == 0
    assert entry(ledger, 0)["status"] == f"FIXED@{H1[:12]}"
    assert entry(ledger, 1)["status"] == "OPEN"


def test_unrecorded_arch_added_only_on_fail(xl, tmp_path):
    ledger = tmp_path / "ledger.json"
    # Entry 0: PENDING-DEVICE with empty arches.
    add_entry(
        xl,
        ledger,
        "WB_HKP",
        "Issue_WB_HKP_01_pending",
        arches=[],
        status="PENDING-DEVICE",
    )
    # Entry 1: single-arch entry on gfx942.
    add_entry(
        xl,
        ledger,
        "WB_HKP",
        "Issue_WB_HKP_02_single",
        arches=["gfx942"],
    )
    # Non-FAIL outcomes on unrecorded gfx950 must not add gfx950.
    non_fail = outcomes(
        tmp_path,
        [
            ("WB_HKP/Issue_WB_HKP_01_pending.Case", "gfx950", "PASS"),
            ("WB_HKP/Issue_WB_HKP_02_single.Case", "gfx950", "SKIP"),
        ],
        name="non_fail.tsv",
    )
    assert update(xl, ledger, non_fail, H1) == 0
    assert entry(ledger, 0)["arches"] == []
    assert entry(ledger, 0)["status"] == "PENDING-DEVICE"
    assert [a["arch"] for a in entry(ledger, 1)["arches"]] == ["gfx942"]

    # FAIL on unrecorded gfx950 appends gfx950 with state OPEN.
    fail = outcomes(
        tmp_path,
        [
            ("WB_HKP/Issue_WB_HKP_01_pending.Case", "gfx950", "FAIL"),
            ("WB_HKP/Issue_WB_HKP_02_single.Case", "gfx950", "FAIL"),
        ],
        name="fail.tsv",
    )
    assert update(xl, ledger, fail, H1) == 0
    assert entry(ledger, 0)["status"] == "OPEN"
    assert entry(ledger, 0)["arches"] == [
        {"arch": "gfx950", "head": H1[:12], "reason": "", "state": "OPEN"}
    ]
    assert entry(ledger, 1)["status"] == "OPEN"
    assert [a["arch"] for a in entry(ledger, 1)["arches"]] == ["gfx942", "gfx950"]
    assert entry(ledger, 1)["arches"][1]["state"] == "OPEN"


def test_pipe_escaping_in_ledger_and_known_blackbox(xl, tmp_path):
    ledger = tmp_path / "ledger.json"
    assert (
        xl.main(
            [
                "add",
                str(ledger),
                "--title",
                "bad | pipe",
                "--severity",
                "High",
                "--reachable",
                "yes",
                "--lane",
                "WB_HKP",
                "--test",
                "Issue_WB_HKP_01_pipe",
                "--arch",
                "gfx942",
                "--head",
                H1,
                "--known-ref",
                "ref|1",
            ]
        )
        == 0
    )
    md = (tmp_path / "LEDGER.md").read_text(encoding="utf-8")
    assert "bad \\| pipe" in md
    assert "ref\\|1" in md

    kb = tmp_path / "known-blackbox.md"
    assert xl.main(["render", str(ledger), "--known-blackbox", str(kb)]) == 0
    kb_text = kb.read_text(encoding="utf-8")
    assert "bad \\| pipe" in kb_text
    assert "ref\\|1" in kb_text


def test_run_id_and_set_triage_validation_errors(xl, tmp_path, capsys):
    assert xl.main(["run-id", str(tmp_path), "--head", "not-hex"]) == 1
    assert "bad commit id" in capsys.readouterr().err

    assert xl.main(["run-id", str(tmp_path), "--head", H1, "--date", "not-a-date"]) == 1
    assert "bad date" in capsys.readouterr().err

    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger)
    capsys.readouterr()

    assert (
        xl.main(
            [
                "update",
                str(ledger),
                "--set-triage",
                "XT-001",
                "--introduced",
                H1[:12],
            ]
        )
        == 1
    )
    assert "--set-triage requires --introduced and --window" in capsys.readouterr().err

    assert (
        xl.main(
            [
                "update",
                str(ledger),
                "--set-triage",
                "XT-999",
                "--introduced",
                H1[:12],
                "--window",
                "inside",
            ]
        )
        == 1
    )
    assert "entry 'XT-999' not found" in capsys.readouterr().err


def test_runs_append_validation_errors(xl, tmp_path, capsys):
    runs = tmp_path / "RUNS.tsv"
    runs.write_text("bad\theader\n", encoding="utf-8")
    assert (
        xl.main(
            [
                "runs-append",
                str(runs),
                "--run",
                "r1",
                "--head",
                H1[:12],
                "--cycles",
                "1",
                "--lanes-worked",
                "1",
                "--findings",
                "0",
            ]
        )
        == 1
    )
    assert "RUNS.tsv: header" in capsys.readouterr().err

    runs_ok = tmp_path / "RUNS_ok.tsv"
    for flag, val in (("--run", "bad\trun"), ("--since", "bad\nval")):
        argv = [
            "runs-append",
            str(runs_ok),
            "--run",
            val if flag == "--run" else "r1",
            "--head",
            H1[:12],
            "--cycles",
            "1",
            "--lanes-worked",
            "1",
            "--findings",
            "0",
        ]
        if flag != "--run":
            argv += [flag, val]
        assert xl.main(argv) == 1
        assert "RUNS.tsv row contains tab or newline" in capsys.readouterr().err


def test_review_verdicts_cross_flags_dash_values_and_rendering(xl, tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    assert (
        xl.main(
            [
                "add",
                str(ledger),
                "--title",
                "-inf clip bound fails",
                "--severity",
                "High",
                "--reachable",
                "yes",
                "--lane",
                "BB_Ops",
                "--test",
                "Issue_BB_Ops_01_clip",
                "--arch",
                "gfx942",
                "--head",
                H1,
            ]
        )
        == 0
    )
    assert entry(ledger, 0)["title"] == "-inf clip bound fails"
    add_entry(xl, ledger, test="Issue_WB_HKP_02_dup")
    add_entry(xl, ledger, test="Issue_WB_HKP_03_false")
    capsys.readouterr()

    # confirmed with component and dash-prefixed reason
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-001",
                "--verdict",
                "confirmed",
                "--component",
                "hipdnn-frontend",
                "--reason",
                "-inf mask triggers wrong output",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == "XT-001\tOPEN\tHigh\tconfirmed\n"
    e0 = entry(ledger, 0)
    assert e0["component"] == "hipdnn-frontend"
    assert e0["review_verdict"] == "confirmed"
    assert e0["review_note"] == "-inf mask triggers wrong output"

    # adjusted without --component preserves existing component
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-001",
                "--verdict",
                "adjusted",
                "--severity",
                "Critical",
                "--reason",
                "  calibrated to Critical  ",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == "XT-001\tOPEN\tCritical\tadjusted\n"
    e0 = entry(ledger, 0)
    assert e0["component"] == "hipdnn-frontend"
    assert e0["severity"] == "Critical"
    assert e0["review_verdict"] == "adjusted"
    assert e0["review_note"] == "calibrated to Critical"

    # merged into XT-001
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-002",
                "--verdict",
                "merged",
                "--merged-into",
                "XT-001",
                "--component",
                "hip-kernel-provider",
                "--reason",
                "duplicate of XT-001",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == "XT-002\tMERGED:XT-001\tHigh\tmerged\n"
    assert entry(ledger, 1)["status"] == "MERGED:XT-001"

    # dismissed
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-003",
                "--verdict",
                "dismissed",
                "--component",
                "delegated-library",
                "--reason",
                "fixed in head",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == "XT-003\tDISMISSED\tHigh\tdismissed\n"
    assert entry(ledger, 2)["status"] == "DISMISSED"

    # 13-col LEDGER.md and 9-col known-blackbox.md
    assert len(xl.LEDGER_COLS) == 13
    assert xl.LEDGER_COLS[-2:] == ("component", "review")
    assert len(xl.KNOWN_BLACKBOX_COLS) == 9
    assert set(xl.KNOWN_BLACKBOX_COLS).isdisjoint(
        {"introduced", "window", "component", "review"}
    )
    md = (tmp_path / "LEDGER.md").read_text(encoding="utf-8")
    assert "| component | review |" in md
    assert "| hipdnn-frontend | adjusted: calibrated to Critical |" in md
    kb = tmp_path / "known-blackbox.md"
    assert xl.main(["render", str(ledger), "--known-blackbox", str(kb)]) == 0
    kb_text = kb.read_text(encoding="utf-8")
    assert "component" not in kb_text
    assert "review" not in kb_text
    assert "MERGED:XT-001" in kb_text
    assert "DISMISSED" in kb_text

    # Cross-flag and validation errors
    for bad_argv in (
        ["review", str(ledger), "XT-001", "--verdict", "adjusted", "--reason", "r"],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "confirmed",
            "--severity",
            "Low",
            "--reason",
            "r",
        ],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "dismissed",
            "--severity",
            "Low",
            "--reason",
            "r",
        ],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "merged",
            "--merged-into",
            "XT-001",
            "--severity",
            "Low",
            "--reason",
            "r",
        ],
        ["review", str(ledger), "XT-001", "--verdict", "merged", "--reason", "r"],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "confirmed",
            "--merged-into",
            "XT-002",
            "--reason",
            "r",
        ],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "adjusted",
            "--severity",
            "Low",
            "--merged-into",
            "XT-002",
            "--reason",
            "r",
        ],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "dismissed",
            "--merged-into",
            "XT-002",
            "--reason",
            "r",
        ],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "confirmed",
            "--reason",
            "   ",
        ],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "merged",
            "--merged-into",
            "XT-001",
            "--reason",
            "self",
        ],
        [
            "review",
            str(ledger),
            "XT-001",
            "--verdict",
            "dismissed",
            "--reason",
            "has dependent MERGED:XT-001",
        ],
    ):
        assert xl.main(bad_argv) == 1, f"expected failure for {bad_argv}"
        capsys.readouterr()
    add_entry(xl, ledger, test="Issue_WB_HKP_04_independent")
    capsys.readouterr()
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-004",
                "--verdict",
                "merged",
                "--merged-into",
                "XT-999",
                "--reason",
                "missing target",
            ]
        )
        == 1
    )
    assert "not found" in capsys.readouterr().err
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-999",
                "--verdict",
                "confirmed",
                "--reason",
                "missing id",
            ]
        )
        == 1
    )
    assert "not found" in capsys.readouterr().err

    # Reject \r in _cell_out preserving "newline" and leaving ledger uncorrupted
    before = ledger.read_text(encoding="utf-8")
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-001",
                "--verdict",
                "confirmed",
                "--reason",
                "bad\rreason",
            ]
        )
        == 1
    )
    assert "newline" in capsys.readouterr().err
    assert ledger.read_text(encoding="utf-8") == before


def test_review_open_only_guards_and_legacy_v2_compat(xl, tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    # Legacy v2 ledger without component/review_verdict/review_note
    ledger.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "entries": [
                    {
                        "id": "XT-001",
                        "title": "open",
                        "severity": "High",
                        "reachable": "yes",
                        "lane": "WB_HKP",
                        "status": "OPEN",
                        "arches": [
                            {
                                "arch": "gfx942",
                                "state": "OPEN",
                                "reason": "",
                                "head": H1[:12],
                            }
                        ],
                        "introduced": "",
                        "window": "",
                        "test": "T1",
                        "known_ref": "",
                    },
                    {
                        "id": "XT-002",
                        "title": "fixed",
                        "severity": "High",
                        "reachable": "yes",
                        "lane": "WB_HKP",
                        "status": f"FIXED@{H1[:12]}",
                        "arches": [],
                        "introduced": "",
                        "window": "",
                        "test": "T2",
                        "known_ref": "",
                    },
                    {
                        "id": "XT-003",
                        "title": "pending",
                        "severity": "High",
                        "reachable": "yes",
                        "lane": "WB_HKP",
                        "status": "PENDING-DEVICE",
                        "arches": [],
                        "introduced": "",
                        "window": "",
                        "test": "T3",
                        "known_ref": "",
                    },
                    {
                        "id": "XT-004",
                        "title": "unverified",
                        "severity": "High",
                        "reachable": "yes",
                        "lane": "WB_HKP",
                        "status": "UNVERIFIED",
                        "arches": [],
                        "introduced": "",
                        "window": "",
                        "test": "T4",
                        "known_ref": "",
                    },
                    {
                        "id": "XT-005",
                        "title": "unconfirmed",
                        "severity": "High",
                        "reachable": "yes",
                        "lane": "WB_HKP",
                        "status": "UNCONFIRMED",
                        "arches": [],
                        "introduced": "",
                        "window": "",
                        "test": "T5",
                        "known_ref": "",
                    },
                    {
                        "id": "XT-006",
                        "title": "dismissed",
                        "severity": "High",
                        "reachable": "yes",
                        "lane": "WB_HKP",
                        "status": "DISMISSED",
                        "arches": [],
                        "introduced": "",
                        "window": "",
                        "test": "T6",
                        "known_ref": "",
                    },
                    {
                        "id": "XT-007",
                        "title": "merged",
                        "severity": "High",
                        "reachable": "yes",
                        "lane": "WB_HKP",
                        "status": "MERGED:XT-002",
                        "arches": [],
                        "introduced": "",
                        "window": "",
                        "test": "T7",
                        "known_ref": "",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert xl.main(["render", str(ledger)]) == 0

    for non_open in ("XT-002", "XT-003", "XT-004", "XT-005", "XT-006", "XT-007"):
        assert (
            xl.main(
                [
                    "review",
                    str(ledger),
                    non_open,
                    "--verdict",
                    "confirmed",
                    "--reason",
                    "should fail",
                ]
            )
            == 1
        )
        assert "only OPEN entries can be reviewed" in capsys.readouterr().err
        assert (
            xl.main(
                [
                    "review",
                    str(ledger),
                    "XT-001",
                    "--verdict",
                    "merged",
                    "--merged-into",
                    non_open,
                    "--reason",
                    "should fail",
                ]
            )
            == 1
        )
        assert "target must be OPEN" in capsys.readouterr().err

    # Positive case: review succeeds on legacy v2 OPEN entry lacking review fields
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-001",
                "--verdict",
                "confirmed",
                "--component",
                "hipdnn-backend",
                "--reason",
                "legacy entry confirmed",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == "XT-001\tOPEN\tHigh\tconfirmed\n"
    e0 = entry(ledger, 0)
    assert e0["component"] == "hipdnn-backend"
    assert e0["review_verdict"] == "confirmed"
    assert e0["review_note"] == "legacy entry confirmed"


def test_update_ledger_skips_terminal_and_clears_review_on_reopen(xl, tmp_path, repo):
    r, c1, c2, c3, _ = repo
    ledger = tmp_path / "ledger.json"
    add_entry(xl, ledger, test="T_open", arches=("gfx942",), head=c1)
    add_entry(xl, ledger, test="T_dismissed", arches=("gfx942",), head=c1)
    add_entry(xl, ledger, test="T_merged", arches=("gfx942",), head=c1)
    add_entry(xl, ledger, test="T_fixed", arches=("gfx942",), head=c1)
    add_entry(xl, ledger, test="T_pending", arches=(), status="PENDING-DEVICE", head=c1)
    add_entry(
        xl, ledger, test="T_unver", arches=("gfx942",), status="UNVERIFIED", head=c1
    )
    add_entry(xl, ledger, test="T_unconf", arches=("gfx942",), head=c1)

    # Review XT-001 (stays OPEN), XT-002 (DISMISSED), XT-003 (MERGED:XT-001)
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-001",
                "--verdict",
                "confirmed",
                "--reason",
                "keep",
            ]
        )
        == 0
    )
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-002",
                "--verdict",
                "dismissed",
                "--reason",
                "false",
            ]
        )
        == 0
    )
    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-003",
                "--verdict",
                "merged",
                "--merged-into",
                "XT-001",
                "--reason",
                "dup",
            ]
        )
        == 0
    )

    # Transition XT-004 to FIXED@c2 and XT-007 to UNCONFIRMED (with stale review_* fields)
    out1 = outcomes(
        tmp_path,
        [
            ("WB_HKP/T_fixed", "gfx942", "PASS"),
            ("WB_HKP/T_unconf", "gfx942", "SKIP"),
        ],
        "o1.tsv",
    )
    assert update(xl, ledger, out1, c2, r) == 0
    data = json.loads(ledger.read_text(encoding="utf-8"))
    for idx in (3, 4, 5, 6):
        data["entries"][idx]["review_verdict"] = "confirmed"
        data["entries"][idx]["review_note"] = "stale"
    ledger.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    # Now FAIL all 7 at c3:
    # - XT-001 stays OPEN, keeps review_verdict/review_note
    # - XT-002 (DISMISSED) and XT-003 (MERGED:XT-001) are skipped
    # - XT-004..XT-007 transition into OPEN and clear review_verdict/review_note
    out2 = outcomes(
        tmp_path,
        [
            ("WB_HKP/T_open", "gfx942", "FAIL"),
            ("WB_HKP/T_dismissed", "gfx942", "FAIL"),
            ("WB_HKP/T_merged", "gfx942", "FAIL"),
            ("WB_HKP/T_fixed", "gfx942", "FAIL"),
            ("WB_HKP/T_pending", "gfx942", "FAIL"),
            ("WB_HKP/T_unver", "gfx942", "FAIL"),
            ("WB_HKP/T_unconf", "gfx942", "FAIL"),
        ],
        "o2.tsv",
    )
    assert update(xl, ledger, out2, c3, r) == 0
    assert entry(ledger, 0)["review_verdict"] == "confirmed"
    assert entry(ledger, 0)["review_note"] == "keep"
    assert entry(ledger, 1)["status"] == "DISMISSED"
    assert entry(ledger, 2)["status"] == "MERGED:XT-001"
    for idx in (3, 4, 5, 6):
        assert entry(ledger, idx)["status"] == "OPEN"
        assert entry(ledger, idx)["review_verdict"] == ""
        assert entry(ledger, idx)["review_note"] == ""


def test_normalize_dash_values_preserves_help_flags_and_double_dash(
    xl, tmp_path, capsys
):
    ledger = tmp_path / "ledger.json"
    assert (
        xl.main(
            [
                "add",
                str(ledger),
                "--title",
                "-inf bug",
                "--severity",
                "High",
                "--reachable",
                "yes",
                "--lane",
                "WB_HKP",
                "--test",
                "Issue_WB_HKP_01_dash",
                "--arch",
                "gfx942",
                "--head",
                "a" * 12,
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert entry(ledger)["title"] == "-inf bug"
    before = ledger.read_text(encoding="utf-8")

    for help_flag in ("--help", "-h"):
        with pytest.raises(SystemExit) as exc:
            xl.main(
                [
                    "review",
                    str(ledger),
                    "XT-001",
                    "--verdict",
                    "confirmed",
                    "--reason",
                    help_flag,
                ]
            )
        assert exc.value.code == 2
        assert "expected one argument" in capsys.readouterr().err
        assert ledger.read_text(encoding="utf-8") == before

        with pytest.raises(SystemExit) as exc:
            xl.main(
                [
                    "review",
                    str(ledger),
                    "XT-001",
                    "--verdict",
                    "confirmed",
                    "--reason",
                    "ok",
                    help_flag,
                ]
            )
        assert exc.value.code == 0
        assert "usage:" in capsys.readouterr().out
        assert ledger.read_text(encoding="utf-8") == before

    for bad_args in (
        ["--reason", "--component", "docs"],
        ["--reason", "--component=docs"],
        ["--reason", "--", "-inf mask"],
    ):
        with pytest.raises(SystemExit) as exc:
            xl.main(
                ["review", str(ledger), "XT-001", "--verdict", "confirmed", *bad_args]
            )
        assert exc.value.code == 2
        capsys.readouterr()
        assert ledger.read_text(encoding="utf-8") == before

    assert (
        xl.main(
            [
                "review",
                str(ledger),
                "XT-001",
                "--verdict",
                "confirmed",
                "--reason",
                "-inf mask",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert entry(ledger)["review_note"] == "-inf mask"
