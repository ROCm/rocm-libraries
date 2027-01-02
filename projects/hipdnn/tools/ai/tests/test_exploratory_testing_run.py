# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for xt_run.py."""

import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-exploratory-testing"
    / "scripts"
    / "xt_run.py"
)
HEAD_A = "a" * 40
HEAD_B = "b" * 40


def run_cli(*args, check=True):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *[str(x) for x in args]],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"xt_run.py {' '.join(map(str, args))} failed ({proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def read_run(run_dir):
    return json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))


def write_run(run_dir, data):
    (Path(run_dir) / "run.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_brief(briefs_dir, lid, kind, risk, paths):
    briefs_dir.mkdir(parents=True, exist_ok=True)
    path_lines = "\n".join(f"  - {p}" for p in paths)
    (briefs_dir / f"{lid}.md").write_text(
        f"---\nid: {lid}\nkind: {kind}\nrisk: {risk}\npaths:\n{path_lines}\n---\n# {lid}\n",
        encoding="utf-8",
    )


def git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr}"
    return proc.stdout.strip()


def init_git_repo(repo):
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    return repo


def commit_file(repo, rel_path, content, msg="commit"):
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    git(repo, "add", rel_path)
    git(repo, "commit", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


def make_default_briefs(briefs_dir):
    write_brief(
        briefs_dir, "BB_Ops", "black-box-ops", 1, ["dnn-providers/miopen-provider/**"]
    )
    write_brief(
        briefs_dir,
        "BB_API",
        "black-box-api",
        2,
        ["projects/hipdnn/frontend/include/**"],
    )
    write_brief(
        briefs_dir, "WB_MIOpen", "white-box", 1, ["dnn-providers/miopen-provider/**"]
    )
    write_brief(
        briefs_dir, "WB_Backend", "white-box", 2, ["projects/hipdnn/backend/**"]
    )
    write_brief(briefs_dir, "T_TSAN", "optional", 3, ["projects/hipdnn/backend/**"])
    (briefs_dir / "common.md").write_text("# common\n", encoding="utf-8")


@pytest.mark.parametrize(
    "subcmd",
    [
        "init",
        "set-status",
        "score",
        "set-tier",
        "next-wave",
        "lane-state",
        "add-lane",
        "resume",
        "dispose",
    ],
)
def test_subcommand_help(subcmd):
    proc = run_cli(subcmd, "--help")
    assert proc.returncode == 0
    assert subcmd in proc.stdout


def test_init_create_duplicate_and_runner_parsing(tmp_path):
    rd = tmp_path / "run1"
    ev = tmp_path / "evidence"
    sc = tmp_path / "scratch"
    run_cli(
        "init",
        rd,
        "--run",
        "20261204-aaaaaaaaaaaa-1",
        "--head",
        HEAD_A,
        "--evidence",
        ev,
        "--scratch",
        sc,
        "--runner",
        "gpu /opt/bin/gpu-runner.sh --arch gfx942",
        "--lanes",
        "BB_Ops,-WB_Backend",
        "--lanes",
        "T_TSAN",
    )
    data = read_run(rd)
    assert data["schema_version"] == 2
    assert data["run"] == "20261204-aaaaaaaaaaaa-1"
    assert data["head"] == HEAD_A
    assert data["since"] is None
    assert data["window_start"] is None
    assert data["status"] == {"cycle": 0, "phase": "pin", "wave": 0}
    assert data["runners"] == {"gpu": ["/opt/bin/gpu-runner.sh", "--arch", "gfx942"]}
    assert data["smoke_engines"] == {}
    assert data["lanes_spec"] == ["BB_Ops", "-WB_Backend", "T_TSAN"]
    assert data["black_box"] == 3
    assert data["white_box"] == 3
    assert data["agents"] == 7
    assert data["cores"] == 56

    dup = run_cli(
        "init",
        rd,
        "--run",
        "20261204-aaaaaaaaaaaa-1",
        "--head",
        HEAD_A,
        "--evidence",
        ev,
        "--scratch",
        sc,
        check=False,
    )
    assert dup.returncode == 1
    assert "xt_run.py init:" in dup.stderr

    bad_runner = run_cli(
        "init",
        tmp_path / "run_bad",
        "--run",
        "r2",
        "--head",
        HEAD_A,
        "--evidence",
        ev,
        "--scratch",
        sc,
        "--runner",
        "onlyname",
        check=False,
    )
    assert bad_runner.returncode == 1
    assert "xt_run.py init:" in bad_runner.stderr


def test_init_since_ancestor_and_diverged_merge_base(tmp_path):
    repo = init_git_repo(tmp_path / "repo")
    c0 = commit_file(repo, "README.md", "init\n", "c0")
    c1 = commit_file(repo, "a.txt", "1\n", "c1")

    rd_anc = tmp_path / "run_anc"
    run_cli(
        "init",
        rd_anc,
        "--run",
        "r-anc",
        "--head",
        c1,
        "--since",
        c0,
        "--repo",
        repo,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    d_anc = read_run(rd_anc)
    assert d_anc["since"] == c0
    assert d_anc["window_start"] == c0
    assert d_anc["window_note"] == ""

    # Create diverged branch from c0
    git(repo, "checkout", "-b", "side", c0)
    c_side = commit_file(repo, "side.txt", "s\n", "side")
    rd_div = tmp_path / "run_div"
    run_cli(
        "init",
        rd_div,
        "--run",
        "r-div",
        "--head",
        c1,
        "--since",
        c_side,
        "--repo",
        repo,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    d_div = read_run(rd_div)
    assert d_div["since"] == c_side
    assert d_div["window_start"] == c0
    assert c0[:12] in d_div["window_note"]


def test_init_update_patches_and_rejects_immutable(tmp_path):
    rd = tmp_path / "run_upd"
    missing = run_cli("init", rd, "--update", "--install", "/opt/hipdnn", check=False)
    assert missing.returncode == 1
    assert not rd.exists()
    run_cli(
        "init",
        rd,
        "--run",
        "r-upd",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--runner",
        "r1 /bin/r1",
    )
    data = read_run(rd)
    data["status"] = {"cycle": 1, "phase": "testing", "wave": 2}
    data["describe"] = {"r1": {"arch": "gfx942", "approval": "per-cycle"}}
    data["lanes"] = {"BB_Ops": {"state": "idle"}}
    data["draft_errors"] = {"BB_Ops/d1": 1}
    write_run(rd, data)

    run_cli(
        "init",
        rd,
        "--update",
        "--install",
        "/opt/hipdnn-new",
        "--install-flags",
        "-DFOO=1",
        "--therock-revision",
        "abc123",
        "--runner",
        "r2 /bin/r2 --flag",
        "--black-box",
        "4",
        "--white-box",
        "2",
        "--agents",
        "6",
        "--cycle-time",
        "8 h",
    )
    updated = read_run(rd)
    assert updated["install"] == "/opt/hipdnn-new"
    assert updated["install_flags"] == "-DFOO=1"
    assert updated["therock_revision"] == "abc123"
    assert updated["runners"] == {"r1": ["/bin/r1"], "r2": ["/bin/r2", "--flag"]}
    assert updated["black_box"] == 4
    assert updated["white_box"] == 2
    assert updated["agents"] == 6
    assert updated["cycle_time"] == "8 h"
    # Untouched fields
    assert updated["status"] == {"cycle": 1, "phase": "testing", "wave": 2}
    assert updated["describe"] == {"r1": {"arch": "gfx942", "approval": "per-cycle"}}
    assert updated["lanes"] == {"BB_Ops": {"state": "idle"}}
    assert updated["draft_errors"] == {"BB_Ops/d1": 1}
    assert updated["head"] == HEAD_A
    assert updated["run"] == "r-upd"

    for flag, val in (
        ("--run", "other"),
        ("--head", HEAD_B),
        ("--since", HEAD_B),
        ("--evidence", "/tmp/x"),
        ("--scratch", "/tmp/y"),
        ("--cores", "32"),
        ("--wave-time", "30 min"),
        ("--grace", "10 min"),
        ("--lanes", "BB_Ops"),
        ("--repo", "/tmp/repo"),
        ("--known", "known.md"),
        ("--hazard-knowledge", "/tmp/hk"),
        ("--contract-knowledge", "ck.md"),
        ("--terms", "terms.txt"),
    ):
        bad = run_cli("init", rd, "--update", flag, val, check=False)
        assert bad.returncode == 1
        assert "immutable" in bad.stderr


def test_set_status(tmp_path):
    rd = tmp_path / "run_st"
    run_cli(
        "init",
        rd,
        "--run",
        "r-st",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    run_cli("set-status", rd, "--phase", "gating", "--cycle", "2", "--wave", "5")
    assert read_run(rd)["status"] == {"cycle": 2, "phase": "gating", "wave": 5}

    bad = run_cli("set-status", rd, "--phase", "bogus", check=False)
    assert bad.returncode == 1
    assert "xt_run.py set-status:" in bad.stderr


def test_score_first_parent_force_lanes_spec_and_unmatched(tmp_path):
    repo = init_git_repo(tmp_path / "repo")
    briefs = tmp_path / "briefs"
    make_default_briefs(briefs)

    c0 = commit_file(repo, "projects/hipdnn/CMakeLists.txt", "# root\n", "base")
    # Create side branch and merge with --no-ff so --diff-merges=first-parent sees it
    git(repo, "checkout", "-b", "feat")
    commit_file(
        repo,
        "projects/hipdnn/frontend/include/Api.hpp",
        "\n".join(f"// line {i}" for i in range(10)) + "\n",
        "frontend api (#42)",
    )
    git(repo, "checkout", "main")
    git(repo, "merge", "--no-ff", "feat", "-m", "Merge pull request #42")

    # Add unmatched 4th provider + ignored paths + dotdir + root file
    commit_file(
        repo, "dnn-providers/new-provider/Engine.cpp", "int x = 1;\n", "new prov"
    )
    commit_file(
        repo, "projects/hipdnn/new_component/Core.cpp", "int y = 2;\n", "new comp"
    )
    commit_file(repo, "projects/hipdnn/tools/helper.py", "pass\n", "tools ignored")
    commit_file(repo, "projects/hipdnn/.github/ci.yml", "jobs:\n", "dot ignored")
    commit_file(
        repo, "projects/hipdnn/test_sdk/Util.hpp", "// sdk\n", "test_sdk ignored"
    )
    commit_file(
        repo, "projects/hipdnn/frontend/tests/TestApi.cpp", "// test\n", "test excluded"
    )
    head = commit_file(
        repo, "dnn-providers/miopen-provider/Conv.cpp", "int c = 1;\n", "miopen"
    )

    rd = tmp_path / "run_sc"
    run_cli(
        "init",
        rd,
        "--run",
        "r-sc",
        "--head",
        head,
        "--since",
        c0,
        "--repo",
        repo,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--lanes",
        "-WB_Backend",
    )
    proc = run_cli("score", rd, "--repo", repo, "--briefs", briefs)
    assert "unmatched: dnn-providers/new-provider/Engine.cpp" in proc.stdout
    assert "unmatched: projects/hipdnn/new_component/Core.cpp" in proc.stdout
    assert "tools/helper.py" not in proc.stdout
    assert ".github/ci.yml" not in proc.stdout
    assert "test_sdk/Util.hpp" not in proc.stdout
    assert "CMakeLists.txt" not in proc.stdout

    digest = (rd / "scope" / "digest.md").read_text(encoding="utf-8")
    assert "unmatched: dnn-providers/new-provider/Engine.cpp" in digest
    assert "unmatched: projects/hipdnn/new_component/Core.cpp" in digest
    assert "| BB_API | black-box | high | 30 | 2 | #42 |" in digest

    data = read_run(rd)
    assert "WB_Backend" not in data["lanes"]
    assert (
        "T_TSAN" not in data["lanes"]
    )  # optional not in base when negative filter used
    assert data["lanes"]["BB_API"]["score"] == 30
    assert data["lanes"]["BB_API"]["tier"] == "high"
    assert data["lanes"]["BB_Ops"]["score"] == 1

    # --force guard when waves_worked > 0
    data["lanes"]["BB_API"]["waves_worked"] = 1
    write_run(rd, data)
    blocked = run_cli("score", rd, "--repo", repo, "--briefs", briefs, check=False)
    assert blocked.returncode == 1
    assert "--force" in blocked.stderr

    forced = run_cli("score", rd, "--repo", repo, "--briefs", briefs, "--force")
    assert forced.returncode == 0
    assert read_run(rd)["lanes"]["BB_API"]["waves_worked"] == 0


def test_set_tier_bump_clamping_and_override(tmp_path):
    rd = tmp_path / "run_tier"
    run_cli(
        "init",
        rd,
        "--run",
        "r-tier",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    data = read_run(rd)
    data["lanes"] = {
        "BB_Ops": {
            "kind": "black-box",
            "risk": 1,
            "score": 0,
            "tier": "low",
            "tier_reason": "",
            "waves_worked": 0,
            "last_wave": 0,
            "state": "idle",
            "agent": "",
            "deadline": "",
        }
    }
    write_run(rd, data)

    run_cli("set-tier", rd, "BB_Ops", "--bump", "+1", "--reason", "scout bump")
    assert read_run(rd)["lanes"]["BB_Ops"]["tier"] == "med"
    assert read_run(rd)["lanes"]["BB_Ops"]["tier_reason"] == "scout bump"

    run_cli("set-tier", rd, "BB_Ops", "--bump", "+1")
    run_cli("set-tier", rd, "BB_Ops", "--bump", "+1")  # clamped at high
    assert read_run(rd)["lanes"]["BB_Ops"]["tier"] == "high"

    run_cli("set-tier", rd, "BB_Ops", "--tier", "none", "--reason", "override")
    assert read_run(rd)["lanes"]["BB_Ops"]["tier"] == "none"
    run_cli("set-tier", rd, "BB_Ops", "--bump", "-1")  # clamped at none
    assert read_run(rd)["lanes"]["BB_Ops"]["tier"] == "none"


def _seed_lane(kind, risk, score, tier, state="idle", waves_worked=0, last_wave=0):
    return {
        "kind": kind,
        "risk": risk,
        "score": score,
        "tier": tier,
        "tier_reason": "",
        "waves_worked": waves_worked,
        "last_wave": last_wave,
        "state": state,
        "agent": "",
        "deadline": "",
    }


def test_next_wave_guards_budget_shrink_and_empty(tmp_path):
    rd = tmp_path / "run_nw"
    run_cli(
        "init",
        rd,
        "--run",
        "r-nw",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--black-box",
        "2",
        "--white-box",
        "2",
        "--agents",
        "3",
        "--runner",
        "gpu /bin/gpu",
    )
    data = read_run(rd)
    data["lanes"] = {
        "BB_1": _seed_lane("black-box", 1, 10, "high"),
        "BB_2": _seed_lane("black-box", 2, 5, "med"),
        "WB_1": _seed_lane("white-box", 1, 10, "high"),
        "WB_2": _seed_lane("white-box", 2, 5, "med"),
    }
    write_run(rd, data)

    # Guard 3: no budget without --host-only / approval:none / envelope
    no_budget = run_cli("next-wave", rd, "--wave", "1", check=False)
    assert no_budget.returncode == 1
    assert "no device budget" in no_budget.stderr

    # Mixed-runner envelope: unregistered runner budget doesn't count
    env_dir = rd / "c1"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "envelope.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "runners": {
                    "other": {"tester_share": 4, "tester_used": 0},
                    "gpu": {"tester_share": 2, "tester_used": 2},
                },
            }
        ),
        encoding="utf-8",
    )
    exhausted = run_cli("next-wave", rd, "--wave", "1", check=False)
    assert exhausted.returncode == 1

    # Give gpu 1 remaining tester_share -> succeeds, shrinks tie (2+2 > 3) -> wb becomes 1
    (env_dir / "envelope.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "runners": {"gpu": {"tester_share": 3, "tester_used": 2}},
            }
        ),
        encoding="utf-8",
    )
    w1 = run_cli("next-wave", rd, "--wave", "1")
    lines = w1.stdout.strip().splitlines()
    assert [ln.split("\t")[0] for ln in lines] == ["BB_1", "BB_2", "WB_1"]
    d1 = read_run(rd)
    assert d1["status"] == {"cycle": 1, "phase": "testing", "wave": 1}

    # Guard 2: active testing lane blocks next-wave
    busy = run_cli("next-wave", rd, "--wave", "2", "--host-only", check=False)
    assert busy.returncode == 1
    assert "still testing" in busy.stderr

    # Return lanes to idle, test Guard 1 (K <= max last_wave)
    for lid in ("BB_1", "BB_2", "WB_1"):
        run_cli("lane-state", rd, lid, "idle")
    stale_w = run_cli("next-wave", rd, "--wave", "1", "--host-only", check=False)
    assert stale_w.returncode == 1

    # approval: none runner satisfies budget guard
    d2 = read_run(rd)
    d2["describe"] = {"gpu": {"approval": "none"}}
    for l in d2["lanes"].values():
        l["state"] = "done"
    write_run(rd, d2)
    (env_dir / "envelope.json").unlink()

    # 0 eligible -> prints none without changing status
    empty = run_cli("next-wave", rd, "--wave", "2")
    assert empty.stdout.strip() == "none"
    assert read_run(rd)["status"]["wave"] == 1


def test_next_wave_focus_weight_multi_wave_ordering(tmp_path):
    rd = tmp_path / "run_fw"
    run_cli(
        "init",
        rd,
        "--run",
        "r-fw",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--black-box",
        "1",
        "--white-box",
        "0",
        "--agents",
        "1",
    )
    data = read_run(rd)
    data["lanes"] = {
        "BB_High": _seed_lane("black-box", 1, 100, "high"),  # focus_weight = 2
        "BB_Low": _seed_lane("black-box", 2, 10, "low"),  # focus_weight = 0
    }
    write_run(rd, data)

    picks = []
    for w in range(1, 5):
        out = run_cli("next-wave", rd, "--wave", str(w), "--host-only")
        lid = out.stdout.strip().split("\t")[0]
        picks.append(lid)
        run_cli("lane-state", rd, lid, "idle")

    # Wave 1: High(eff=0, w=0), Low(eff=0, w=0) -> High
    # Wave 2: High(eff=0, w=1), Low(eff=0, w=0) -> Low (waves_worked=0 < 1)
    # Wait: let's check sort key: (max(0, waves_worked - focus_weight[tier]), waves_worked, tier_rank, ...)
    # Wave 2: High has eff=max(0,1-2)=0, w=1; Low has eff=0, w=0 -> Low!
    # Wave 3: High has eff=0, w=1; Low has eff=max(0,1-0)=1, w=1 -> High!
    # Wave 4: High has eff=max(0,2-2)=0, w=2; Low has eff=1, w=1 -> High!
    assert picks == ["BB_High", "BB_Low", "BB_High", "BB_High"]


def test_lane_state_and_add_lane(tmp_path):
    rd = tmp_path / "run_la"
    briefs = tmp_path / "briefs"
    make_default_briefs(briefs)
    run_cli(
        "init",
        rd,
        "--run",
        "r-la",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--lanes",
        "-T_TSAN",
    )
    run_cli("add-lane", rd, "T_TSAN", "--briefs", briefs)
    data = read_run(rd)
    assert "T_TSAN" in data["lanes"]
    assert "-T_TSAN" not in data["lanes_spec"]
    assert "T_TSAN" in data["lanes_spec"]
    assert data["lanes"]["T_TSAN"]["state"] == "idle"
    assert data["lanes"]["T_TSAN"]["tier"] == "none"
    assert data["lanes"]["T_TSAN"]["kind"] == "white-box"

    dup = run_cli("add-lane", rd, "T_TSAN", "--briefs", briefs, check=False)
    assert dup.returncode == 1

    run_cli(
        "lane-state",
        rd,
        "T_TSAN",
        "testing",
        "--agent",
        "agent-7",
        "--deadline",
        "2026-12-04T12:00:00Z",
    )
    d1 = read_run(rd)["lanes"]["T_TSAN"]
    assert d1["state"] == "testing"
    assert d1["agent"] == "agent-7"
    assert d1["deadline"] == "2026-12-04T12:00:00Z"

    run_cli("lane-state", rd, "T_TSAN", "idle")
    d2 = read_run(rd)["lanes"]["T_TSAN"]
    assert d2["state"] == "idle"
    assert d2["agent"] == ""
    assert d2["deadline"] == ""
    nw = run_cli("next-wave", rd, "--wave", "1", "--host-only")
    assert "T_TSAN\twhite-box\tnone" in nw.stdout


def test_add_lane_preserves_existing_lanes_on_rescore(tmp_path):
    repo = init_git_repo(tmp_path / "repo")
    briefs = tmp_path / "briefs"
    make_default_briefs(briefs)
    c0 = commit_file(repo, "README.md", "base\n", "c0")
    head = commit_file(
        repo, "dnn-providers/miopen-provider/Conv.cpp", "int x = 1;\n", "c1"
    )

    # Case 1: empty lanes_spec -> add-lane T_TSAN -> rescore keeps all default lanes + T_TSAN
    rd1 = tmp_path / "run_empty_spec"
    run_cli(
        "init",
        rd1,
        "--run",
        "r-empty",
        "--head",
        head,
        "--since",
        c0,
        "--repo",
        repo,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    run_cli("score", rd1, "--repo", repo, "--briefs", briefs)
    run_cli("add-lane", rd1, "T_TSAN", "--briefs", briefs)
    run_cli("score", rd1, "--repo", repo, "--briefs", briefs, "--force")
    assert sorted(read_run(rd1)["lanes"]) == [
        "BB_API",
        "BB_Ops",
        "T_TSAN",
        "WB_Backend",
        "WB_MIOpen",
    ]

    # Case 2: exclusion-only lanes_spec -> add-lane T_TSAN -> rescore keeps non-excluded + T_TSAN
    rd2 = tmp_path / "run_excl_spec"
    run_cli(
        "init",
        rd2,
        "--run",
        "r-excl",
        "--head",
        head,
        "--since",
        c0,
        "--repo",
        repo,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--lanes",
        "-WB_Backend",
    )
    run_cli("score", rd2, "--repo", repo, "--briefs", briefs)
    run_cli("add-lane", rd2, "T_TSAN", "--briefs", briefs)
    run_cli("score", rd2, "--repo", repo, "--briefs", briefs, "--force")
    assert sorted(read_run(rd2)["lanes"]) == ["BB_API", "BB_Ops", "T_TSAN", "WB_MIOpen"]


def test_resume_overruns_unfetched_and_phases(tmp_path):
    rd = tmp_path / "run_res"
    run_cli(
        "init",
        rd,
        "--run",
        "r-res",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--grace",
        "15 min",
        "--runner",
        "gpu /bin/gpu",
    )
    # Phase awaiting-envelope without envelope.json -> request-envelope
    run_cli("set-status", rd, "--phase", "awaiting-envelope", "--cycle", "0")
    r_env = run_cli("resume", rd)
    assert "action: request-envelope" in r_env.stdout
    assert "next_wave: 1" in r_env.stdout

    # Testing phase with agent-not-live and past-deadline overruns
    data = read_run(rd)
    data["status"] = {"cycle": 1, "phase": "testing", "wave": 1}
    data["lanes"] = {
        "L1": {
            **_seed_lane(
                "black-box", 1, 10, "high", state="testing", waves_worked=1, last_wave=1
            ),
            "agent": "dead-agent",
            "deadline": "2026-12-04T12:00:00Z",
        },
        "L2": {
            **_seed_lane(
                "white-box", 1, 10, "high", state="testing", waves_worked=1, last_wave=1
            ),
            "agent": "live-agent",
            "deadline": "2026-12-04T10:00:00Z",
        },
    }
    write_run(rd, data)
    prep_dir = rd / "c1" / "jobs" / "prep1"
    prep_dir.mkdir(parents=True, exist_ok=True)
    (prep_dir / "job.json").write_text(
        json.dumps({"schema_version": 2, "state": "done", "out": ""}), encoding="utf-8"
    )
    job_dir = rd / "c1" / "jobs" / "j1"
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(
        json.dumps({"schema_version": 2, "state": "done", "out": "/tmp/out"}),
        encoding="utf-8",
    )

    r_ov = run_cli(
        "resume", rd, "--live", "live-agent", "--now", "2026-12-04T10:20:00Z"
    )
    assert "action: handle-overrun" in r_ov.stdout
    assert "overrun: L1 agent-not-live" in r_ov.stdout
    assert "overrun: L2 past-deadline" in r_ov.stdout
    assert "unfetched_jobs: 1" in r_ov.stdout
    assert "next_wave: 2" in r_ov.stdout

    # Gating with unfetched submit job -> fetch-jobs; fetched -> finish-gate (prepare job ignored)
    run_cli("lane-state", rd, "L1", "idle")
    run_cli("lane-state", rd, "L2", "idle")
    run_cli("set-status", rd, "--phase", "gating", "--cycle", "1", "--wave", "1")
    assert "action: fetch-jobs" in run_cli("resume", rd).stdout

    (job_dir / "job.json").write_text(
        json.dumps({"schema_version": 2, "state": "fetched", "out": "/tmp/out"}),
        encoding="utf-8",
    )
    r_fg = run_cli("resume", rd)
    assert "unfetched_jobs: 0" in r_fg.stdout
    assert "action: finish-gate" in r_fg.stdout
    run_cli("set-status", rd, "--phase", "closed", "--cycle", "1", "--wave", "1")
    assert "action: none" in run_cli("resume", rd).stdout


def test_score_without_since_and_invalid_head(tmp_path):
    repo = init_git_repo(tmp_path / "repo")
    briefs = tmp_path / "briefs"
    make_default_briefs(briefs)
    head = commit_file(repo, "projects/hipdnn/backend/src/a.cpp", "int a = 1;\n")
    rd = tmp_path / "run_nosince"
    run_cli(
        "init",
        rd,
        "--run",
        "r-nosince",
        "--head",
        head,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    assert read_run(rd)["window_start"] is None
    proc = run_cli("score", rd, "--repo", repo, "--briefs", briefs)
    assert "unmatched:" not in proc.stdout
    assert (rd / "scope" / "digest.md").is_file()
    lanes = read_run(rd)["lanes"]
    assert lanes
    assert all(info["score"] == 0 and info["tier"] == "none" for info in lanes.values())

    # Invalid head commit must fail score with exit 1.
    data = read_run(rd)
    data["head"] = "f" * 40
    write_run(rd, data)
    bad = run_cli("score", rd, "--repo", repo, "--briefs", briefs, check=False)
    assert bad.returncode == 1


def test_resume_all_envelope_testing_gating_and_user_branches(tmp_path):
    rd = tmp_path / "run_res_branches"
    run_cli(
        "init",
        rd,
        "--run",
        "r-branches",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--grace",
        "15 min",
        "--runner",
        "gpu /bin/gpu",
    )
    # awaiting-envelope with approved envelope.json: cycle 0 -> install, cycle > 0 -> testing wave
    c1 = rd / "c1"
    c1.mkdir(parents=True, exist_ok=True)
    (c1 / "envelope.json").write_text(
        json.dumps({"schema_version": 2, "runners": {"gpu": {"approved": 2}}}),
        encoding="utf-8",
    )
    run_cli("set-status", rd, "--phase", "awaiting-envelope", "--cycle", "0")
    r_c0 = run_cli("resume", rd)
    assert "action: advance" in r_c0.stdout
    assert "cycle 0 install" in r_c0.stdout

    run_cli("set-status", rd, "--phase", "awaiting-envelope", "--cycle", "1")
    r_c1 = run_cli("resume", rd)
    assert "action: advance" in r_c1.stdout
    assert "testing wave 1" in r_c1.stdout

    # awaiting-envelope with runner declaring approval: none -> advance without envelope.json
    (c1 / "envelope.json").unlink()
    data = read_run(rd)
    data["describe"] = {"gpu": {"approval": "none"}}
    write_run(rd, data)
    r_none = run_cli("resume", rd)
    assert "action: advance" in r_none.stdout

    # testing phase: spawn-testers (testing with empty agent)
    data = read_run(rd)
    data["status"] = {"cycle": 1, "phase": "testing", "wave": 1}
    data["lanes"] = {
        "L1": _seed_lane(
            "black-box", 1, 10, "high", state="testing", waves_worked=1, last_wave=1
        ),
    }
    write_run(rd, data)
    assert "action: spawn-testers" in run_cli("resume", rd).stdout

    # testing phase: wait-testers (live agent within deadline)
    data = read_run(rd)
    data["lanes"]["L1"]["agent"] = "live-1"
    data["lanes"]["L1"]["deadline"] = "2026-12-04T12:00:00Z"
    write_run(rd, data)
    r_wait = run_cli("resume", rd, "--live", "live-1", "--now", "2026-12-04T11:30:00Z")
    assert "action: wait-testers" in r_wait.stdout

    # testing phase: begin-gate (all lanes done after wave > 0)
    run_cli("lane-state", rd, "L1", "done")
    assert "action: begin-gate" in run_cli("resume", rd).stdout

    # testing phase: allocate (idle lanes ready for next wave)
    data = read_run(rd)
    data["status"] = {"cycle": 1, "phase": "testing", "wave": 0}
    data["lanes"]["L1"] = _seed_lane("black-box", 1, 10, "high", state="idle")
    write_run(rd, data)
    assert "action: allocate" in run_cli("resume", rd).stdout

    # gating phase with unassigned testing lane -> overrun: L1 no-agent
    data = read_run(rd)
    data["status"] = {"cycle": 1, "phase": "gating", "wave": 1}
    data["lanes"]["L1"] = _seed_lane(
        "black-box", 1, 10, "high", state="testing", waves_worked=1, last_wave=1
    )
    write_run(rd, data)
    r_no_agent = run_cli("resume", rd)
    assert "action: handle-overrun" in r_no_agent.stdout
    assert "overrun: L1 no-agent" in r_no_agent.stdout

    # lane with state == overrun -> overrun: L1 marked
    run_cli("lane-state", rd, "L1", "overrun")
    r_marked = run_cli("resume", rd)
    assert "action: handle-overrun" in r_marked.stdout
    assert "overrun: L1 marked" in r_marked.stdout

    # awaiting-user phase -> action: ask-user
    run_cli("set-status", rd, "--phase", "awaiting-user", "--cycle", "1", "--wave", "1")
    assert "action: ask-user" in run_cli("resume", rd).stdout


def test_dispose_ledger_guard_error_retry_and_final(tmp_path):
    rd = tmp_path / "run_disp"
    ledger = tmp_path / "ledger.json"
    run_cli(
        "init",
        rd,
        "--run",
        "r-disp",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    drafts = rd / "lanes" / "BB_Ops" / "drafts"
    drafts.mkdir(parents=True, exist_ok=True)
    (drafts / "draft_1.cpp").write_text("// cpp\n", encoding="utf-8")
    (drafts / "test_draft_1.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    for status in ("OPEN", "PENDING-DEVICE", "UNVERIFIED", "UNCONFIRMED"):
        ledger.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "entries": [{"id": "XT-001", "test": "draft_1", "status": status}],
                }
            ),
            encoding="utf-8",
        )
        blocked = run_cli(
            "dispose",
            rd,
            "BB_Ops",
            "draft_1",
            "--ledger",
            ledger,
            "--final",
            check=False,
        )
        assert blocked.returncode == 1
        assert (drafts / "draft_1.cpp").exists()

    # FIXED@ allows disposal
    ledger.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "entries": [
                    {
                        "id": "XT-001",
                        "test": "draft_1",
                        "status": f"FIXED@{HEAD_A[:12]}",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Missing draft files with --error must fail without polluting draft_errors
    missing_err = run_cli(
        "dispose",
        rd,
        "BB_Ops",
        "missing_draft",
        "--ledger",
        ledger,
        "--error",
        check=False,
    )
    assert missing_err.returncode == 1
    assert "BB_Ops/missing_draft" not in read_run(rd)["draft_errors"]
    # --error 1st attempt keeps files and increments draft_errors
    e1 = run_cli("dispose", rd, "BB_Ops", "draft_1", "--ledger", ledger, "--error")
    assert "retry: BB_Ops/draft_1 attempt=1" in e1.stdout
    assert (drafts / "draft_1.cpp").exists()
    assert read_run(rd)["draft_errors"]["BB_Ops/draft_1"] == 1

    # --error 2nd attempt moves files
    e2 = run_cli("dispose", rd, "BB_Ops", "draft_1", "--ledger", ledger, "--error")
    assert "disposed: BB_Ops/draft_1 files=2" in e2.stdout
    assert not (drafts / "draft_1.cpp").exists()
    assert (rd / "lanes" / "BB_Ops" / "disposed" / "draft_1.cpp").exists()
    assert (rd / "lanes" / "BB_Ops" / "disposed" / "test_draft_1.sh").exists()
    assert read_run(rd)["draft_errors"]["BB_Ops/draft_1"] == 2

    # --final moves files
    (drafts / "draft_2.cpp").write_text("// cpp2\n", encoding="utf-8")
    f1 = run_cli("dispose", rd, "BB_Ops", "draft_2", "--ledger", ledger, "--final")
    assert "disposed: BB_Ops/draft_2 files=1" in f1.stdout
    assert (rd / "lanes" / "BB_Ops" / "disposed" / "draft_2.cpp").exists()


def test_concurrent_lock_run_contention(tmp_path):
    rd = tmp_path / "run_conc"
    briefs = tmp_path / "briefs"
    n_lanes = 12
    for i in range(n_lanes):
        write_brief(briefs, f"L_{i}", "white-box", i + 1, [f"projects/hipdnn/l{i}/**"])

    run_cli(
        "init",
        rd,
        "--run",
        "r-conc",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(run_cli, "add-lane", rd, f"L_{i}", "--briefs", briefs)
            for i in range(n_lanes)
        ]
        for fut in futs:
            fut.result()

    data = read_run(rd)
    assert len(data["lanes"]) == n_lanes
    for i in range(n_lanes):
        assert f"L_{i}" in data["lanes"]


def test_valid_phases_includes_critical_review_and_resume_fallback(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("xt_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod.VALID_PHASES) == 14
    assert list(mod.VALID_PHASES[-4:]) == [
        "triage",
        "critical-review",
        "awaiting-user",
        "closed",
    ]

    rd = tmp_path / "run_cr"
    run_cli(
        "init",
        rd,
        "--run",
        "r-cr",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    run_cli("set-status", rd, "--phase", "critical-review", "--cycle", "1")
    res = run_cli("resume", rd)
    assert "action: critical-review" in res.stdout
    assert "detail: continue phase critical-review" in res.stdout


def test_dispose_allows_dismissed_and_merged(tmp_path):
    rd = tmp_path / "run_disp_cr"
    ledger = tmp_path / "ledger.json"
    run_cli(
        "init",
        rd,
        "--run",
        "r-disp-cr",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    drafts = rd / "lanes" / "BB_Ops" / "drafts"
    drafts.mkdir(parents=True, exist_ok=True)
    for idx, status in enumerate(("DISMISSED", "MERGED:XT-001"), start=1):
        draft_name = f"draft_{idx}"
        (drafts / f"{draft_name}.cpp").write_text("// cpp\n", encoding="utf-8")
        ledger.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "entries": [
                        {"id": f"XT-00{idx + 1}", "test": draft_name, "status": status}
                    ],
                }
            ),
            encoding="utf-8",
        )
        res = run_cli(
            "dispose", rd, "BB_Ops", draft_name, "--ledger", ledger, "--final"
        )
        assert f"disposed: BB_Ops/{draft_name} files=1" in res.stdout
        assert not (drafts / f"{draft_name}.cpp").exists()
        assert (rd / "lanes" / "BB_Ops" / "disposed" / f"{draft_name}.cpp").exists()


def test_smoke_engines_validation_backfill_and_per_runner_replace(tmp_path):
    rd = tmp_path / "run_se"
    # Rejected on fresh init
    bad_fresh = run_cli(
        "init",
        rd,
        "--run",
        "r-se",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--runner",
        "r1 /bin/r1",
        "--smoke-engines",
        "r1=EngA",
        check=False,
    )
    assert bad_fresh.returncode == 1
    assert "--smoke-engines requires --update" in bad_fresh.stderr

    # Fresh init succeeds and initializes smoke_engines to {}
    run_cli(
        "init",
        rd,
        "--run",
        "r-se",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--runner",
        "r1 /bin/r1",
    )
    assert read_run(rd)["smoke_engines"] == {}

    # Legacy v2 run.json lacking smoke_engines gets backfilled on init --update
    legacy = read_run(rd)
    del legacy["smoke_engines"]
    write_run(rd, legacy)
    run_cli("init", rd, "--update", "--install", "/opt/hipdnn")
    assert read_run(rd)["smoke_engines"] == {}

    # --runner and --smoke-engines in same --update call: runner updated BEFORE validation
    run_cli(
        "init",
        rd,
        "--update",
        "--runner",
        "r2 /bin/r2",
        "--smoke-engines",
        "r1= EngB , EngA , EngB , ",
        "--smoke-engines",
        "r2=EngX",
    )
    assert read_run(rd)["smoke_engines"] == {
        "r1": ["EngA", "EngB"],
        "r2": ["EngX"],
    }

    # Updating r1 replaces r1's engines while preserving r2
    run_cli("init", rd, "--update", "--smoke-engines", "r1=EngC")
    assert read_run(rd)["smoke_engines"] == {
        "r1": ["EngC"],
        "r2": ["EngX"],
    }

    # Invalid specs rejected
    for bad_spec in ("r1", "unknown=EngA", "r1=", "r1= , , "):
        bad = run_cli("init", rd, "--update", "--smoke-engines", bad_spec, check=False)
        assert bad.returncode == 1, f"expected failure for {bad_spec!r}"
    assert read_run(rd)["smoke_engines"] == {
        "r1": ["EngC"],
        "r2": ["EngX"],
    }


def test_init_repo_persistence_backfill_and_immutability(tmp_path):
    repo = init_git_repo(tmp_path / "src_repo")
    commit_file(repo, "README.md", "init\n", "init")
    rd_with = tmp_path / "run_with_repo"
    run_cli(
        "init",
        rd_with,
        "--run",
        "r-repo",
        "--head",
        "HEAD",
        "--repo",
        repo,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    assert read_run(rd_with)["repo"] == str(repo)
    bad = run_cli("init", rd_with, "--update", "--repo", "/tmp/other", check=False)
    assert bad.returncode == 1
    assert "immutable" in bad.stderr

    rd_without = tmp_path / "run_without_repo"
    run_cli(
        "init",
        rd_without,
        "--run",
        "r-norepo",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    assert read_run(rd_without)["repo"] == ""

    # Legacy v2 run.json lacking repo gets backfilled on init --update
    legacy = read_run(rd_without)
    del legacy["repo"]
    write_run(rd_without, legacy)
    run_cli("init", rd_without, "--update", "--install", "/opt/hipdnn")
    assert read_run(rd_without)["repo"] == ""


def test_init_install_none_requires_runner_and_resume_advances(tmp_path):
    rd_bad = tmp_path / "run_none_bad"
    bad = run_cli(
        "init",
        rd_bad,
        "--run",
        "r-none-bad",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--install",
        "none",
        check=False,
    )
    assert bad.returncode == 1
    assert "--install none requires at least one --runner" in bad.stderr
    assert not (rd_bad / "run.json").exists()

    # --update to --install none without runners fails, with --runner succeeds
    rd_upd = tmp_path / "run_none_upd"
    run_cli(
        "init",
        rd_upd,
        "--run",
        "r-none-upd",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
    )
    bad_upd = run_cli("init", rd_upd, "--update", "--install", "none", check=False)
    assert bad_upd.returncode == 1
    assert "--install none requires at least one --runner" in bad_upd.stderr
    assert read_run(rd_upd)["install"] == ""

    run_cli(
        "init",
        rd_upd,
        "--update",
        "--install",
        "none",
        "--runner",
        "gpu /bin/gpu",
    )
    assert read_run(rd_upd)["install"] == "none"

    # Fresh init with --install none and --runner succeeds; resume c0 -> prepare
    rd = tmp_path / "run_none_ok"
    run_cli(
        "init",
        rd,
        "--run",
        "r-none-ok",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--install",
        "none",
        "--runner",
        "gpu /bin/gpu",
    )
    c1 = rd / "c1"
    c1.mkdir(parents=True, exist_ok=True)
    (c1 / "envelope.json").write_text(
        json.dumps({"schema_version": 2, "runners": {"gpu": {"approved": 2}}}),
        encoding="utf-8",
    )
    run_cli("set-status", rd, "--phase", "awaiting-envelope", "--cycle", "0")
    res_none = run_cli("resume", rd)
    assert "action: advance" in res_none.stdout
    assert "cycle 0 prepare" in res_none.stdout

    # Explicit prefix install still advances cycle 0 to install
    run_cli("init", rd, "--update", "--install", "/opt/hipdnn")
    res_prefix = run_cli("resume", rd)
    assert "action: advance" in res_prefix.stdout
    assert "cycle 0 install" in res_prefix.stdout


def test_runner_timeout_validation_backfill_and_persistence(tmp_path):
    rd = tmp_path / "run_rt"
    bad_fresh = run_cli(
        "init",
        rd,
        "--run",
        "r-rt",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--runner",
        "r1 /bin/r1",
        "--runner-timeout",
        "r1=300",
        check=False,
    )
    assert bad_fresh.returncode == 1
    assert "--runner-timeout requires --update" in bad_fresh.stderr

    run_cli(
        "init",
        rd,
        "--run",
        "r-rt",
        "--head",
        HEAD_A,
        "--evidence",
        tmp_path / "ev",
        "--scratch",
        tmp_path / "sc",
        "--runner",
        "r1 /bin/r1",
    )
    assert read_run(rd)["runner_timeouts"] == {}

    legacy = read_run(rd)
    del legacy["runner_timeouts"]
    write_run(rd, legacy)
    run_cli("init", rd, "--update", "--install", "/opt/hipdnn")
    assert read_run(rd)["runner_timeouts"] == {}

    run_cli(
        "init",
        rd,
        "--update",
        "--runner",
        "r2 /bin/r2",
        "--runner-timeout",
        "r1=600",
        "--runner-timeout",
        "r2=1200",
    )
    assert read_run(rd)["runner_timeouts"] == {"r1": 600, "r2": 1200}

    run_cli("init", rd, "--update", "--runner-timeout", "r1=900")
    assert read_run(rd)["runner_timeouts"] == {"r1": 900, "r2": 1200}

    for bad_spec in ("r1", "unknown=300", "r1=0", "r1=-5", "r1=abc", "=300"):
        bad = run_cli("init", rd, "--update", "--runner-timeout", bad_spec, check=False)
        assert bad.returncode == 1, f"expected failure for {bad_spec!r}"
    assert read_run(rd)["runner_timeouts"] == {"r1": 900, "r2": 1200}
