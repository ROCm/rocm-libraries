# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-exploratory-testing skill's xt_scope.py."""

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

_FX = Path(__file__).resolve().parent / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

XS = fx.load_xt("xt_state")


@pytest.fixture(scope="module")
def sc():
    return fx.load_xt("xt_scope")


def write_brief(briefs, lane, paths, kind="white-box", risk=3):
    text = fx.lane_brief_text(lane, kind=kind, risk=risk).replace(
        "  - projects/example/**", "\n".join(f"  - {g}" for g in paths)
    )
    (briefs / f"{lane}.md").write_text(text, encoding="utf-8")


def make_briefs(root, specs):
    """specs: (lane, paths, kind, risk) tuples -> lanes directory."""
    briefs = Path(root) / "lanes"
    briefs.mkdir(parents=True, exist_ok=True)
    for lane, paths, kind, risk in specs:
        write_brief(briefs, lane, paths, kind, risk)
    return briefs


# Scoring


def test_excluded_and_surface_files(sc):
    for p in (
        "projects/hipdnn/tests/test_a.cpp",
        "projects/hipdnn/test_sdk/x.cpp",
        "dnn-providers/miopen-provider/tests/a.cpp",
        "projects/hipdnn/integration-test-bundles/b/x.cpp",
        "projects/hipdnn/frontend/golden_files/a.txt",
        "projects/hipdnn/frontend/data.json",
        "projects/hipdnn/frontend/gen/generated/a.cpp",
        "projects/hipdnn/frontend/libx.so",
        "projects/hipdnn/frontend/kernel.hsaco",
    ):
        assert sc.file_weight(p) == 0, p
    assert sc.file_weight("projects/hipdnn/frontend/src/a.cpp") == 1
    for p in (
        "projects/hipdnn/frontend/include/a.hpp",
        "projects/hipdnn/docs/Guide.txt",
        "projects/hipdnn/frontend/README.md",
        "projects/hipdnn/python/pkg/a.py",
        "projects/hipdnn/samples/s.cpp",
    ):
        assert sc.file_weight(p) == 3, p


def test_tests_and_data_do_not_score(sc):
    lanes = {"L": ["projects/hipdnn/**"]}
    files = [
        ("projects/hipdnn/tests/a.cpp", 900),
        ("projects/hipdnn/integration-test-bundles/b.cpp", 900),
        ("projects/hipdnn/data/a.json", 900),
        ("projects/hipdnn/src/a.cpp", 7),
    ]
    assert sc.score_lanes(lanes, files) == {"L": 7}


def test_surface_weight_applies(sc):
    lanes = {"L": ["projects/hipdnn/**"]}
    files = [("projects/hipdnn/include/a.hpp", 10), ("projects/hipdnn/src/a.cpp", 10)]
    assert sc.score_lanes(lanes, files) == {"L": 40}


def test_file_in_two_lanes_scores_both(sc):
    lanes = {"A": ["projects/hipdnn/frontend/**"], "B": ["projects/hipdnn/**/*.cpp"]}
    files = [("projects/hipdnn/frontend/a.cpp", 10)]
    assert sc.score_lanes(lanes, files) == {"A": 10, "B": 10}


def test_glob_semantics(sc):
    m = lambda g, p: bool(sc.glob_regex(g).fullmatch(p))  # noqa: E731
    assert m("a/**", "a/b/c.txt")
    assert m("a/**/c.txt", "a/c.txt")
    assert m("a/**/c.txt", "a/b/c.txt")
    assert m("a/*.txt", "a/c.txt") and not m("a/*.txt", "a/b/c.txt")
    assert m("a/", "a/b/c.txt")
    assert not m("a/**", "ab/c.txt")
    assert m("**/*.[oa]", "x/y/z.o") and not m("**/*.[oa]", "x/y/z.c")


def test_changed_lane_outranks_unchanged(sc):
    lanes = {"hot": ("white-box", 5), "cold": ("white-box", 1)}
    scores = sc.score_lanes(
        {"hot": ["a/**"], "cold": ["b/**"]}, [("a/x.cpp", 30), ("c/z.cpp", 99)]
    )
    assert scores == {"hot": 30, "cold": 0}
    tiers = sc.assign_tiers(lanes, scores)
    assert tiers == {"hot": "high", "cold": "none"}


# Tiers


def test_tiers_rank_within_kind_and_break_ties_by_risk(sc):
    lanes = {f"W{i}": ("white-box", i) for i in range(1, 6)}
    lanes.update({"B1": ("black-box", 1), "B2": ("black-box", 2)})
    scores = {"W1": 50, "W2": 50, "W3": 40, "W4": 10, "W5": 0, "B1": 5, "B2": 5}
    t = sc.assign_tiers(lanes, scores)
    # n = 4 scored white-box lanes: ceil(4/4) = 1 high, 1 med, 2 low; W1 beats W2 on risk
    assert [t[f"W{i}"] for i in range(1, 6)] == ["high", "med", "low", "low", "none"]
    # n = 2 black-box lanes: 1 high, 1 med
    assert (t["B1"], t["B2"]) == ("high", "med")


def test_tier_counts_use_ceil_quarter(sc):
    lanes = {f"W{i}": ("white-box", i) for i in range(1, 6)}
    scores = {f"W{i}": 100 - i for i in range(1, 6)}
    t = sc.assign_tiers(lanes, scores)
    assert sorted(t.values()) == ["high", "high", "low", "med", "med"]


def test_quota_and_adjust_tier(sc):
    assert [sc.quota(t) for t in ("high", "med", "low", "none")] == [3, 2, 1, 0]
    assert sc.adjust_tier("med", +1) == "high"
    assert sc.adjust_tier("med", -1) == "low"
    assert sc.adjust_tier("high", +1) == "high"
    assert sc.adjust_tier("none", -1) == "none"
    assert sc.adjust_tier("none", +1) == "low"
    assert sc.adjust_tier("low", 0) == "low"


def test_churn_fixture_spreads_tiers(sc):
    """Churn modeled on a window with 1.45 M lines of test bundles and every area > 500 lines."""
    bb = {
        f"BB{i}": (f"projects/hipdnn/surface{i}/**", "black-box") for i in range(1, 9)
    }
    wb = {f"WB{i}": (f"projects/hipdnn/area{i}/**", "white-box") for i in range(1, 11)}
    globs = {k: [v[0]] for k, v in {**bb, **wb}.items()}
    lanes = {k: (v[1], n % 5 + 1) for n, (k, v) in enumerate({**bb, **wb}.items())}
    files = [("projects/hipdnn/integration-test-bundles/data/a.cpp", 1_450_000)]
    files += [
        (f"projects/hipdnn/surface{i}/src/a.cpp", 520 + 137 * i) for i in range(1, 9)
    ]
    files += [
        (f"projects/hipdnn/area{i}/src/a.cpp", 510 + 211 * i) for i in range(1, 11)
    ]
    scores = sc.score_lanes(globs, files)
    assert all(s > 500 for s in scores.values())
    assert max(scores.values()) < 5000  # the bundles did not leak in
    tiers = sc.assign_tiers(lanes, scores)
    for kind in ("black-box", "white-box"):
        used = {tiers[k] for k, (kd, _) in lanes.items() if kd == kind}
        assert len(used) >= 2, (kind, used)
        assert "none" not in used


# Git window


def git(repo, *args):
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def commit_file(repo, rel, lines, msg):
    p = Path(repo) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(f"line {i}\n" for i in range(lines)), encoding="utf-8")
    git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    base = commit_file(r, "base/a.cpp", 3, "base")
    git(r, "checkout", "-q", "-b", "side")
    side = commit_file(r, "side/y.cpp", 20, "side change (#2)")
    git(r, "checkout", "-q", "main")
    mid = commit_file(r, "main/x.cpp", 10, "main change (#1)")
    top = commit_file(r, "main/tests/t.cpp", 50, "tests only (#3)")
    return {"path": r, "base": base, "side": side, "mid": mid, "top": top}


@pytest.fixture
def briefs(tmp_path):
    return make_briefs(
        tmp_path,
        [
            ("L1", ["main/**"], "white-box", 1),
            ("L2", ["side/**"], "white-box", 2),
            ("L3", ["base/**"], "black-box-api", 3),
            ("T1", ["main/**"], "optional", 4),
        ],
    )


def run_main(sc, capsys, *argv):
    rc = sc.main(list(map(str, argv)))
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def digest_rows(sc, path):
    return {r["lane"]: r for r in XS.parse_digest(Path(path).read_text())}


def test_score_ancestor_since(sc, repo, briefs, tmp_path, capsys):
    out = tmp_path / "scope" / "digest.md"
    rc, stdout, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--head", repo["top"], "--since", repo["base"], "--digest", out,
    )  # fmt: skip
    assert rc == 0, err
    rows = digest_rows(sc, out)
    assert set(rows) == {"L1", "L2", "L3"}  # optional lane is not in the default set
    assert rows["L1"]["score"] == 10 and rows["L1"]["tier"] == "high"
    assert (
        rows["L1"]["commits"] == "1" and rows["L1"]["prs"] == "#1"
    )  # tests-only commit does not count
    assert rows["L2"]["score"] == 0 and rows["L2"]["tier"] == "none"
    assert rows["L3"]["tier"] == "none"
    assert f"head: {repo['top']}" in stdout
    assert f"window-start: {repo['base']}" in stdout
    assert "window-note: \n" in stdout
    assert "lane: L1 white-box high 10" in stdout


def test_non_ancestor_since_uses_merge_base(sc, repo, briefs, tmp_path, capsys):
    out = tmp_path / "digest.md"
    rc, stdout, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--head", repo["top"], "--since", repo["side"], "--digest", out,
    )  # fmt: skip
    assert rc == 0, err
    rows = digest_rows(sc, out)
    # side/y.cpp is not in base..head; a plain side..head diff would score L2 as 20
    assert rows["L2"]["score"] == 0
    assert rows["L1"]["score"] == 10
    assert f"window-start: {repo['base']}" in stdout
    assert "merge-base" in stdout
    assert "merge-base" in Path(out).read_text()


def test_unknown_commit_is_an_error(sc, repo, briefs, tmp_path, capsys):
    rc, out, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--head", repo["top"], "--since", "0" * 40, "--digest", tmp_path / "d.md",
    )  # fmt: skip
    assert rc == 1 and out == ""
    assert err.startswith("xt_scope.py score: unknown commit for since:")
    assert not (tmp_path / "d.md").exists()
    rc, _, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--head", "nonexistent-branch", "--digest", tmp_path / "d.md",
    )  # fmt: skip
    assert rc == 1 and err.startswith("xt_scope.py score: unknown commit for head:")


def test_no_since_is_a_general_sweep(sc, repo, briefs, tmp_path, capsys):
    out = tmp_path / "digest.md"
    rc, _, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--head", repo["top"], "--digest", out,
    )  # fmt: skip
    assert rc == 0, err
    rows = digest_rows(sc, out)
    assert {r["tier"] for r in rows.values()} == {"none"}
    assert {r["score"] for r in rows.values()} == {0}


def test_lane_set_from_pin_restricts_rows_and_ranks_within(
    sc, repo, briefs, tmp_path, capsys
):
    # L3 is the only lane of its kind; L2 and L1 are white-box
    out = tmp_path / "digest.md"
    common = ["--repo", repo["path"], "--briefs", briefs, "--head", repo["top"],
              "--since", repo["base"], "--digest", out]  # fmt: skip
    rc, _, err = run_main(sc, capsys, "score", *common, "--lanes", "L2,T1")
    assert rc == 0, err
    rows = digest_rows(sc, out)
    assert list(rows) == ["L2", "T1"]  # bare ids: exactly those; optional allowed
    assert rows["T1"]["kind"] == "white-box" and rows["T1"]["tier"] == "high"
    assert rows["T1"]["score"] == 10
    assert rows["L2"]["tier"] == "none"

    rc, _, err = run_main(sc, capsys, "score", *common, "--lanes=-L1")
    assert rc == 0, err
    assert list(digest_rows(sc, out)) == ["L2", "L3"]  # default set minus L1


def test_lane_set_from_pin_file(sc, repo, briefs, tmp_path, capsys):
    pin = tmp_path / "PIN.md"
    pin.write_text(f"head: {repo['top']}\nsince: {repo['base']}\nlanes: L1\n")
    out = tmp_path / "digest.md"
    rc, _, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--pin", pin, "--digest", out,
    )  # fmt: skip
    assert rc == 0, err
    rows = digest_rows(sc, out)
    assert list(rows) == ["L1"] and rows["L1"]["tier"] == "high"


def test_tiers_rank_within_pinned_lanes(sc):
    globs = {"W1": ["a/**"], "W2": ["b/**"], "W3": ["c/**"]}
    kinds = {"W1": ("white-box", 1), "W2": ("white-box", 2), "W3": ("white-box", 3)}
    files = [("a/x.cpp", 100), ("b/x.cpp", 50), ("c/x.cpp", 10)]
    everything = sc.assign_tiers(kinds, sc.score_lanes(globs, files))
    assert everything == {"W1": "high", "W2": "med", "W3": "low"}
    # without W1 the ranking is over W2 and W3 only
    pinned = {k: v for k, v in kinds.items() if k != "W1"}
    scores = sc.score_lanes({k: globs[k] for k in pinned}, files)
    assert sc.assign_tiers(pinned, scores) == {"W2": "high", "W3": "med"}


def test_lanes_value_errors(sc, briefs):
    b = sc.load_briefs(briefs)
    with pytest.raises(sc.XtError, match="no lane brief for NOPE"):
        sc.run_lane_set(b, "NOPE")
    with pytest.raises(sc.XtError, match="empty"):
        sc.run_lane_set(b, "-L1,-L2,-L3")
    assert sc.run_lane_set(b, "") == ["L1", "L2", "L3"]
    assert sc.run_lane_set(b, "L3,-L3,L1") == ["L1"]


# Digest and adjustments


def test_digest_roundtrip(sc):
    rows = [
        {"lane": "A1", "kind": "black-box", "tier": "high", "score": 12, "commits": 2, "prs": "#4,#9"},
        {"lane": "C1", "kind": "white-box", "tier": "none", "score": 0, "commits": 0, "prs": ""},
    ]  # fmt: skip
    text = XS.write_digest(rows, "a" * 40, "b" * 40, "a note")
    assert "window: bbbbbbbbbbbb..aaaaaaaaaaaa" in text
    back = XS.parse_digest(text)
    assert [(r["lane"], r["tier"], r["score"], r["prs"]) for r in back] == [
        ("A1", "high", 12, "#4,#9"),
        ("C1", "none", 0, ""),
    ]


def test_adjust_command(sc, tmp_path, capsys):
    rows = [
        {"lane": "A1", "kind": "black-box", "tier": "med", "score": 5, "commits": 1, "prs": ""},
        {"lane": "A2", "kind": "black-box", "tier": "none", "score": 0, "commits": 0, "prs": ""},
        {"lane": "C1", "kind": "white-box", "tier": "high", "score": 9, "commits": 1, "prs": ""},
    ]  # fmt: skip
    digest = tmp_path / "digest.md"
    digest.write_text(XS.write_digest(rows))
    focus = tmp_path / "focus.md"
    focus.write_text(
        "## A1\nadjust: +1 public entry point reworked\n- item one\n"
        "## A2\nadjust: -1 nothing to see\n"
        "## C1\nadjust: 0\n- engine knob\n"
    )
    rc, out, err = run_main(sc, capsys, "adjust", "--digest", digest, "--focus", focus)
    assert rc == 0, err
    got = [ln.split("\t") for ln in out.strip().splitlines()]
    assert got == [
        ["A1", "med", "+1", "high", "public entry point reworked"],
        ["A2", "none", "-1", "none", "nothing to see"],
        ["C1", "high", "+0", "high", "-"],
    ]
    # the digest keeps the script tier: applying twice does not compound
    rc, out2, _ = run_main(sc, capsys, "adjust", "--digest", digest, "--focus", focus)
    assert out2 == out


def test_adjust_rejects_lane_outside_digest(sc, tmp_path, capsys):
    digest = tmp_path / "digest.md"
    digest.write_text(
        XS.write_digest(
            [{"lane": "A1", "kind": "black-box", "tier": "low", "score": 1, "commits": 0, "prs": ""}]
        )
    )  # fmt: skip
    focus = tmp_path / "focus.md"
    focus.write_text("## ZZ\nadjust: 0\n")
    rc, out, err = run_main(sc, capsys, "adjust", "--digest", digest, "--focus", focus)
    assert rc == 1 and out == ""
    assert err.startswith(
        "xt_scope.py adjust: focus.md names lanes outside the lane set"
    )


# Error format


def test_missing_head_and_briefs(sc, repo, briefs, tmp_path, capsys):
    rc, out, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--digest", tmp_path / "d.md",
    )  # fmt: skip
    assert (rc, out) == (1, "")
    assert err == "xt_scope.py score: no head: give --head or --pin with a head: line\n"
    empty = tmp_path / "empty"
    empty.mkdir()
    rc, _, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", empty,
        "--head", repo["top"], "--digest", tmp_path / "d.md",
    )  # fmt: skip
    assert rc == 1 and err.startswith("xt_scope.py score: no lane briefs in")


def test_hazard_lane_uses_repo_operation_support(sc, repo, tmp_path, capsys):
    ops = fx.write_operation_support(
        Path(repo["path"]) / "projects/hipdnn/docs/OperationSupport.md"
    )
    assert ops.is_file()
    briefs = Path(tmp_path) / "lanes"
    briefs.mkdir()
    text = fx.lane_brief_text(
        "F-X",
        kind="white-box-fuzz",
        source="hazard-knowledge",
        provider="miopen-provider",
    ).replace("  - projects/example/**", "  - main/**")
    (briefs / "F-X.md").write_text(text)
    rc, out, err = run_main(
        sc, capsys, "score", "--repo", repo["path"], "--briefs", briefs,
        "--head", repo["top"], "--since", repo["base"], "--digest", tmp_path / "d.md",
    )  # fmt: skip
    assert rc == 0, err
    assert "lane: F-X white-box high 10" in out


# merge-focus


def test_merge_focus_joins_the_group_files(sc, tmp_path, capsys):
    scope = tmp_path / "scope"
    scope.mkdir()
    (scope / "focus-API.md").write_text("## A1\nadjust: +1 reworked\n- item a\n")
    (scope / "focus-Code.md").write_text("## C1\nadjust: 0\n- knob\n- other\n")
    rc, out, err = run_main(sc, capsys, "merge-focus", scope)
    assert (rc, out) == (0, "merged: 2 files, 2 lanes\n"), err
    merged = XS.parse_focus((scope / "focus.md").read_text())
    assert list(merged) == ["A1", "C1"]
    assert (merged["A1"].adjust, merged["A1"].items) == (1, ["item a"])
    assert merged["C1"].items == ["knob", "other"]
    # idempotent: focus.md is not itself an input
    rc, out2, _ = run_main(sc, capsys, "merge-focus", scope)
    assert (rc, out2) == (0, out)


def test_merge_focus_rejects_a_lane_in_two_files_and_an_empty_directory(
    sc, tmp_path, capsys
):
    scope = tmp_path / "scope"
    scope.mkdir()
    rc, out, err = run_main(sc, capsys, "merge-focus", scope)
    assert (rc, out) == (1, "")
    assert err.startswith("xt_scope.py merge-focus: no focus-<group>.md file in")
    (scope / "focus-API.md").write_text("## A1\nadjust: 0\n")
    (scope / "focus-Ops.md").write_text("## A1\nadjust: 0\n- x\n")
    rc, out, err = run_main(sc, capsys, "merge-focus", scope)
    assert (rc, out) == (1, "")
    assert (
        err == "xt_scope.py merge-focus: lane A1 appears in more than one focus file\n"
    )
    assert not (scope / "focus.md").exists()


def test_merge_commit_contributes_paths_and_pr_number(sc, tmp_path, capsys):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    commit_file(r, "base/a.cpp", 3, "base")
    git(r, "checkout", "-q", "-b", "pr42")
    side = commit_file(r, "side/y.cpp", 20, "pr work")
    git(r, "checkout", "-q", "main")
    main_c = commit_file(r, "main/x.cpp", 10, "main work")
    git(
        r,
        "merge",
        "--no-ff",
        "-q",
        "-m",
        "Merge pull request #42 from org/pr42",
        "pr42",
    )
    head = git(r, "rev-parse", "HEAD")
    log = sc.read_log(r, main_c, head)
    assert len(log) == 2 and {sha for sha, _, _ in log} == {head, side}
    merge_entries = [c for c in log if c[0] == head]
    assert len(merge_entries) == 1 and merge_entries[0][2] == ["side/y.cpp"]
    assert sc.lane_commits({"L1": ["main/**"], "L2": ["side/**"]}, log) == {
        "L1": (0, []),
        "L2": (2, ["42"]),
    }
    briefs = make_briefs(
        tmp_path,
        [("L1", ["main/**"], "white-box", 1), ("L2", ["side/**"], "white-box", 2)],
    )
    digest = tmp_path / "digest.md"
    rc, _, err = run_main(
        sc, capsys, "score", "--repo", r, "--briefs", briefs,
        "--head", head, "--since", main_c, "--digest", digest,
    )  # fmt: skip
    assert rc == 0, err
    rows = digest_rows(sc, digest)
    assert rows["L2"]["score"] == 20
    assert rows["L2"]["commits"] == "2" and rows["L2"]["prs"] == "#42"
    assert rows["L1"]["score"] == 0
    assert rows["L1"]["commits"] == "0" and rows["L1"]["prs"] == ""
