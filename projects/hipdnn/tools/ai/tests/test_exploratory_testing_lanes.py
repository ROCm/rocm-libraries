# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Schema and content tests for the hipdnn-exploratory-testing lane briefs, roles and policy."""

import importlib.util
import os
import re
from pathlib import Path

import pytest

_FX = Path(__file__).resolve().parent / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

SKILL = fx.SKILL
LANES_DIR = SKILL / "lanes"
# tests/ -> ai -> tools -> hipdnn -> projects -> repository root
REPO = Path(__file__).resolve().parents[5]

BLACK_BOX_API = [f"A{n}" for n in range(1, 9)]
BLACK_BOX_OPS = [f"O{n}" for n in range(1, 6)]
WHITE_BOX = [f"C{n}" for n in (1, 2, 3, 4, 5, 6, 7, "8a", "8b", 9)]
FUZZ = {
    "F-MIOpen": "miopen-provider",
    "F-hipBLASLt": "hipblaslt-provider",
    "F-HKP": "hip-kernel-provider",
}
OPTIONAL = ["T1"]
ALL_LANES = BLACK_BOX_API + BLACK_BOX_OPS + WHITE_BOX + list(FUZZ) + OPTIONAL
EXPECTED_KIND = {
    **{lane: "black-box-api" for lane in BLACK_BOX_API},
    **{lane: "black-box-ops" for lane in BLACK_BOX_OPS},
    **{lane: "white-box" for lane in WHITE_BOX},
    **{lane: "white-box-fuzz" for lane in FUZZ},
    "T1": "optional",
}
BRIEF_LANES = [lane for lane in ALL_LANES if lane not in FUZZ]
BLACK_BOX = BLACK_BOX_API + BLACK_BOX_OPS


@pytest.fixture(scope="module")
def xs():
    return fx.load_xt("xt_state")


@pytest.fixture(scope="module")
def scope():
    return fx.load_xt("xt_scope")


def brief_path(lane):
    return LANES_DIR / f"{lane}.md"


def brief(xs, lane, **kw):
    return xs.parse_lane_brief(brief_path(lane), **kw)


def anchor(glob):
    """The first two path segments: the checkout area a glob needs in order to be tested."""
    return REPO.joinpath(*glob.split("/")[:2])


def literal_prefix(glob):
    parts = []
    for seg in glob.split("/"):
        if re.search(r"[*?\[]", seg):
            break
        parts.append(seg)
    return parts


def matches_some_file(scope, glob):
    rx = scope.glob_regex(glob)
    parts = literal_prefix(glob)
    if len(parts) == len(glob.split("/")):  # no wildcard: a literal file
        return (REPO / glob).is_file()
    base = REPO.joinpath(*parts)
    if not base.is_dir():
        return False
    for root, _dirs, files in os.walk(base):
        rel = Path(root).relative_to(REPO).as_posix()
        if any(rx.fullmatch(f"{rel}/{name}") for name in files):
            return True
    return False


def frontmatter_text_without_paths(lane):
    """Brief text with the `paths:` block removed: scoring globs may reach provider code."""
    text = brief_path(lane).read_text(encoding="utf-8")
    return re.sub(r"^paths:\n(?:[ \t]+- .*\n)+", "", text, flags=re.M)


# Catalog and schema


def test_every_catalog_lane_has_a_brief_and_nothing_else_is_a_lane():
    assert len(ALL_LANES) == 27 and len(set(ALL_LANES)) == 27
    on_disk = {p.stem for p in LANES_DIR.glob("*.md")}
    assert on_disk == set(ALL_LANES) | {"common"}


@pytest.mark.parametrize("lane", ALL_LANES)
def test_frontmatter_matches_the_lane_brief_schema(xs, lane):
    text = brief_path(lane).read_text(encoding="utf-8")
    fm, _ = xs._frontmatter(text, brief_path(lane))
    assert fm["id"] == lane
    assert fm["kind"] == EXPECTED_KIND[lane]
    assert fm["kind"] in xs.BRIEF_KINDS
    surface_key = "surface" if lane in BLACK_BOX else "area"
    other_key = "area" if lane in BLACK_BOX else "surface"
    assert fm.get(surface_key) and other_key not in fm
    assert isinstance(fm["paths"], list) and fm["paths"]
    assert isinstance(fm["start"], list) and fm["start"]
    for glob in fm["paths"] + fm["start"]:
        assert not glob.startswith(("/", "./", "../")) and ".." not in glob.split("/")
        assert "\\" not in glob and " " not in glob
    if lane in FUZZ:
        assert fm["checklist-source"] == "hazard-knowledge"
        assert fm["provider"] == FUZZ[lane]
    else:
        assert fm["checklist-source"] == "brief"
        assert "provider" not in fm
    if lane not in FUZZ:
        assert brief(xs, lane).frontmatter["risk"] >= 1


def test_risk_ranks_are_unique_positive_integers(xs):
    ranks = []
    for lane in ALL_LANES:
        fm, _ = xs._frontmatter(
            brief_path(lane).read_text(encoding="utf-8"), brief_path(lane)
        )
        ranks.append(xs._int(fm["risk"], f"{lane} risk"))
    assert all(r >= 1 for r in ranks) and len(set(ranks)) == len(ranks)


def test_ops_lanes_that_reach_miopen_include_the_miopen_project(xs):
    for lane in BLACK_BOX_OPS:
        fm, _ = xs._frontmatter(
            brief_path(lane).read_text(encoding="utf-8"), brief_path(lane)
        )
        if "dnn-providers/miopen-provider/**" in fm["paths"]:
            assert "projects/miopen/**" in fm["paths"], lane


# Checklist sections


@pytest.mark.parametrize("lane", BRIEF_LANES)
def test_brief_lanes_list_numbered_checklist_sections(xs, lane):
    sections = brief(xs, lane).sections
    assert sections, lane
    assert sections == [f"{lane}.{n}" for n in range(1, len(sections) + 1)]
    body = brief_path(lane).read_text(encoding="utf-8")
    assert len(re.findall(r"^### \S+ \S", body, re.M)) == len(sections)


@pytest.mark.parametrize("lane", FUZZ)
def test_fuzzer_briefs_name_no_section_ids(lane):
    body = brief_path(lane).read_text(encoding="utf-8")
    assert not re.search(r"^## Checklist\s*$", body, re.M)
    assert not re.search(r"^###\s", body, re.M)
    assert not re.search(rf"\b{re.escape(lane)}\.[\w-]+\.[\w-]+", body)


@pytest.mark.parametrize("lane", FUZZ)
def test_fuzzer_sections_come_from_a_hazard_directory(xs, tmp_path, lane):
    hazard = fx.write_hazard_dir(tmp_path / "hazard")
    pages = hazard / "providers"
    if lane == "F-hipBLASLt":  # the shared fixture has no page for this provider
        (pages / "hipblaslt-provider.md").write_text(
            (pages / "miopen-provider.md").read_text(encoding="utf-8"), encoding="utf-8"
        )
    sections = brief(xs, lane, hazard_dir=hazard).sections
    engines = {
        "F-MIOpen": fx.PROPERTY_FIRST_ENGINES,
        "F-hipBLASLt": fx.PROPERTY_FIRST_ENGINES,
        "F-HKP": fx.TRANSPOSED_ENGINES,
    }[lane]
    assert len(sections) == len(fx.PROPERTY_IDS) * len(engines)
    assert all(s.startswith(f"{lane}.") for s in sections)
    assert len(set(sections)) == len(sections)


@pytest.mark.parametrize("lane", FUZZ)
def test_fuzzer_sections_come_from_the_operation_support_fixture(
    xs, tmp_path, monkeypatch, lane
):
    monkeypatch.setitem(
        fx.OPS_BULLETS, "hip-kernel-provider", ["Gizmo operations (Forward)"]
    )
    ops = fx.write_operation_support(tmp_path / "docs" / "OperationSupport.md")
    sections = brief(xs, lane, operation_support=ops).sections
    assert sections and all(s.startswith(f"{lane}.") for s in sections)


def _available_plugin_bullets(ops, provider):
    inside = False
    in_provider = False
    second_indent = None
    second_level = []
    deeper = []
    for ln in ops.read_text(encoding="utf-8").splitlines():
        if re.match(r"#{1,3}\s+Available Plugins\s*$", ln):
            inside = True
        elif inside and re.match(r"#{1,6}\s", ln):
            break
        elif inside and re.match(r"[-*]\s", ln):
            second_indent = None
            in_provider = f"dnn-providers/{provider}/" in ln
        elif inside and in_provider and (m := re.match(r"(\s+)[-*]\s+(.*\S)", ln)):
            indent = len(m.group(1))
            if second_indent is None:
                second_indent = indent
            if indent == second_indent:
                second_level.append(m.group(2))
            else:
                deeper.append(m.group(2))
    return second_level, deeper


@pytest.mark.parametrize("lane", FUZZ)
def test_fuzzer_sections_come_from_the_in_tree_operation_support(xs, lane):
    ops = REPO / "projects" / "hipdnn" / "docs" / "OperationSupport.md"
    if not ops.is_file():
        pytest.skip("projects/hipdnn/docs/OperationSupport.md is absent")
    sections = brief(xs, lane, operation_support=ops).sections
    assert sections and all(s.startswith(f"{lane}.") for s in sections)
    second_level, deeper = _available_plugin_bullets(ops, FUZZ[lane])
    assert len(sections) == len(second_level)
    if lane == "F-HKP":
        assert deeper
    if deeper:
        assert len(sections) < len(second_level) + len(deeper)
        deeper_ids = {
            f"{lane}.{xs.slug(re.split(r'[:(]', text, 1)[0])}" for text in deeper
        }
        assert deeper_ids.isdisjoint(sections)


# Paths and visibility


@pytest.mark.parametrize("lane", [lane for lane in ALL_LANES if lane != "T1"])
def test_paths_are_repo_root_globs_that_match_files(xs, scope, lane):
    fm, _ = xs._frontmatter(
        brief_path(lane).read_text(encoding="utf-8"), brief_path(lane)
    )
    checked = 0
    for glob in fm["paths"]:
        if not anchor(glob).is_dir():
            continue
        checked += 1
        assert matches_some_file(scope, glob), f"{lane}: {glob} matches no file"
    if not checked:
        pytest.skip(f"no top-level anchor of {lane} paths exists")


@pytest.mark.parametrize("lane", ALL_LANES)
def test_start_files_exist_when_their_area_is_checked_out(xs, lane):
    fm, _ = xs._frontmatter(
        brief_path(lane).read_text(encoding="utf-8"), brief_path(lane)
    )
    for start in fm["start"]:
        if anchor(start).is_dir():
            assert (REPO / start).is_file(), f"{lane}: {start}"


@pytest.mark.parametrize("lane", BLACK_BOX)
def test_black_box_briefs_name_no_implementation_paths(lane):
    text = frontmatter_text_without_paths(lane)
    assert "backend/src" not in text
    assert "projects/miopen" not in text
    # provider documentation is public; provider sources are not
    assert not re.search(r"dnn-providers/[\w.-]+/(?!docs/)", text)


# Common contract, roles, policy


COMMON_MARKERS = {
    "loop": "## Loop",
    "checkpoint after every probe": "Checkpoint after every probe",
    "timeout capped at the deadline": "`Deadline − now`",
    "write ownership": "## Write ownership",
    "runner writes": "`c<N>/ENVELOPE.md` counters",
    "forbidden direct calls": "Never call a runner executable",
    "candidates rule": "## CANDIDATES.md content rule",
    "batched probing": "**Batch probes.**",
    "stop returns": "Return `STOP: <reason>`",
    "decisions needed": "## Decisions needed",
    "fixed is not known": "`FIXED@<head>` ledger entry is not known",
    "pass under any valid fix": "**Pass under any valid fix.**",
    "force each engine": "**Force each engine in turn**",
}


@pytest.mark.parametrize("name", COMMON_MARKERS)
def test_common_contract_covers(name):
    text = (LANES_DIR / "common.md").read_text(encoding="utf-8")
    assert COMMON_MARKERS[name] in text


def test_common_forbids_every_direct_scheduler_call():
    text = (LANES_DIR / "common.md").read_text(encoding="utf-8")
    for tool in ("sbatch", "srun", "salloc", "scancel", "ssh", "rsync"):
        assert f"`{tool}`" in text


ROLE_MARKERS = {
    "scout": ["scope/focus.md", "adjust:", "public-surface names only"],
    "gate-reviewer": ["## Harness-check audit", "`bad-assertion`", "`duplicate:<ref>`"],
    "triager": [
        "introduced:",
        "window:",
        "unknown: <reason>",
        "inside | outside | n/a",
    ],
}


@pytest.mark.parametrize("role", ROLE_MARKERS)
def test_roles_exist_with_their_contract(role):
    text = (SKILL / "roles" / f"{role}.md").read_text(encoding="utf-8")
    for marker in ROLE_MARKERS[role]:
        assert marker in text, f"{role}: {marker}"


POLICY_SECTIONS = (
    "## Severity rubric",
    "## Reachability cap",
    "## Test rules",
    "## Known-issue rule",
    "## Contract escalation",
    "## Outcome semantics",
)


def test_policy_has_each_required_section():
    text = (SKILL / "policy.md").read_text(encoding="utf-8")
    for heading in POLICY_SECTIONS:
        assert re.search(rf"^{re.escape(heading)}\s*$", text, re.M), heading
    for severity in ("Critical", "High", "Medium", "Low"):
        assert re.search(rf"^\| {severity} \|", text, re.M)
    assert "at most Medium" in text


def test_common_caps_tester_builds_and_bounds_hangs_inside_the_test():
    text = (LANES_DIR / "common.md").read_text(encoding="utf-8")
    assert "-j4" in text
    assert "inside the test" in text


def test_policy_reachable_is_yes_or_no_and_hangs_are_bounded_by_the_test():
    text = (SKILL / "policy.md").read_text(encoding="utf-8")
    assert "`reachable` column is `yes`" in text
    assert "bounds the hang itself" in text
