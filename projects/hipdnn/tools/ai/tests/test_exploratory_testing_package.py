# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Package-level drift-guard and leak-scan tests for hipdnn-exploratory-testing."""

import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

TESTS = Path(__file__).resolve().parent
SKILL = TESTS.parent / "skills" / "hipdnn-exploratory-testing"
SCRIPTS = SKILL / "scripts"
LANES = SKILL / "lanes"
REPO_ROOT = TESTS.parent.parent.parent.parent.parent

# Patterns are assembled from fragments so this file never matches its own rules.
HOME_PATH = "/ho" + "me/"
TICKET_KEY = re.compile(r"\b[A-Z][A-Z0-9]+" + "-" + r"[0-9]+\b")
TICKET_ALLOWED = re.compile(r"\bXT-[0-9]+\b|\bUTF-8\b|\bSHA-256\b")
REVIEW_TAG = re.compile(r"\b[" + "UN" + r"][0-9]+\b")
CORR_TAG = re.compile(r"\b" + "CORR" + "-" + r"[0-9]+\b")

SKIP_DIRS = {"__pycache__"}

COVERED_TREES = (
    "projects/hipdnn/frontend/",
    "projects/hipdnn/backend/",
    "projects/hipdnn/data_sdk/",
    "projects/hipdnn/flatbuffers_sdk/",
    "projects/hipdnn/plugin_sdk/",
    "projects/hipdnn/python/",
    "projects/hipdnn/samples/",
    "projects/hipdnn/docs/",
    "dnn-providers/miopen-provider/",
    "dnn-providers/hipblaslt-provider/",
    "dnn-providers/hip-kernel-provider/",
)


def _load_xt_run():
    spec = importlib.util.spec_from_file_location("xt_run_pkg", SCRIPTS / "xt_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


XT_RUN = _load_xt_run()


def _skill_files():
    out = []
    for root, dirs, files in os.walk(SKILL):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            out.append(Path(root) / name)
    return out


def _scanned_files():
    others = [
        p
        for p in sorted(TESTS.glob("test_exploratory_testing_*.py"))
        if p.name != Path(__file__).name
    ]
    return _skill_files() + others


def _read_lines(path):
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []
    return text.splitlines()


def _git_tracked_files():
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def _parse_start_paths(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    starts = []
    in_start = False
    for ln in lines[1:end]:
        if re.match(r"^start:\s*$", ln):
            in_start = True
            continue
        if in_start:
            m = re.fullmatch(r"\s*-\s+(.*?)\s*", ln)
            if m:
                starts.append(m.group(1).strip("'\""))
            else:
                in_start = False
    return starts


def _runbook_commands():
    text = (SKILL / "RUNBOOK.md").read_text(encoding="utf-8")
    found = {}
    for script, cmd in re.findall(r"\b(xt_[a-z]+\.py)\s+([a-z][a-z0-9-]*)", text):
        found.setdefault(script, set()).add(cmd)
    return found


# --------------------------------------------------------------------------- #
# Leak scans
# --------------------------------------------------------------------------- #


def test_scan_covers_files():
    names = {p.name for p in _scanned_files()}
    assert {
        "SKILL.md",
        "RUNBOOK.md",
        "xt_run.py",
        "test_exploratory_testing_run.py",
    } <= names
    assert Path(__file__).name not in names


def test_no_absolute_home_path():
    hits = [
        f"{p.relative_to(TESTS.parent)}:{lineno}: {line}"
        for p in _scanned_files()
        for lineno, line in enumerate(_read_lines(p), 1)
        if HOME_PATH in line
    ]
    assert not hits, hits


def test_no_ticket_keys():
    hits = []
    for p in _scanned_files():
        for lineno, line in enumerate(_read_lines(p), 1):
            cleaned = TICKET_ALLOWED.sub("", line)
            if TICKET_KEY.search(cleaned):
                hits.append(f"{p.relative_to(TESTS.parent)}:{lineno}: {line}")
    assert not hits, hits


def test_no_review_or_decision_tags():
    hits = [
        f"{p.relative_to(TESTS.parent)}:{lineno}: {line}"
        for p in _scanned_files()
        for lineno, line in enumerate(_read_lines(p), 1)
        if REVIEW_TAG.search(line) or CORR_TAG.search(line)
    ]
    assert not hits, hits


def test_no_private_terms():
    terms_file = os.environ.get("XT_LEAK_TERMS")
    if not terms_file:
        pytest.skip("XT_LEAK_TERMS is not set")
    terms = [
        t.strip().lower()
        for t in Path(terms_file).read_text(encoding="utf-8").splitlines()
        if t.strip()
    ]
    hits = []
    for p in _scanned_files():
        for lineno, line in enumerate(_read_lines(p), 1):
            low = line.lower()
            for term in terms:
                if term in low:
                    hits.append(f"{p.relative_to(TESTS.parent)}:{lineno}: {term}")
    assert not hits, hits


# --------------------------------------------------------------------------- #
# Entry contract and docs consistency
# --------------------------------------------------------------------------- #


def test_entry_contract_matches_argument_hint_and_run_json():
    skill_text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    report_text = (SKILL / "report.md").read_text(encoding="utf-8")

    assert "focus-share" not in skill_text
    assert "focus_share" not in skill_text
    assert "focus-share" not in report_text
    assert "focus_share" not in report_text

    hint_match = re.search(r'^argument-hint:\s*"([^"]+)"', skill_text, re.M)
    assert hint_match is not None
    hint_keys = set(re.findall(r"([a-z][a-z0-9-]*):", hint_match.group(1)))

    section = re.search(
        r"^## Entry contract\n(.*?)(?=^## |\Z)", skill_text, re.M | re.S
    )
    assert section is not None
    table_rows = re.findall(
        r"^\|\s*`([a-z][a-z0-9-]*):`\s*\|\s*`([a-z][a-z0-9_]*)`\s*\|",
        section.group(1),
        re.M,
    )
    assert table_rows
    contract_inputs = {inp for inp, _ in table_rows}
    run_json_keys = {key for _, key in table_rows}

    assert hint_keys == contract_inputs

    run_json_block = re.search(
        r"### `<run-dir>/run\.json`.*?```json\n(.*?)\n```",
        report_text,
        re.S,
    )
    assert run_json_block is not None
    run_schema = json.loads(run_json_block.group(1))
    assert run_json_keys <= set(run_schema)


def test_runbook_names_every_script():
    assert set(_runbook_commands()) == {p.name for p in SCRIPTS.glob("xt_*.py")}


def test_runbook_subcommands_exit_zero_on_help():
    for script, commands in sorted(_runbook_commands().items()):
        for cmd in sorted(commands):
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS / script), cmd, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (script, cmd, proc.stderr)


def test_help_rejects_nonexistent_subcommand():
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "xt_run.py"),
            "nonexistent-subcommand",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_runbook_set_status_phases_are_valid():
    text = (SKILL / "RUNBOOK.md").read_text(encoding="utf-8")
    phases = re.findall(
        r"xt_run\.py\s+set-status\b[^\n]*--phase\s+([a-z][a-z0-9-]*)", text
    )
    assert phases
    for phase in phases:
        assert phase in XT_RUN.VALID_PHASES, phase


def test_report_documents_runner_fetch_exit_zero_on_failed():
    text = (SKILL / "report.md").read_text(encoding="utf-8")
    assert re.search(
        r"`fetch <job>`[^\n]*exits `0` for both `done` and `failed` jobs once valid 7-col `outcomes\.tsv` is written",
        text,
    )


def test_lanes_common_requires_device_health_and_probe_tally():
    text = (LANES / "common.md").read_text(encoding="utf-8")
    for token in (
        "harness::deviceHealthy()",
        '"not run: device fault earlier in this process"',
        "harness::ProbeTally",
        "at least one config",
    ):
        assert token in text, token


def test_gate_reviewer_and_draft_naming():
    gate_text = (SKILL / "roles" / "gate-reviewer.md").read_text(encoding="utf-8")
    for token in ("DeviceHealth", "ProbeTally", "executed"):
        assert token in gate_text, token

    for rel in ("lanes/common.md", "RUNBOOK.md", "report.md"):
        assert "Issue_<lane>_<nn>_<slug>" in (SKILL / rel).read_text(
            encoding="utf-8"
        ), rel


# --------------------------------------------------------------------------- #
# Permanent drift guards
# --------------------------------------------------------------------------- #


def test_lane_briefs_frontmatter_and_ids():
    brief_files = [p for p in sorted(LANES.glob("*.md")) if p.name != "common.md"]
    assert len(brief_files) == 12
    for p in brief_files:
        lines = p.read_text(encoding="utf-8").splitlines()
        assert lines and lines[0].strip() == "---", p.name
        fm = XT_RUN.parse_brief_frontmatter(p)
        assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", fm["id"]), p.name
        assert fm["id"] == p.stem, p.name


def test_lane_paths_forbid_disallowed_patterns():
    briefs = XT_RUN.load_briefs(LANES)
    for lid, fm in briefs.items():
        for glob in fm["paths"]:
            assert not glob.endswith(".cpp"), (lid, glob)
            assert not glob.startswith("projects/miopen"), (lid, glob)
            assert "**/test*/**" not in glob, (lid, glob)
            if "src/engines/" in glob:
                assert len(Path(glob).parts) < 4, (lid, glob)


def test_lane_tracked_file_overlap_is_zero():
    briefs = XT_RUN.load_briefs(LANES)
    tracked = _git_tracked_files()

    for prefix in ("BB_", "WB_"):
        group = {
            lid: fm["paths"] for lid, fm in briefs.items() if lid.startswith(prefix)
        }
        matched = {
            lid: {p for p in tracked if XT_RUN._any_glob(globs, p)}
            for lid, globs in group.items()
        }
        names = sorted(matched)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                overlap = sorted(matched[a] & matched[b])
                assert not overlap, (a, b, overlap[:5])


def test_lane_globs_match_tracked_files_and_start_paths_exist():
    briefs = XT_RUN.load_briefs(LANES)
    tracked = _git_tracked_files()

    for lid, fm in briefs.items():
        for glob in fm["paths"]:
            assert any(XT_RUN.glob_regex(glob).fullmatch(p) for p in tracked), (
                lid,
                glob,
            )

    for p in sorted(LANES.glob("*.md")):
        if p.name == "common.md":
            continue
        for start in _parse_start_paths(p):
            assert (REPO_ROOT / start).exists(), (p.name, start)


def test_default_lanes_cover_all_hipdnn_and_provider_trees():
    briefs = XT_RUN.load_briefs(LANES)
    default_globs = [fm["paths"] for fm in briefs.values() if fm["kind"] != "optional"]
    assert len(default_globs) == 11

    tracked = _git_tracked_files()
    uncovered = []
    for path in tracked:
        if not path.startswith(COVERED_TREES):
            continue
        if XT_RUN.file_weight(path) == 0:
            continue
        if not any(XT_RUN._any_glob(globs, path) for globs in default_globs):
            uncovered.append(path)
    assert not uncovered, uncovered[:10]


def test_scripts_no_coverage_md_or_cross_script_imports():
    script_names = {p.stem for p in SCRIPTS.glob("xt_*.py")} | {"xt_state"}
    for p in sorted(SCRIPTS.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        assert "COVERAGE.md" not in text, p.name

        tree = ast.parse(text, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in script_names, (
                        p.name,
                        alias.name,
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in script_names, (
                    p.name,
                    node.module,
                )


def test_bb_lanes_no_hip_kernel_provider_readme():
    for p in sorted(LANES.glob("BB_*.md")):
        text = p.read_text(encoding="utf-8")
        assert "hip-kernel-provider/README.md" not in text, p.name
