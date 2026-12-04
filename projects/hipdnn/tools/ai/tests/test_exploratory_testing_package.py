# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Package-level tests for the hipdnn-exploratory-testing skill.

A leak scan over the skill tree and the other exploratory-testing test files, the match between the
entry contract in SKILL.md and the PIN.md keys in report.md, and the match between the script
subcommands RUNBOOK.md names and what each script's `--help` lists.

This file is excluded from the leak scan and builds its patterns by concatenation, so it does not
match them itself.
"""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SKILL = TESTS.parent / "skills" / "hipdnn-exploratory-testing"
SCRIPTS = SKILL / "scripts"

_FX = TESTS / "test_exploratory_testing_fixtures.py"
_spec = importlib.util.spec_from_file_location("xt_fixtures", _FX)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

# Patterns are assembled from fragments so this file never contains a match.
HOME_PATH = "/ho" + "me/"
TICKET_KEY = re.compile(r"\b[A-Z][A-Z0-9]+" + "-" + r"[0-9]+\b")
TICKET_ALLOWED = re.compile(r"\bXT-[0-9]+\b|\bUTF-8\b|\bSHA-256\b")
REVIEW_TAG = re.compile(r"\b[" + "UN" + r"][0-9]+\b")

# PIN keys that the orchestrator derives or records; every other key is an entry-contract input.
DERIVED_PIN_KEYS = {
    "run",
    "window-start",
    "window-note",
    "describe",
    "install-flags",
    "therock-revision",
}

SKIP_DIRS = {"__pycache__"}


def skill_files():
    out = []
    for path in sorted(SKILL.rglob("*")):
        if path.is_dir() or SKIP_DIRS & set(path.parts):
            continue
        out.append(path)
    return out


def scanned_files():
    others = [
        p
        for p in sorted(TESTS.glob("test_exploratory_testing_*.py"))
        if p.name != Path(__file__).name
    ]
    return skill_files() + others


def read_lines(path):
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []
    return text.splitlines()


def test_scan_covers_files():
    names = {p.name for p in scanned_files()}
    assert {"SKILL.md", "RUNBOOK.md", "xt_state.py"} <= names
    assert "test_exploratory_testing_state.py" in names
    assert Path(__file__).name not in names


def test_no_absolute_home_path():
    hits = [
        f"{p}:{n}"
        for p in scanned_files()
        for n, line in enumerate(read_lines(p), 1)
        if HOME_PATH in line
    ]
    assert not hits, hits


def test_no_ticket_keys():
    hits = []
    for p in scanned_files():
        for n, line in enumerate(read_lines(p), 1):
            rest = TICKET_ALLOWED.sub("", line)
            if TICKET_KEY.search(rest):
                hits.append(f"{p}:{n}")
    assert not hits, hits


def test_no_review_or_decision_tags():
    hits = [
        f"{p}:{n}"
        for p in scanned_files()
        for n, line in enumerate(read_lines(p), 1)
        if REVIEW_TAG.search(line)
    ]
    assert not hits, hits


def test_no_private_terms():
    terms_file = os.environ.get("XT_LEAK_TERMS")
    if not terms_file:
        pytest.skip("XT_LEAK_TERMS is not set")
    terms = [
        t.strip().lower()
        for t in Path(terms_file).read_text(encoding="utf-8").splitlines()
        if t.strip() and not t.strip().startswith("#")
    ]
    assert terms, "terms file is empty"
    hits = [
        f"{p}:{n}: {term}"
        for p in scanned_files()
        for n, line in enumerate(read_lines(p), 1)
        for term in terms
        if term in line.lower()
    ]
    assert not hits, hits


def table_first_cells(text, heading):
    """First-column cells of the pipe-table rows under the `## <heading>` section."""
    section = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.M | re.S
    )
    assert section, f"no section {heading!r}"
    cells = []
    for line in section.group(1).splitlines():
        if not line.startswith("|"):
            continue
        cell = line.strip("|").split("|")[0].strip()
        if (
            cell
            and not set(cell) <= {"-", " ", ":"}
            and cell != "Input"
            and cell != "Key"
        ):
            cells.append(cell)
    return cells


def entry_inputs():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    names = set()
    for cell in table_first_cells(text, "Entry contract"):
        for token in re.findall(r"`([^`]+)`", cell):
            assert token.endswith(":"), f"input {token!r} lacks a trailing colon"
            names.add(token[:-1].lower())
    return names, text


def pin_keys():
    text = (SKILL / "report.md").read_text(encoding="utf-8")
    keys = set()
    for cell in table_first_cells(text, "PIN.md"):
        keys.update(re.findall(r"`([^`]+)`", cell))
    return keys


def test_entry_contract_matches_pin_keys():
    inputs, _ = entry_inputs()
    keys = pin_keys()
    assert {"lanes", "runners"} <= inputs
    assert inputs <= keys, sorted(inputs - keys)
    assert keys - DERIVED_PIN_KEYS <= inputs, sorted(keys - DERIVED_PIN_KEYS - inputs)


def test_argument_hint_names_every_input():
    inputs, text = entry_inputs()
    hint = re.search(r'^argument-hint: "(.*)"$', text, re.M)
    assert hint
    for name in inputs:
        assert f"{name}:" in hint.group(1).lower(), name


def help_text(script, command=None):
    argv = [sys.executable, str(SCRIPTS / script)]
    if command is not None:
        argv.append(command)
    argv.append("--help")
    return subprocess.run(argv, capture_output=True, text=True, check=True).stdout


def runbook_commands():
    text = (SKILL / "RUNBOOK.md").read_text(encoding="utf-8")
    found = {}
    for m in re.finditer(r"\b(xt_[a-z]+\.py)\s+([a-z][a-z-]*)\b", text):
        found.setdefault(m.group(1), set()).add(m.group(2))
    return found


def test_runbook_names_every_script():
    assert set(runbook_commands()) == {p.name for p in SCRIPTS.glob("xt_*.py")}


def test_runbook_subcommands_are_in_script_help():
    for script, commands in runbook_commands().items():
        for command in commands:
            out = help_text(script, command)
            assert "usage:" in out.lower(), (script, command)
            assert command in out.splitlines()[0], (script, command)


def test_help_text_rejects_nonexistent_subcommand():
    script = "xt_gate.py"
    assert "usage" in help_text(script).lower()
    with pytest.raises(subprocess.CalledProcessError):
        help_text(script, "usage")


def test_runbook_uses_the_subcommands_that_keep_state_consistent():
    found = runbook_commands()
    assert {"wave", "lane-state", "add-lane"} <= found["xt_allocate.py"]
    assert "merge-focus" in found["xt_scope.py"]
    assert {"verdict", "dispose", "progress", "reconcile"} <= found["xt_gate.py"]
    assert "known-blackbox" in found["xt_ledger.py"]
    text = (SKILL / "RUNBOOK.md").read_text(encoding="utf-8")
    for needle in (
        "describe <run-dir> <runner> --record",
        "<run-dir>/lanes/SMOKE",
        "lane-state <run-dir> <lane> idle",
        "lane-state <run-dir> <lane> testing --agent",
        "--arch <arch>",
    ):
        assert needle in text, needle
    assert "build-lane.sh" not in text  # the runner builds the smoke lane


def test_scouts_write_one_focus_file_per_group():
    scout = (SKILL / "roles" / "scout.md").read_text(encoding="utf-8")
    assert "scope/focus-<group>.md" in scout
    for group in ("API", "Ops", "Code", "Fuzz"):
        assert f"focus-{group}.md" in (SKILL / "RUNBOOK.md").read_text(encoding="utf-8")


def test_every_table_column_list_lives_in_xt_state():
    """`report.md` says no other script defines a parser or a column list."""
    pattern = re.compile(r"_COLS\s*=")
    offenders = [
        p.name
        for p in SCRIPTS.glob("xt_*.py")
        if p.name != "xt_state.py" and pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert not offenders, offenders
    parsers = re.compile(r"^def (parse|write)_[a-z_]+\(", re.M)
    offenders = [
        p.name
        for p in SCRIPTS.glob("xt_*.py")
        if p.name != "xt_state.py" and parsers.search(p.read_text(encoding="utf-8"))
    ]
    assert not offenders, offenders


def runbook_status_values():
    """The backticked `cycle ...` STATUS values the runbook sets, placeholders filled in."""
    text = " ".join((SKILL / "RUNBOOK.md").read_text(encoding="utf-8").split())
    numbers = {"<N+1>": "2", "<N>": "2", "<k+1>": "4", "<k>": "3"}
    values = set()
    for value in re.findall(r"`(cycle [^`]+)`", text):
        for placeholder, number in numbers.items():
            value = value.replace(placeholder, number)
        values.add(value)
    return values


def test_every_runbook_status_value_parses():
    xt = fx.load_xt("xt_state")
    values = runbook_status_values()
    assert values
    for value in sorted(values):
        xt.parse_status(value)
