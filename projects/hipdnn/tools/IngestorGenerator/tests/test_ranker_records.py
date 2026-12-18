# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""tools/ranker_records.py: marking a ``trained_codegen`` record stale in place, and the
report a release checks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

from codegen.config_loader import load_config

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "tools"))

import ranker_records  # noqa: E402
from ranker_records import Record, mark_entry_stale  # noqa: E402

_OLD = "ab" * 32
_OTHER = "cd" * 32
_SINCE = "0123456789ab"
_UHD = "11111111-2222-4333-8444-555555555555"

_ENGINE_TEXT = f"""\
engine:
  name: hipkernel:Example
  # a comment the edit keeps
  trained_codegen:
    gfx942:
      llvm_flavor: llvm24
      sha256: {_OLD}
      trained_at: 76edde2ef049
      basis: revalidated
    gfx950:
      llvm_flavor: llvm24
      sha256: {_OTHER}
      trained_at: 76edde2ef049
      basis: retrained
other:
  gfx942:
    sha256: {_OLD}
    basis: retrained
"""


def test_only_the_arch_and_value_named_are_marked():
    text, marked = mark_entry_stale(_ENGINE_TEXT, "gfx942", _OLD, _SINCE)
    assert marked == 1
    raw = yaml.safe_load(text)
    assert raw["engine"]["trained_codegen"]["gfx942"] == {
        "llvm_flavor": "llvm24",
        "sha256": _OLD,
        "trained_at": "76edde2ef049",
        "basis": "stale",
        "stale_since": _SINCE,
    }
    assert raw["engine"]["trained_codegen"]["gfx950"]["basis"] == "retrained"
    assert raw["other"]["gfx942"]["basis"] == "retrained"
    assert "# a comment the edit keeps" in text
    assert len(text.splitlines()) == len(_ENGINE_TEXT.splitlines()) + 1


def test_an_entry_already_stale_is_left_alone():
    text, _ = mark_entry_stale(_ENGINE_TEXT, "gfx942", _OLD, _SINCE)
    again, marked = mark_entry_stale(text, "gfx942", _OLD, "fedcba987654")
    assert (again, marked) == (text, 0)


def test_another_arch_or_value_marks_nothing():
    assert mark_entry_stale(_ENGINE_TEXT, "gfx950", _OLD, _SINCE)[1] == 0
    assert mark_entry_stale(_ENGINE_TEXT, "gfx942", _OTHER, _SINCE)[1] == 0


def test_a_slot_record_and_a_top_level_record_are_marked():
    slot = f"""\
slots:
- name: main
  trained_codegen:
    gfx942:
      llvm_flavor: llvm24
      sha256: {_OLD}
      trained_at: 9536c09500f4
      basis: re-recorded
"""
    text, marked = mark_entry_stale(slot, "gfx942", _OLD, _SINCE)
    assert marked == 1
    assert yaml.safe_load(text)["slots"][0]["trained_codegen"]["gfx942"]["basis"] == (
        "stale"
    )
    top = f"""\
trained_codegen:
  gfx942:
    llvm_flavor: llvm24
    sha256: {_OLD}
    trained_at: 9536c09500f4
    basis: re-recorded
"""
    text, marked = mark_entry_stale(top, "gfx942", _OLD, _SINCE)
    assert marked == 1
    assert yaml.safe_load(text)["trained_codegen"]["gfx942"]["stale_since"] == _SINCE


def _bound_config(config_path, tmp_path: Path) -> Path:
    raw = yaml.safe_load(config_path("scale_add.yaml").read_text())
    raw["engine"]["heuristics"] = {"sort_kernel_catalog": {"gfx950": [_UHD]}}
    raw["engine"]["trained_catalog_sha256"] = {"gfx950": _OTHER}
    raw["engine"]["trained_codegen"] = {
        "gfx950": {
            "llvm_flavor": "llvm24",
            "sha256": _OLD,
            "trained_at": "76edde2ef049",
            "basis": "revalidated",
        }
    }
    path = tmp_path / "scale_add.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_marking_edits_the_config_and_notes_the_model(config_path, tmp_path):
    path = _bound_config(config_path, tmp_path)
    twin = tmp_path / "scale_add.engine.yaml"
    twin.write_text(path.read_text())
    bundle = tmp_path / "bundle"
    note = (
        bundle / "heuristics" / "ued" / "sort_kernel_catalog" / "gfx950" / "TRAINING.md"
    )
    note.parent.mkdir(parents=True)
    note.write_text("# How this ranker was trained\n")
    config = load_config(path)
    record = Record(
        path,
        config.engine.name,
        None,
        "gfx950",
        config.engine.trained_codegen["gfx950"],
        (),
        bundle,
    )
    changed = ranker_records.mark_stale(
        record, _SINCE, "Kernel code changed", _OTHER, files=[path, twin]
    )
    assert changed == [path, twin, note]
    entry = load_config(path).engine.trained_codegen["gfx950"]
    assert (entry["basis"], entry["stale_since"], entry["sha256"]) == (
        "stale",
        _SINCE,
        _OLD,
    )
    assert twin.read_text() == path.read_text()
    # written as UTF-8 whatever the locale's encoding
    text = note.read_bytes().decode("utf-8")
    assert f"## Stale since `{_SINCE}`" in text
    assert "Kernel code changed." in text
    assert "…" in text


def test_marking_a_record_its_config_does_not_hold_is_refused(config_path, tmp_path):
    path = _bound_config(config_path, tmp_path)
    config = load_config(path)
    record = Record(
        path,
        config.engine.name,
        None,
        "gfx950",
        {**config.engine.trained_codegen["gfx950"], "sha256": _OTHER},
        (),
        tmp_path,
    )
    with pytest.raises(ValueError, match="no engine.trained_codegen.gfx950"):
        ranker_records.mark_stale(record, _SINCE, "x", files=[path])


def _record(basis: str, **extra) -> Record:
    entry = {"llvm_flavor": "llvm24", "sha256": _OLD, "trained_at": _SINCE}
    return Record(
        Path("c.yaml"),
        "hipkernel:E",
        None,
        "gfx942",
        {**entry, "basis": basis, **extra},
        (),
        Path("b"),
    )


def test_the_release_report_fails_only_on_a_stale_record(monkeypatch, capsys):
    monkeypatch.setattr(ranker_records, "records", lambda: [_record("revalidated")])
    assert ranker_records.main(["report", "--fail-on-stale"]) == 0
    stale = _record("stale", stale_since=_SINCE)
    monkeypatch.setattr(ranker_records, "records", lambda: [stale])
    assert ranker_records.main(["report"]) == 0
    assert ranker_records.main(["report", "--fail-on-stale"]) == 1
    assert f"stale since {_SINCE}" in capsys.readouterr().out


def test_marking_by_hand_needs_a_reason_and_both_names(monkeypatch):
    monkeypatch.setattr(ranker_records, "records", lambda: [_record("revalidated")])
    base = ["mark-stale", "--since", _SINCE]
    assert ranker_records.main([*base, "--engine", "hipkernel:E"]) == 2
    assert (
        ranker_records.main([*base, "--engine", "hipkernel:E", "--arch", "gfx942"]) == 2
    )


def test_marking_with_no_kdp_pulled_is_unusable_input(monkeypatch, capsys):
    monkeypatch.setattr(ranker_records, "records", lambda: [_record("revalidated")])
    monkeypatch.setattr(ranker_records, "shipped_fingerprint", lambda r: None)
    assert ranker_records.main(["mark-stale", "--since", _SINCE]) == 2
    captured = capsys.readouterr()
    assert "no moved codegen fingerprint" not in captured.out
    assert "dvc pull" in captured.err


def test_marking_names_the_records_it_could_not_check(monkeypatch, capsys):
    checked, unchecked = _record("revalidated"), _record("retrained")
    monkeypatch.setattr(ranker_records, "records", lambda: [checked, unchecked])
    monkeypatch.setattr(
        ranker_records,
        "shipped_fingerprint",
        lambda r: _OLD if r is checked else None,
    )
    assert ranker_records.main(["mark-stale", "--since", _SINCE]) == 0
    assert "1 record(s) not checked" in capsys.readouterr().out
    # the count is printed even when a moved record is found
    monkeypatch.setattr(
        ranker_records,
        "shipped_fingerprint",
        lambda r: _OTHER if r is checked else None,
    )
    assert ranker_records.main(["mark-stale", "--since", _SINCE, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would mark stale" in out
    assert "1 record(s) not checked" in out


@pytest.mark.parametrize(
    "record",
    ranker_records.records(),
    ids=lambda r: f"{r.config.stem}-{r.owner}-{r.arch}",
)
def test_every_shipped_record_can_be_marked_where_it_lives(record):
    """The text edit finds each shipped record in its selection config, its engine
    config, and, for a slot generated from one, the source file: a layout it cannot edit
    fails here, not when a record has to be marked."""
    holders = []
    for path in ranker_records.record_files():
        _, marked = mark_entry_stale(
            path.read_text(), record.arch, record.entry["sha256"], _SINCE
        )
        assert marked <= 1, path
        if marked:
            holders.append(path.name)
    if record.stale:
        return
    assert record.config.name in holders
    engine_yaml = record.config.with_suffix(".engine.yaml")
    if engine_yaml.is_file():
        assert engine_yaml.name in holders
