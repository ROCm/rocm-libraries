# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os

import pytest

from ..schema import SchemaError, atomic_write, decode, edit_id, encode, validate_candidates
from .cases import candidates, edit


def test_canonical_bytes():
    data = '{\n  "a": "µs",\n  "b": true\n}\n'.encode("utf-8")
    assert encode({"b": True, "a": "µs"}) == data
    assert decode(data) == {"a": "µs", "b": True}
    with pytest.raises(ValueError):
        encode(float("nan"))


@pytest.mark.parametrize("value", [b'[{"m": 1, "m": 2}]', b"NaN", b"-Infinity", b"1e400"])
def test_ambiguous_json(value):
    with pytest.raises(SchemaError):
        decode(value)


def test_edit_id_matches_tensilelite():
    source = {"logic_sha256": "ab" * 32, "edit_id_scheme": "logic-row-v1"}
    edit = {"exact_index": 3, "solution_index": 1, "param": "GlobalSplitU", "from": 4, "to": 1}
    expected = "f128c247ff848f52ea4f36a0d37294175ccf66db7488b4d62be22b0af586e031"
    assert edit_id(edit, source) == expected
    assert edit_id(dict(edit, kernel_name="not part of the ID"), source) == expected


@pytest.mark.parametrize("scheme", [None, "", "logic-row-v2"])
def test_only_marked_logical_ids(scheme):
    plan = candidates(edit())
    plan["source"]["edit_id_scheme"] = scheme
    with pytest.raises(SchemaError, match="edit ID scheme"):
        validate_candidates(plan)
    del plan["source"]["edit_id_scheme"]
    with pytest.raises(SchemaError, match="missing field edit_id_scheme"):
        validate_candidates(plan)


@pytest.mark.parametrize(
    "key,value",
    [
        ("solution_index", True),
        ("solution_id", ""),
        ("exact_index", -1),
        ("direction", "addition"),
        ("legal", 1),
        ("runtime_expressible", None),
        ("param", "unknown"),
        ("to", True),
        ("derived_changes", {"problem": [2]}),
        ("reject_reasons", "invalid"),
        ("active_signature", "invalid"),
    ],
)
def test_invalid_edit_even_with_matching_id(key, value):
    plan = candidates(edit(**{key: value}))
    with pytest.raises(SchemaError):
        validate_candidates(plan)


def test_check_logical_identity_and_uniqueness():
    plan = candidates(edit(), edit())
    with pytest.raises(SchemaError, match="duplicate"):
        validate_candidates(plan)
    plan["edits"][0]["exact_index"] += 1
    with pytest.raises(SchemaError, match="canonical edit"):
        validate_candidates(plan)


@pytest.mark.parametrize("units", [False, 0, -2, 38.0])
def test_invalid_compute_units(units):
    with pytest.raises(SchemaError, match="compute_units"):
        validate_candidates(dict(candidates(), compute_units=units))


@pytest.mark.parametrize("path", ["../logic.yaml", "/logic.yaml", "C:\\logic.yaml", "logic.txt"])
def test_invalid_logic_path(path):
    plan = candidates()
    plan["source"]["logic_file"] = path
    with pytest.raises(SchemaError, match="repository-relative"):
        validate_candidates(plan)


def test_atomic_write_respects_existing_destination(tmp_path):
    path = tmp_path / "cache"
    atomic_write(path, b"first", overwrite=False)
    with pytest.raises(FileExistsError):
        atomic_write(path, b"second", overwrite=False)
    assert path.read_bytes() == b"first"
    atomic_write(path, b"third", overwrite=True)
    assert path.read_bytes() == b"third"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("overwrite", [True, False])
def test_atomic_write_cleans_up_on_failure(tmp_path, monkeypatch, overwrite):
    path = tmp_path / "report"

    def fail(_):
        assert not path.exists()
        raise OSError("flush failed")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="flush failed"):
        atomic_write(path, b"data", overwrite=overwrite)
    assert not list(tmp_path.iterdir())
