# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for geko SolutionUID representation boundaries."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from geko.library.solution_uid import (
    UINT64_MAX,
    decode_solution_uid,
    decode_solution_uid_column,
    encode_solution_uid,
    load_solution_uid_index,
)


@pytest.mark.parametrize(
    ("solution_uid", "encoded_uid"),
    [(0, "0u0"), (61, "0uz"), (62, "0u10"), (UINT64_MAX, "0uLygHa16AHYF")],
)
def test_solution_uid_codec_round_trip(
    solution_uid: int,
    encoded_uid: str,
) -> None:
    """Round-trip representative SolutionUID values.

    Args:
        solution_uid: Numeric UID under test.
        encoded_uid: Expected canonical representation.

    Returns:
        None.

    Raises:
        AssertionError: If either codec direction returns an unexpected value.
    """
    assert encode_solution_uid(solution_uid) == encoded_uid
    assert decode_solution_uid(encoded_uid) == solution_uid


@pytest.mark.parametrize("encoded_uid", ["0u00", "0u0ABC", "0u+", "7", "0"])
def test_decode_solution_uid_rejects_noncanonical_text(encoded_uid: str) -> None:
    """Reject malformed or noncanonical text representations.

    Args:
        encoded_uid: Invalid representation under test.

    Returns:
        None.

    Raises:
        AssertionError: If invalid text is accepted.
    """
    with pytest.raises(ValueError):
        decode_solution_uid(encoded_uid)


def test_decode_solution_uid_column_decodes_each_value() -> None:
    """A column of UID text decodes in order.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a value decodes wrongly or out of order.
    """
    assert decode_solution_uid_column(["0u3E", "0uz"], "results.csv") == [200, 61]


@pytest.mark.parametrize("value", [7, "7"])
def test_decode_solution_uid_column_says_index_data_must_be_benchmarked_again(
    value: object,
) -> None:
    """A solution index left from older data fails with the source and what to do.

    Args:
        value: A solution index, as an int or as text.

    Returns:
        None.

    Raises:
        AssertionError: If the message lacks the source, the value or the hint.
    """
    with pytest.raises(ValueError, match=rf"results.csv: solutionUid {value!r} .*benchmarked again"):
        decode_solution_uid_column(["0u3E", value], "results.csv")


def test_load_solution_uid_index_decodes_match_table_keys(tmp_path: Path) -> None:
    """Decode MatchTable keys to integer identities immediately.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If MatchTable keys remain strings or locations change.
    """
    path = tmp_path / "MatchTable.yaml"
    path.write_text(yaml.safe_dump({"0u3E": ["logic.yaml", 4]}), encoding="utf-8")
    assert load_solution_uid_index(path) == {200: ("logic.yaml", 4)}


@pytest.mark.parametrize("content", [{3: ["logic.yaml", 4]}, {"7": ["logic.yaml", 4]}])
def test_load_solution_uid_index_rejects_index_keyed_table(
    tmp_path: Path, content: dict
) -> None:
    """A MatchTable keyed by solution index is rejected with a regenerate hint.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        content: MatchTable keyed by an integer or a plain numeric string.

    Returns:
        None.

    Raises:
        AssertionError: If the table is accepted or the message lacks the hint.
    """
    path = tmp_path / "MatchTable.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="not a SolutionUID.*regenerate"):
        load_solution_uid_index(path)


def test_load_solution_uid_index_requires_a_file(tmp_path: Path) -> None:
    """A missing MatchTable raises ``FileNotFoundError``.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``FileNotFoundError`` is raised.
    """
    with pytest.raises(FileNotFoundError):
        load_solution_uid_index(tmp_path / "missing.yaml")


def test_load_solution_uid_index_requires_a_mapping(tmp_path: Path) -> None:
    """A MatchTable that is not a mapping raises ``ValueError``.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    path = tmp_path / "MatchTable.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a mapping"):
        load_solution_uid_index(path)


@pytest.mark.parametrize("solution_uid", [-1, UINT64_MAX + 1])
def test_encode_solution_uid_rejects_out_of_range_values(solution_uid: int) -> None:
    """Values outside uint64 cannot be encoded.

    Args:
        solution_uid: Out-of-range integer.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError, match="out of range"):
        encode_solution_uid(solution_uid)


def test_decode_solution_uid_rejects_a_value_above_uint64() -> None:
    """Text that decodes above uint64 is rejected.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    too_big = encode_solution_uid(UINT64_MAX)[:-1] + "z"

    with pytest.raises(ValueError, match="out of range"):
        decode_solution_uid(too_big)


def test_module_falls_back_to_the_python_yaml_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``CSafeLoader`` the module uses ``yaml.SafeLoader``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the fallback loader is not used.
    """
    import importlib

    import geko.library.solution_uid as module

    monkeypatch.delattr(yaml, "CSafeLoader", raising=False)
    try:
        reloaded = importlib.reload(module)
        assert reloaded.SafeLoader is yaml.SafeLoader
    finally:
        monkeypatch.undo()
        importlib.reload(module)


def _checkout_solution_id_gen():
    """Load this checkout's ``tensilelite/SolutionIdGen.py`` by path.

    By path, so a test that installs a stand-in ``tensilelite.SolutionIdGen``
    cannot replace the codec this one compares against.

    Args:
        None.

    Returns:
        The loaded module.

    Raises:
        FileNotFoundError: If the checkout has no ``SolutionIdGen.py``.
    """
    path = Path(__file__).resolve().parents[3] / "tensilelite" / "tensilelite" / "SolutionIdGen.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("_checkout_solution_id_gen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PARITY_VALUES = [0, 1, 61, 62, 200, 3843, 3844, 366086900597401295, UINT64_MAX - 1, UINT64_MAX]
_PARITY_BAD_TEXT = ["", "0", "3E", "0u", "1u3E", "0x3E", "0u03E", "0u3-", "0u 3", "0uLygHa16AHYG"]


def test_codec_matches_tensilelite_solution_id_gen() -> None:
    """Geko's copy of the codec gives the same text and errors as TensileLite's.

    Geko keeps its own copy so that reading results does not need TensileLite;
    this keeps the two from drifting.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the two codecs disagree on a value or on bad text.
    """
    reference = _checkout_solution_id_gen()
    for value in _PARITY_VALUES:
        text = reference.encode_solution_uid(value)
        assert encode_solution_uid(value) == text
        assert decode_solution_uid(text) == reference.decode_solution_uid(text) == value
        assert decode_solution_uid(text.replace("0u", "0U", 1)) == value
    for text in _PARITY_BAD_TEXT:
        with pytest.raises(ValueError):
            reference.decode_solution_uid(text)
        with pytest.raises(ValueError):
            decode_solution_uid(text)
