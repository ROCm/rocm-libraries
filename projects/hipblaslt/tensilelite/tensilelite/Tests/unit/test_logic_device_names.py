# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Hermetic tests for the DeviceNames rule of non-chip-ID architectures."""

from typing import Any

import pytest

import tensilelite.logic.valid_logic_change as change
from tensilelite.logic.valid_chip_id import logicDeviceNamesErrors

pytestmark = pytest.mark.unit

_REL = f"projects/hipblaslt/library/{change._LOGIC_MARK}aquavanjaram/gfx942/Equality/x.yaml"


def _dict(arch: str, names: Any) -> dict:
    """Build a minimal dict-format logic document.

    Args:
        arch: ``ArchitectureName``.
        names: ``DeviceNames`` value.

    Returns:
        The document.

    Raises:
        None.
    """
    return {"ArchitectureName": arch, "DeviceNames": names}


def _names(*ids: str) -> list[str]:
    """Spell device IDs the way a logic file lists them.

    Args:
        ids: Hex device IDs.

    Returns:
        ``Device <id>`` strings.

    Raises:
        None.
    """
    return [f"Device {i}" for i in ids]


def _gfx942(*ids: str) -> dict:
    """Build a gfx942 document that declares the given IDs.

    Args:
        ids: Hex device IDs.

    Returns:
        The document.

    Raises:
        None.
    """
    return _dict("gfx942", _names(*ids))


@pytest.mark.parametrize("ids", [("0049", "0050"), ("0049",), ("74a1",), ("0050", "74A1", "74a0")])
def test_a_new_file_may_declare_listed_ids(ids: tuple[str, ...]) -> None:
    """Every ID of a new gfx942 file is in ``GFX_CHIP_IDS`` or ``GFX_LOGIC_DEVICE_IDS``.

    Args:
        ids: Device IDs of the new file.

    Returns:
        None.

    Raises:
        AssertionError: If a listed ID is rejected.
    """
    assert logicDeviceNamesErrors(_gfx942(*ids)) == []


def test_a_new_file_may_not_declare_an_unlisted_id() -> None:
    """An ID that neither list has is an error in a new file.

    Returns:
        None.

    Raises:
        AssertionError: If the unlisted ID passes or the message is wrong.
    """
    errors = logicDeviceNamesErrors(_gfx942("0049", "1234"))
    assert len(errors) == 1
    assert "['1234']" in errors[0] and "GFX_CHIP_IDS" in errors[0]


def test_removing_an_id_is_an_error() -> None:
    """An edit that drops an ID without replacing it fails.

    Returns:
        None.

    Raises:
        AssertionError: If the removal passes or the message is wrong.
    """
    base = _gfx942("0049", "0050")
    assert logicDeviceNamesErrors(_gfx942("0049"), base) == [
        "gfx942 logic removed DeviceNames ['0050']."
    ]
    assert logicDeviceNamesErrors(_dict("gfx942", None), base)


def test_changing_an_id_checks_the_new_one() -> None:
    """A replaced ID is not a removal; the new ID must be listed.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    base = _gfx942("0049", "0050")
    assert logicDeviceNamesErrors(_gfx942("74a1", "0050"), base) == []
    errors = logicDeviceNamesErrors(_gfx942("1234", "0050"), base)
    assert len(errors) == 1 and "['1234']" in errors[0]


def test_adding_an_id_checks_the_new_one() -> None:
    """An added ID must be listed; an old one is not checked again.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    base = _gfx942("0049")
    assert logicDeviceNamesErrors(_gfx942("0049", "74a1"), base) == []
    assert logicDeviceNamesErrors(_gfx942("0049", "1234"), base)
    legacy = _gfx942("0049", "1234")
    assert logicDeviceNamesErrors(legacy, legacy) == []
    assert logicDeviceNamesErrors(_gfx942("0049", "1234", "0050"), legacy) == []


def test_list_format_header_is_read_too() -> None:
    """A list document gives its architecture as a string or a CU mapping.

    Returns:
        None.

    Raises:
        AssertionError: If either list header is misread.
    """
    names = _names("0049", "0050")
    assert logicDeviceNamesErrors([{}, "aquavanjaram", "gfx942", names]) == []
    cu = {"Architecture": "gfx942", "CUCount": 80}
    assert logicDeviceNamesErrors([{}, "aquavanjaram", cu, _names("1234")])
    base = [{}, "aquavanjaram", cu, names]
    assert logicDeviceNamesErrors([{}, "aquavanjaram", cu, _names("0049")], base)


def test_other_architectures_are_left_to_other_rules() -> None:
    """Chip-ID-aware and unlisted architectures, and short documents, pass.

    Returns:
        None.

    Raises:
        AssertionError: If an unlisted architecture is checked.
    """
    assert logicDeviceNamesErrors(_dict("gfx950", ["Device 1234"])) == []
    assert logicDeviceNamesErrors(_dict("gfx1250", [])) == []
    assert logicDeviceNamesErrors(["short"]) == []


def test_change_checks_report_the_device_name_errors() -> None:
    """``logic_change_errors`` runs the rule with the base revision.

    Returns:
        None.

    Raises:
        AssertionError: If an error is missed or an old gap is reported.
    """
    both = _gfx942("0049", "0050")
    one = _gfx942("0049")
    removed = "gfx942 logic removed DeviceNames ['0050']."
    assert removed in change.logic_change_errors(_REL, one, both, False)
    assert removed not in change.logic_change_errors(_REL, one, one, False)
    bad = _gfx942("1234")
    assert any("['1234']" in e for e in change.logic_change_errors(_REL, bad, None, True))
    assert change.file_errors(_REL, both) == change.library_shape_errors(both, _REL)
