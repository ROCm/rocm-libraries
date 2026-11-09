# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Hermetic tests for the DeviceNames rule of non-chip-ID architectures."""

import pytest

import tensilelite.logic.valid_logic_change as change
from tensilelite.logic.valid_chip_id import logicDeviceNamesErrors

pytestmark = pytest.mark.unit


def _dict(arch: str, names: object) -> dict:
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


def test_gfx942_logic_declares_both_device_names() -> None:
    """gfx942 needs Device 0049 and Device 0050, in any order.

    Returns:
        None.

    Raises:
        AssertionError: If a complete list fails or a partial one passes.
    """
    assert logicDeviceNamesErrors(_dict("gfx942", ["Device 0050", "Device 0049"])) == []
    assert logicDeviceNamesErrors(_dict("gfx942", ["Device 0049"])) == [
        "gfx942 logic must declare DeviceNames ['0049', '0050']; found ['0049']."
    ]
    assert logicDeviceNamesErrors(_dict("gfx942", None))


def test_list_format_header_is_read_too() -> None:
    """A list document gives its architecture as a string or a CU mapping.

    Returns:
        None.

    Raises:
        AssertionError: If either list header is misread.
    """
    names = ["Device 0049", "Device 0050"]
    assert logicDeviceNamesErrors([{}, "aquavanjaram", "gfx942", names]) == []
    cu = {"Architecture": "gfx942", "CUCount": 80}
    assert logicDeviceNamesErrors([{}, "aquavanjaram", cu, ["Device 0049"]])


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


def test_changed_file_reports_a_device_name_the_change_drops() -> None:
    """Dropping Device 0050 from an edited gfx942 file fails; an old gap does not.

    Returns:
        None.

    Raises:
        AssertionError: If the dropped ID passes or the old gap fails.
    """
    rel = f"projects/hipblaslt/library/{change._LOGIC_MARK}aquavanjaram/gfx942/Equality/x.yaml"
    both = _dict("gfx942", ["Device 0049", "Device 0050"])
    one = _dict("gfx942", ["Device 0049"])
    message = "gfx942 logic must declare DeviceNames ['0049', '0050']; found ['0049']."
    assert message in change.logic_change_errors(rel, one, both, False)
    assert message not in change.logic_change_errors(rel, one, one, False)
    assert message in change.logic_change_errors(rel, one, None, True)
    assert change.file_errors(rel, both) == change.library_shape_errors(both, rel)
