# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""PLAIN_LAUNCH sets PlainLaunch on the DirectStoreEpilogue twins and adds no group."""

from pathlib import Path
from typing import Any, Dict, List

import pytest

from tests.config_generator.test_direct_store_epilogue_space import KEY as STORE_KEY
from tests.config_generator.test_direct_store_epilogue_space import (
    _is_twin,
    _mi_groups,
    _others,
    _space,
)

PLAIN_KEY = "PlainLaunch"
PLAIN_CONFIG = {"DIRECT_STORE_EPILOGUE": True, "EPILOGUES": False}


@pytest.fixture(scope="module")
def spaces(tmp_path_factory) -> Dict[str, Dict[str, Any]]:
    """The DirectStoreEpilogue space with PLAIN_LAUNCH off and on."""
    tmp_path = tmp_path_factory.mktemp("plain_launch")
    return {
        "off": _space(tmp_path, "off", {**PLAIN_CONFIG, "PLAIN_LAUNCH": False}),
        "on": _space(tmp_path, "on", {**PLAIN_CONFIG, "PLAIN_LAUNCH": True}),
    }


def _describe(groups: List[Dict[str, Any]]) -> List[list]:
    return [
        sorted(
            (name, str(param.values), param.active, str(sorted(param.metadata.items())))
            for name, param in group.items()
        )
        for group in groups
    ]


@pytest.mark.cg_components
def test_knob_off_is_byte_identical_to_a_space_without_the_key(spaces, tmp_path: Path) -> None:
    absent = _space(tmp_path, "absent", PLAIN_CONFIG)
    assert _describe(_mi_groups(spaces["off"])) == _describe(_mi_groups(absent))
    assert not any(PLAIN_KEY in group for group in _mi_groups(spaces["off"]))


@pytest.mark.cg_components
def test_knob_on_marks_every_twin_and_no_other_group(spaces) -> None:
    groups = _mi_groups(spaces["on"])
    twins = [group for group in groups if _is_twin(group)]
    assert twins
    for group in groups:
        assert (PLAIN_KEY in group) == _is_twin(group)
    for twin in twins:
        assert twin[PLAIN_KEY].values == [True]
        assert twin["MatrixInstruction"].metadata[PLAIN_KEY] is True
        assert twin["MatrixInstruction"].metadata[STORE_KEY] is True


@pytest.mark.cg_components
def test_knob_on_keeps_the_group_count_and_the_other_fork_params(spaces) -> None:
    assert len(_mi_groups(spaces["on"])) == len(_mi_groups(spaces["off"]))
    assert _others(spaces["on"]) == _others(spaces["off"])


@pytest.mark.cg_components
def test_plain_launch_is_never_a_flat_fork_param(spaces) -> None:
    assert PLAIN_KEY not in spaces["on"]


@pytest.mark.cg_components
def test_plain_launch_without_direct_store_adds_nothing(tmp_path: Path) -> None:
    groups = _mi_groups(_space(tmp_path, "no_store", {"EPILOGUES": False, "PLAIN_LAUNCH": True}))
    assert not any(PLAIN_KEY in group for group in groups)
