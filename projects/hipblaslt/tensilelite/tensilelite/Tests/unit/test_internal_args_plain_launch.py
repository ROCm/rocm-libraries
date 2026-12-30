# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the plainLaunch flag of Contractions.InternalArgsSupport."""

import pytest

from tensilelite.Common.GlobalParameters import defaultInternalSupportParams
from tensilelite.Contractions import InternalArgsSupport

pytestmark = pytest.mark.unit


def _state(**solution_state):
    solution_state["InternalSupportParams"] = dict(defaultInternalSupportParams)
    return InternalArgsSupport.FromOriginalState(solution_state).state()


@pytest.mark.parametrize("plain_launch", [False, True])
def test_state_emits_plain_launch_only_when_set(plain_launch):
    state = _state(PlainLaunch=plain_launch)
    assert state.get("plainLaunch") is (True if plain_launch else None)


def test_state_of_an_ordinary_kernel_has_no_plain_launch_key():
    assert "plainLaunch" not in _state()
