# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Helpers that other modules call have public names; each private name is an alias of one."""

import pytest

from .. import scheduler, scoring
from ..advisor import engine, library

ALIASES = [
    (library, "_fresh_uids", "fresh_uids"),
    (engine, "_matrix", "model_matrix"),
    (engine, "_uids", "kernel_uids"),
    (scheduler, "_reserve_devices", "reserve_devices"),
    (scoring, "_checkout", "checkout"),
]


@pytest.mark.parametrize(
    "module, former, public",
    ALIASES,
    ids=[f"{module.__name__}.{new}" for module, _, new in ALIASES],
)
def test_a_former_name_is_the_public_one(module, former, public):
    assert getattr(module, former) is getattr(module, public)
