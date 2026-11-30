# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dropout dump kernel on gfx942: the dump equals the keep mask bit for bit
(check in ``_dropout_dump_gpu``)."""

from __future__ import annotations

import pytest
from rocke.tests.gpu import current_device_arch_in

from ._dropout_dump_gpu import CASES, check_dump

pytestmark = pytest.mark.gpu

_ARCH = "gfx942"


@pytest.fixture
def gfx942():
    current_device_arch_in((_ARCH,), "the gfx942 dropout dump kernel")


@pytest.mark.parametrize("case", [pytest.param(c, id=c.name) for c in CASES])
def test_dump_bit_exact(gfx942, case):
    check_dump(case, _ARCH)
