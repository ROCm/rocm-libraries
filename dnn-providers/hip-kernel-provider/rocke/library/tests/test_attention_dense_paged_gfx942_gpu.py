# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Torch-free on-GPU checks of the gfx942 dense kernel's paged K/V.

The CI GPU lane has no torch, so the paged cases of
``test_attention_dense_gfx942_numeric.py`` skip there. This file launches the spec
unpinned dispatch serves for each paged request from numpy arrays and checks it
against the float64 reference over the pages the block table names (cases, cache,
launch and checks in ``_dense_paged_gpu_common``, shared with the gfx950 lane).

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_dense_paged_gfx942_gpu.py

Set ``ROCKE_REQUIRE_GFX942=1`` to fail instead of skip without a gfx942.
"""

from __future__ import annotations

import pytest

from _dense_paged_gpu_common import CASES, run_case
from kernels.gfx942 import attention_dense
from rocke.tests.gpu import current_device_arch_in

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def gfx942():
    current_device_arch_in(("gfx942",), subject="the gfx942 dense paged lane")


@pytest.mark.parametrize("case", list(CASES))
def test_paged_launch_matches_the_reference(case):
    run_case(case, attention_dense, "gfx942", "gfx942_dense")
