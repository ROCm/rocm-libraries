# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU checks of the gfx950 dense kernel's paged K/V as unpinned dispatch serves it.

The paged classes of ``test_attention_dense_gfx950_numeric.py`` pin their specs;
this file launches the spec unpinned dispatch serves for each paged request
from numpy arrays and checks it against the float64 reference over the pages
the block table names (cases, cache, launch and checks in
``_dense_paged_gpu_common``, shared with the gfx942 file).

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_dense_paged_gfx950_gpu.py

Set ``ROCKE_REQUIRE_GFX950=1`` to fail instead of skip without a gfx950.
"""

from __future__ import annotations

import pytest
from kernels.gfx950 import attention_dense
from rocke.tests.gpu import current_device_arch_in

from ._dense_paged_gpu_common import CASES, run_case

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def gfx950():
    current_device_arch_in(("gfx950",), subject="the gfx950 dense paged lane")


@pytest.mark.parametrize("case", list(CASES))
def test_paged_launch_matches_the_reference(case):
    run_case(case, attention_dense, "gfx950", "gfx950_dense_grid")
