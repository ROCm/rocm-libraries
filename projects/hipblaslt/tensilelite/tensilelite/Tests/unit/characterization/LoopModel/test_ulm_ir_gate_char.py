# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fast IR companion to the sharded ULM build-only ELF parity gate."""

from __future__ import annotations

import pytest

from tensilelite.Lowering.gir import check_plan
from test_loopmodel import BF16_NT_KMN, build_gir, theta


@pytest.mark.parametrize("pgr,plr", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_ulm_like_bf16_decode_lower_check_plan(pgr, plr):
    gir = build_gir(theta(dict(BF16_NT_KMN, PrefetchGlobalRead=pgr, PrefetchLocalRead=plr)))
    assert not check_plan(gir)
