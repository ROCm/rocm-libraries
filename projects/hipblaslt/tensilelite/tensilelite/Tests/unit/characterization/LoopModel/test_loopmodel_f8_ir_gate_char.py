# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fast IR companion to the external per-SIA build-only ELF parity gate.

This characterization pins decode → GIR → check_plan for representative f8
forks; the gfx1250 FFM environment runs the full YAML with no FFM execution.
"""

from __future__ import annotations

import pytest

from tensilelite.LoopModel import QuantityTable, adapter, build_S
from tensilelite.LoopModel.skeleton import decode_theta
from tensilelite.Lowering.gir import check_plan
from tensilelite.Lowering.loopir_to_gir import lower_to_gir
from test_loopmodel import theta as _theta


#: Representative f8 TN fork from loopmodel_f8_gfx1250.yaml (first problem block).
_F8_BASE = dict(
    MatrixInstruction=[16, 16, 128, 1, 1, 2, 2, 1, 1],
    DepthU=256,
    WavefrontSize=32,
    UseLoopModel=True,
    TDMInst=3,
    LDSTrInst=False,
    SourceSwap=False,
    ExpandPointerSwap=False,
    UseSubtileImpl=False,
    ElemBytes=1,
    LoopOrder="KMN",
    MIWaveTile=[2, 2],
)


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("plr", [0, 1])
def test_f8_decode_lower_check_plan_clean(pgr, plr):
    th = _theta({**_F8_BASE, "PrefetchGlobalRead": pgr, "PrefetchLocalRead": plr})
    decoded = decode_theta(th)
    gir = lower_to_gir(decoded.program, decoded.profile)
    assert not check_plan(gir)


@pytest.mark.parametrize("plr,expect_L", [(0, 0), (1, 1)])
def test_f8_quantity_table_lead_tracks_plr(plr, expect_L):
    th = _theta({**_F8_BASE, "PrefetchGlobalRead": 2, "PrefetchLocalRead": plr})
    depths, _ = build_S(th)
    table = QuantityTable(th, depths)
    lead = table.lead(th.op("A"))
    operand_geometry = table.geometry(th.op("A"))
    assert lead.requested == expect_L
    assert lead.selected == expect_L
    assert {
        group: value.realized
        for group, value in lead.groups.items()
    } == {"g0": expect_L}
    assert lead.selected_distance == (
        lead.selected
        * operand_geometry.prefetch_unit_positions
        * operand_geometry.carrier_walk_step
    )
