# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Characterization pins for LoopModel quantity and schedule formulas."""

from __future__ import annotations

import pytest

from tensilelite.LoopModel import adapter
from tensilelite.LoopModel import build_S
from tensilelite.LoopModel import quantities as Q
from tensilelite.LoopModel import geometry as T
from tensilelite.LoopModel.quantities import QuantityTable, group_register_buffers
from test_loopmodel import (
    _theta as _make_theta,
    calculate_registers,
)


_KMN = dict(
    MatrixInstruction=[16, 16, 32, 1],
    MIWaveTile=[2, 2],
    DepthU=64,
    ElemBytes=2,
    LoopOrder="KMN",
    PrefetchGlobalRead=2,
)


def _forced_theta(*, order="KMN", pgr=1, plr=1, va=2, shared=2):
    """Build a diagnostic point without the adapter's allocation validation."""
    params = calculate_registers(
        {
            **_KMN,
            "LoopOrder": order,
            "PrefetchGlobalRead": min(pgr, 2),
            "PrefetchLocalRead": 1,
            "NumLdsBlk": max(2, shared),
        }
    )
    params.update(
        PrefetchGlobalRead=pgr,
        PrefetchGlobalReadA=pgr,
        PrefetchGlobalReadB=pgr,
        PrefetchLocalRead=plr,
        PrefetchLocalReadA=plr,
        PrefetchLocalReadB=plr,
        VgprAllocA=va,
        VgprAllocB=va,
        VgprAllocExplicitA=True,
        VgprAllocExplicitB=True,
        ClusterLocalReadA=0,
        ClusterLocalReadB=0,
        LDSBufferA=shared,
        LDSBufferB=shared,
        NumLdsBlk=max(2, shared, pgr),
    )
    return adapter.params_to_theta(params, validate_register_depths=False)


def _case(name):
    if name == "baseline-plr1":
        return _make_theta({**_KMN, "PrefetchLocalRead": 1}), "A"
    if name == "baseline-plr0":
        return _make_theta({**_KMN, "PrefetchLocalRead": 0}), "A"
    if name == "copy-first-inplace":
        return _make_theta(
            {**_KMN, "PrefetchGlobalRead": 1, "PrefetchLocalRead": 2}
        ), "A"
    if name == "split-regions-ncopy3":
        return _make_theta(
            {
                **_KMN,
                "PrefetchGlobalRead": 1,
                "PrefetchLocalRead": 2,
                "TDMSplit": [2, 2],
            }
        ), "B"
    if name == "requested-selected-cap":
        return _make_theta(
            {
                **_KMN,
                "LoopOrder": "MKN",
                "PrefetchGlobalRead": 1,
                "PrefetchLocalRead": 2,
                "TDMSplit": [2, 2],
            }
        ), "B"
    if name == "band-empty-refusal":
        return _forced_theta(pgr=1, plr=2, va=1, shared=2), "A"
    if name == "capacity-refusal":
        return _forced_theta(pgr=1, plr=1, va=1, shared=1), "A"
    if name == "assignment-refusal":
        return _forced_theta(
            order="MKN", pgr=1, plr=1, va=2, shared=1
        ), "A"
    if name == "unknown-refusal":
        return _forced_theta(pgr=1, plr=1, va=2, shared=1), "A"
    if name == "cross-group":
        return _make_theta(
            {
                **_KMN,
                "MIWaveTile": [8, 8],
                "PrefetchLocalRead": 2,
                "VgprPartitionA": 2,
                "VgprReuseStrategyA": 1,
            }
        ), "A"
    if name == "merged-w3":
        return _make_theta(
            {
                **_KMN,
                "MIWaveTile": [4, 4],
                "ReadInstances": {"A": 3},
            }
        ), "A"
    raise AssertionError(name)


def _refusal_value(value):
    if value is None:
        return None
    details = {
        key: tuple(item) if isinstance(item, list) else item
        for key, item in value.values.items()
    }
    return value.requested, value.derived, value.reason, details


def _snap(theta, operand_name):
    th = theta
    depths, _ = build_S(th)
    table = QuantityTable(th, depths)
    op = th.op(operand_name)
    groups = tuple(op.fragment.groups())
    selected = table.selected_lead(op)
    realized = {
        group: table.realized_lead(op, selected)
        for group in groups
    }
    selected_distance = Q.prefetch_distance_for(th, op, selected)
    realized_distance = {
        group: Q.prefetch_distance_for(th, op, steps)
        for group, steps in realized.items()
    }
    va = {group: depths.get(op.name, group) for group in groups}
    return {
        "L_requested": Q._raw_read_ahead(th, op),
        "L_selected": selected,
        "L_realized": realized,
        "U": T.group_prefetch_unit_positions(th, op),
        "W": T.carrier_walk_step(th, op),
        "D_selected": selected_distance,
        "D_realized": realized_distance,
        "Span": T.axis_strides(th, T.reload_modes(th, op))[1],
        "X_selected": Q.chunks_crossed(th, op, selected),
        "X_realized": {
            group: Q.chunks_crossed(th, op, steps)
            for group, steps in realized.items()
        },
        "C": Q.concurrent_regions(th, op),
        "S": Q.lds_buffers(th, op) if op.trajectory.shared is not None else None,
        "VA": va,
        "P": {
            group: Q.ring_positions(th, op)
            for group in groups
        },
        "live_peak": {
            group: Q.group_live_peak(th, op, group)
            for group in groups
        },
        "live_peak_prefetch": {
            group: Q.group_live_peak(
                th,
                op,
                group,
                post_war=False,
                off=realized_distance[group],
            )
            for group in groups
        },
        "reuse_floor": {
            group: Q.group_reuse_floor(th, op, group)
            for group in groups
        },
        "selected_buffers": {
            group: group_register_buffers(th, op, group)
            for group in groups
        },
        "refusal": {
            group: _refusal_value(
                table.refusal(op, group, selected)
            )
            for group in groups
        },
        "copy_first": table.copy_must_lead(op),
        "inplace": table.loads_in_place(op, selected),
        "inplace_by_group": {
            group: table.loads_in_place(op, selected, group)
            for group in groups
        },
        "N_copy": Q.ring_trip_copies(th, depths),
    }


_CASES = (
    (
        "baseline-plr1",
        {
            "L_requested": 1,
            "L_selected": 1,
            "L_realized": {"g0": 1},
            "U": 2,
            "W": 1,
            "D_selected": 2,
            "D_realized": {"g0": 2},
            "Span": 4,
            "X_selected": 1,
            "X_realized": {"g0": 1},
            "C": 1,
            "S": 2,
            "VA": {"g0": 2},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 2},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 2},
            "refusal": {"g0": None},
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 1,
        },
    ),
    (
        "baseline-plr0",
        {
            "L_requested": 0,
            "L_selected": 0,
            "L_realized": {"g0": 0},
            "U": 2,
            "W": 1,
            "D_selected": 0,
            "D_realized": {"g0": 0},
            "Span": 4,
            "X_selected": 0,
            "X_realized": {"g0": 0},
            "C": 1,
            "S": 2,
            "VA": {"g0": 1},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 1},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 1},
            "refusal": {"g0": None},
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 1,
        },
    ),
    (
        "copy-first-inplace",
        {
            "L_requested": 2,
            "L_selected": 2,
            "L_realized": {"g0": 2},
            "U": 2,
            "W": 1,
            "D_selected": 4,
            "D_realized": {"g0": 4},
            "Span": 4,
            "X_selected": 1,
            "X_realized": {"g0": 1},
            "C": 1,
            "S": 2,
            "VA": {"g0": 2},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 3},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 2},
            "refusal": {"g0": None},
            "copy_first": True,
            "inplace": True,
            "inplace_by_group": {"g0": True},
            "N_copy": 1,
        },
    ),
    (
        "split-regions-ncopy3",
        {
            "L_requested": 2,
            "L_selected": 2,
            "L_realized": {"g0": 2},
            "U": 1,
            "W": 1,
            "D_selected": 2,
            "D_realized": {"g0": 2},
            "Span": 4,
            "X_selected": 1,
            "X_realized": {"g0": 1},
            "C": 2,
            "S": 2,
            "VA": {"g0": 3},
            "P": {"g0": 4},
            "live_peak": {"g0": 2},
            "live_peak_prefetch": {"g0": 6},
            "reuse_floor": {"g0": 2},
            "selected_buffers": {"g0": 2},
            "refusal": {"g0": None},
            "copy_first": True,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 3,
        },
    ),
    (
        "requested-selected-cap",
        {
            "L_requested": 2,
            "L_selected": 0,
            "L_realized": {"g0": 0},
            "U": 1,
            "W": 1,
            "D_selected": 0,
            "D_realized": {"g0": 0},
            "Span": 4,
            "X_selected": 0,
            "X_realized": {"g0": 0},
            "C": 2,
            "S": 2,
            "VA": {"g0": 4},
            "P": {"g0": 4},
            "live_peak": {"g0": 2},
            "live_peak_prefetch": {"g0": 1},
            "reuse_floor": {"g0": 4},
            "selected_buffers": {"g0": 4},
            "refusal": {"g0": None},
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 1,
        },
    ),
    (
        "band-empty-refusal",
        {
            "L_requested": 2,
            "L_selected": 2,
            "L_realized": {"g0": 1},
            "U": 2,
            "W": 1,
            "D_selected": 4,
            "D_realized": {"g0": 2},
            "Span": 4,
            "X_selected": 1,
            "X_realized": {"g0": 1},
            "C": 1,
            "S": 2,
            "VA": {"g0": 1},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 2},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 2},
            "refusal": {
                "g0": (
                    2,
                    1,
                    "band-empty",
                    {"depth": 2, "buffers": 1, "rate": 2, "fan": 1},
                )
            },
            "copy_first": True,
            "inplace": True,
            "inplace_by_group": {"g0": True},
            "N_copy": 1,
        },
    ),
    (
        "capacity-refusal",
        {
            "L_requested": 1,
            "L_selected": 1,
            "L_realized": {"g0": 0},
            "U": 2,
            "W": 1,
            "D_selected": 2,
            "D_realized": {"g0": 0},
            "Span": 4,
            "X_selected": 1,
            "X_realized": {"g0": 0},
            "C": 1,
            "S": 1,
            "VA": {"g0": 1},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 1},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 2},
            "refusal": {
                "g0": (
                    1,
                    0,
                    "capacity",
                    {"depth": 1, "buffers": 1, "peak": 2},
                )
            },
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 1,
        },
    ),
    (
        "assignment-refusal",
        {
            "L_requested": 1,
            "L_selected": 1,
            "L_realized": {"g0": 0},
            "U": 2,
            "W": 1,
            "D_selected": 2,
            "D_realized": {"g0": 0},
            "Span": 4,
            "X_selected": 1,
            "X_realized": {"g0": 0},
            "C": 1,
            "S": 1,
            "VA": {"g0": 2},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 1},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 2},
            "refusal": {
                "g0": (
                    1,
                    0,
                    "assignment",
                    {
                        "depth": 1,
                        "buffers": 2,
                        "distance": 2,
                        "groups": ("g0",),
                        "fan": 1,
                    },
                )
            },
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 1,
        },
    ),
    (
        "unknown-refusal",
        {
            "L_requested": 1,
            "L_selected": 1,
            "L_realized": {"g0": 0},
            "U": 2,
            "W": 1,
            "D_selected": 2,
            "D_realized": {"g0": 0},
            "Span": 4,
            "X_selected": 1,
            "X_realized": {"g0": 0},
            "C": 1,
            "S": 1,
            "VA": {"g0": 2},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 1},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 2},
            "refusal": {
                "g0": (
                    1,
                    0,
                    "unknown",
                    {"depth": 1, "buffers": 2},
                )
            },
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 1,
        },
    ),
    (
        "cross-group",
        {
            "L_requested": 2,
            "L_selected": 2,
            "L_realized": {"g0": 2, "g1": 2},
            "U": 4,
            "W": 1,
            "D_selected": 8,
            "D_realized": {"g0": 8, "g1": 8},
            "Span": 16,
            "X_selected": 1,
            "X_realized": {"g0": 1, "g1": 1},
            "C": 1,
            "S": 2,
            "VA": {"g0": 3, "g1": 1},
            "P": {"g0": 4, "g1": 4},
            "live_peak": {"g0": 1, "g1": 1},
            "live_peak_prefetch": {"g0": 3, "g1": 3},
            "reuse_floor": {"g0": 1, "g1": 1},
            "selected_buffers": {"g0": 3, "g1": 1},
            "refusal": {"g0": None, "g1": None},
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False, "g1": True},
            "N_copy": 3,
        },
    ),
    (
        # Three instances over a four-tile axis leave the reads at walk positions 0, 3, 4 and 7
        # of eight, which no non-zero shift maps onto itself: the lead is refused outright.
        "merged-w3",
        {
            "L_requested": 1,
            "L_selected": 1,
            "L_realized": {"g0": 0},
            "U": 2,
            "W": 3,
            "D_selected": 6,
            "D_realized": {"g0": 0},
            "Span": 8,
            "X_selected": 1,
            "X_realized": {"g0": 0},
            "C": 1,
            "S": 2,
            "VA": {"g0": 2},
            "P": {"g0": 2},
            "live_peak": {"g0": 1},
            "live_peak_prefetch": {"g0": 1},
            "reuse_floor": {"g0": 1},
            "selected_buffers": {"g0": 2},
            "refusal": {
                "g0": (
                    1, 0, "walk",
                    {"depth": 1, "buffers": 2, "distance": 6, "span": 8, "reads": 4},
                )
            },
            "copy_first": False,
            "inplace": False,
            "inplace_by_group": {"g0": False},
            "N_copy": 1,
        },
    ),
)


@pytest.mark.parametrize("case,expect", _CASES, ids=[case for case, _ in _CASES])
def test_quantity_formulas_match_pre_refactor_helpers(case, expect):
    """Pin current formulas, including caps, refusals, groups, and copied steady bodies."""
    theta, operand = _case(case)
    assert _snap(theta, operand) == expect


@pytest.mark.parametrize("case,_expect", _CASES, ids=[case for case, _ in _CASES])
def test_distance_is_lead_times_unit_times_carrier_step(case, _expect):
    theta, operand = _case(case)
    got = _snap(theta, operand)
    assert got["D_selected"] == (
        got["L_selected"] * got["U"] * got["W"]
    )
    assert got["D_realized"] == {
        group: lead * got["U"] * got["W"]
        for group, lead in got["L_realized"].items()
    }


@pytest.mark.parametrize("case,_expect", _CASES, ids=[case for case, _ in _CASES])
def test_chunks_crossed_uses_floor_span_formula(case, _expect):
    theta, operand = _case(case)
    got = _snap(theta, operand)

    def crossed(distance):
        return 0 if distance <= 0 else (
            got["Span"] - 1 + distance
        ) // got["Span"]

    assert got["X_selected"] == crossed(got["D_selected"])
    assert got["X_realized"] == {
        group: crossed(distance)
        for group, distance in got["D_realized"].items()
    }


@pytest.mark.parametrize("case,expect", _CASES, ids=[case for case, _ in _CASES])
def test_authoritative_quantity_table_matches_frozen_behavior(case, expect):
    from tensilelite.LoopModel.quantities import QuantityTable

    theta, operand_name = _case(case)
    operand = theta.op(operand_name)
    got = dict(QuantityTable(theta).as_mapping(operand))
    got["refusal"] = {
        group: _refusal_value(value)
        for group, value in got["refusal"].items()
    }
    assert got == expect


def test_the_copy_leads_the_read_only_at_the_crossed_chunk_with_a_free_buffer():
    assert Q.copy_leads_read(2, 2, 3)
    assert not Q.copy_leads_read(2, 2, 2)
    assert not Q.copy_leads_read(1, 2, 3)
    assert not Q.copy_leads_read(0, 0, 2)
