# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The gfx11 and gfx12 default plan: a smaller ladder rung outranks a larger one.

Within one (op, dtype, class, dropout) the priority of a ``gfx11-generic`` or ``gfx12-generic`` backward row falls strictly with its
tile, so the heuristic's default order takes the smallest rung that covers the problem and never falls back to the kernel-id
tie-break. gfx12-generic's wide rungs (320, 384, 448, 512) extend the same formula. A gfx11 small-Sq row (a tile-16 row that pins
the 16-row query tile) is its own group: it ranks ``SDPA_BWD_GFX11_SMALL_SQ_BOOST`` above the formula of its tile and ``store_db``,
above every other tile-16 row, and no two rows of one group share a tile. Pure Python.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLYDSL))
from generators import _instances  # noqa: E402
from generators._instances import instances_for  # noqa: E402

pytestmark = pytest.mark.quick

SMALL_KNOB = _instances.SDPA_BWD_GFX11_SMALL_SQ_KNOB
BLOCK = _instances.SDPA_BWD_GFX11_SMALL_SQ_BLOCK
BOOST = _instances.SDPA_BWD_GFX11_SMALL_SQ_BOOST
TARGET = _instances.SDPA_BWD_GFX11_TARGET


def _is_small_sq(kind: str, row) -> bool:
    knob = SMALL_KNOB.get(kind)
    return (
        knob is not None
        and row.knobs["head_dim"] == _instances.SDPA_BWD_GFX11_LADDER[0]
        and row.knobs[knob] == BLOCK
    )


def _group_key(kind: str, row) -> tuple:
    knobs = row.knobs
    return (
        row.dtype,
        knobs["causal"],
        knobs["has_bias"],
        knobs["has_dropout"],
        knobs.get("bias_f32"),
        knobs.get("u2"),
        knobs.get("store_db"),
        knobs.get("split_q"),
        knobs.get("split_kv"),
        knobs.get("sink"),
        _is_small_sq(kind, row),
    )


@pytest.mark.parametrize("kind", ["prep", "dkdv", "dq"])
def test_priority_falls_strictly_with_tile(kind: str) -> None:
    groups = defaultdict(dict)
    for row in instances_for(f"sdpa_bwd_{kind}", "gfx11-generic"):
        knobs = row.knobs
        key = _group_key(kind, row)
        tile = knobs["head_dim"]
        assert tile not in groups[key], f"duplicate tile {tile} in {key}"
        groups[key][tile] = row.priority
    assert groups
    for key, by_tile in groups.items():
        ordered = [by_tile[tile] for tile in sorted(by_tile)]
        assert all(a > b for a, b in zip(ordered, ordered[1:])), (key, by_tile)


def test_the_priority_formula_extends_to_the_gfx12_wide_rungs() -> None:
    from generators import _instances as inst  # noqa: PLC0415
    from generators._sdpa_bwd_spec import (
        GFX12_FP32_LADDER,
        GFX12_LADDER,
    )  # noqa: PLC0415

    # The instance module spells the ladders itself (it imports no generator module); the Spec module's are the same.
    assert inst.SDPA_BWD_GFX12_LADDER == GFX12_LADDER
    assert inst.SDPA_BWD_GFX12_FP32_LADDER == GFX12_FP32_LADDER
    assert inst.PRIORITY_SPECIALIZED == 100


@pytest.mark.parametrize("dtype", ["f16", "bf16", "fp32"])
@pytest.mark.parametrize("bias_store", [(0, 0), (1, 0), (1, 1)])
def test_a_gfx12_row_of_each_rung_ranks_below_every_smaller_rung(
    dtype, bias_store
) -> None:
    """A synthetic gfx12 table with one row per rung of the arch's ladder for the dtype: priorities fall strictly with the tile, the wide
    rungs at 85 / 69 / 53 / 37 (plus one for a bias dQ row that stores no dB)."""
    from generators import _instances as inst  # noqa: PLC0415

    has_bias, no_db = bias_store
    ladder = (
        inst.SDPA_BWD_GFX12_FP32_LADDER
        if dtype == "fp32"
        else inst.SDPA_BWD_GFX12_LADDER
    )
    cls = "bias" if has_bias else "plain"
    names = inst.SDPA_BWD_GFX11_KNOBS["dq"][
        :-2
    ]  # the trailing feature columns (bias_f32, u2) may be left out of a row
    perf = tuple(
        (
            0
            if (n == "store_db" and no_db)
            else "auto" if n in ("bias_stage", "kt_lds_layout") else -1
        )
        for n in names
    )
    priorities = {}
    for tile in ladder:
        row = (dtype, tile, cls, "bk", 0, 1, "g1", 0, 1, *perf)
        priorities[tile] = inst._sdpa_bwd_rdna_row("dq", "gfx12-generic", row).priority
    for tile, priority in priorities.items():
        assert priority == 100 + 1 + 4 * ((256 - tile) // 16) + (
            has_bias and no_db
        ), tile
    ordered = [priorities[t] for t in sorted(priorities)]
    assert all(a > b for a, b in zip(ordered, ordered[1:]))
    if not has_bias:
        for tile, priority in {320: 85, 384: 69, 448: 53, 512: 37}.items():
            if tile in priorities:
                assert priorities[tile] == priority


@pytest.mark.parametrize(
    "dtype,tile,floor",
    [
        ("f16", 320, "256"),
        ("f16", 384, "320"),
        ("f16", 448, "384"),
        ("f16", 512, "448"),
        ("bf16", 512, "448"),
        ("fp32", 512, "256"),
        ("f16", 256, "224"),
        ("fp32", 256, "224"),
    ],
)
def test_a_gfx12_prep_floor_is_the_rung_below_on_its_dtype_ladder(
    dtype, tile, floor
) -> None:
    """The prep floor comes from the (arch, dtype) ladder: 16-bit 512 sits above 448, fp32 512 above 256; gfx11 prep floors are unchanged."""
    from generators import _instances as inst  # noqa: PLC0415

    row = (dtype, tile, "plain", "bk", 0, 1, "tail", 0, 1)
    assert inst._sdpa_bwd_rdna_row("prep", "gfx12-generic", row).knobs["floor"] == floor
    if tile <= 256:
        assert (
            inst._sdpa_bwd_rdna_row("prep", "gfx11-generic", row).knobs["floor"]
            == floor
        )


def _dq_perf(inst, no_db: bool) -> tuple:
    names = inst.SDPA_BWD_GFX11_KNOBS["dq"][:-2]
    return tuple(
        (
            0
            if (n == "store_db" and no_db)
            else "auto" if n in ("bias_stage", "kt_lds_layout") else -1
        )
        for n in names
    )


@pytest.mark.parametrize("kind", ["dkdv", "dq"])
@pytest.mark.parametrize("cls,no_db", [("plain", 0), ("bias", 0), ("bias", 1)])
def test_a_gfx12_exact_row_outranks_its_padded_twin_and_ranks_below_the_next_smaller_rung(
    kind, cls, no_db
) -> None:
    """Exact (``padded`` 0) above padded at one tile; the padded row of a rung is above the next rung's exact row; a bias dQ
    padded ``store_db`` 0 row ranks below the exact dB-storing row of its rung."""
    from generators import _instances as inst  # noqa: PLC0415

    names = inst.SDPA_BWD_GFX11_KNOBS[kind][:-2]
    perf = _dq_perf(inst, bool(no_db)) if kind == "dq" else tuple(-1 for _ in names)

    def prio(tile: int, padded: int, store_no_db: int = 0) -> int:
        p = _dq_perf(inst, bool(store_no_db)) if kind == "dq" else perf
        row = ("f16", tile, cls, "bk", 0, padded, "tail", 0, 1, *p)
        return inst._sdpa_bwd_rdna_row(kind, "gfx12-generic", row).priority

    for tile in (48, 64, 80, 96, 128, 256):
        assert prio(tile, 0, no_db) > prio(tile, 1, no_db)
        assert prio(tile, 1, no_db) < prio(tile - 16 if tile != 96 else 80, 0, no_db)
    if kind == "dq" and cls == "bias":
        # the gfx12 formula: exact dB-storing (+2) over padded store_db 0 (+1)
        assert prio(128, 0, 0) > prio(128, 1, 1)
    # gfx11 keeps the padded-agnostic formula
    row = ("f16", 128, cls, "bk", 0, 0, "tail", 0, 1, *perf)
    assert inst._sdpa_bwd_rdna_row(kind, "gfx11-generic", row).priority == (
        100
        + 1
        + 2 * ((256 - 128) // 16)
        + (kind == "dq" and cls == "bias" and bool(no_db))
    )


@pytest.mark.parametrize("kind", ["prep", "dkdv", "dq"])
def test_gfx12_priorities_are_strictly_unique_per_class(kind: str) -> None:
    """Within a gfx12 (op, dtype, class, dropout, knobs, store_db), no two rows share a priority."""
    groups = defaultdict(dict)
    for row in instances_for(f"sdpa_bwd_{kind}", "gfx12-generic"):
        k = row.knobs
        key = (
            row.dtype,
            k["causal"],
            k["has_bias"],
            k["has_dropout"],
            k.get("bias_f32"),
            k.get("u2"),
            k.get("store_db"),
            k.get("split_q"),
            k.get("split_kv"),
            k.get("sink"),
            k["head_dim_v"] == k["head_dim"],
        )
        slot = (k["head_dim"], k["padded"], k["floor"])
        assert slot not in groups[key], f"duplicate {slot} in {key}"
        assert row.priority not in groups[key].values(), (key, slot, row.priority)
        groups[key][slot] = row.priority
    assert groups


def _with_block(kind: str, row: tuple, block: int) -> tuple:
    """@p row (a table row of @p kind) with its query-tile knob pinned to @p block."""
    names = _instances.SDPA_BWD_GFX11_KNOBS[kind]
    head, perf = row[:9], list(row[9:])
    perf += [_instances.SDPA_BWD_OPTIONAL_KNOBS[n] for n in names[len(perf) :]]
    perf[names.index(SMALL_KNOB[kind])] = block
    return (*head, *perf)


@pytest.mark.parametrize("kind", ["dkdv", "dq"])
def test_small_sq_row_outranks_every_tile16_row_of_its_cell(kind: str) -> None:
    """Each existing 16-bit tile-16 row, pinned to the small tile, is the existing priority plus the boost and above its whole cell."""
    table = _instances.SDPA_BWD_GFX11_TABLES[kind]
    existing = [i for i in instances_for(f"sdpa_bwd_{kind}", TARGET)]
    small = 0
    for row in table:
        dtype, tile, cls = row[0], row[1], row[2]
        base = _row_instance(kind, row)
        if (
            tile != 16
            or dtype == "fp32"
            or _is_small_sq(kind, base)
            or base.knobs.get("split_q") == 1
            or base.knobs.get("split_kv") == 1
        ):
            continue
        new = _row_instance(kind, _with_block(kind, row, BLOCK))
        assert _is_small_sq(kind, new) and not _is_small_sq(kind, base)
        assert new.priority == base.priority + BOOST, (kind, row)
        cell = [
            i
            for i in existing
            if i.knobs["head_dim"] == 16
            and (
                i.dtype,
                i.knobs["causal"],
                i.knobs["has_bias"],
                i.knobs["has_dropout"],
            )
            == (dtype, int(cls == "causal"), int(cls == "bias"), row[4])
            and not _is_small_sq(kind, i)
            and i.knobs.get("split_q") != 1
            and i.knobs.get("split_kv") != 1
        ]
        assert cell
        assert new.priority > max(i.priority for i in cell), (kind, row)
        small += 1
    assert small


def _row_instance(kind: str, row: tuple):
    return _instances._sdpa_bwd_rdna_row(kind, TARGET, row)


def test_small_sq_boost_preserves_store_db_twin_order_and_other_priorities() -> None:
    """A bias dQ twin that stores no dB still outranks its dB-storing twin, small tile or not; the boost clears the formula's span at tile 16."""
    names = _instances.SDPA_BWD_GFX11_KNOBS["dq"]
    twins = {}
    for store_db in (0, 1):
        perf = [-1] * len(names)
        perf[names.index("store_db")] = store_db
        perf[names.index("bias_stage")] = "auto"
        perf[names.index("block_m")] = BLOCK
        row = ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, *perf)
        twins[store_db] = _row_instance("dq", row)
    assert twins[0].priority == twins[1].priority + 1
    formula_span = 1  # store_db adds 0 or 1 to the tile's priority
    assert BOOST > formula_span
    for arch in ("gfx942", "gfx90a"):
        for kind in ("dkdv", "dq"):
            by_cell: dict[tuple, list[int]] = {}
            for row in instances_for(f"sdpa_bwd_{kind}", arch):
                k = row.knobs
                split_boost = (
                    4096 if (k.get("split_q") == 1 or k.get("split_kv") == 1) else 0
                )
                bias_no_db = (
                    4
                    if kind == "dq"
                    and k.get("has_bias") == 1
                    and k.get("store_db") == 0
                    else 0
                )
                default_sched = (
                    2
                    if kind == "dkdv" and k.get("schedule", "auto") in ("auto", None)
                    else 0
                )
                cdna9_d256_small_sq_boost = (
                    1
                    if kind == "dq"
                    and k.get("head_dim") == 256
                    and k.get("padded") == 0
                    and k.get("num_waves") == 4
                    and k.get("block_n") == 32
                    else 0
                )
                gfx90a_d256_bm32_boost = (
                    1
                    if arch == "gfx90a"
                    and kind == "dq"
                    and row.dtype == "fp32"
                    and k.get("head_dim") == 256
                    and k.get("block_m") == 32
                    else 0
                )
                assert (
                    row.priority
                    == _instances.PRIORITY_SPECIALIZED
                    + 1
                    + ((512 - k["head_dim"]) // 16) * 8
                    + bias_no_db
                    + default_sched
                    + cdna9_d256_small_sq_boost
                    + gfx90a_d256_bm32_boost
                    + split_boost
                )
                cell = (
                    row.dtype,
                    k["head_dim"],
                    k.get("padded", 0),
                    k["causal"],
                    k["has_bias"],
                    k["has_dropout"],
                    k.get("bias_f32", -1),
                    k.get("u2", "auto"),
                    k.get("split_q", -1),
                    k.get("split_kv", -1),
                )
                by_cell.setdefault(cell, []).append(row.priority)
            ties = {
                c: p for c, p in by_cell.items() if len(p) > 1 and len(set(p)) < len(p)
            }
            assert not ties, f"{arch} {kind} same-cell ties: {ties}"
