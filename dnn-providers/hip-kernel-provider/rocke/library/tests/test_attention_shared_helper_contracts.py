# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Contracts of the shared attention helpers that the byte-identity gate cannot see.

The gate proves that the Python and C++ engines emit the same bytes for the
specs that exist today. It says nothing about *why* those bytes are correct, so
a helper whose contract is restated at its call sites can be changed in both
engines at once and stay green while silently breaking the caller's reasoning.

Two such contracts came out of the shared-helper move, and neither had
a test:

* ``KvLdsSwizzle.col`` is its own inverse. ``src_linear`` depends on that and
  on nothing else: it feeds each lane's async copy the element that lane's LDS
  position holds by applying ``col`` a second time rather than by computing an
  inverse. A swizzle that is not an involution would make every lane fetch the
  wrong K/V element, with the right shape and the right op count.
* ``load_additive_bias_x4_at`` plus ``apply_additive_bias_x4`` is the fused
  ``add_additive_bias_x4_at`` split in two. The split exists so the gfx950
  dense kernel can hoist the loads of a tile ahead of QK. Its whole
  justification is "same arithmetic, in the same order", which is a claim about
  emitted IR, so it is checked against emitted IR.

Both are CPU-only and cost milliseconds.
"""

from __future__ import annotations

import pytest
from rocke.core.ir import F32, I32, IRBuilder, PtrType

from kernels.common._attention_additive_bias import (
    add_additive_bias_x4_at,
    apply_additive_bias_x4,
    load_additive_bias_x4_at,
)
from kernels.common._attention_tiled_shared import KvLdsSwizzle

# The tiled 3D K/V rows this swizzle serves: head sizes 64 and 128 at 2 bytes
# per element, so 8 or 16 chunks of 16 bytes per row.
_GEOMETRY = [(64, 8), (128, 16)]


def _ops(b: IRBuilder) -> list:
    return b._region_stack[-1].ops


def _fold(value, env: dict) -> int:
    """Evaluate an integer op tree built from constants and ``env`` params."""
    name = (getattr(value, "name", None) or "").lstrip("%")
    if name in env:
        return env[name]
    op = getattr(value, "op", None)
    assert op is not None, f"expected an op-backed or bound value, got {value!r}"
    if op.name == "arith.constant":
        return int(op.attrs["value"])
    args = [_fold(x, env) for x in op.operands]
    if op.name == "arith.add":
        return args[0] + args[1]
    if op.name == "arith.mul":
        return args[0] * args[1]
    if op.name == "arith.div":
        return args[0] // args[1]
    if op.name == "arith.mod":
        return args[0] % args[1]
    if op.name == "arith.xor":
        return args[0] ^ args[1]
    raise AssertionError(f"unexpected op in the swizzle tree: {op.name}")


def _col(hd: int, chunks: int, row: int, col: int) -> int:
    b = IRBuilder("swizzle_probe")
    r = b.param("row", I32)
    c = b.param("col", I32)
    sw = KvLdsSwizzle(b=b, hd=hd, swizzle=True, chunks_per_row=chunks)
    return _fold(sw.col(r, c), {"row": row, "col": col})


@pytest.mark.parametrize("hd,chunks", _GEOMETRY)
def test_the_swizzle_column_is_its_own_inverse(hd, chunks):
    """``col(row, col(row, c)) == c`` for every row and column of the tile."""
    for row in range(chunks * 2):
        for c in range(hd):
            once = _col(hd, chunks, row, c)
            twice = _col(hd, chunks, row, once)
            assert twice == c, (
                f"hd={hd} chunks={chunks} row={row}: col({c}) -> {once} -> "
                f"{twice}, so the swizzle is not an involution and "
                "src_linear's second application does not undo it"
            )


@pytest.mark.parametrize("hd,chunks", _GEOMETRY)
def test_the_swizzle_permutes_each_row_rather_than_moving_elements_between_rows(
    hd, chunks
):
    """An involution is only useful here if it stays inside the row.

    ``src_linear`` rebuilds the linear index as ``row * hd + col(row, ...)``,
    which assumes the swizzled column is still a column of the same row.
    """
    for row in range(chunks * 2):
        seen = {_col(hd, chunks, row, c) for c in range(hd)}
        assert seen == set(range(hd)), (
            f"hd={hd} row={row}: the swizzle maps the row onto {sorted(seen)}, "
            "not onto a permutation of its own columns"
        )


@pytest.mark.parametrize("hd,chunks", _GEOMETRY)
def test_the_swizzle_is_an_identity_and_emits_nothing_when_off(hd, chunks):
    b = IRBuilder("swizzle_off_probe")
    row = b.param("row", I32)
    col = b.param("col", I32)
    linear = b.param("linear", I32)
    sw = KvLdsSwizzle(b=b, hd=hd, swizzle=False, chunks_per_row=chunks)
    before = len(_ops(b))
    assert sw.col(row, col) is col
    assert sw.src_linear(linear) is linear
    assert len(_ops(b)) == before, "the off path emitted IR"


def _op_trace(build) -> list[tuple]:
    """The ops one builder emits, as comparable (name, operand-position) rows."""
    b = IRBuilder("bias_trace")
    ptr = b.param("bias", PtrType(F32, "global"))
    scale = b.const_f32(1.0)
    scores = [b.const_f32(float(j)) for j in range(4)]
    base = len(_ops(b))
    out = build(b, scores, ptr, scale)
    assert len(out) == 4
    ops = _ops(b)[base:]
    # Every value gets a slot, inputs included and seeded in a fixed order, so
    # which score lands in which operand position is part of the trace. Index
    # only the ops and the score constants collapse to one anonymous slot, and
    # the comparison stops being able to see a reordering at all.
    slots: dict[int, int] = {}

    def slot(value) -> int:
        return slots.setdefault(id(value), len(slots))

    for seed in (ptr, scale, *scores):
        slot(seed)
    return [(op.name, tuple(slot(x) for x in op.operands)) for op in ops]


def test_the_split_bias_helpers_emit_what_the_fused_one_emits():
    """The split form is the fused form, in the same order.

    The gfx950 dense bias-load grouping hoists the loads of a tile ahead of QK
    by calling the two halves separately. That is only sound if the pair is the
    fused helper taken apart rather than a second implementation of it, and the
    gfx950 kernel reaches both forms depending on its tile, so a divergence
    would show up as a numeric difference between tiles rather than as a
    failure here.
    """
    fused = _op_trace(
        lambda b, scores, ptr, scale: add_additive_bias_x4_at(
            b, scores, ptr, offset=0, rcp_ln2=scale
        )
    )
    split = _op_trace(
        lambda b, scores, ptr, scale: apply_additive_bias_x4(
            b,
            scores,
            load_additive_bias_x4_at(b, ptr, offset=0),
            rcp_ln2=scale,
        )
    )
    assert fused == split, (
        "the split bias helpers no longer emit the fused helper's ops in the "
        f"fused helper's order:\n  fused: {fused}\n  split: {split}"
    )


def test_the_trace_would_notice_a_reordering():
    """The comparison above is only worth running if it can fail."""
    reordered = _op_trace(
        lambda b, scores, ptr, scale: apply_additive_bias_x4(
            b,
            list(reversed(scores)),
            load_additive_bias_x4_at(b, ptr, offset=0),
            rcp_ln2=scale,
        )
    )
    fused = _op_trace(
        lambda b, scores, ptr, scale: add_additive_bias_x4_at(
            b, scores, ptr, offset=0, rcp_ln2=scale
        )
    )
    assert reordered != fused, "the op trace cannot tell the score order apart"
