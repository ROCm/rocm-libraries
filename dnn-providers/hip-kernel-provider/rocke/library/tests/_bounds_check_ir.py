# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Structural checks that a built kernel bounds its paged reads to its sequence.

An attention kernel walks fixed-size KV tiles and fixed-height Q blocks, so it
runs past the sequence whenever the length is not a tile multiple. Scores for
those positions are masked to -inf and contribute nothing, but the masking
happens *after* the address is formed: an unbounded block-table read returns an
arbitrary page id and the K/V load built from it is an illegal access (AICK-2955
on the gfx942 D128 body, D256 q=129 on the lean body).

These helpers walk the builder's IR and assert the index DAG of each read passes
through the clamp, so the contract is checked on any host without a GPU. The GPU
oracles are the matching ``*_bounds_numeric`` suites.

Two clamp shapes are recognised:

  * ``select(cmp, x, load(param) - 1)`` -- bound to the last key or token, and
  * ``smin(x, (load(param) - 1) >> log2(block_size))`` -- bound to the last page.

The dense paged bodies mask instead of clamping (:func:`masked_to_page_count_of`).

The page form pins the shift: one short would bound to a page past the last.
"""

from __future__ import annotations


def walk_ops(region):
    """Every op in ``region``, descending into nested regions."""
    for op in region.ops:
        yield op
        for sub in op.regions:
            yield from walk_ops(sub)


# Ops that read global memory as ``(base_ptr, element_index, ...)``. The async
# DMA family lives under ``tile.`` rather than ``memref.``, so a prefix match on
# ``memref.global_load`` alone silently finds nothing on the gfx1250 DTLA and
# software-pipeline paths, whose V operand is staged by
# ``global_load_async_to_lds``. Both families put the base pointer at operand 0
# and the element index at operand 1.
_GLOBAL_LOAD_PREFIXES = ("memref.global_load", "tile.global_load_async_to_lds")


def global_loads(kernel, param):
    """Every global read in ``kernel`` whose base pointer is ``param``.

    Covers the ``memref.global_load*`` family and the gfx1250 async
    global-to-LDS DMA, so a kernel that stages an operand asynchronously is
    checked rather than skipped.
    """
    return [
        op
        for op in walk_ops(kernel.body)
        if op.name.startswith(_GLOBAL_LOAD_PREFIXES)
        and op.operands[0].name == f"%{param}"
    ]


def is_last_index_of(value, param):
    """``value`` is ``load(param, ...) - 1`` (the last valid key / token)."""
    op = value.op
    if op is None or op.name != "arith.sub":
        return False
    lhs, rhs = op.operands
    return (
        lhs.op is not None
        and lhs.op.name.startswith("memref.global_load")
        and lhs.op.operands[0].name == f"%{param}"
        and rhs.op is not None
        and rhs.op.name == "arith.constant"
        and rhs.op.attrs.get("value") == 1
    )


def is_last_page_of(value, param, block_size):
    """``value`` is ``(load(param, ...) - 1) >> log2(block_size)`` (the last valid
    page). The shift is pinned: one short would bound to a page past the last."""
    op = value.op
    if op is None or op.name != "arith.lshr":
        return False
    shift = op.operands[1].op
    return (
        is_last_index_of(op.operands[0], param)
        and shift is not None
        and shift.name == "arith.constant"
        and shift.attrs.get("value") == block_size.bit_length() - 1
    )


def clamped_to_last_of(value, param, block_size=None):
    """The index DAG of ``value`` passes through ``select(cmp, x, load(param)-1)``
    (last key / token) or, given ``block_size``, through
    ``smin(x, (load(param)-1) >> log2(block_size))`` (last page)."""
    seen, stack = set(), [value]
    while stack:
        v = stack.pop()
        if id(v) in seen or v.op is None:
            continue
        seen.add(id(v))
        op = v.op
        if op.name == "arith.select" and is_last_index_of(op.operands[2], param):
            return True
        if (
            block_size is not None
            and op.name == "arith.smin"
            and any(is_last_page_of(x, param, block_size) for x in op.operands)
        ):
            return True
        stack.extend(op.operands)
    return False


def _is_page_count_of(value, param, block_size):
    """``value`` is ``(load(param, ...) + block_size - 1) / block_size``."""
    op = value.op
    if op is None or op.name != "arith.div":
        return False
    add, divisor = op.operands[0].op, op.operands[1].op
    return (
        divisor is not None
        and divisor.name == "arith.constant"
        and divisor.attrs.get("value") == block_size
        and add is not None
        and add.name == "arith.add"
        and add.operands[0].op is not None
        and add.operands[0].op.name.startswith("memref.global_load")
        and add.operands[0].op.operands[0].name == f"%{param}"
        and add.operands[1].op is not None
        and add.operands[1].op.attrs.get("value") == block_size - 1
    )


def masked_to_page_count_of(index, param, block_size):
    """``index`` is ``select(page < ceil(load(param) / block_size), row + page, 0)``:
    a table read at a page past the sequence's own pages goes to element 0 (and
    its value is discarded), so no column past them is read."""
    op = index.op
    if op is None or op.name != "arith.select":
        return False
    cond, live, dead = (v.op for v in op.operands)
    if cond is None or cond.name != "arith.cmp" or cond.attrs.get("pred") != "lt":
        return False
    page = cond.operands[0]
    return (
        _is_page_count_of(cond.operands[1], param, block_size)
        and dead is not None
        and dead.name == "arith.constant"
        and dead.attrs.get("value") == 0
        and live is not None
        and live.name == "arith.add"
        and live.operands[1] is page
    )
