# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""At packed strides, a strided gfx950 dense body moves the bytes a packed body does.

A body that reads its strides (``body_serves_strides``) addresses each K/V LDS-DMA
issue as a per-lane part (``_dense_kv_lane_offsets``, or
``_dense_kv_lane_offsets_wide`` on the wide-DMA body) plus a wave-uniform row term,
and each Q and O row through ``_dense_row_offset``; a packed body composes the same
addresses its own way in its loaders. Both take the lane's row and column within an
issue from ``_narrow_dma_lane_position`` / ``_wide_dma_lane_position``, but each adds
the wave's, the issue's and the tile's rows on its own. Launched with the strides of
packed ``[B, S, H, D]`` tensors, a strided body must therefore read every Q, K and V
byte and write every O byte a packed body of the same tile does, from the same lane,
and copy each K/V element into the same LDS slot.

The check runs on the IR, so it runs in every lane (no gfx950 runner checks these
offsets otherwise). Each kernel is walked for every lane of its first and last wave,
over all its workgroups, with :mod:`_dense_ir_integer_walk`; per thread, the multiset
of ``(tensor, byte offset, LDS slot)`` of its accesses must match. A multiset, not a
sequence: a packed twin may order its work items differently (the wide-DMA twin's
``gqa_pair`` order). Each access is distinct (its own row, column or tile), so a
geometry that moves an access in either body alone changes the multiset.

Pairs, for every tile ``gfx950_dense_tile_legality`` admits at head sizes 64 (two
rows per narrow issue) and 128 (one row): the grid body against the grid body's
packed loader (ragged at whole-tile lengths), and with ``scalar_dma_offset`` (a
descriptor rebased within the slab per DMA) against the packed scalar-offset loader
(ragged with ``scalar_dma_offset``); the same two pairs for the persistent body; and
the wide-DMA persistent body (head size 128, block_n 64) against the wide-DMA body in
the ``gqa_pair`` order, its packed form. Both engines: the C++ kernels come from
``rocke_library_engine``.

The pull-request tier checks, per head size and body, the first and the last tile
``gfx950_dense_tile_legality`` admits for that body, plus the first tile it admits
for each distinct ``block_n``, so every KV tile width runs on every pull request
whatever order the legality list is in; the other tiles are marked ``exhaustive``
and run in the comprehensive tier.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import re

import pytest
from rocke.core.ir import IRBuilder
from rocke.core.ir_serialize import parse
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from kernels.common._attention_dense_strides import DENSE_ELEM_BYTES
from kernels.gfx950 import attention_dense as k950

from ._dense_ir_integer_walk import WAVE_LANES, IntegerThread, path_walk

# The access ops, as op name -> (index of the pointer or buffer resource, index of
# the first offset operand, number of offset operands, offset unit in bytes).
_ACCESSES = {
    "tile.async_buffer_load_lds_addr": (0, 2, 2, 1),  # K/V: voffset + soffset
    "tile.buffer_load_vN": (0, 1, 2, 1),  # ragged Q: voffset + soffset
    "memref.global_load_vN": (0, 1, 1, DENSE_ELEM_BYTES),  # Q: element index
    "memref.global_store_vN": (0, 1, 1, DENSE_ELEM_BYTES),  # O: element index
}
_TENSORS = {"%q_ptr": "q", "%k_ptr": "k", "%v_ptr": "v", "%o_ptr": "o"}
# The pointer moves a slab or a rebased K/V descriptor is built with (byte offsets).
_POINTER_MOVES = ("tile.global_ptr_add", "tile.global_ptr_offset")

_PERSIST = {"persistent": True, "num_persistent": 2}
# The gqa_pair order pairs query blocks, so the wide-DMA pair runs two of them, on
# one workgroup per (query-block pair, KV head, batch).
_WIDE = {
    "persistent": True,
    "num_persistent": 4,
    "wide_lds_dma": True,
    "lds_k_group_pad": 8,
}
# (strided body, packed twin, query blocks) per body; the specs are fields over the
# tile's base spec.
_BODIES = {
    "grid/packed": ({}, {"ragged": True}, 1),
    "grid/scalar_dma_offset": (
        {"scalar_dma_offset": True},
        {"ragged": True, "scalar_dma_offset": True},
        1,
    ),
    "persistent/packed": (_PERSIST, {**_PERSIST, "ragged": True}, 1),
    "persistent/scalar_dma_offset": (
        {**_PERSIST, "scalar_dma_offset": True},
        {**_PERSIST, "ragged": True, "scalar_dma_offset": True},
        1,
    ),
    "wide_dma/packed": (_WIDE, {**_WIDE, "persist_decode": "gqa_pair"}, 2),
}


def _cases():
    for head_size in (64, 128):
        for body in _BODIES:
            tiles = [
                (block_m, block_n)
                for block_m, block_n in k950.gfx950_dense_tile_legality(
                    head_size=head_size
                )
                if not body.startswith("wide_dma") or (head_size, block_n) == (128, 64)
            ]
            # The first and the last tile of the body in legality order, and the
            # first tile of each distinct block_n, run on every pull request; the
            # other tiles are the exhaustive sweep.
            pr_tier = {tiles[0], tiles[-1]} if tiles else set()
            first_per_block_n = {}
            for tile in tiles:
                first_per_block_n.setdefault(tile[1], tile)
            pr_tier.update(first_per_block_n.values())
            for block_m, block_n in tiles:
                yield pytest.param(
                    head_size,
                    block_m,
                    block_n,
                    body,
                    id=f"d{head_size}-m{block_m}-n{block_n}-{body}",
                    marks=(
                        ()
                        if (block_m, block_n) in pr_tier
                        else (pytest.mark.exhaustive,)
                    ),
                )


_CASES = list(_cases())


def _specs(head_size, block_m, block_n, body):
    """``(strided spec, packed spec)``: one query block (two for the wide-DMA pair),
    two KV tiles, two batches and two query heads sharing one KV head (persistent
    workgroups carry two work items each), so batch, head, tile and issue offsets
    all show."""
    strided_kw, packed_kw, query_blocks = _BODIES[body]
    base = {
        "batch": 2,
        "seqlen_q": query_blocks * block_m,
        "seqlen_kv": 2 * block_n,
        "num_query_heads": 2,
        "num_kv_heads": 1,
        "head_size": head_size,
        "causal": True,
        "dtype": "bf16",
        "block_m": block_m,
        "block_n": block_n,
    }
    strided = k950.AttentionDenseSpec(**base, **strided_kw)
    packed = k950.AttentionDenseSpec(**base, **packed_kw)
    assert k950.body_serves_strides(strided), f"{body}: the strided body is packed"
    assert not k950.body_serves_strides(packed), f"{body}: the packed twin is strided"
    for spec in (strided, packed):
        ok, why = k950.supports_attention_dense(spec)
        assert ok, f"{body}: {why}"
    return strided, packed


@functools.cache
def _kernel(spec, engine):
    """The kernel of ``spec`` built by ``engine``; read only."""
    if engine == "python":
        return k950.build_attention_dense(spec, arch="gfx950")
    native = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
    fields = dataclasses.asdict(spec)
    return parse(native.gfx950_attention_dense_serialize_ir(fields, "gfx950"))


def _pointer(thread, pointer):
    """``(tensor, byte offset)`` of ``pointer``: the Q/K/V/O kernel parameter it is
    moved from and the bytes it is moved by."""
    offset = 0
    while pointer.op is not None and pointer.op.name in _POINTER_MOVES:
        pointer, moved_by = pointer.op.operands[:2]
        offset += thread.value(moved_by)
    assert pointer.op is None, f"an access reaches {pointer.op.name}; teach the walk"
    return _TENSORS.get(pointer.name), offset


def _lds_slot(thread, destination):
    """``(allocation, byte offset)`` of an LDS-DMA destination."""
    offset = 0
    while destination.op.name == "tile.smem_ptr_add":
        destination, moved_by = destination.op.operands
        offset += thread.value(moved_by)
    assert destination.op.name == "tile.smem_addr_of", destination.op.name
    (allocation,) = destination.op.operands
    return re.sub(r"_\d+$", "", allocation.name), offset


def _access(op, thread):
    """``(tensor, byte offset, LDS slot)`` of a Q/K/V/O access, else None."""
    at, first, count, unit = _ACCESSES[op.name]
    base = op.operands[at]
    if base.op is not None and base.op.name == "tile.buffer_rsrc":
        base = base.op.operands[0]
    tensor, offset = _pointer(thread, base)
    if tensor is None:
        return None
    offset += unit * sum(thread.value(o) for o in op.operands[first : first + count])
    slot = None
    if op.name == "tile.async_buffer_load_lds_addr":
        slot = _lds_slot(thread, op.operands[1])
    return tensor, offset, slot


def _accesses_by_thread(spec, engine):
    """``{thread id: Counter of (tensor, byte offset, LDS slot)}`` over every
    workgroup of ``spec``'s launch, for each lane of its first and last wave."""
    kernel = _kernel(spec, engine)
    params = {f"%{k}": v for k, v in k950.attention_dense_runtime_args(spec).items()}
    threads = k950.attention_dense_block(spec)[0]
    grid = k950.attention_dense_grid(spec)
    tids = [*range(WAVE_LANES), *range(threads - WAVE_LANES, threads)]
    walk = path_walk(lambda op: op.name in _ACCESSES, "a Q/K/V/O access")
    seen = {tid: collections.Counter() for tid in tids}
    for x in range(grid[0]):
        for y in range(grid[1]):
            for z in range(grid[2]):
                for tid in tids:

                    def visit(op, thread, _loops, tally=seen[tid]):
                        access = _access(op, thread)
                        if access is not None:
                            tally[access] += 1

                    walk(kernel.body, IntegerThread(params, (x, y, z), tid), visit)
    return seen


def _difference(got, want):
    missing = sorted((want - got).elements())[:4]
    extra = sorted((got - want).elements())[:4]
    return f"the packed body only: {missing}; the strided body only: {extra}"


@pytest.mark.parametrize("engine", ["python", "cpp"])
@pytest.mark.parametrize(("head_size", "block_m", "block_n", "body"), _CASES)
def test_strided_body_at_packed_strides_moves_the_packed_bytes(
    head_size, block_m, block_n, body, engine
):
    """Per lane, a strided body launched with packed strides reads and writes the
    bytes, and fills the LDS slots, its packed twin does (see the module
    docstring)."""
    strided, packed = _specs(head_size, block_m, block_n, body)
    got = _accesses_by_thread(strided, engine)
    want = _accesses_by_thread(packed, engine)
    for tid, accesses in want.items():
        tensors = {tensor for tensor, _, _ in accesses}
        assert tensors == {"q", "k", "v", "o"}, (
            f"thread {tid} of the packed twin accesses only {sorted(tensors)}: the "
            "walk no longer recognizes its loads and stores (_ACCESSES)"
        )
        assert got[tid] == accesses, (
            f"{body}, thread {tid} (wave {tid // WAVE_LANES}, lane "
            f"{tid % WAVE_LANES}): {_difference(got[tid], accesses)}"
        )


def test_a_one_row_issue_has_no_lane_row():
    """At head size 128 one narrow issue covers one row, so every lane is in it:
    asking for the lane's row refuses instead of emitting a row term."""
    b = IRBuilder("one_row_issue")
    lane_pos = k950._narrow_dma_lane_position(
        b, b.lane_id(), head_size=128, rows_per_instr=1
    )
    with pytest.raises(
        ValueError,
        match=r"DMA lane row failed - rows in the issue=1, expected more than 1",
    ):
        lane_pos.row()
