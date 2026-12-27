# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The shared fp8 KV sync-dequant tile loader (CPU only).

* ``fp8_kv_chunks_per_thread`` deals the tile evenly or refuses the shape at
  host time, before any IR exists;
* the emitted loop is one global load, one dequant and one LDS store per
  chunk, and never the ``tile.async_buffer_load_lds_addr`` DMA the bf16 KV
  loaders use -- that instruction has no register stop to dequant at, which
  is the whole reason this loader exists;
* the scale is applied as one explicit ``arith.fmul`` per element, never the
  fused ``cvt_scalef32`` (E8M0-only, truncates a non-power-of-two scale);
* ``kv_row_stride`` is invoked once per chunk rather than hoisted, which is
  what keeps two runtime-shape specs sharing a cache key from lowering to
  different IR;
* ``packed_group`` selects the row-group-packed K_lds layout and costs
  exactly one extra div/mod/mul/add per chunk.
"""

from __future__ import annotations

from collections import Counter

import pytest
from kernels.common._attention_fp8_kv_load import (
    FP8_KV_CHUNK_ELEMS,
    fp8_kv_chunks_per_thread,
    issue_fp8_kv_dequant_tile_load,
)
from rocke.core.ir import BF16, F32, FP8E4M3, I32, IRBuilder, PtrType

THREADS = 256


def _emit(*, block_n, head_size, threads=THREADS, packed_group=1, stride_calls=None):
    """Emit one tile load into a bare kernel; return the ops it added."""
    b = IRBuilder("k")
    ptr = b.param("k", PtrType(FP8E4M3, "global"))
    scale = b.param("k_scale", F32)
    kv_base = b.param("kv_base", I32)
    stride = b.param("kv_row_stride", I32)
    seqlen_kv = b.param("seqlen_kv", I32)
    tid = b.param("tid", I32)
    rows = block_n // packed_group
    lds = b.smem_alloc(BF16, [1, rows, head_size * packed_group])

    def _stride():
        if stride_calls is not None:
            stride_calls.append(stride)
        return stride

    n0 = len(b.kernel.body.ops)
    issue_fp8_kv_dequant_tile_load(
        b,
        ptr=ptr,
        lds=lds,
        buf_val=b.const_i32(0),
        tile_key0=b.const_i32(0),
        scale=scale,
        kv_base=kv_base,
        kv_row_stride=_stride,
        seqlen_kv=seqlen_kv,
        tid=tid,
        threads=threads,
        block_n=block_n,
        head_size=head_size,
        kv_dtype=FP8E4M3,
        dtype=BF16,
        packed_group=packed_group,
    )
    return Counter(o.name for o in b.kernel.body.ops[n0:])


# --- the host-side deal -----------------------------------------------------


@pytest.mark.parametrize(
    "block_n,head_size,threads,want",
    [
        (32, 64, 256, 1),  # exactly one chunk per thread
        (128, 64, 256, 4),
        (128, 128, 256, 8),
        (256, 128, 256, 16),
        (64, 64, 64, 8),  # a single wave
    ],
)
def test_chunks_per_thread_deals_the_whole_tile(block_n, head_size, threads, want):
    assert (
        fp8_kv_chunks_per_thread(block_n=block_n, head_size=head_size, threads=threads)
        == want
    )
    # the deal is exact: every element of the tile is owned once
    assert want * threads * FP8_KV_CHUNK_ELEMS == block_n * head_size


@pytest.mark.parametrize(
    "block_n,head_size,threads",
    [
        (100, 64, 256),  # 6400 % 2048 != 0
        (128, 65, 256),  # an odd head_size cannot align to 8-element chunks
        (16, 64, 256),  # fewer elements than one chunk per thread
        (128, 64, 100),  # a thread count that does not divide the tile
    ],
)
def test_chunks_per_thread_refuses_an_unservable_tile(block_n, head_size, threads):
    with pytest.raises(ValueError, match="must be divisible"):
        fp8_kv_chunks_per_thread(block_n=block_n, head_size=head_size, threads=threads)


def test_chunk_width_matches_the_dequant_helper():
    """The chunk is exactly what ``dequant_fp8x8_to_dtype`` consumes.

    Asserting the constant alone cannot catch the dequant helper's width
    changing underneath it, which is the skew that would matter: the loader
    would then load 8 elements and dequantise a different number. Emit one call
    and count its converts instead, since each ``cvt_pk_f32_fp8x4`` covers 4.
    """
    from rocke.helpers.attention import dequant_fp8x8_to_dtype

    b = IRBuilder("k")
    scale = b.param("s", F32)
    packed = b.param("p", PtrType(FP8E4M3, "global"))
    vec = b.global_load_vN(packed, b.const_i32(0), FP8E4M3, FP8_KV_CHUNK_ELEMS)
    n0 = len(b.kernel.body.ops)
    dequant_fp8x8_to_dtype(b, vec, scale, BF16)
    ops = Counter(o.name for o in b.kernel.body.ops[n0:])
    assert ops["arith.cvt_pk_f32_fp8x4"] * 4 == FP8_KV_CHUNK_ELEMS, (
        f"dequant helper converts {ops['arith.cvt_pk_f32_fp8x4'] * 4} elements "
        f"but the loader feeds it {FP8_KV_CHUNK_ELEMS}"
    )
    # One unfused scale multiply per element, the same invariant the loop pins.
    assert ops["arith.fmul"] == FP8_KV_CHUNK_ELEMS


# --- the emitted loop -------------------------------------------------------


@pytest.mark.parametrize(
    "block_n,head_size,chunks", [(32, 64, 1), (128, 64, 4), (128, 128, 8)]
)
def test_one_load_dequant_store_per_chunk(block_n, head_size, chunks):
    ops = _emit(block_n=block_n, head_size=head_size)
    assert ops["memref.global_load_vN"] == chunks
    assert ops["tile.smem_store_vN"] == chunks
    # dequant_fp8x8_to_dtype is two cvt_pk_f32_fp8x4 per 8-element chunk
    assert ops["arith.cvt_pk_f32_fp8x4"] == 2 * chunks
    # the out-of-range key clamp: one compare and one select per chunk
    assert ops["arith.cmp"] == chunks
    assert ops["arith.select"] == chunks


def test_never_emits_the_async_dma():
    """The DMA has no register stop, so an fp8 dequant cannot ride it."""
    ops = _emit(block_n=128, head_size=64)
    assert ops["tile.async_buffer_load_lds_addr"] == 0


@pytest.mark.parametrize(
    "block_n,head_size,chunks", [(32, 64, 1), (128, 64, 4), (128, 128, 8)]
)
def test_scale_is_one_unfused_fmul_per_element(block_n, head_size, chunks):
    """Explicit fmul, never the fused cvt_scalef32 (E8M0-only, truncating).

    Deleting the scale multiply from ``dequant_fp8x8_to_dtype`` drops this
    count to zero and fails here.
    """
    ops = _emit(block_n=block_n, head_size=head_size)
    assert ops["arith.fmul"] == chunks * FP8_KV_CHUNK_ELEMS
    assert ops["arith.cast_f32_to"] == chunks * FP8_KV_CHUNK_ELEMS


@pytest.mark.parametrize("chunks,block_n", [(1, 32), (4, 128), (8, 256)])
def test_row_stride_is_called_once_per_chunk(chunks, block_n):
    """Invoked per chunk, never hoisted.

    Two runtime-shape specs differing only in head counts share a cache key
    and a symbol; a hoisted stride made them lower to different IR under that
    one key, and the launcher cache then served whichever compiled first to
    both.
    """
    calls = []
    _emit(block_n=block_n, head_size=64, stride_calls=calls)
    assert len(calls) == chunks


def test_packed_group_costs_one_extra_div_mod_mul_add_per_chunk():
    """The row-group-packed K_lds layout, against the natural [token, dim] one."""
    flat = _emit(block_n=128, head_size=64, packed_group=1)
    packed = _emit(block_n=128, head_size=64, packed_group=4)
    chunks = 4
    for op in ("arith.div", "arith.mod", "arith.mul", "arith.add"):
        assert packed[op] - flat[op] == chunks, op
    # the data movement itself is unchanged
    for op in (
        "memref.global_load_vN",
        "tile.smem_store_vN",
        "arith.cvt_pk_f32_fp8x4",
        "arith.fmul",
    ):
        assert packed[op] == flat[op], op


def test_emitter_refuses_an_unservable_tile_before_emitting():
    """The host-side deal gates the emitter, so no partial IR is left behind."""
    b = IRBuilder("k")
    args = dict(
        ptr=b.param("k", PtrType(FP8E4M3, "global")),
        lds=b.smem_alloc(BF16, [1, 100, 64]),
        buf_val=b.const_i32(0),
        tile_key0=b.const_i32(0),
        scale=b.param("s", F32),
        kv_base=b.param("kb", I32),
        seqlen_kv=b.param("sl", I32),
        tid=b.param("tid", I32),
    )
    stride = b.param("st", I32)
    n0 = len(b.kernel.body.ops)  # after every argument is built
    with pytest.raises(ValueError, match="must be divisible"):
        issue_fp8_kv_dequant_tile_load(
            b,
            kv_row_stride=lambda: stride,
            threads=THREADS,
            block_n=100,
            head_size=64,
            kv_dtype=FP8E4M3,
            dtype=BF16,
            **args,
        )
    assert len(b.kernel.body.ops) == n0


# --- the fp8 store lands where the bf16 DMA would ------------------------------


def _dma_k_offset(key, d, *, head_size, rows_per_instr, group_stride, row_stride):
    """Element offset the bf16 async DMA lands ``(key, d)`` at, from the DMA's own
    rule rather than the loader's formula.

    One ``buffer_load ... lds`` instruction writes ``rows_per_instr`` CONSECUTIVE
    key rows contiguously, which is why D64 cannot carry a per-row pad. So group
    ``g = key // rows_per_instr`` starts at ``g * group_stride`` and the row's own
    data sits ``(key % rows_per_instr) * head_size`` into it. Any pad is the
    unwritten tail of the group. With one row per instruction there are no groups
    and the row stride carries the pad directly.
    """
    if rows_per_instr == 1:
        return key * row_stride + d
    return (
        (key // rows_per_instr) * group_stride + (key % rows_per_instr) * head_size + d
    )


_BINOP = {
    "arith.add": lambda a, b: a + b,
    "arith.mul": lambda a, b: a * b,
    "arith.div": lambda a, b: a // b,
    "arith.mod": lambda a, b: a % b,
}


def _fold_int_ops(ops, bindings):
    """Constant-fold the i32 ops of ``ops`` under concrete ``bindings``.

    Keyed by SSA name, so what comes back is what the loader actually emitted,
    not a re-typing of the formula it was supposed to emit. Float and vector ops
    are skipped: only the address and index chains are integer-valued, and they
    are the whole point here.
    """
    env = dict(bindings)
    for op in ops:
        have = [env[str(v)] for v in op.operands if str(v) in env]
        if len(have) != len(op.operands):
            continue  # depends on a value we do not model (a vector or float)
        if op.name == "arith.constant" and op.attrs.get("ity") == "i32":
            env[str(op.result)] = int(op.attrs["value"])
        elif op.name in _BINOP:
            env[str(op.result)] = _BINOP[op.name](*have)
        elif op.name == "arith.cmp" and op.attrs.get("pred") == "lt":
            env[str(op.result)] = have[0] < have[1]
        elif op.name == "arith.select":
            env[str(op.result)] = have[1] if have[0] else have[2]
    return env


@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_n", [32, 64, 128])
# Both pads must be non-negative multiples of 8 elements (16 bytes), so the
# K group pitch stays ds_read_b128-aligned.
@pytest.mark.parametrize("pad", [0, 8, 16, 24])
# One wave, the shipped block, and the 512-thread deal that block_m=256 brings.
# The per-thread chunk count falls as threads rise, so the loader's two terms
# (``it * threads`` and ``tid``) trade places across this axis: a model that
# folded the shipped 256 into either one passes at 256 and fails here.
@pytest.mark.parametrize("threads", [64, 256, 512])
def test_fp8_store_lands_where_the_bf16_dma_would(head_size, block_n, pad, threads):
    """The fp8 loader's LDS placement equals the bf16 DMA's, across the pad knobs.

    Reads the EMITTED index chain: the loader is emitted on a bare kernel, then
    each chunk's ``memref.global_load_vN`` address and its
    ``tile.smem_store_vN`` ``(row, col)`` are folded to concrete integers for
    every thread. The element the chunk fetched is recovered from the load
    address, so what is compared against the DMA rule is where the loader really
    puts the byte it really read.

    Do not reintroduce a local copy of the placement arithmetic here:
    re-typing the loader's own formula and comparing that to the DMA rule
    passes under a mutation that corrupts the packed-K column term, because
    the same corruption lands on both sides of the comparison.

    The knob walk reaches non-default ``lds_row_pad`` and ``lds_k_group_pad``
    under fp8 that no GPU case covers, and a disagreement is silently wrong
    numerics rather than a crash.
    """
    from kernels.common._attention_fp8_kv_load import fp8_kv_chunks_per_thread
    from kernels.gfx942.attention_dense import (
        Gfx942AttentionDenseSpec,
        _k_group_pad_active,
        _k_group_stride,
        _lds_row_stride,
        _rows_per_instr,
    )
    from rocke.core.ir import BF16, F32, FP8E4M3, I32, IRBuilder, PtrType

    spec = Gfx942AttentionDenseSpec(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=head_size,
        block_m=128,
        block_n=block_n,
        kv_storage_dtype="fp8e4m3",
        lds_row_pad=pad,
        lds_k_group_pad=pad,
    )
    rows_per_instr = _rows_per_instr(head_size)
    row_stride = _lds_row_stride(spec)
    packed = _k_group_pad_active(spec)
    # What the builder hands the loader, and the shape it allocates.
    packed_group = rows_per_instr if packed else 1
    group_stride = _k_group_stride(spec) if packed else row_stride
    last_dim = group_stride if packed else row_stride

    # One KV head, so the row stride is head_size and the load address decodes
    # straight back to (key, d) without the loader being told anything about it.
    if (block_n * head_size) % (threads * FP8_KV_CHUNK_ELEMS):
        pytest.skip(
            f"{block_n}x{head_size} does not deal evenly across {threads} threads"
        )
    chunks = fp8_kv_chunks_per_thread(
        block_n=block_n, head_size=head_size, threads=threads
    )
    b = IRBuilder("k")
    ptr = b.param("k", PtrType(FP8E4M3, "global"))
    scale = b.param("k_scale", F32)
    kv_base = b.param("kv_base", I32)
    stride = b.param("kv_row_stride", I32)
    seqlen_kv = b.param("seqlen_kv", I32)
    tid = b.param("tid", I32)
    lds = b.smem_alloc(BF16, [1, block_n // packed_group, last_dim])
    n0 = len(b.kernel.body.ops)
    issue_fp8_kv_dequant_tile_load(
        b,
        ptr=ptr,
        lds=lds,
        buf_val=b.const_i32(0),
        tile_key0=b.const_i32(0),
        scale=scale,
        kv_base=kv_base,
        kv_row_stride=lambda: stride,
        seqlen_kv=seqlen_kv,
        tid=tid,
        threads=threads,
        block_n=block_n,
        head_size=head_size,
        kv_dtype=FP8E4M3,
        dtype=BF16,
        packed_group=packed_group,
    )
    ops = b.kernel.body.ops[n0:]
    loads = [o for o in ops if o.name == "memref.global_load_vN"]
    stores = [o for o in ops if o.name == "tile.smem_store_vN"]
    assert len(loads) == len(stores) == chunks

    seen = {}
    for t in range(threads):
        env = _fold_int_ops(
            ops,
            {
                str(tid): t,
                str(kv_base): 0,
                str(stride): head_size,
                str(seqlen_kv): 1 << 30,  # no row is clamped away
            },
        )
        for load, store in zip(loads, stores):
            addr = env[str(load.operands[1])]
            # smem_store_vN(lds, [buf_val, row, col], value)
            row, col = env[str(store.operands[2])], env[str(store.operands[3])]
            key, d0 = divmod(addr, head_size)
            for j in range(FP8_KV_CHUNK_ELEMS):
                d = d0 + j
                assert (
                    0 <= col + j < last_dim
                ), f"fp8 store column {col + j} runs past the K_lds row width {last_dim}"
                got = row * last_dim + col + j
                want = _dma_k_offset(
                    key,
                    d,
                    head_size=head_size,
                    rows_per_instr=rows_per_instr if packed else 1,
                    group_stride=group_stride,
                    row_stride=row_stride,
                )
                assert got == want, (
                    f"tid={t} (key={key}, d={d}) fp8 store lands at {got}, "
                    f"DMA lands at {want}"
                )
                assert (
                    got not in seen
                ), f"offset {got} written twice: {seen[got]} and {(key, d)}"
                seen[got] = (key, d)
    assert (
        len(seen) == block_n * head_size
    ), f"loader covered {len(seen)} of {block_n * head_size} tile elements"


@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_n", [32, 64])
def test_the_out_of_range_key_clamp_targets_row_zero(head_size, block_n):
    """A key at or past ``seqlen_kv`` reads row 0 of its own (batch, head) slice.

    The load is a raw pointer load with no bounds check, so this select is the
    only thing standing between an over-prefetched tile and a read off the end
    of the cache. Nothing else in the suite makes it fire: every other fold
    binds ``seqlen_kv`` to a huge value precisely so it does not.

    What is asserted is the TARGET, not just that the address changed. Clamping
    to row 0 is safe because row 0 of the slice is always allocated. Clamping to
    any other row would also change the address while reading memory the slice
    may not own, so a test that only checked for a difference would accept it.
    The store side must be untouched: a clamped chunk still writes the LDS slot
    its key owns, because the caller discards that tile rather than skipping it.
    """
    from kernels.common._attention_fp8_kv_load import fp8_kv_chunks_per_thread
    from rocke.core.ir import BF16, F32, FP8E4M3, I32, IRBuilder, PtrType

    threads = 64
    chunks = fp8_kv_chunks_per_thread(
        block_n=block_n, head_size=head_size, threads=threads
    )
    b = IRBuilder("k")
    ptr = b.param("k", PtrType(FP8E4M3, "global"))
    scale = b.param("k_scale", F32)
    kv_base = b.param("kv_base", I32)
    stride = b.param("kv_row_stride", I32)
    seqlen_kv = b.param("seqlen_kv", I32)
    tid = b.param("tid", I32)
    tile_key0 = b.param("tile_key0", I32)
    lds = b.smem_alloc(BF16, [1, block_n, head_size])
    n0 = len(b.kernel.body.ops)
    issue_fp8_kv_dequant_tile_load(
        b,
        ptr=ptr,
        lds=lds,
        buf_val=b.const_i32(0),
        tile_key0=tile_key0,
        scale=scale,
        kv_base=kv_base,
        kv_row_stride=lambda: stride,
        seqlen_kv=seqlen_kv,
        tid=tid,
        threads=threads,
        block_n=block_n,
        head_size=head_size,
        kv_dtype=FP8E4M3,
        dtype=BF16,
        packed_group=1,
    )
    ops = b.kernel.body.ops[n0:]
    loads = [o for o in ops if o.name == "memref.global_load_vN"]
    stores = [o for o in ops if o.name == "tile.smem_store_vN"]
    assert len(loads) == len(stores) == chunks

    # The tile starts on the last in-range key, so the first key of the tile is
    # live and every later one is past the end: both sides of the select fire
    # within one fold rather than needing two runs to compare.
    base, cut = 4096, block_n
    for t in range(threads):
        env = _fold_int_ops(
            ops,
            {
                str(tid): t,
                str(kv_base): base,
                str(stride): head_size,
                str(seqlen_kv): cut,
                str(tile_key0): cut - 1,
            },
        )
        for load, store in zip(loads, stores):
            addr = env[str(load.operands[1])]
            row, col = env[str(store.operands[2])], env[str(store.operands[3])]
            # The store side names the key this chunk owns, unclamped.
            key, d0 = row, col
            kv_row = (cut - 1) + key
            want_row = kv_row if kv_row < cut else 0
            assert addr == base + want_row * head_size + d0, (
                f"tid={t} key={key} (kv_row={kv_row}, seqlen_kv={cut}) reads "
                f"{addr}, expected row {want_row} at {base + want_row * head_size + d0}"
            )
            assert 0 <= row < block_n and 0 <= col < head_size


def _flatten(op):
    """``op`` and every op nested in its regions, in emission order."""
    yield op
    for region in getattr(op, "regions", ()):
        for child in region.ops:
            yield from _flatten(child)


@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_n", [32, 64])
@pytest.mark.parametrize("block_m", [128, 256])
@pytest.mark.parametrize("lds_row_pad", [None, 8])
def test_built_kernel_fp8_k_stores_tile_exactly_like_the_dma(
    head_size, block_n, block_m, lds_row_pad
):
    """The BUILT gfx942 kernel's fp8 K stores cover the tile the way the DMA does.

    The sibling test above calls the loader directly, so it pins the loader
    given a ``packed_group`` and says nothing about the one the builder passes.
    Replacing the builder's ``K_GROUP if KPAD_D64 else 1`` argument with ``1``
    left that test, and every other CPU suite, green.

    This folds the real kernel instead: ``gpu.thread_id`` is bound to each
    thread and the emitted ``(row, col)`` of every ``tile.smem_store_vN`` into
    K_lds is evaluated, then the SET of element offsets is compared with the
    set the bf16 DMA writes. No per-thread formula is restated, so the only
    thing asserted is that the two paths tile K_lds identically and that every
    element is written exactly once.

    The row stride comes from the shape of the EMITTED ``tile.smem_alloc``,
    and the reference is the bf16 DMA build's own allocations, rather than
    either being restated from ``_lds_row_stride(spec)``. Both buffers are
    folded, not K alone, and the pads and the CTA width are parametrised
    rather than left at one default thread count.

    Three things are asserted per buffer, and the last two are what make the
    check bite: no element is written twice, every store lands inside the
    emitted allocation, and exactly ``block_n * head_size`` elements are
    covered. K_lds is PADDED (``rows * last_dim`` exceeds the tile), so
    containment alone would admit a tiling that skipped part of the tile and
    wrote pad instead. K additionally has its offset SET compared with
    :func:`_dma_k_offset`, the DMA's published rule, built from the stride
    helpers while ``got`` is built from the emitted ``last_dim`` -- so a
    builder whose row stride drifts from the helper that rule is stated in
    cannot cancel out on both sides of the comparison.
    """
    from kernels.gfx942.attention_dense import (
        Gfx942AttentionDenseSpec,
        _k_group_pad_active,
        _k_group_stride,
        _lds_row_stride,
        _rows_per_instr,
        build_attention_dense,
    )

    fields = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=head_size,
        causal=True,
        dtype="bf16",
        block_m=block_m,
        block_n=block_n,
        use_cfvst=False,
        persistent=False,
    )
    if lds_row_pad is not None:
        fields["lds_row_pad"] = lds_row_pad
    try:
        spec = Gfx942AttentionDenseSpec(kv_storage_dtype="fp8e4m3", **fields)
        bf16_spec = Gfx942AttentionDenseSpec(**fields)
    except ValueError as exc:
        pytest.skip(f"spec not constructible at this combination: {exc}")
    threads = (spec.block_m // 32) * 64
    if (block_n * head_size) % (threads * FP8_KV_CHUNK_ELEMS):
        pytest.skip(
            f"block_n*head_size={block_n * head_size} is not a whole number of "
            f"{threads}-thread chunks of {FP8_KV_CHUNK_ELEMS}; the loader "
            "refuses this tile rather than emitting a tail guard"
        )

    def _allocs(built):
        """``{ssa name: shape}`` for every emitted LDS allocation."""
        return {
            str(o.results[0]): tuple(o.results[0].type.shape)
            for o in (x for top in built.body.ops for x in _flatten(top))
            if o.name == "tile.smem_alloc"
        }

    kernel = build_attention_dense(spec, arch="gfx942")
    bf16_kernel = build_attention_dense(bf16_spec, arch="gfx942")
    fp8_allocs, dma_allocs = _allocs(kernel), _allocs(bf16_kernel)
    # The DMA build is the reference. If fp8 allocated K_lds or V_lds at a
    # different geometry, the two paths cannot be tiling them the same way,
    # whatever the per-thread offsets then work out to.
    assert sorted(fp8_allocs.values()) == sorted(dma_allocs.values()), (
        f"fp8 allocates LDS as {sorted(fp8_allocs.values())} but the bf16 DMA "
        f"build allocates {sorted(dma_allocs.values())}"
    )

    ops = [o for top in kernel.body.ops for o in _flatten(top)]
    tids = [o for o in ops if o.name == "gpu.thread_id"]
    assert len(tids) == 1, f"expected one gpu.thread_id, got {len(tids)}"
    stores = [o for o in ops if o.name == "tile.smem_store_vN"]
    assert stores, "no fp8 LDS stores in the built kernel"

    # Both buffers, each against its own emitted shape. Keyed by the SSA name
    # the store targets, so K and V are never conflated.
    by_buffer: dict[str, list] = {}
    for store in stores:
        by_buffer.setdefault(str(store.operands[0]), []).append(store)
    assert len(by_buffer) == 2, (
        f"expected fp8 stores into K_lds and V_lds, got {len(by_buffer)} "
        f"buffer(s): {sorted(by_buffer)}"
    )

    # K_lds is the buffer the DMA packs in row GROUPS, so it is the one with
    # a published tiling rule to compare against. It is the padded one, so it
    # is also the one a containment-only check would let drift.
    packed = _k_group_pad_active(spec)
    row_stride = _lds_row_stride(spec)
    group_stride = _k_group_stride(spec) if packed else row_stride
    dma_k_offsets = {
        _dma_k_offset(
            key,
            d,
            head_size=head_size,
            rows_per_instr=_rows_per_instr(head_size) if packed else 1,
            group_stride=group_stride,
            row_stride=row_stride,
        )
        for key in range(block_n)
        for d in range(head_size)
    }
    k_lds = str(stores[0].operands[0])

    folded = [_fold_int_ops(ops, {str(tids[0].result): t}) for t in range(threads)]
    for buffer, buffer_stores in sorted(by_buffer.items()):
        shape = fp8_allocs[buffer]
        last_dim = shape[-1]
        # Every element the allocation can address. Containment in this is the
        # weak half of the check: K_lds is PADDED (its rows*last_dim exceeds
        # block_n*head_size), so staying inside it does not mean the tile was
        # covered. The two assertions after the fold carry that.
        want = {
            row * last_dim + col for row in range(shape[-2]) for col in range(last_dim)
        }
        got: dict[int, int] = {}
        for t, env in enumerate(folded):
            for store in buffer_stores:
                row, col = env[str(store.operands[2])], env[str(store.operands[3])]
                for j in range(FP8_KV_CHUNK_ELEMS):
                    off = row * last_dim + col + j
                    assert off not in got, (
                        f"{buffer} element {off} written twice, by thread "
                        f"{got[off]} and thread {t}"
                    )
                    got[off] = t
        stray = set(got) - want
        assert not stray, (
            f"{buffer} shape {shape}: {len(stray)} store offsets fall outside "
            f"the allocation, lowest {min(stray)}, highest {max(stray)}"
        )
        # Exact coverage: every element of the LOGICAL tile written once, so a
        # tiling that stayed inside the padded allocation while skipping part
        # of the tile (or writing a pad element instead) still fails.
        assert len(got) == block_n * head_size, (
            f"{buffer} shape {shape}: fp8 stores cover {len(got)} elements, "
            f"the tile is block_n*head_size={block_n * head_size}"
        )
        if buffer == k_lds:
            # And for K specifically, the SET matches the bf16 DMA's own
            # tiling rule. ``got`` is built with the EMITTED last_dim while
            # dma_k_offsets comes from the stride helpers, so a builder whose
            # row stride drifts from the helper the DMA rule is stated in
            # fails here rather than cancelling out on both sides.
            assert set(got) == dma_k_offsets, (
                f"K_lds shape {shape}: fp8 stores cover "
                f"{len(set(got) - dma_k_offsets)} offsets the bf16 DMA does "
                f"not, and miss {len(dma_k_offsets - set(got))} it writes "
                f"(packed_group={_rows_per_instr(head_size) if packed else 1})"
            )


@pytest.mark.parametrize("head_size", [64, 128])
def test_built_kernel_drains_lgkm_between_the_fp8_stores_and_the_barrier(head_size):
    """The load-bearing ``s_waitcnt lgkmcnt=0`` sits before the tile barrier.

    Unlike the bf16 DMA, the fp8 path's LDS writes are in-loop ``ds_write``s,
    so the tile-start barrier needs an lgkm drain ahead of it. Without one,
    gfx90a and later let LLVM sink the wait past the barrier to the ``ds_read``
    consumer under FeatureBackOffBarrier, which is a read-after-barrier race:
    wrong numbers, intermittently, only on hardware.

    Deleting that one line left every CPU test green and moved only a golden
    hash, which is exactly the shape of change a re-bless waves through. This
    asserts the ordering property instead, so the wait has a test that says
    what it is for rather than a hash that says the bytes changed.
    """
    from kernels.gfx942.attention_dense import (
        Gfx942AttentionDenseSpec,
        build_attention_dense,
    )

    spec = Gfx942AttentionDenseSpec(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=head_size,
        causal=True,
        dtype="bf16",
        block_m=128,
        block_n=64,
        kv_storage_dtype="fp8e4m3",
        use_cfvst=False,
        persistent=False,
    )
    kernel = build_attention_dense(spec, arch="gfx942")
    ops = [o for top in kernel.body.ops for o in _flatten(top)]
    names = [o.name for o in ops]
    assert "tile.smem_store_vN" in names, "no fp8 LDS stores in the built kernel"
    assert "tile.s_barrier_bare" in names, "no tile barrier in the built kernel"

    last_store = max(i for i, n in enumerate(names) if n == "tile.smem_store_vN")
    after = [
        i for i, n in enumerate(names) if n == "tile.s_barrier_bare" and i > last_store
    ]
    assert after, (
        "the fp8 tile load's last LDS store is not followed by a barrier, so "
        "there is no barrier for the lgkm drain to precede"
    )
    barrier = min(after)

    def _lgkm(op):
        attrs = getattr(op, "attrs", None) or {}
        return attrs.get("lgkmcnt")

    drains = [
        i
        for i in range(last_store + 1, barrier)
        if names[i] == "tile.s_waitcnt" and _lgkm(ops[i]) == 0
    ]
    assert drains, (
        "no s_waitcnt with lgkmcnt=0 between the fp8 tile load's last LDS "
        f"store (op {last_store}) and the following barrier (op {barrier}); "
        "without it LLVM may sink the wait past the barrier to the ds_read"
    )


@pytest.mark.parametrize("head_size", [64, 128])
def test_built_kernel_scales_each_fp8_tensor_with_its_own_kernarg(head_size):
    """Every dequant multiply traces back to the tensor whose scale it uses.

    The builder makes two calls into the same loader closure, one per tensor,
    differing only in which pointer and which scale kernarg they bind. Swapping
    those two arguments produces a kernel that builds, lowers, compiles and
    tiles LDS identically, and is wrong by the ratio of the two scales -- a
    quiet numeric error that only silicon with unequal K and V scales would
    show, and the fp8 GPU lanes cannot run on every box.

    So the pairing is asserted structurally: each ``arith.fmul`` against a
    scale kernarg is traced back through the convert chain to the
    ``memref.global_load_vN`` that produced its value, and that load's pointer
    must be the matching tensor. This is a claim about the kernel the builder
    emits, not about the loader, which never sees either name.
    """
    from kernels.gfx942.attention_dense import (
        Gfx942AttentionDenseSpec,
        build_attention_dense,
    )

    spec = Gfx942AttentionDenseSpec(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=head_size,
        causal=True,
        dtype="bf16",
        block_m=128,
        block_n=64,
        kv_storage_dtype="fp8e4m3",
        use_cfvst=False,
        persistent=False,
    )
    kernel = build_attention_dense(spec, arch="gfx942")
    ops = [o for top in kernel.body.ops for o in _flatten(top)]
    # Keyed off ``results``, not ``result``: a multi-result op (``scf.for``
    # carries one per loop-carried value) raises on the singular accessor.
    by_result = {
        str(value): o for o in ops for value in getattr(o, "results", ()) or ()
    }

    def _source_pointer(value, seen):
        """The global-load pointer ``value`` descends from, or None."""
        name = str(value)
        if name in seen:
            return None
        seen.add(name)
        op = by_result.get(name)
        if op is None:
            return None
        if op.name == "memref.global_load_vN":
            return str(op.operands[0])
        for operand in op.operands:
            found = _source_pointer(operand, seen)
            if found is not None:
                return found
        return None

    want = {"%k_scale": "%k_ptr", "%v_scale": "%v_ptr"}
    pairs = []
    for op in ops:
        if op.name != "arith.fmul":
            continue
        scales = [o for o in op.operands if str(o) in want]
        if not scales:
            continue
        scale = str(scales[0])
        other = [o for o in op.operands if str(o) != scale]
        pointer = _source_pointer(other[0], set())
        if pointer is None:
            continue
        pairs.append((scale, pointer))
        assert pointer == want[scale], (
            f"a dequant multiply scales a value loaded from {pointer} by "
            f"{scale}; {scale} belongs to {want[scale]}"
        )
    # Both tensors must actually be present, or the loop above proves nothing.
    assert {s for s, _ in pairs} == set(want), (
        f"expected dequant multiplies against both scales, saw "
        f"{sorted({s for s, _ in pairs})}"
    )


# --- the 32-bit addressing limit -------------------------------------------


@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_n", [32, 64, 128])
@pytest.mark.parametrize("packed_group", [1, 4])
def test_every_emitted_index_is_i32(head_size, block_n, packed_group):
    """Nothing in the loader's address or index chain is wider than i32.

    The loader's ADDRESSING LIMIT note is only true while the chain stays
    32-bit: the moment one term is i64 the ceiling moves and the preflight gate
    that pairs with it becomes the wrong bound in the other direction, refusing
    caches the kernel could address. Both readings are silent, so the width is
    pinned here rather than described.

    Checked on the emitted ops, not on the source, so a widened helper (a stride
    callable returning i64, an i64 ``kv_base``) fails here instead of changing
    the ceiling unobserved.
    """
    from rocke.core.ir import BF16, F32, FP8E4M3, I32, IRBuilder, PtrType

    b = IRBuilder("k")
    ptr = b.param("k", PtrType(FP8E4M3, "global"))
    scale = b.param("k_scale", F32)
    kv_base = b.param("kv_base", I32)
    stride = b.param("kv_row_stride", I32)
    seqlen_kv = b.param("seqlen_kv", I32)
    tid = b.param("tid", I32)
    lds = b.smem_alloc(BF16, [1, block_n // packed_group, head_size * packed_group])
    n0 = len(b.kernel.body.ops)
    issue_fp8_kv_dequant_tile_load(
        b,
        ptr=ptr,
        lds=lds,
        buf_val=b.const_i32(0),
        tile_key0=b.const_i32(0),
        scale=scale,
        kv_base=kv_base,
        kv_row_stride=lambda: stride,
        seqlen_kv=seqlen_kv,
        tid=tid,
        threads=THREADS,
        block_n=block_n,
        head_size=head_size,
        kv_dtype=FP8E4M3,
        dtype=BF16,
        packed_group=packed_group,
    )
    ops = b.kernel.body.ops[n0:]
    integral = [
        (o, r)
        for o in ops
        for r in o.results
        if str(r.type).startswith("i") and str(r.type) != "i1"
    ]
    assert integral, "the loader emitted no integer-valued op"
    wide = [(o.name, str(r), str(r.type)) for o, r in integral if str(r.type) != "i32"]
    assert not wide, f"the index chain is not i32 everywhere: {wide}"

    # The address operand of every global load, and the (row, col) of every LDS
    # store, are the terms the limit is actually about.
    for op in ops:
        if op.name == "memref.global_load_vN":
            assert str(op.operands[1].type) == "i32"
        elif op.name == "tile.smem_store_vN":
            for v in op.operands[1:4]:
                assert str(v.type) == "i32"


def _fp8_limit_spec(
    arch, *, seqlen_kv, batch=1, num_kv_heads=1, head_size=64, block_n=64
):
    """An fp8 dense spec on ``arch`` whose KV extent is the thing under test."""
    kwargs = dict(
        batch=batch,
        seqlen_q=512,
        seqlen_kv=seqlen_kv,
        num_query_heads=8,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        causal=True,
        dtype="bf16",
        block_n=block_n,
        kv_storage_dtype="fp8e4m3",
        persistent=False,
    )
    if arch == "gfx942":
        from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec

        return Gfx942AttentionDenseSpec(use_cfvst=False, **kwargs)
    from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

    return Gfx950AttentionDenseSpec(**kwargs)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_preflight_refuses_exactly_at_the_fp8_element_limit(arch):
    """The dense preflight gate lands on the loader's own 2^31-element ceiling.

    The loader's index is a 32-bit ELEMENT offset and it emits no guard of its
    own, so the only thing standing between an over-large fp8 cache and an
    ``add nsw`` the compiler is free to assume never overflows is
    ``check_dense_spec_preflight``. That gate is written in BYTES against
    ``spec.kv_elem_bytes``, which is 1 under fp8, and the loader's note leans on
    the two bounds coinciding there. This pins the coincidence.

    The step between adjacent accepted shapes is ``block_n`` keys, so the
    largest accepted extent is checked to be under the limit and the next one up
    is checked to be exactly at it, with the step above refused too.
    """
    from kernels.common.attention_dense_spec import (
        INT32_LIMIT,
        check_dense_spec_preflight,
    )

    head_size, block_n = 64, 64
    elems_per_key = head_size  # batch=1, one KV head
    at_limit = INT32_LIMIT // elems_per_key
    assert at_limit % block_n == 0, "pick a shape whose limit lands on a tile edge"

    below = _fp8_limit_spec(arch, seqlen_kv=at_limit - block_n)
    assert below.kv_elem_bytes == 1, "fp8 KV must be 1 byte for the bounds to coincide"
    ok, why = check_dense_spec_preflight(below)
    assert ok, f"{arch}: the largest in-range fp8 cache was refused: {why}"
    # The last element this shape can address, plus the rest of its chunk.
    last = (at_limit - block_n) * elems_per_key - 1
    assert last + FP8_KV_CHUNK_ELEMS < INT32_LIMIT

    for seqlen_kv, label in (
        (at_limit, "exactly at"),
        (at_limit + block_n, "one tile past"),
    ):
        spec = _fp8_limit_spec(arch, seqlen_kv=seqlen_kv)
        ok, why = check_dense_spec_preflight(spec)
        assert not ok, f"{arch}: an fp8 cache {label} the 32-bit limit was accepted"
        assert "32-bit" in why, why
        assert seqlen_kv * elems_per_key >= INT32_LIMIT


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_the_largest_accepted_fp8_shape_folds_inside_i32(arch):
    """Fold the real chain at the largest accepted shape: no term reaches 2^31.

    The previous test reads the gate's arithmetic. This one reads the loader's,
    at the worst-case bindings that shape allows (the last KV row, the last
    thread, the last chunk), so the claim is about the offset the kernel forms
    rather than about the formula the gate uses.
    """
    from kernels.common.attention_dense_spec import (
        INT32_LIMIT,
        check_dense_spec_preflight,
    )
    from rocke.core.ir import BF16, F32, FP8E4M3, I32, IRBuilder, PtrType

    head_size, block_n, threads = 64, 64, THREADS
    elems_per_key = head_size
    seqlen_kv = INT32_LIMIT // elems_per_key - block_n
    spec = _fp8_limit_spec(arch, seqlen_kv=seqlen_kv)
    ok, why = check_dense_spec_preflight(spec)
    assert ok, why

    b = IRBuilder("k")
    ptr = b.param("k", PtrType(FP8E4M3, "global"))
    scale = b.param("k_scale", F32)
    kv_base = b.param("kv_base", I32)
    stride = b.param("kv_row_stride", I32)
    seqlen_p = b.param("seqlen_kv", I32)
    tid = b.param("tid", I32)
    tile_key0 = b.param("tile_key0", I32)
    lds = b.smem_alloc(BF16, [1, block_n, head_size])
    n0 = len(b.kernel.body.ops)
    issue_fp8_kv_dequant_tile_load(
        b,
        ptr=ptr,
        lds=lds,
        buf_val=b.const_i32(0),
        tile_key0=tile_key0,
        scale=scale,
        kv_base=kv_base,
        kv_row_stride=lambda: stride,
        seqlen_kv=seqlen_p,
        tid=tid,
        threads=threads,
        block_n=block_n,
        head_size=head_size,
        kv_dtype=FP8E4M3,
        dtype=BF16,
        packed_group=1,
    )
    ops = b.kernel.body.ops[n0:]

    # Worst case for a flat packed cache: one batch, one KV head, so kv_base is
    # 0 and the row stride is head_size, and the last tile starts at the last
    # block_n keys.
    env = _fold_int_ops(
        ops,
        {
            str(tid): threads - 1,
            str(kv_base): 0,
            str(stride): elems_per_key,
            str(seqlen_p): seqlen_kv,
            str(tile_key0): seqlen_kv - block_n,
        },
    )
    addrs = [env[str(o.operands[1])] for o in ops if o.name == "memref.global_load_vN"]
    assert addrs, "no global loads folded"
    top = max(addrs) + FP8_KV_CHUNK_ELEMS - 1
    assert top < INT32_LIMIT, (
        f"{arch}: the loader forms element offset {top} at the largest shape "
        f"the preflight accepts, which is at or past the i32 ceiling "
        f"{INT32_LIMIT}"
    )
    assert top == seqlen_kv * elems_per_key - 1, (
        f"{arch}: the worst-case fold reached {top}, not the last element of "
        f"the cache ({seqlen_kv * elems_per_key - 1}); the bindings no longer "
        f"describe the worst case"
    )
    assert all(v < INT32_LIMIT for v in env.values() if isinstance(v, int))
