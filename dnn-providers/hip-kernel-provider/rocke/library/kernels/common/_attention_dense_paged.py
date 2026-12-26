# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Paged K/V (block table) pieces shared by the gfx942 and gfx950 dense prefill kernels.

The cache is ``[num_kv_blocks, block_size, num_kv_heads, head_size]``; sequence
``s``'s logical page ``j`` lives at physical block ``block_tables[s][j]``. The
spec's paged validation keeps every wave's rows of a K/V tile in one page, so one
block-table lookup per wave serves all of the wave's rows.
"""

from __future__ import annotations

from rocke.core.ir import I32, I64, PtrType
from rocke.helpers.spec import require_bool

from kernels.common._attention_dense_varlen import (
    check_bottom_right_lengths,
    sequence_lengths,
)
from kernels.common._attention_kv_addr_checks import check_block_table_rows


def declare_paged_params(b):
    """Declare ``block_tables``, ``kv_lens``, ``block_table_stride``, in ABI order."""
    block_tables = b.param(
        "block_tables", PtrType(I32, "global"), noalias=True, readonly=True, align=4
    )
    kv_lens = b.param(
        "kv_lens", PtrType(I32, "global"), noalias=True, readonly=True, align=4
    )
    bt_stride = b.param("block_table_stride", I32)
    return block_tables, kv_lens, bt_stride


def paged_page_bytes(spec) -> int:
    """Bytes of one cache page (``block_size`` rows of all kv heads)."""
    return page_bytes_of(
        spec.block_size, spec.num_kv_heads, spec.head_size, spec.kv_elem_bytes
    )


def page_bytes_of(
    block_size: int, num_kv_heads: int, head_size: int, kv_elem_bytes: int = 2
) -> int:
    """:func:`paged_page_bytes` from plain ints, before a spec exists."""
    return block_size * num_kv_heads * head_size * kv_elem_bytes


def paged_tile_check(block_size: int, block_m: int, block_n: int) -> tuple[bool, str]:
    """Whether pages of ``block_size`` keys fit a ``block_m`` x ``block_n`` tile: whole
    pages per KV tile, and each wave's rows of a tile (one wave per 32 query rows)
    inside one page, so one lookup per wave serves its rows."""
    if block_n % block_size:
        return False, (
            f"block_n ({block_n}) must be a multiple of page block_size ({block_size})"
        )
    waves = block_m // 32
    if waves < 1 or waves > block_n:
        return False, f"paged tile requires 1..{block_n} waves, got {waves}"
    rows_per_wave = block_n // waves
    if block_size < rows_per_wave or block_size % rows_per_wave:
        return False, (
            f"paged block_size ({block_size}) must be >= and a multiple of "
            f"ROWS_PER_WAVE ({rows_per_wave})"
        )
    return True, ""


def paged_seq_setup(b, bt, kv_lens, bt_stride, block_size: int):
    """Return ``(seq_base, n_pages, kv_len)``: the sequence's block-table row offset,
    its live page count ``ceil(kv_lens[bt] / block_size)``, which bounds every
    lookup, and ``kv_lens[bt]`` itself."""
    seq_base = b.mul(bt, bt_stride)
    kv_len = b.global_load_i32(kv_lens, bt)
    n_pages = b.div(
        b.add(kv_len, b.const_i32(block_size - 1)),
        b.const_i32(block_size),
    )
    return seq_base, n_pages, kv_len


def paged_wave_block_id(b, block_tables, seq_base, n_pages, wave_key0, block_size: int):
    """Physical block id of the page holding key ``wave_key0``.

    ``wave_key0`` is the wave's first key of the tile; it must be non-negative, so
    the page split is a shift and a mask. A page past ``n_pages`` reads block 0.
    The id itself is not range-checked here: the i32 form bounds it by the
    whole-cache resource (:func:`paged_wave_row_base`), the i64 form clamps it
    (:func:`paged_page_rsrc`).
    """
    page = b.lshr(wave_key0, b.const_i32(block_size.bit_length() - 1))
    return b.masked_global_load(
        block_tables,
        b.add(seq_base, page),
        b.cmp_lt(page, n_pages),
        b.const_i32(0),
        dtype=I32,
        align=4,
    )


def paged_wave_row_base(b, block_tables, seq_base, n_pages, wave_key0, block_size: int):
    """Physical row of the page holding key ``wave_key0`` (``block_id * block_size``).

    The K/V buffer resource spans the whole cache (``num_kv_blocks`` pages of
    :func:`paged_page_bytes`), so an id slightly past it reads 0, but a large one wraps
    in the i32 offset and can land on another page: only the launcher's
    ``validate_paged`` content check catches a corrupt table.
    """
    block_id = paged_wave_block_id(
        b, block_tables, seq_base, n_pages, wave_key0, block_size
    )
    return b.mul(block_id, b.const_i32(block_size))


def paged_page_bytes_ir(b, block_size: int, kv_row_bytes):
    """:func:`paged_page_bytes` as an IR value: ``kv_row_bytes`` is the byte stride of
    one cache row (all kv heads), a kernarg-derived value on the runtime-shape path."""
    return b.mul(kv_row_bytes, b.const_i32(block_size))


def paged_kv_rsrcs(b, k, v, num_kv_blocks, page_bytes, use_i64: bool):
    """``(k_rsrc, v_rsrc, page_bounds)`` of the paged K/V caches; ``num_kv_blocks``
    and ``page_bytes`` are i32 IR values.

    The i32 form bounds both caches by the whole cache (``num_kv_blocks`` pages of
    :func:`paged_page_bytes`): any page id the table can name is in range, and the spec
    admits it only while the cache fits the i32 buffer range, so the product cannot
    wrap. Its ``page_bounds`` is None. The i64 form has no whole-cache resource, since
    the cache is past what an i32 ``num_records`` and voffset can address: one resource
    per page is built per wave and tile (:func:`paged_wave_view`) from ``page_bounds``.
    """
    if use_i64:
        return None, None, (num_kv_blocks, page_bytes)
    cache_bytes = b.mul(num_kv_blocks, page_bytes)
    return b.buffer_rsrc(k, cache_bytes), b.buffer_rsrc(v, cache_bytes), None


def paged_page_rsrc(b, base_ptr, block_id, num_kv_blocks, page_bytes):
    """Buffer resource over the one page ``block_id`` of the cache at ``base_ptr``
    (``use_i64_kv_addr``): the 64-bit page base goes into the resource, so the
    voffset stays within a page (:func:`paged_in_page_row`). ``num_kv_blocks`` and
    ``page_bytes`` are i32 IR values (:func:`paged_page_bytes_ir`).

    ``block_id`` must be wave-uniform (one page per wave and tile). Unlike the i32
    form, nothing bounds a bad id here: it would be an arbitrary 64-bit address. So
    it is clamped (unsigned, so a negative id clamps too) to the last block: a
    corrupt table reads a real page instead of faulting; ``validate_paged`` still
    reports it on the host. ``num_records`` is one page, never the whole cache: a
    range past the page's allocation could fault. Reads past ``num_records`` return
    zero (CDNA3/CDNA4 ISA, buffer range checking §9.1.5.1; LDS-DMA clamping §9.1.9.1).
    """
    block_id = b.readfirstlane(block_id)
    block_id = b.select(
        b.cmp_ult(block_id, num_kv_blocks),
        block_id,
        b.sub(num_kv_blocks, b.const_i32(1)),
    )
    page_base = b.mul(b.zext(block_id, I64), b.zext(page_bytes, I64))
    return b.buffer_rsrc(b.global_ptr_add(base_ptr, page_base), page_bytes)


def paged_wave_page_rsrc(
    b, base_ptr, block_tables, seq_base, n_pages, wave_key0, block_size: int, bounds
):
    """Resource over the page holding key ``wave_key0`` (``use_i64_kv_addr``): one
    per wave and tile, shared by all of the wave's copies of the tile, rows then
    addressed within the page. ``bounds`` is ``(num_kv_blocks, page_bytes)`` as
    :func:`paged_page_rsrc` takes them."""
    block_id = paged_wave_block_id(
        b, block_tables, seq_base, n_pages, wave_key0, block_size
    )
    return paged_page_rsrc(b, base_ptr, block_id, *bounds)


def paged_in_page_row(b, key, block_size: int):
    """Row of logical key ``key`` (non-negative) within its page."""
    return b.land(key, b.const_i32(block_size - 1))


def paged_kv_row(b, row_base, key, block_size: int):
    """Cache row of logical key ``key`` (non-negative) in the page at ``row_base``."""
    return b.add(row_base, paged_in_page_row(b, key, block_size))


def paged_wave_view(
    b, src, rsrc, block_tables, seq_base, n_pages, wave_key0, block_size: int, bounds
):
    """``(rsrc, row_of)`` for keys in the page of ``wave_key0`` (a wave's or a tile's
    rows, which the spec keeps in one page): the block-table lookup is emitted
    here, ``row_of(key)`` emits the row of logical key ``key`` where it is called.

    ``bounds`` is the ``page_bounds`` of :func:`paged_kv_rsrcs`. With it (i64) the
    returned resource is the page's own and rows are within the page; without it
    ``rsrc`` (the whole cache of ``src``) is returned and rows are cache rows.
    """
    if bounds is not None:
        rsrc = paged_wave_page_rsrc(
            b, src, block_tables, seq_base, n_pages, wave_key0, block_size, bounds
        )
        return rsrc, lambda key: paged_in_page_row(b, key, block_size)
    row_base = paged_wave_row_base(
        b, block_tables, seq_base, n_pages, wave_key0, block_size
    )
    return rsrc, lambda key: paged_kv_row(b, row_base, key, block_size)


def paged_ceil_tiles(b, kv_len, block_n: int):
    """KV tiles of a sequence of ``kv_len`` keys, the partial last one included: it
    is visited, and the upper mask drops its keys past ``kv_len``
    (:func:`paged_kv_tail_tile`)."""
    return b.div(b.add(kv_len, b.const_i32(block_n - 1)), b.const_i32(block_n))


def paged_kv_tail_tile(b, tile, kv_len, block_n: int):
    """``tile`` capped at the first KV tile that holds a key past ``kv_len``.

    Top-left paged varlen: a row past its sequence's ``kv_len`` reaches the partial
    last KV tile, whose keys past ``kv_len`` causal no longer hides (it does only
    for ``q_len <= kv_len``, so bottom-right rows never reach them). So the causal
    bound is clamped to ``kv_len - 1`` and this cap keeps that tile out of the
    phases without the causal mask.
    """
    full = b.div(kv_len, b.const_i32(block_n))
    return b.select(b.cmp_lt(tile, full), tile, full)


def validate_paged_launch(
    spec,
    k,
    v,
    block_tables,
    kv_lens,
    validate_paged: bool,
    *,
    q=None,
    out=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
):
    """Host checks of a paged dense launch, before compile/launch.

    Always (metadata only), as the unified binding checks its paged inputs:
    ``block_tables`` [batch, >= pages] and ``kv_lens`` [batch] are int32 arrays with
    unit inner stride on the K/V device, and the K/V caches are contiguous GPU arrays
    on one device with the spec's shape and dtype. The kernel bakes the cache layout
    and takes the cache extent ``num_kv_blocks`` from the spec (a kernel argument on
    the runtime-shape bodies): the i32 form bounds its loads by the whole cache
    (``num_kv_blocks`` pages of :func:`paged_page_bytes`), the i64 form clamps the
    page id to ``num_kv_blocks`` and bounds each page (:func:`paged_page_rsrc`).
    Either way a strided view or a smaller cache would be read at the wrong addresses
    or past the allocation. Paged varlen also needs packed contiguous ``q``/``out``
    [total_q, Hq, D] and an int32 ``cu_seqlens_q`` [batch + 1] there, and no
    ``cu_seqlens_kv``: its KV lengths come from ``kv_lens``. With ``validate_paged``
    the contents are checked too (device->host copies; pass False on the hot path):
    every block id the kernel dereferences must be in ``[0, num_kv_blocks)``. A
    single sequence needs ``kv_lens[0] == seqlen_kv``, since the kernel visits all
    ``seqlen_kv`` keys; paged varlen needs ``cu_seqlens_q`` to span the packed Q in
    order, and each sequence's lengths within the spec maxima (``q_len <= kv_len``
    under ``causal_bottom_right``, where a negative shift would hide keys). Without
    ``validate_paged`` nothing checks the contents: the caller guarantees them. A
    bad block id reads a wrong page; bad ``cu_seqlens_q`` / ``kv_lens`` values can
    read and write out of bounds.

    Every array is anything :func:`rocke.runtime.device_array.array_info` describes
    (a torch tensor or a ``DeviceArray``).
    """
    require_bool("validate_paged", validate_paged, what="validate_paged_launch")
    if spec.paged and (block_tables is None or kv_lens is None):
        raise ValueError("paged=True requires block_tables and kv_lens")
    if not spec.paged and (block_tables is not None or kv_lens is not None):
        raise ValueError("block_tables/kv_lens provided but spec.paged is False")
    if not spec.paged:
        return
    from rocke.runtime.device_array import array_info, host_values

    if spec.varlen and cu_seqlens_q is None:
        raise ValueError("paged varlen requires cu_seqlens_q (int32 [batch+1])")
    if spec.varlen and cu_seqlens_kv is not None:
        raise ValueError(
            "paged varlen takes the KV lengths from kv_lens; cu_seqlens_kv "
            "must not be provided"
        )
    n_pages = -(-spec.seqlen_kv // spec.block_size)
    table = array_info(block_tables)
    lengths = array_info(kv_lens)
    k_device = array_info(k).device
    if (
        len(table.shape) != 2
        or table.shape[0] != spec.batch
        or table.shape[1] < n_pages
    ):
        raise ValueError(
            f"paged block_tables shape {table.shape} must be [batch={spec.batch}, "
            f">= {n_pages} pages] (the kernel reads that many entries)"
        )
    if lengths.shape != (spec.batch,):
        raise ValueError(
            f"paged kv_lens shape {lengths.shape} must be [batch={spec.batch}]"
        )
    metadata = [("block_tables", table), ("kv_lens", lengths)]
    if spec.varlen:
        offsets = array_info(cu_seqlens_q)
        if offsets.shape != (spec.batch + 1,):
            raise ValueError(
                f"paged cu_seqlens_q shape {offsets.shape} must be "
                f"[batch+1={spec.batch + 1}]"
            )
        metadata.append(("cu_seqlens_q", offsets))
    for name, info in metadata:
        check_paged_metadata(name, info, k_device)
    check_block_table_rows(
        table.shape[0], table.shape[1], table.strides[0], name="paged block_tables"
    )
    want = (spec.num_kv_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
    for name, cache in (("k", k), ("v", v)):
        info = array_info(cache)
        if info.shape != want:
            raise ValueError(
                f"paged {name} cache shape {info.shape} != spec-derived "
                f"[num_kv_blocks, block_size, num_kv_heads, head_size]={want}; "
                "a mismatch mis-sizes the buffer-resource bound and can read OOB"
            )
        if not info.is_contiguous():
            raise ValueError(
                f"paged {name} cache must be contiguous: the kernel bakes its layout"
            )
        if info.device is None or info.device != k_device:
            raise ValueError(
                f"paged {name} cache must be a GPU array on the K device {k_device}, "
                f"got {info.device}"
            )
        if info.dtype != spec.dtype:
            raise ValueError(
                f"paged {name} cache dtype {info.dtype} must be {spec.dtype} (the "
                "spec dtype): the buffer bound assumes its element size"
            )
    if spec.varlen:
        _check_packed_queries(spec, q, out, k_device)
    if not validate_paged:
        return
    # One copy per array, not per row.
    used_rows = host_values(block_tables)[:, :n_pages].tolist()
    kv_values = host_values(kv_lens).tolist()
    if spec.varlen:
        q_lens = sequence_lengths(
            "cu_seqlens_q",
            host_values(cu_seqlens_q).tolist(),
            array_info(q).shape[0],
            maximum=spec.seqlen_q,
            maximum_name="seqlen_q",
        )
    for i, (kv_len, used) in enumerate(zip(kv_values, used_rows)):
        if not spec.varlen:
            if kv_len != spec.seqlen_kv:
                raise ValueError(
                    f"paged kv_lens[{i}]={kv_len} != seqlen_kv={spec.seqlen_kv}; the "
                    "kernel reads all seqlen_kv tiles, so a mismatched kv_len leaves "
                    "uncovered tiles reading page 0 or drops keys -> silently wrong "
                    "output"
                )
            live_pages = n_pages
        else:
            if not 0 <= kv_len <= spec.seqlen_kv:
                raise ValueError(
                    f"paged kv_lens[{i}]={kv_len} outside [0, seqlen_kv="
                    f"{spec.seqlen_kv}]: the table holds only that many keys"
                )
            # Columns past the sequence's own pages are never read: any value.
            live_pages = -(-kv_len // spec.block_size)
        for block_id in used[:live_pages]:
            if not 0 <= block_id < spec.num_kv_blocks:
                raise ValueError(
                    f"paged block_tables[{i}] physical block id {block_id} "
                    f"outside [0, num_kv_blocks={spec.num_kv_blocks}); a "
                    "malformed entry reads a wrong page -> silently wrong output"
                )
    if spec.varlen and spec.causal_bottom_right:
        check_bottom_right_lengths(q_lens, kv_values)


def check_paged_metadata(name: str, info, device) -> None:
    """Structural rules of one int32 metadata array, given its
    :class:`rocke.runtime.device_array.ArrayInfo`."""
    if info.dtype != "i32":
        raise ValueError(f"paged {name} dtype must be int32, got {info.dtype}")
    if info.device is None:
        raise ValueError(f"paged {name} must be a GPU array")
    if info.device != device:
        raise ValueError(
            f"paged {name} must be on the K/V device {device}, got {info.device}"
        )
    if info.strides[-1] != 1:
        raise ValueError(f"paged {name} innermost stride must be 1")


def _check_packed_queries(spec, q, out, device) -> None:
    """Packed Q/out of a paged varlen launch: the kernel addresses both as
    contiguous [total_q, Hq, D] and bounds Q reads by ``cu_seqlens_q[batch]``."""
    from rocke.runtime.device_array import array_info

    if q is None or out is None:
        raise ValueError("paged varlen validation needs q and out")
    q_info, out_info = array_info(q), array_info(out)
    q_shape = q_info.shape
    if (
        len(q_shape) != 3
        or q_shape[1:] != (spec.num_query_heads, spec.head_size)
        or q_shape[0] > spec.batch * spec.seqlen_q
    ):
        raise ValueError(
            f"paged varlen q shape {q_shape} must be packed [total_q <= batch*"
            f"seqlen_q={spec.batch * spec.seqlen_q}, {spec.num_query_heads}, "
            f"{spec.head_size}]"
        )
    if out_info.shape != q_shape:
        raise ValueError(
            f"paged varlen out shape {out_info.shape} must equal q shape {q_shape}"
        )
    for name, info in (("q", q_info), ("out", out_info)):
        if not info.is_contiguous():
            raise ValueError(f"paged varlen {name} must be contiguous")
        if info.device != device:
            raise ValueError(
                f"paged varlen {name} must be on the K/V device {device}, "
                f"got {info.device}"
            )


def paged_launch_args(block_tables, kv_lens) -> dict:
    """Kernel argument values of the paged params (:func:`declare_paged_params`)."""
    from rocke.runtime.device_array import array_info

    return {
        "block_tables": block_tables,
        "kv_lens": kv_lens,
        "block_table_stride": array_info(block_tables).strides[0],
    }
