# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Paged K/V (block table) pieces shared by the gfx942 and gfx950 dense prefill kernels.

The cache is ``[num_kv_blocks, block_size, num_kv_heads, head_size]``; sequence
``s``'s logical page ``j`` lives at physical block ``block_tables[s][j]``. The
spec's paged validation keeps every wave's rows of a K/V tile in one page, so one
block-table lookup per wave serves all of the wave's rows.
"""

from __future__ import annotations

from rocke.core.ir import I32, PtrType
from rocke.helpers.spec import require_bool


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


def paged_cache_bytes(spec) -> int:
    """Byte extent of one paged K (or V) cache: the buffer-resource bound.

    The whole cache, not one sequence's logical length: any page id the table can
    name must be in range, and loads past ``num_records`` silently return 0. The
    spec's 2 GiB check uses it too.
    """
    return (
        spec.num_kv_blocks
        * spec.block_size
        * spec.num_kv_heads
        * spec.head_size
        * spec.kv_elem_bytes
    )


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
    """Return ``(seq_base, n_pages)``: the sequence's block-table row offset and its
    live page count ``ceil(kv_lens[bt] / block_size)``, which bounds every lookup."""
    seq_base = b.mul(bt, bt_stride)
    kv_len = b.global_load_i32(kv_lens, bt)
    n_pages = b.div(
        b.add(kv_len, b.const_i32(block_size - 1)),
        b.const_i32(block_size),
    )
    return seq_base, n_pages


def paged_wave_row_base(b, block_tables, seq_base, n_pages, wave_key0, block_size: int):
    """Physical row of the page holding key ``wave_key0`` (``block_id * block_size``).

    ``wave_key0`` is the wave's first key of the tile; it must be non-negative, so
    the page split is a shift and a mask. A page past ``n_pages`` reads block 0.
    The block id is not range-checked. The K/V buffer resource spans the whole cache
    (:func:`paged_cache_bytes`), so an id slightly past it reads 0, but a large one
    wraps in the i32 offset and can land on another page: only the launcher's
    ``validate_paged`` content check catches a corrupt table. An i64 path that folds
    the block into a 64-bit base must check the id explicitly.
    """
    page = b.lshr(wave_key0, b.const_i32(block_size.bit_length() - 1))
    block_id = b.masked_global_load(
        block_tables,
        b.add(seq_base, page),
        b.cmp_lt(page, n_pages),
        b.const_i32(0),
        dtype=I32,
        align=4,
    )
    return b.mul(block_id, b.const_i32(block_size))


def paged_kv_row(b, row_base, key, block_size: int):
    """Cache row of logical key ``key`` (non-negative) in the page at ``row_base``."""
    return b.add(row_base, b.land(key, b.const_i32(block_size - 1)))


def validate_paged_launch(spec, k, v, block_tables, kv_lens, validate_paged: bool):
    """Host checks of a paged dense launch, before compile/launch.

    Always (metadata only), as the unified binding checks its paged inputs:
    ``block_tables`` [batch, >= pages] and ``kv_lens`` [batch] are int32 arrays with
    unit inner stride on the K/V device, and the K/V caches are contiguous GPU arrays
    on one device with the spec's shape and dtype. The kernel bakes the cache layout
    and takes the buffer bound from the spec (:func:`paged_cache_bytes`), so a strided
    view or a smaller cache would be read at the wrong addresses or past the
    allocation. With ``validate_paged`` the table contents are checked too
    (device->host copies; pass False on the hot path): every block id the kernel
    dereferences must be in ``[0, num_kv_blocks)``, and ``kv_lens[i]`` must equal
    ``seqlen_kv``, since the kernel visits all ``seqlen_kv`` keys. Without
    ``validate_paged`` nothing checks either: the caller guarantees both, and a
    violation reads wrong pages without a fault.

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
    for name, info in (("block_tables", table), ("kv_lens", lengths)):
        if info.dtype != "i32":
            raise ValueError(f"paged {name} dtype must be int32, got {info.dtype}")
        if info.device is None:
            raise ValueError(f"paged {name} must be a GPU array")
        if info.device != k_device:
            raise ValueError(
                f"paged {name} must be on the K/V device {k_device}, got {info.device}"
            )
        if info.strides[-1] != 1:
            raise ValueError(f"paged {name} innermost stride must be 1")
    if not table.shape[1] <= table.strides[0] <= 0x7FFF_FFFF:
        raise ValueError(
            "paged block_tables row stride must be non-overlapping and fit int32"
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
    if not validate_paged:
        return
    # One copy per array, not per row: every row uses n_pages (kv_len == seqlen_kv).
    used_rows = host_values(block_tables)[:, :n_pages].tolist()
    for i, (kv_len, used) in enumerate(zip(host_values(kv_lens).tolist(), used_rows)):
        if kv_len != spec.seqlen_kv:
            raise ValueError(
                f"paged kv_lens[{i}]={kv_len} != seqlen_kv={spec.seqlen_kv}; the "
                "kernel reads all seqlen_kv tiles, so a mismatched kv_len leaves "
                "uncovered tiles reading page 0 or drops keys -> silently wrong output"
            )
        for block_id in used:
            if not 0 <= block_id < spec.num_kv_blocks:
                raise ValueError(
                    f"paged block_tables[{i}] physical block id {block_id} "
                    f"outside [0, num_kv_blocks={spec.num_kv_blocks}); a "
                    "malformed entry reads a wrong page -> silently wrong output"
                )


def paged_launch_args(block_tables, kv_lens) -> dict:
    """Kernel argument values of the paged params (:func:`declare_paged_params`)."""
    from rocke.runtime.device_array import array_info

    return {
        "block_tables": block_tables,
        "kv_lens": kv_lens,
        "block_table_stride": array_info(block_tables).strides[0],
    }
