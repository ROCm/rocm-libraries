# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host-side checks shared by the attention spec and problem dataclasses."""


def require_bool(name: str, value: object) -> None:
    """Refuse a flag that is not exactly ``bool``.

    ``bool("false")`` is ``True``, and ``1`` or ``"yes"`` would silently change a
    kernel's identity, so a flag is checked, never coerced. ``type(value)`` rather
    than ``isinstance`` keeps the check exact.
    """
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")


# Largest paged KV cache, in bytes, that i32 addressing reads correctly on the
# tiled and dense builders. The tiled builders bound K/V buffer loads at
# num_records=0x7FFF0000, so a load at or past that offset returns zero; the dense
# builders bound at the cache size, which must fit below it.
I32_KV_BUFFER_BYTES = 0x7FFF_0000


def kv_cache_needs_i64_addr(num_kv_blocks: int, block_bytes: int) -> bool:
    """True when ``num_kv_blocks`` blocks of ``block_bytes`` each need i64 addressing.

    The single threshold for the spec builders, the dispatcher's tuning specs
    and the launch guard, so they cannot disagree. ``num_kv_blocks <= 0`` means
    the cache size is unknown, so assume small.
    """
    return num_kv_blocks > 0 and num_kv_blocks * block_bytes > I32_KV_BUFFER_BYTES


_I32_MAX = 0x7FFF_FFFF


def check_block_table_rows(
    rows: int, width: int, row_stride: int, *, name: str
) -> None:
    """Refuse a block table whose rows overlap or whose last entry lies past the i32
    element index.

    The paged kernels take the row stride as an i32 kernel argument and address entry
    ``[seq, page]`` as ``seq * row_stride + page`` in i32, on the ``use_i64_kv_addr``
    path too (it widens only the K/V addresses), so a table that needs a wider index
    would wrap to another row or before the table.
    """
    if row_stride > _I32_MAX:
        raise ValueError(f"{name} row stride {row_stride} does not fit int32")
    if row_stride < width:
        raise ValueError(
            f"{name} row stride {row_stride} must be non-overlapping (>= {width} columns)"
        )
    last = (rows - 1) * row_stride + width - 1
    if last > _I32_MAX:
        raise ValueError(
            f"{name} last entry index {last} ({rows} rows of stride {row_stride}) "
            "does not fit int32: the kernels index the table in i32"
        )
