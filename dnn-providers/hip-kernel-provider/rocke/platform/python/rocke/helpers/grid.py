# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Grid / workgroup-id remapping helpers for chiplet locality.

gfx942 and gfx950 GPUs are multi-die chiplet GPUs: the L2 is
partitioned across XCDs (Accelerated Compute Dies). The default linear-blockIdx assignment round-robins workgroups
across XCDs (WG 0 -> XCD 0, WG 1 -> XCD 1, ...), which is the WORST case
for L2 reuse — two consecutive output tiles (which usually share input
rows) end up on different XCDs and have to refetch the same data
through the cross-die fabric.

``chiplet_transform_chunked`` remaps the linear WGID so that every
``chunk_size`` consecutive WGs land in the *same* XCD. Within each
XCD a standard "super-tile" / Hilbert-like swizzle
(:func:`super_tile_swizzle`) further increases spatial locality of
adjacent tile loads.

Both helpers in this module emit IR for the in-kernel address math via
an :class:`IRBuilder`. The runtime grid is sized as usual (e.g.
``grid = (M_tiles * N_tiles, 1, 1)`` or ``(N_tiles, M_tiles, 1)``); the
remap happens at the *top* of every kernel body.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from ..core.ir import IRBuilder, Value


# HIP's grid.y / grid.z limit (16-bit dispatch-packet fields; grid.x takes
# 2**31 - 1). The one home of the number for the GEMM validators and planners.
HIP_GRID_YZ_MAX = 65535

# XCD (chiplet) count per gfx target. NUM_XCDS_GFX942 is the 304-CU gfx942
# part; the 228-CU gfx942 part has 6 XCDs, so pass num_xcds=6 there.
NUM_XCDS_GFX942 = 8
NUM_XCDS_GFX950 = 8


def chiplet_transform_chunked(
    b: IRBuilder,
    wgid: Value,
    *,
    num_wgs: int,
    num_xcds: int = NUM_XCDS_GFX942,
    chunk_size: int = 64,
) -> Value:
    """Remap a linear WGID so every ``chunk_size`` consecutive WGs land
    on the same XCD.

    This is the inverse of the default round-robin XCD assignment:

    - HW default: WG ``i`` -> XCD ``i % num_xcds``.
    - After remap: WG ``i`` (logical) -> XCD ``(i / chunk_size) % num_xcds``,
      i.e. WGs ``[0, chunk_size)`` all hit XCD 0, ``[chunk_size, 2*chunk_size)``
      hit XCD 1, etc.

    The remap is identity for WGs past the last complete
    ``num_xcds * chunk_size`` block — the tail uses the original WGID,
    so we don't synthesise an out-of-range index.

    Parameters
    ----------
    b
        IRBuilder to emit math into.
    wgid
        The linear blockIdx (i32 SSA, typically
        ``b.block_id_x()`` for a 1D grid).
    num_wgs
        Total number of workgroups in the kernel launch (compile-time
        constant). Pass `M_tiles * N_tiles` for a 1D-flat grid.
    num_xcds
        XCD count for the GPU. Use one of the ``NUM_XCDS_*`` constants.
    chunk_size
        WGs per XCD per block. 64 is a good default for gfx942 /
        gfx950; smaller values give finer locality at the cost of
        more cross-XCD spills.

    Returns
    -------
    SSA ``Value`` (i32) with the remapped WGID.
    """
    if num_xcds <= 0 or chunk_size <= 0 or num_wgs <= 0:
        raise ValueError(
            f"chiplet_transform_chunked: invalid args "
            f"num_wgs={num_wgs} num_xcds={num_xcds} chunk_size={chunk_size}"
        )

    block = num_xcds * chunk_size
    limit = (num_wgs // block) * block

    c_num_xcds = b.const_i32(int(num_xcds))
    c_chunk_size = b.const_i32(int(chunk_size))
    c_block = b.const_i32(int(block))
    c_limit = b.const_i32(int(limit))

    xcd = b.mod(wgid, c_num_xcds)
    local_pid = b.div(wgid, c_num_xcds)
    chunk_idx = b.div(local_pid, c_chunk_size)
    pos_in_chunk = b.mod(local_pid, c_chunk_size)

    new_wgid = b.add(
        b.add(b.mul(chunk_idx, c_block), b.mul(xcd, c_chunk_size)),
        pos_in_chunk,
    )
    # Tail handling: WGs past the last full block keep their original
    # WGID (so we don't synthesise an invalid index).
    in_full_block = b.cmp_lt(wgid, c_limit)
    return b.select(in_full_block, new_wgid, wgid)


@dataclass(frozen=True)
class SuperTileSwizzleResult:
    """Tile (row, col) decomposition produced by :func:`super_tile_swizzle`."""

    row: Value  # i32 SSA, M-tile index
    col: Value  # i32 SSA, N-tile index


def super_tile_swizzle(
    b: IRBuilder,
    wgid: Value,
    *,
    num_pid_m: int,
    num_pid_n: int,
    wgm: int = 8,
) -> SuperTileSwizzleResult:
    """ "WGM super-tile" grid swizzle for L2 locality within an XCD.

    Groups ``wgm * num_pid_n`` consecutive WGs into a super-tile of
    shape ``(wgm, num_pid_n)``. Inside the super-tile, the WGs walk
    column-first instead of the default row-first order. This means
    two WGs that share an M-tile (and therefore share an A-row) end up
    adjacent in the dispatch stream — they hit L2 *after* the
    chiplet remap has already pinned them to the same XCD.

    This is the same idea as Triton's ``GROUP_M`` matmul swizzle.

    Parameters
    ----------
    b
        IRBuilder.
    wgid
        Linear workgroup id (typically the output of
        :func:`chiplet_transform_chunked`).
    num_pid_m, num_pid_n
        Tile-count along M and N (compile-time constants, e.g.
        ``ceil_div(M, BLOCK_M)``).
    wgm
        Super-tile height (M-stride). 4 or 8 are typical depending on
        problem shape; 8 is a safe default.

    Returns
    -------
    SuperTileSwizzleResult with ``row`` = M-tile, ``col`` = N-tile,
    both i32 SSA.
    """
    if num_pid_m <= 0 or num_pid_n <= 0 or wgm <= 0:
        raise ValueError(
            f"super_tile_swizzle: invalid args "
            f"num_pid_m={num_pid_m} num_pid_n={num_pid_n} wgm={wgm}"
        )

    num_wgid_in_group = wgm * num_pid_n
    c_wgm = b.const_i32(int(wgm))
    c_num_pid_m = b.const_i32(int(num_pid_m))
    c_num_wgid_in_group = b.const_i32(int(num_wgid_in_group))

    group_id = b.div(wgid, c_num_wgid_in_group)
    first_pid_m = b.mul(group_id, c_wgm)
    # group_size_m = min(num_pid_m - first_pid_m, wgm) for tail handling.
    rem = b.sub(c_num_pid_m, first_pid_m)
    use_wgm = b.cmp_lt(c_wgm, rem)
    group_size_m = b.select(use_wgm, c_wgm, rem)

    local_id = b.mod(wgid, c_num_wgid_in_group)
    pid_m = b.add(first_pid_m, b.mod(local_id, group_size_m))
    pid_n = b.div(local_id, group_size_m)

    return SuperTileSwizzleResult(row=pid_m, col=pid_n)


def chiplet_transform_chunked_dynamic(
    b: IRBuilder,
    wgid: Value,
    *,
    num_wgs: Value,
    num_xcds: int = NUM_XCDS_GFX942,
    chunk_size: int = 64,
) -> Value:
    """Runtime variant of :func:`chiplet_transform_chunked`.

    ``num_wgs`` is an i32 SSA value (typically
    ``M_tiles * N_tiles`` computed at kernel entry from the dynamic
    M/N args). ``num_xcds`` and ``chunk_size`` remain compile-time
    constants — they're tied to the GPU family, not the problem.
    """
    if num_xcds <= 0 or chunk_size <= 0:
        raise ValueError(
            f"chiplet_transform_chunked_dynamic: invalid args "
            f"num_xcds={num_xcds} chunk_size={chunk_size}"
        )
    block = num_xcds * chunk_size
    c_num_xcds = b.const_i32(int(num_xcds))
    c_chunk_size = b.const_i32(int(chunk_size))
    c_block = b.const_i32(int(block))

    # limit = (num_wgs / block) * block  (largest full-block boundary)
    limit = b.mul(b.div(num_wgs, c_block), c_block)

    xcd = b.mod(wgid, c_num_xcds)
    local_pid = b.div(wgid, c_num_xcds)
    chunk_idx = b.div(local_pid, c_chunk_size)
    pos_in_chunk = b.mod(local_pid, c_chunk_size)

    new_wgid = b.add(
        b.add(b.mul(chunk_idx, c_block), b.mul(xcd, c_chunk_size)),
        pos_in_chunk,
    )
    in_full_block = b.cmp_lt(wgid, limit)
    return b.select(in_full_block, new_wgid, wgid)


def chiplet_transform_chunked_runtime(
    b: IRBuilder,
    wgid: Value,
    *,
    num_wgs: Value,
    num_xcds: int,
    chunk_size: Value | None = None,
) -> Value:
    """XCD-contiguous remap whose chunk is a runtime value too.

    :func:`chiplet_transform_chunked_dynamic` keeps ``chunk_size`` a
    compile-time constant, which only suits kernels whose locality unit does
    not depend on the problem. Here both the grid and the chunk are i32 SSA
    values: by default ``chunk = max(1, num_wgs / num_xcds)`` -- the launch
    split into ``num_xcds`` contiguous runs, one per XCD -- or the caller's
    ``chunk_size`` (e.g. the workgroups of one image row band, computed from
    the kernargs). Only ``num_xcds`` stays compile-time: it is a property of
    the GPU family, not of the problem.

    The arithmetic is the closed form of
    :func:`python_chiplet_transform_chunked` with ``block = num_xcds *
    chunk``; workgroups past the last full block keep their id, so the map is
    a bijection of ``[0, num_wgs)`` for every positive ``num_wgs`` and chunk.
    The chunk is clamped to 1 so a grid smaller than ``num_xcds`` (chunk 0)
    is the identity rather than a divide by zero.
    """
    if num_xcds <= 0:
        raise ValueError(
            f"chiplet_transform_chunked_runtime: invalid args num_xcds={num_xcds}"
        )
    c_num_xcds = b.const_i32(int(num_xcds))
    c_one = b.const_i32(1)
    if chunk_size is None:
        chunk_size = b.div(num_wgs, c_num_xcds)
    chunk = b.smax(chunk_size, c_one)
    block = b.mul(chunk, c_num_xcds)

    # limit = (num_wgs / block) * block  (largest full-block boundary)
    limit = b.mul(b.div(num_wgs, block), block)

    xcd = b.mod(wgid, c_num_xcds)
    local_pid = b.div(wgid, c_num_xcds)
    chunk_idx = b.div(local_pid, chunk)
    pos_in_chunk = b.mod(local_pid, chunk)

    new_wgid = b.add(b.add(b.mul(chunk_idx, block), b.mul(xcd, chunk)), pos_in_chunk)
    in_full_block = b.cmp_lt(wgid, limit)
    return b.select(in_full_block, new_wgid, wgid)


def _as_i32(b: IRBuilder, v: Value | int) -> Value:
    return b.const_i32(v) if isinstance(v, int) else v


def _xcd_remap_gated(
    b: IRBuilder,
    wgid: Value,
    *,
    num_wgs: Value | int,
    n: Value | int,
    chunk: Value | int,
) -> Value:
    """Chunked remap with runtime ``n`` / ``chunk``; identity when either is <= 0."""
    num_wgs, n, chunk = _as_i32(b, num_wgs), _as_i32(b, n), _as_i32(b, chunk)
    zero, one = b.const_i32(0), b.const_i32(1)
    on = b.land(b.cmp_gt(n, zero), b.cmp_gt(chunk, zero))
    n1 = b.select(on, n, one)
    c1 = b.select(on, chunk, one)
    block = b.mul(n1, c1)
    limit = b.mul(b.div(num_wgs, block), block)
    xcd = b.mod(wgid, n1)
    local = b.div(wgid, n1)
    new = b.add(b.add(b.mul(b.div(local, c1), block), b.mul(xcd, c1)), b.mod(local, c1))
    return b.select(b.land(on, b.cmp_lt(wgid, limit)), new, wgid)


def _xcd_remap_contiguous(
    b: IRBuilder, pid: Value, npid: Value | int, num_xcds: int
) -> Value:
    """One contiguous ``ceil(npid / num_xcds)`` range per XCD (a bijection of ``[0, npid)``).

    The hardware hands workgroup ``pid`` to XCD ``pid % num_xcds``. XCD ``x``
    gets the range starting at ``x * ceil(npid / num_xcds)``, minus one slot
    for each earlier XCD that received one fewer workgroup when ``npid`` is
    not a multiple of ``num_xcds``. Unlike the chunked forms no workgroup past
    a block boundary keeps its hardware order.
    """
    if num_xcds <= 0:
        raise ValueError(f"xcd_remap(mode='contiguous'): invalid num_xcds={num_xcds}")
    npid = _as_i32(b, npid)
    n = b.const_i32(num_xcds)
    xcd = b.mod(pid, n)
    tall = b.add(b.mod(b.sub(npid, b.const_i32(1)), n), b.const_i32(1))
    per = b.div(b.add(npid, b.const_i32(num_xcds - 1)), n)
    short = b.smax(b.sub(xcd, tall), b.const_i32(0))
    return b.sub(b.add(b.div(pid, n), b.mul(xcd, per)), short)


def xcd_remap(
    b: IRBuilder,
    wgid: Value,
    *,
    num_wgs: Value | int,
    num_xcds: Value | int,
    chunk: Value | int | None = None,
    mode: str = "chunked",
) -> Value:
    """The one XCD workgroup-remap entry point: logical id for hardware id ``wgid``.

    ``mode="chunked"``: every ``chunk`` consecutive logical ids share an XCD;
    ids past the last full ``num_xcds * chunk`` block keep their id. An ``int``
    is a compile-time constant, anything else an SSA Value:
      * ``num_wgs`` / ``num_xcds`` / ``chunk`` all ints: :func:`chiplet_transform_chunked`.
      * ``num_xcds`` and ``chunk`` ints, ``num_wgs`` a Value:
        :func:`chiplet_transform_chunked_dynamic`.
      * ``num_xcds`` an int, ``chunk`` a Value or ``None`` (``num_wgs / num_xcds``):
        :func:`chiplet_transform_chunked_runtime`.

    ``mode="gated"``: the chunked remap with ``num_xcds`` and ``chunk`` both
    runtime Values (kernargs); the identity when either is <= 0, so one kernel
    serves both remapped and plain launches.

    ``mode="contiguous"``: one contiguous ``ceil(num_wgs / num_xcds)`` range per
    XCD (``num_xcds`` an int, ``chunk`` unused).

    Every form is a bijection of ``[0, num_wgs)``; use :func:`xcd_remap_plane`
    for a per-batch-plane remap. :func:`python_xcd_remap` is the host evaluator.
    """
    if mode == "gated":
        if chunk is None:
            raise TypeError("xcd_remap(mode='gated') needs a chunk")
        return _xcd_remap_gated(b, wgid, num_wgs=num_wgs, n=num_xcds, chunk=chunk)
    if mode == "contiguous":
        if not isinstance(num_xcds, int) or chunk is not None:
            raise TypeError(
                "xcd_remap(mode='contiguous') takes an int num_xcds and no chunk"
            )
        return _xcd_remap_contiguous(b, wgid, num_wgs, num_xcds)
    if mode != "chunked":
        raise ValueError(f"xcd_remap: unknown mode {mode!r}")
    if not isinstance(num_xcds, int):
        raise TypeError(
            "xcd_remap(mode='chunked') takes an int num_xcds; use mode='gated'"
        )
    if chunk is None or not isinstance(chunk, int):
        return chiplet_transform_chunked_runtime(
            b, wgid, num_wgs=_as_i32(b, num_wgs), num_xcds=num_xcds, chunk_size=chunk
        )
    if isinstance(num_wgs, int):
        return chiplet_transform_chunked(
            b, wgid, num_wgs=num_wgs, num_xcds=num_xcds, chunk_size=chunk
        )
    return chiplet_transform_chunked_dynamic(
        b, wgid, num_wgs=num_wgs, num_xcds=num_xcds, chunk_size=chunk
    )


def xcd_remap_plane(
    b: IRBuilder,
    x: Value,
    y: Value,
    *,
    gx: Value,
    gy: Value,
    num_xcds: Value,
    chunk: Value,
) -> tuple[Value, Value]:
    """Gated :func:`xcd_remap` of one ``gx * gy`` batch plane; returns the remapped ``(x, y)``.

    The plane id ``x + gx * y`` is remapped with ``num_wgs = gx * gy`` and split
    back, so a kernel whose ABI carries no batch count still gets a bijection of
    each plane. ``num_xcds`` / ``chunk`` are kernarg Values (identity when
    either is <= 0); ``gx`` must be >= 1.
    """
    plane = _xcd_remap_gated(
        b, b.add(x, b.mul(gx, y)), num_wgs=b.mul(gx, gy), n=num_xcds, chunk=chunk
    )
    return b.mod(plane, gx), b.div(plane, gx)


def super_tile_swizzle_dynamic(
    b: IRBuilder,
    wgid: Value,
    *,
    num_pid_m: Value,
    num_pid_n: Value,
    wgm: int = 8,
) -> SuperTileSwizzleResult:
    """Runtime variant of :func:`super_tile_swizzle`.

    ``num_pid_m`` and ``num_pid_n`` are i32 SSA values. The ``wgm``
    constant stays compile-time because the AMDGPU backend folds it
    into ``s_lshl_b32`` / ``s_mul_i32`` immediates.
    """
    if wgm <= 0:
        raise ValueError(f"super_tile_swizzle_dynamic: wgm={wgm} must be > 0")
    c_wgm = b.const_i32(int(wgm))
    num_wgid_in_group = b.mul(c_wgm, num_pid_n)

    group_id = b.div(wgid, num_wgid_in_group)
    first_pid_m = b.mul(group_id, c_wgm)
    rem = b.sub(num_pid_m, first_pid_m)
    use_wgm = b.cmp_lt(c_wgm, rem)
    group_size_m = b.select(use_wgm, c_wgm, rem)

    local_id = b.mod(wgid, num_wgid_in_group)
    pid_m = b.add(first_pid_m, b.mod(local_id, group_size_m))
    pid_n = b.div(local_id, group_size_m)

    return SuperTileSwizzleResult(row=pid_m, col=pid_n)


def chiplet_aware_super_tile_dynamic(
    b: IRBuilder,
    wgid: Value,
    *,
    num_pid_m: Value,
    num_pid_n: Value,
    wgm: int = 8,
    num_xcds: int = NUM_XCDS_GFX942,
    chunk_size: int = 64,
) -> SuperTileSwizzleResult:
    """Runtime composition of chiplet remap + super-tile swizzle.

    Use in kernels with dynamic M/N (e.g. universal GEMM whose tile
    counts are computed at kernel entry from i32 args). Combines
    :func:`chiplet_transform_chunked_dynamic` with
    :func:`super_tile_swizzle_dynamic`.
    """
    num_wgs = b.mul(num_pid_m, num_pid_n)
    remapped = chiplet_transform_chunked_dynamic(
        b,
        wgid,
        num_wgs=num_wgs,
        num_xcds=num_xcds,
        chunk_size=chunk_size,
    )
    return super_tile_swizzle_dynamic(
        b,
        remapped,
        num_pid_m=num_pid_m,
        num_pid_n=num_pid_n,
        wgm=wgm,
    )


def chiplet_aware_super_tile(
    b: IRBuilder,
    wgid: Value,
    *,
    num_pid_m: int,
    num_pid_n: int,
    wgm: int = 8,
    num_xcds: int = NUM_XCDS_GFX942,
    chunk_size: int = 64,
) -> SuperTileSwizzleResult:
    """One-shot composition: chiplet remap then super-tile swizzle.

    Equivalent to::

        remapped = chiplet_transform_chunked(b, wgid, num_wgs=..., num_xcds=...)
        result = super_tile_swizzle(b, remapped, num_pid_m=..., num_pid_n=..., wgm=...)

    This is the canonical kernel-entry preamble for chiplet-aware
    GEMM / conv kernels: every workgroup remaps its blockIdx into
    ``(pid_m, pid_n)`` *before* loading any tile coordinates.
    """
    num_wgs = int(num_pid_m) * int(num_pid_n)
    remapped = chiplet_transform_chunked(
        b,
        wgid,
        num_wgs=num_wgs,
        num_xcds=num_xcds,
        chunk_size=chunk_size,
    )
    return super_tile_swizzle(
        b,
        remapped,
        num_pid_m=num_pid_m,
        num_pid_n=num_pid_n,
        wgm=wgm,
    )


def python_chiplet_transform_chunked(
    wgid: int,
    *,
    num_wgs: int,
    num_xcds: int = NUM_XCDS_GFX942,
    chunk_size: int = 64,
) -> int:
    """Pure-Python reference for :func:`chiplet_transform_chunked`.

    Used by unit tests to validate the IR-emitting helper against
    the well-known closed-form remap.
    """
    block = num_xcds * chunk_size
    limit = (num_wgs // block) * block
    if wgid >= limit:
        return wgid
    xcd = wgid % num_xcds
    local_pid = wgid // num_xcds
    chunk_idx = local_pid // chunk_size
    pos_in_chunk = local_pid % chunk_size
    return chunk_idx * block + xcd * chunk_size + pos_in_chunk


def python_chiplet_transform_chunked_runtime(
    wgid: int,
    *,
    num_wgs: int,
    num_xcds: int,
    chunk_size: int | None = None,
) -> int:
    """Pure-Python reference for :func:`chiplet_transform_chunked_runtime`."""
    chunk = num_wgs // num_xcds if chunk_size is None else chunk_size
    return python_chiplet_transform_chunked(
        wgid, num_wgs=num_wgs, num_xcds=num_xcds, chunk_size=max(1, chunk)
    )


def python_xcd_remap(
    wgid: int,
    *,
    num_wgs: int,
    num_xcds: int,
    chunk: int | None = None,
    mode: str = "chunked",
) -> int:
    """Pure-Python reference for :func:`xcd_remap`.

    ``mode="gated"``: needs a ``chunk``; the identity when ``num_xcds <= 0`` or
    ``chunk <= 0``. ``mode="contiguous"``: takes ``num_xcds >= 1`` and no
    ``chunk``. Both refuse what :func:`xcd_remap` refuses. ``mode="chunked"``: a missing chunk is ``num_wgs //
    num_xcds`` and every chunk is clamped to ``>= 1``, as
    :func:`chiplet_transform_chunked_runtime` does.
    """
    if mode == "contiguous":
        if chunk is not None:
            raise TypeError("python_xcd_remap(mode='contiguous') takes no chunk")
        if num_xcds <= 0:
            raise ValueError(
                f"python_xcd_remap(mode='contiguous'): invalid num_xcds={num_xcds}"
            )
        xcd = wgid % num_xcds
        tall = (num_wgs - 1) % num_xcds + 1
        per = (num_wgs + num_xcds - 1) // num_xcds
        return wgid // num_xcds + xcd * per - max(xcd - tall, 0)
    if mode not in ("chunked", "gated"):
        raise ValueError(f"python_xcd_remap: unknown mode {mode!r}")
    if mode == "gated":
        if chunk is None:
            raise TypeError("python_xcd_remap(mode='gated') needs a chunk")
        if num_xcds <= 0 or chunk <= 0:
            return wgid
    return python_chiplet_transform_chunked_runtime(
        wgid, num_wgs=num_wgs, num_xcds=num_xcds, chunk_size=chunk
    )


def python_super_tile_swizzle(
    wgid: int,
    *,
    num_pid_m: int,
    num_pid_n: int,
    wgm: int = 8,
) -> Tuple[int, int]:
    """Pure-Python reference for :func:`super_tile_swizzle`.

    Returns ``(pid_m, pid_n)``.
    """
    num_wgid_in_group = wgm * num_pid_n
    group_id = wgid // num_wgid_in_group
    first_pid_m = group_id * wgm
    group_size_m = min(num_pid_m - first_pid_m, wgm)
    local_id = wgid % num_wgid_in_group
    pid_m = first_pid_m + (local_id % group_size_m)
    pid_n = local_id // group_size_m
    return pid_m, pid_n
