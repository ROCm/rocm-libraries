# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Offline tests for ``TiledBand`` and ``DenseBand``, the forward bodies' band.

The emitted scalar IR is evaluated on the host over small exhaustive grids and
compared with the keep rule of ``rocke.helpers.attention_band``:

    keep(q, k) = k < seqlen_k
             and (right < 0 or k <= q + diag_offset + right)
             and (left  < 0 or k >= q + diag_offset - left)

with ``left = window_to_left_bound(W)``.  Byte-identity against the C++ twin is
held by the ``attention_fwd_band_emit`` parity pair (``DenseBand.row_has_key`` by
``attention_dense_lse_emit``; the rest of ``DenseBand`` is Python-only).
"""

from __future__ import annotations

import itertools

import pytest

from rocke.core.ir import I32, IRBuilder
from rocke.helpers.attention_band import (
    DenseBand,
    TiledBand,
    diagonal_offset,
    window_to_left_bound,
)


def _trunc_div(a: int, d: int) -> int:
    q = abs(a) // abs(d)
    return q if (a >= 0) == (d > 0) else -q


_BIN = {
    "arith.add": lambda a, c: a + c,
    "arith.sub": lambda a, c: a - c,
    "arith.mul": lambda a, c: a * c,
    "arith.div": _trunc_div,
    "arith.smin": min,
    "arith.smax": max,
    "arith.and": lambda a, c: a and c,
    "arith.or": lambda a, c: a or c,
}
_CMP = {
    "lt": lambda a, c: a < c,
    "le": lambda a, c: a <= c,
    "gt": lambda a, c: a > c,
    "ge": lambda a, c: a >= c,
    "eq": lambda a, c: a == c,
    "ne": lambda a, c: a != c,
}


def _evaluate(kernel, params: dict, outs) -> list:
    """Evaluate the straight-line scalar ops of ``kernel``; return ``outs``."""
    env = {f"%{k}": v for k, v in params.items()}
    for op in kernel.body.ops:
        args = [env[str(x)] for x in op.operands]
        if op.name == "arith.constant":
            val = op.attrs["value"]
        elif op.name == "arith.cmp":
            val = _CMP[op.attrs["pred"]](*args)
        elif op.name == "arith.select":
            val = args[1] if args[0] else args[2]
        elif op.name in _BIN:
            val = _BIN[op.name](*args)
        else:
            raise AssertionError(f"unexpected op {op.name}")
        env[str(op.result)] = val
    return [env[str(v)] for v in outs]


def _keep(q, k, sk, off, left, right):
    return (
        k < sk
        and (right < 0 or k <= q + off + right)
        and (left < 0 or k >= q + off - left)
    )


def test_window_to_left_bound():
    assert window_to_left_bound(0) == -1
    assert window_to_left_bound(-1) == -1
    assert window_to_left_bound(1) == 0
    assert window_to_left_bound(64) == 63


def test_right_bound_below_minus_one_is_rejected():
    with pytest.raises(ValueError, match="right_bound"):
        TiledBand(IRBuilder("x"), -2)


def test_causal_band_emits_nothing_up_front():
    b = IRBuilder("x")
    TiledBand(b, 0, b.param("w", I32))
    assert not b.kernel.body.ops


def test_unmasked_split_rejects_a_window():
    b = IRBuilder("x")
    w = b.param("w", I32)
    band = TiledBand(b, 0, w)
    with pytest.raises(ValueError, match="window"):
        band.unmasked_tile_split(w, w, w, 16, w, w)


_RIGHTS = (-1, 0, 3)
_WINDOWS = (None, 1, 5)


def _cell_kernel(right, has_window, top_left):
    b = IRBuilder("cell")
    sq, sk, q, k, w, row_ok = (
        b.param(n, I32) for n in ("sq", "sk", "q", "k", "w", "row_ok")
    )
    band = TiledBand(b, right, w if has_window else None)
    ctx = diagonal_offset(b, top_left, sk, sq)
    causal_lim = b.add(ctx, q)
    msp = band.max_prefix_len(ctx, q, 0, sk)
    keep = band.cell_mask(b.cmp_ne(row_ok, b.const_i32(0)), k, causal_lim, msp)
    return b.kernel, keep


@pytest.mark.parametrize("right", _RIGHTS)
@pytest.mark.parametrize("window", _WINDOWS)
@pytest.mark.parametrize("top_left", (False, True))
def test_cell_mask_matches_keep(right, window, top_left):
    kernel, keep = _cell_kernel(right, window is not None, top_left)
    left = window_to_left_bound(window or 0)
    for sq, sk in ((5, 5), (3, 7), (7, 3), (1, 0)):
        off = 0 if top_left else sk - sq
        for q, k in itertools.product(range(sq), range(-1, sk + 4)):
            (got,) = _evaluate(
                kernel,
                dict(sq=sq, sk=sk, q=q, k=k, w=window or 0, row_ok=1),
                [keep],
            )
            assert got == _keep(q, k, sk, off, left, right), (sq, sk, q, k)


def _range_kernel(right, has_window, last_row, block_k):
    b = IRBuilder("range")
    ctx, qb, q_len, sk, w = (b.param(n, I32) for n in ("ctx", "qb", "ql", "sk", "w"))
    band = TiledBand(b, right, w if has_window else None)
    msp, n, start, end = band.k_tile_range(ctx, qb, last_row, q_len, sk, block_k)
    outs = [msp, n, start, end]
    if not has_window:
        outs.append(band.unmasked_tile_split(ctx, qb, msp, block_k, start, end))
        for top_left in (False, True):
            outs.append(
                band.diagonal_tile_split(
                    ctx, qb, msp, block_k, start, end, top_left=top_left
                )
            )
    return b.kernel, outs


@pytest.mark.parametrize("right", _RIGHTS)
@pytest.mark.parametrize("window", _WINDOWS)
@pytest.mark.parametrize("last_row", (0, 3))
def test_k_tile_range_covers_every_kept_key(right, window, last_row):
    """Every key some valid row of the block keeps lies in a tile of
    ``[tile_start, tile_end)``, and below ``prefix_len``; tiles before the
    unmasked split keep every key for every row of the block."""
    T = 4
    kernel, outs = _range_kernel(right, window is not None, last_row, T)
    left = window_to_left_bound(window or 0)
    for sq, sk, top_left in itertools.product((1, 4, 9), (0, 3, 8, 13), (0, 1)):
        off = 0 if top_left else sk - sq
        for qb in range(0, sq, last_row + 1):
            vals = _evaluate(
                kernel, dict(ctx=off, qb=qb, ql=sq, sk=sk, w=window or 0), outs
            )
            msp, _, start, end = vals[:4]
            rows = range(qb, min(qb + last_row + 1, sq))
            for q in rows:
                for k in range(sk):
                    if _keep(q, k, sk, off, left, right):
                        assert k < msp, (sq, sk, qb, q, k)
                        assert start <= k // T < end, (sq, sk, qb, q, k)
            if window is None and end > start:
                # an empty range (end <= start, e.g. a negative prefix when
                # seqlen_q > seqlen_k bottom-right) runs no loop trip at all;
                # the coverage loop above already proved no row keeps a key
                # unmasked_tile_split, then the diagonal split of this mode
                for split in (vals[4], vals[6 if top_left else 5]):
                    assert start <= split <= end
                    for j in range(start, split):
                        for q in range(qb, qb + last_row + 1):
                            for k in range(j * T, (j + 1) * T):
                                # the body's prefix / right-bound mask, which
                                # the split elides, keeps every key of the tile
                                assert k < msp
                                assert right < 0 or k <= q + off + right


def _block_kernel(right, has_window, top_left, rows, block_k):
    b = IRBuilder("block")
    sq, sk, qbase, q, k, w = (
        b.param(n, I32) for n in ("sq", "sk", "qb", "q", "k", "w")
    )
    band = TiledBand(b, right, w if has_window else None)
    ctx = diagonal_offset(b, top_left, sk, sq)
    dropped = band.cell_dropped(k, band.causal_limit(ctx, q), sk)
    keyless = band.keyless_row(ctx, q, sk, top_left=top_left)
    end = band.diagonal_tile_end(ctx, qbase, rows, sk, block_k)
    start = band.window_tile_start(ctx, qbase, block_k)
    a, c = band.interior_tile_range(ctx, qbase, rows, sk, block_k, start, end)
    return b.kernel, [dropped, keyless, end, start, a, c]


@pytest.mark.parametrize("right", (0, 2))
@pytest.mark.parametrize("window", _WINDOWS)
@pytest.mark.parametrize("top_left", (False, True))
def test_whole_block_methods_match_keep(right, window, top_left):
    rows, T = 4, 4
    kernel, outs = _block_kernel(right, window is not None, top_left, rows, T)
    left = window_to_left_bound(window or 0)
    for sq, sk in itertools.product((1, 4, 9, 13), (1, 4, 9, 13)):
        off = 0 if top_left else sk - sq
        for qbase in range(0, sq, rows):
            for q in range(qbase, qbase + rows):
                k_kept = [k for k in range(sk) if _keep(q, k, sk, off, left, right)]
                for k in range(-1, sk + 3):
                    dropped, keyless, end, start, a, c = _evaluate(
                        kernel,
                        dict(sq=sq, sk=sk, qb=qbase, q=q, k=k, w=window or 0),
                        outs,
                    )
                    assert dropped == (not _keep(q, k, sk, off, left, right))
                if q < sq:
                    assert keyless == (not k_kept), (sq, sk, q)
                for k in k_kept:
                    assert start <= k // T < end, (sq, sk, qbase, q, k)
                if end <= start:
                    # an empty loop (e.g. a block left of key 0): no row keeps
                    # a key, which the coverage check above already proved
                    continue
                assert start <= a <= c <= end
                for j in range(a, c):
                    for k in range(j * T, (j + 1) * T):
                        assert _keep(q, k, sk, off, left, right), (sq, sk, q, j, k)


def test_keyless_and_interior_need_a_right_bound():
    b = IRBuilder("x")
    v = b.param("v", I32)
    band = TiledBand(b, -1)
    with pytest.raises(ValueError, match="right bound"):
        band.keyless_row(v, v, v, top_left=False)
    with pytest.raises(ValueError, match="right bound"):
        band.interior_tile_range(v, v, 4, v, 4, v, v)


# -- DenseBand ------------------------------------------------------------------


def test_dense_band_rejects_bad_bounds():
    b = IRBuilder("x")
    with pytest.raises(ValueError, match="right_bound"):
        DenseBand(b, True, -1)
    with pytest.raises(ValueError, match="causal"):
        DenseBand(b, False, 4)
    with pytest.raises(ValueError, match="window"):
        DenseBand(b, True, 0, -1)


def test_dense_band_emits_nothing_up_front():
    b = IRBuilder("x")
    DenseBand(b, True, 2, 128)
    assert not b.kernel.body.ops


_DENSE_BANDS = [
    (causal, right, window)
    for causal in (True, False)
    for right in ((0, 3) if causal else (0,))
    for window in (0, 1, 2, 4)
]
# A bottom-right shift (diag 3) comes only with the plain causal or unmasked
# band; the dense kernels refuse it with a window or a right bound.
_DENSE_SHIFTED = [
    (causal, right, window, diag)
    for causal, right, window in _DENSE_BANDS
    for diag in (0, 3)
    if not (diag and (right or window))
]


@pytest.mark.parametrize("causal,right,window,diag", _DENSE_SHIFTED)
def test_dense_mask_score_matches_keep(causal, right, window, diag):
    b = IRBuilder("dense_cell")
    q, k = b.param("q", I32), b.param("k", I32)
    band = DenseBand(b, causal, right, window)
    qpos = band.query_pos(q, diag)
    floor, upper = band.score_limits(qpos, lower=window > 0)
    one, zero = b.const_i32(1), b.const_i32(0)
    kept = band.mask_score(one, k, upper, floor, zero)
    left = window_to_left_bound(window)
    for qq, kk in itertools.product(range(8), range(-2, 16)):
        (got,) = _evaluate(b.kernel, dict(q=qq, k=kk), [kept])
        want = _keep(qq, kk, 1 << 20, diag, left, right if causal else -1)
        assert bool(got) == want, (qq, kk)


@pytest.mark.parametrize("causal,right,window,diag", _DENSE_SHIFTED)
def test_dense_band_row_has_key_matches_keep(causal, right, window, diag):
    b = IRBuilder("dense_row")
    q, sk = b.param("q", I32), b.param("sk", I32)
    has = DenseBand(b, causal, right, window).row_has_key(q, sk, diagonal=diag)
    left = window_to_left_bound(window)
    for sk_v, qq in itertools.product(range(1, 9), range(12)):
        (got,) = _evaluate(b.kernel, dict(q=qq, sk=sk_v), [has])
        want = any(
            _keep(qq, kk, sk_v, diag, left, right if causal else -1)
            for kk in range(sk_v)
        )
        assert bool(got) == want, (sk_v, qq)


def _dense_tiles_kernel(causal, right, window, block_m, block_n, n_kt):
    b = IRBuilder("dense_tiles")
    qb = b.param("qb", I32)
    band = DenseBand(b, causal, right, window)
    nk = b.const_i32(n_kt)
    end = band.tile_end(qb, block_m, block_n, nk)
    outs = [end]
    if window:
        start = band.window_start_tile(qb, block_m, block_n)
        lo, mid_lo, mid_hi = band.window_phase_split(
            qb, block_m, block_n, start, end, peel_first=False
        )
        outs += [start, mid_lo, mid_hi if mid_hi is not None else end]
    else:
        outs += [b.const_i32(0)] * 3
    outs.append(band.diagonal_split_tile(qb, block_m, block_n))
    return b.kernel, outs


@pytest.mark.parametrize("causal,right,window", _DENSE_BANDS)
def test_dense_tile_limits_cover_the_band(causal, right, window):
    """Every key a row of the block keeps lies in ``[start, end)``; the window
    phases and the diagonal split only skip masks a kept key never needs."""
    BM, BN, NKT = 8, 4, 6  # 24 keys; W a multiple of BN, as the specs require
    window = window * BN if window else 0
    kernel, outs = _dense_tiles_kernel(causal, right, window, BM, BN, NKT)
    left = window_to_left_bound(window)
    R = right if causal else -1
    for qb in range(4):
        end, start, mid_lo, mid_hi, split = _evaluate(kernel, dict(qb=qb), outs)
        rows = range(qb * BM, qb * BM + BM)
        for q in rows:
            for k in range(NKT * BN):
                if _keep(q, k, NKT * BN, 0, left, R):
                    assert start <= k // BN < end, (qb, q, k)
        if window:
            assert start <= mid_lo <= mid_hi <= end
            for j in range(mid_lo, mid_hi):  # mask-free
                for q in rows:
                    for k in range(j * BN, (j + 1) * BN):
                        assert _keep(q, k, 1 << 20, 0, left, R), (qb, j, q, k)
            if window >= BM:
                # A window spanning the block: the window edge needs no upper mask
                # and the diagonal edge no window mask (the gfx942 L / R phases).
                for j in range(start, mid_lo):
                    for q in rows:
                        for k in range(j * BN, (j + 1) * BN):
                            assert R < 0 or k <= q + R
                for j in range(mid_hi, end):
                    for q in rows:
                        for k in range(j * BN, (j + 1) * BN):
                            assert k >= q - left
        if causal and not window:
            for j in range(0, split):  # below the diagonal: no upper mask
                for q in rows:
                    for k in range(j * BN, (j + 1) * BN):
                        assert k <= q + R


@pytest.mark.parametrize("right", (0, 5))
@pytest.mark.parametrize("window", (4, 8))
def test_dense_tile_keyless_matches_keep(right, window):
    b = IRBuilder("dense_wave")
    key0, q0 = b.param("key0", I32), b.param("q0", I32)
    rows, BN = 4, 4
    dead = DenseBand(b, True, right, window).tile_keyless(key0, q0, rows, BN)
    left = window_to_left_bound(window)
    for k0, qq in itertools.product(range(0, 40, BN), range(0, 32)):
        (got,) = _evaluate(b.kernel, dict(key0=k0, q0=qq), [dead])
        any_kept = any(
            _keep(q, k, 1 << 20, 0, left, right)
            for q in range(qq, qq + rows)
            for k in range(k0, k0 + BN)
        )
        assert bool(got) == (not any_kept), (k0, qq)


def test_dense_build_time_facts():
    b = IRBuilder("x")
    assert DenseBand(b, True, 0, 128).keyless_rows(2048, 1024)
    assert not DenseBand(b, True, 0, 128).keyless_rows(1024, 1024)
    assert not DenseBand(b, True, 0, 0).keyless_rows(4096, 1024)
    assert DenseBand(b, True, 0, 0).drops_padded_keys(1000, 1000)
    assert not DenseBand(b, True, 1, 0).drops_padded_keys(1000, 1000)
    assert not DenseBand(b, False, 0, 0).drops_padded_keys(10, 1000)
