#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/attention_fwd_band_emit.py -- Python reference emitter for the
# forward band of rocke.helpers.attention_band (TiledBand, diagonal_offset).
# The helper has no kernel of its own, so this builds a small probe kernel that
# calls every entry point once per config; the C twin attention_fwd_band_emit.c
# builds the same kernel through helper_rocke.helpers.attention_band.h and the
# two .ll must match.
#
# A config is (arch, tile, right_bound, window, top_left), decoded from argv[1]
# by divmod with the tile list of the arch: (last_row, block_k) pairs of the
# shipped tiled 2D / 3D bodies ((BLOCK_M - 1) // NQK, TILE_SIZE).
#
# argv[2] selects the output: ll (default), ir, verify (see _emit_common.py).
from _emit_common import run_emit
from rocke.core.ir import I32, IRBuilder, PtrType
from rocke.helpers.attention_band import TiledBand, diagonal_offset

TILES = {
    "gfx942": ((15, 32), (63, 64)),
    "gfx950": ((15, 64), (31, 128)),
}
RIGHTS = (-1, 0, 3)
WINDOWS = (False, True)
TOP_LEFT = (False, True)
_SPAN = len(RIGHTS) * len(WINDOWS) * len(TOP_LEFT)


def _decode(idx: int):
    base = 0
    for arch, tiles in TILES.items():
        span = len(tiles) * _SPAN
        if idx < base + span:
            t, rest = divmod(idx - base, _SPAN)
            r, rest = divmod(rest, len(WINDOWS) * len(TOP_LEFT))
            w, tl = divmod(rest, len(TOP_LEFT))
            return arch, tiles[t], RIGHTS[r], WINDOWS[w], TOP_LEFT[tl]
        base += span
    raise SystemExit(f"unknown config index {idx}")


def _spec(idx: int):
    arch, *spec = _decode(idx)
    return tuple(spec), arch


def build_attention_fwd_band_kernel(spec, *, arch: str):
    """The probe kernel of one config."""
    (last_row, block_k), right, has_window, top_left = spec
    b = IRBuilder("attn_fwd_band_probe")
    q_len = b.param("q_len", I32)
    kv_len = b.param("kv_len", I32)
    qb = b.param("qb", I32)
    window = b.param("window", I32)
    out = b.param("out", PtrType(I32, "global"))
    col = b.thread_id_x()
    qpos = b.block_id_x()

    ctx = diagonal_offset(b, top_left, kv_len, q_len)
    band = TiledBand(b, right, window if has_window else None)
    causal_lim = band.causal_limit(ctx, qpos)
    res = [ctx]
    res.append(band.upper_lim(causal_lim))
    res.append(band.last_key(ctx, qpos, kv_len))
    res.append(band.valid_tail(causal_lim, col))
    upper = band.upper_ok(col, causal_lim)
    res.append(upper)
    row_ok = b.cmp_lt(qpos, q_len)
    in_prefix = b.cmp_lt(col, kv_len)
    res.append(band.row_mask(row_ok, upper, in_prefix))
    res.append(band.window_ok(causal_lim, col))
    res += list(band.k_tile_range(ctx, qb, last_row, q_len, kv_len, block_k))
    msp, _, start, end = res[-4:]
    res.append(band.cell_mask(row_ok, col, causal_lim, msp))
    if not has_window:
        res.append(band.unmasked_tile_split(ctx, qb, msp, block_k, start, end))
        res.append(
            band.diagonal_tile_split(
                ctx, qb, msp, block_k, start, end, top_left=top_left
            )
        )

    # Whole-block bodies (the gfx942 4-warp GQA kernels).
    res.append(band.cell_dropped(col, causal_lim, kv_len))
    rows = last_row + 1
    end4 = band.diagonal_tile_end(ctx, qb, rows, kv_len, block_k)
    start4 = band.window_tile_start(ctx, qb, block_k)
    res += [end4, start4]
    if right >= 0:
        res.append(band.keyless_row(ctx, qpos, kv_len, top_left=top_left))
        res += list(
            band.interior_tile_range(ctx, qb, rows, kv_len, block_k, start4, end4)
        )

    # Keep every result live: one store per value.
    for i, v in enumerate(v for v in res if v is not None):
        if v.type.name == "i1":
            v = b.zext(v, I32)
        b.global_store(out, b.const_i32(i), v)
    b.ret()
    return b.kernel


def main() -> int:
    return run_emit(
        _spec,
        build_attention_fwd_band_kernel,
        usage="usage: attention_fwd_band_emit.py <config_index> [ll|ir|verify]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
