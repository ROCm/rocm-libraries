#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Attribution before the scalar-path rewrite — two cheap isolations.

1. **prep vs scan:** the scalar-path only speeds the PREP tile build. If the SCAN
   (serial state recurrence) dominates at the batch sizes where rocKE trails
   FlyDSL/HIP, the scalar-path is the wrong lever.
2. **chunk-size confound:** rocKE ran C=32, AITER C=64. C changes scan depth
   (NC) and tile cost independent of gate granularity. Time rocKE at C=64 too; if
   the cost drops toward AITER, the gap is chunk-depth, not gate waste.
"""
from __future__ import annotations

import dataclasses
import os
import statistics
import sys

_HERE = os.path.dirname(__file__)
_RK = os.path.abspath(os.path.join(_HERE, "../../../.."))
sys.path[:0] = [_RK + "/library", _RK + "/platform/python", _HERE]

import torch  # noqa: E402

import gdn_prefill as gp  # noqa: E402
import kda_chunk_prep as prep_mod  # noqa: E402
import kda_chunk_split as split_mod  # noqa: E402
from kernels.gfx950.kda_chunkwise import (  # noqa: E402
    KdaChunkScanSpec,
    KdaTileSpec,
    is_valid_scan_spec,
    is_valid_spec,
)

SHAPES = [(8, 8, 1024), (8, 16, 2048), (32, 16, 2048)]  # (B, H, T) MHA
DK = DV = 128
WARMUP, ITERS = 10, 30


def _time(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)


def _specs_for_chunk(chunk):
    scan = KdaChunkScanSpec(
        head_k=DK, head_v=DV, tile=KdaTileSpec(chunk=chunk),
        value_splits=1, token_major_io=True,
    )
    prep = dataclasses.replace(
        split_mod.prep_spec_of(scan, raw=True), gate_kind="gdn", kv_group=1
    )
    return scan, prep


def _full_thunk(scan, prep, q, k, v, a, beta, a_log, dt_bias, B, H, T):
    C = scan.tile.chunk
    BH, NC = B * H, T // C
    ws = prep_mod.alloc_tiles(BH * NC, prep)
    o = torch.empty_like(v)
    ht = torch.zeros(B * H, DV, DK, dtype=torch.float32, device=q.device)
    scale = DK**-0.5

    def do_prep():
        prep_mod.run_prep(
            prep, q, k, a, beta, ws, scale,
            batch=B, heads=H, tseq=T, nc=NC, a_log=a_log, dt_bias=dt_bias,
        )

    def do_scan():
        split_mod.run_scan(scan, ws, v, o, ht, BH, NC, batch=B, heads=H, tseq=T)

    def do_both():
        do_prep()
        do_scan()

    return do_prep, do_scan, do_both


def run_shape(B, H, T):
    q, k, v, a, beta, a_log, dt_bias = gp.make_gdn_inputs(B, H, H, T, DK, DV, gate_low=-0.5)
    BH = B * H

    scan32, prep32 = _specs_for_chunk(32)
    p, s, both = _full_thunk(scan32, prep32, q, k, v, a, beta, a_log, dt_bias, B, H, T)
    tp, ts, tb = _time(p), _time(s), _time(both)
    line = (
        f"B={B:<3d} H={H:<3d} T={T:<5d} BH={BH:<4d} | C32 prep {tp:7.1f} scan {ts:7.1f} "
        f"full {tb:7.1f}us (scan {100*ts/tb:4.1f}%)"
    )

    scan64, prep64 = _specs_for_chunk(64)
    ok = is_valid_scan_spec(scan64)[0] and is_valid_spec(prep64)[0]
    if ok:
        _, _, both64 = _full_thunk(scan64, prep64, q, k, v, a, beta, a_log, dt_bias, B, H, T)
        tb64 = _time(both64)
        line += f" || C64 full {tb64:7.1f}us (C64/C32 {tb64/tb:4.2f})"
    else:
        line += " || C64 invalid"
    print(line)


def main() -> int:
    if not torch.cuda.is_available():
        print("no HIP device", file=sys.stderr)
        return 2
    print("device:", torch.cuda.get_device_name(0))
    print("scalar-path optimizes PREP only; scan-share high => wrong lever. C64 tests chunk-depth confound.")
    for B, H, T in SHAPES:
        run_shape(B, H, T)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
