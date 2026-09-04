#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Post-value_splits re-attribution at BH=64 (8x8x1024) — scalar-path go/no-go.

value_splits parallelizes the SCAN across the value dim (more workgroups), but it
cannot shorten the serial per-(bh,split) walk over NC chunks. So it only helps if
the scan was occupancy-bound. This measures prep vs scan at each value_splits: if
at the best split the PREP now dominates, the scalar-path (prep-only optimization)
is worth building; if the SCAN still dominates, the residual gap is serial-scan
latency and the scalar-path won't move it.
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
from kernels.gfx950.kda_chunkwise import is_valid_scan_spec, is_valid_spec  # noqa: E402

B, H, T = 8, 8, 1024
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


def main() -> int:
    if not torch.cuda.is_available():
        print("no HIP device", file=sys.stderr)
        return 2
    print("device:", torch.cuda.get_device_name(0))
    print(f"BH={B*H}, shape {B}x{H}x{T}: prep vs scan at each value_splits")
    q, k, v, a, beta, a_log, dt_bias = gp.make_gdn_inputs(B, H, H, T, DK, DV, gate_low=-0.5)
    scale = DK**-0.5
    BH = B * H

    for vs in [1, 2, 4, 8]:
        scan, prep_kda = split_mod.aligned_split_specs(vs)
        prep = dataclasses.replace(prep_kda, gate_kind="gdn", kv_group=1)
        if not (is_valid_scan_spec(scan)[0] and is_valid_spec(prep)[0]):
            print(f"  value_splits={vs}: INVALID")
            continue
        C = scan.tile.chunk
        NC = T // C
        ws = prep_mod.alloc_tiles(BH * NC, prep)
        o = torch.empty_like(v)
        ht = torch.zeros(B * H, DV, DK, dtype=torch.float32, device=q.device)

        def do_prep(prep=prep, ws=ws, NC=NC):
            prep_mod.run_prep(
                prep, q, k, a, beta, ws, scale,
                batch=B, heads=H, tseq=T, nc=NC, a_log=a_log, dt_bias=dt_bias,
            )

        def do_scan(scan=scan, ws=ws, o=o, ht=ht, NC=NC):
            split_mod.run_scan(scan, ws, v, o, ht, BH, NC, batch=B, heads=H, tseq=T)

        def do_both(do_prep=do_prep, do_scan=do_scan):
            do_prep()
            do_scan()

        tp, ts_, tb = _time(do_prep), _time(do_scan), _time(do_both)
        print(
            f"  value_splits={vs}: prep {tp:6.1f}  scan {ts_:6.1f}  full {tb:6.1f}us | "
            f"prep-share {100*tp/tb:4.1f}%  scan-share {100*ts_/tb:4.1f}%  "
            f"({'PREP-bound => scalar-path helps' if tp > ts_ else 'SCAN-bound => scalar-path wont move it'})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
