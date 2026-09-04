#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Sweep GDN-prefill scan `value_splits` at the batch sizes where rocKE trails.

Attribution (job 255) showed the small/mid-batch loss lives in the SCAN, which is
parallelism-starved at low BH. `value_splits` splits the value dim across
workgroups to manufacture scan parallelism (KDA analogue of GDN decode's
`blocks_per_v_dim`) — an existing spec knob, no emitter change. Does it close the
gap to FlyDSL? Every config is correctness-gated vs the fp64 oracle, then timed.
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
import torch.nn.functional as F  # noqa: E402

import gdn_prefill as gp  # noqa: E402
import kda_chunk_prep as prep_mod  # noqa: E402
import kda_chunk_split as split_mod  # noqa: E402
from kernels.gfx950.kda_chunkwise import is_valid_scan_spec, is_valid_spec  # noqa: E402

SHAPES = [(8, 8, 1024), (8, 16, 2048)]  # (B, H, T) MHA — the losing shapes
VALUE_SPLITS = [1, 2, 4, 8]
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


def _err(o_bthv, o_ref_bhtv):
    o = o_bthv.permute(0, 2, 1, 3).float()
    return ((o - o_ref_bhtv).abs().max() / o_ref_bhtv.abs().max().clamp_min(1e-6)).item()


def flydsl_time_err(q, k, v, a, beta, a_log, dt_bias, o_ref):
    from aiter.ops.triton._triton_kernels.gated_delta_rule.prefill.chunk import (
        chunk_gated_delta_rule_fwd_opt_vk as fwd,
    )

    qn = F.normalize(q.float(), dim=-1).to(torch.bfloat16)
    kn = F.normalize(k.float(), dim=-1).to(torch.bfloat16)
    x = a.float() + dt_bias.float()[None, None, :]
    sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    g_log = (-torch.exp(a_log.float())[None, None, :] * sp).contiguous()
    beta_eff = torch.sigmoid(beta.float())
    scale = DK**-0.5

    def f():
        _, o, st = fwd(
            qn, kn, v, g_log, beta_eff, scale, None, True, None,
            use_chunk_hip=False, use_chunk_flydsl=True,
        )
        return o

    o = f()
    torch.cuda.synchronize()
    return _time(f), _err(o, o_ref)


def run_shape(B, H, T):
    q, k, v, a, beta, a_log, dt_bias = gp.make_gdn_inputs(B, H, H, T, DK, DV, gate_low=-0.5)
    scale = DK**-0.5
    o_ref, _ = gp.ref_gdn_raw(q, k, v, a, beta, a_log, dt_bias, scale, 1)
    BH = B * H

    ft, fe = flydsl_time_err(q, k, v, a, beta, a_log, dt_bias, o_ref)
    print(f"B={B} H={H} T={T} BH={BH} | FlyDSL {ft:7.1f}us e={fe:.1e}  <-- target")

    best = None
    for vs in VALUE_SPLITS:
        scan, prep_kda = split_mod.aligned_split_specs(vs)
        prep = dataclasses.replace(prep_kda, gate_kind="gdn", kv_group=1)
        ok = is_valid_scan_spec(scan)[0] and is_valid_spec(prep)[0]
        if not ok:
            print(f"    value_splits={vs}: INVALID spec")
            continue
        C = scan.tile.chunk
        NC = T // C
        ws = prep_mod.alloc_tiles(BH * NC, prep)
        o = torch.empty_like(v)
        ht = torch.zeros(B * H, DV, DK, dtype=torch.float32, device=q.device)

        def full(scan=scan, prep=prep, ws=ws, o=o, ht=ht, NC=NC):
            prep_mod.run_prep(
                prep, q, k, a, beta, ws, scale,
                batch=B, heads=H, tseq=T, nc=NC, a_log=a_log, dt_bias=dt_bias,
            )
            split_mod.run_scan(scan, ws, v, o, ht, BH, NC, batch=B, heads=H, tseq=T)

        full()
        torch.cuda.synchronize()
        e = _err(o, o_ref)
        t = _time(full)
        vsf = t / ft
        tag = "PASS" if e < 3e-2 else "FAIL"
        print(f"    value_splits={vs}: rocKE {t:7.1f}us  vs FlyDSL {vsf:4.2f}x  e={e:.1e} {tag}")
        if e < 3e-2 and (best is None or t < best[1]):
            best = (vs, t)
    if best:
        print(f"  best: value_splits={best[0]}  {best[1]:.1f}us  ({best[1]/ft:.2f}x FlyDSL)")


def main() -> int:
    if not torch.cuda.is_available():
        print("no HIP device", file=sys.stderr)
        return 2
    print("device:", torch.cuda.get_device_name(0))
    print("rocKE/FlyDSL ratio: <1 => rocKE faster")
    for B, H, T in SHAPES:
        run_shape(B, H, T)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
