#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rocKE GDN prefill vs AITER {FlyDSL, Triton, HIP} GDN prefill — 3-backend A/B (MHA).

AITER's full GDN chunk forward `chunk_gated_delta_rule_fwd_opt_vk` returns o and
selects the hidden-state backend by flag:
  use_chunk_flydsl=True -> FlyDSL h-stage
  use_chunk_hip=True    -> HIP h-stage
  both False            -> Triton h-stage (opt_vk)
All feed the same Triton o-stage, so the three are the same operator, different
backend. We drive each explicitly and compare to rocKE's split-path forward.

Both engines are fed the SAME operator: rocKE gets RAW a/beta/A_log/dt_bias and
cooks in-kernel; AITER gets cooked log-decay g + sigmoid(beta) + host-L2-normed
q/k (done once, outside the timed loop). Every backend is gated vs an fp64
token-serial oracle, then timed (hot median, device events).
"""
from __future__ import annotations

import os
import statistics
import sys

_HERE = os.path.dirname(__file__)
_RK = os.path.abspath(os.path.join(_HERE, "../../../.."))
sys.path[:0] = [_RK + "/library", _RK + "/platform/python", _HERE]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import gdn_prefill as gp  # noqa: E402

SHAPES = [(8, 8, 1024), (8, 16, 2048), (32, 16, 2048)]  # (B, H, T), MHA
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
        ts.append(a.elapsed_time(b) * 1e3)  # us
    return statistics.median(ts)


def _err(o_bthv, o_ref_bhtv):
    o = o_bthv.permute(0, 2, 1, 3).float()
    return ((o - o_ref_bhtv).abs().max() / o_ref_bhtv.abs().max().clamp_min(1e-6)).item()


def run_shape(B, H, T, seed=0):
    q, k, v, a, beta, a_log, dt_bias = gp.make_gdn_inputs(
        B, H, H, T, DK, DV, gate_low=-0.5, seed=seed
    )
    scale = DK**-0.5
    o_ref, _ = gp.ref_gdn_raw(q, k, v, a, beta, a_log, dt_bias, scale, 1)

    # ---- rocKE full forward (prep + scan; fuses norm/gate/beta in-kernel) ----
    scan, prep = gp.gdn_specs(DK, DV, 1, False)

    def rocke():
        return gp.launch_gdn(scan, prep, q, k, v, a, beta, a_log, dt_bias)

    # ---- AITER: shared cooked inputs (norm once, outside timing) ----
    from aiter.ops.triton._triton_kernels.gated_delta_rule.prefill.chunk import (
        chunk_gated_delta_rule_fwd_opt_vk as fwd,
    )

    qn = F.normalize(q.float(), dim=-1).to(torch.bfloat16)
    kn = F.normalize(k.float(), dim=-1).to(torch.bfloat16)
    x = a.float() + dt_bias.float()[None, None, :]
    sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    g_log = (-torch.exp(a_log.float())[None, None, :] * sp).contiguous()  # [B,T,H]
    beta_eff = torch.sigmoid(beta.float())

    def mk(use_hip, use_flydsl):
        def f():
            _, o, st = fwd(
                qn, kn, v, g_log, beta_eff, scale, None, True, None,
                use_chunk_hip=use_hip, use_chunk_flydsl=use_flydsl,
            )
            return o, st
        return f

    backends = [
        ("rocke", lambda: rocke()),
        ("flydsl", mk(False, True)),
        ("triton", mk(False, False)),
        ("hip", mk(True, False)),
    ]

    results = {}
    for name, fn in backends:
        try:
            o, _ = fn()
            torch.cuda.synchronize()
            e = _err(o, o_ref)
            t = _time(fn)
            results[name] = (t, e)
        except Exception as exc:  # noqa: BLE001
            results[name] = (None, f"FAIL:{type(exc).__name__}:{str(exc)[:50]}")

    rt = results["rocke"][0]

    def cell(name):
        t, e = results[name]
        if t is None:
            return f"{name}={e}"
        ratio = f" ({rt/t:.2f}x)" if (rt and name != "rocke") else ""
        return f"{name} {t:8.1f}us{ratio} e={e:.1e}"

    print(f"B={B:<3d} H={H:<3d} T={T:<5d} | " + " | ".join(cell(n) for n, _ in backends))
    return results


def main() -> int:
    if not torch.cuda.is_available():
        print("no HIP device", file=sys.stderr)
        return 2
    print("device:", torch.cuda.get_device_name(0))
    print("ratio = rocke/backend  (<1 => rocKE faster);  e = max rel err vs fp64 oracle")
    for B, H, T in SHAPES:
        run_shape(B, H, T)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
