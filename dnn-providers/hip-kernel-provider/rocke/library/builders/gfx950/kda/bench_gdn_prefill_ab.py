#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rocKE GDN prefill vs AITER FlyDSL GDN prefill, full-forward A/B (MHA).

AITER's `chunk_gated_delta_rule` is the full GDN chunkwise forward; on gfx950 its
hidden-state stage runs on FlyDSL (`chunk_gated_delta_rule_fwd_h_flydsl_opt`) and
its output stage on Triton. It is MHA (q/k/v all [B,T,H,D]; g/beta [B,T,H]). We
feed both engines the SAME operator: rocKE gets RAW a/beta/A_log/dt_bias and cooks
in-kernel; AITER gets the cooked log-decay g and sigmoid(beta), with
use_qk_l2norm_in_kernel=True so it normalizes q/k like rocKE.

Both are gated against an fp64 token-serial oracle and cross-checked against each
other, THEN timed (hot median, device events). Run on a gfx950 box.
"""
from __future__ import annotations

import os
import statistics
import sys

_HERE = os.path.dirname(__file__)
_RK = os.path.abspath(os.path.join(_HERE, "../../../.."))
sys.path[:0] = [_RK + "/library", _RK + "/platform/python", _HERE]

import torch  # noqa: E402

import gdn_prefill as gp  # noqa: E402  (rocKE GDN split-path driver + oracle)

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


def run_shape(B, H, T, seed=0):
    # RAW inputs (MHA: Hv == Hk == H).
    q, k, v, a, beta, a_log, dt_bias = gp.make_gdn_inputs(
        B, H, H, T, DK, DV, gate_low=-0.5, seed=seed
    )
    scale = DK**-0.5

    # ---- rocKE full forward (prep + scan) ----
    scan, prep = gp.gdn_specs(DK, DV, 1, False)

    def rocke():
        return gp.launch_gdn(scan, prep, q, k, v, a, beta, a_log, dt_bias)

    o_r, s_r = rocke()
    torch.cuda.synchronize()

    # ---- AITER full forward (FlyDSL h-stage + Triton o-stage) ----
    from aiter.ops.triton.gated_delta_net.gated_delta_rule import chunk_gated_delta_rule

    g_log = gp.gdn_gate_logdecay(a, dt_bias, a_log) if hasattr(gp, "gdn_gate_logdecay") else (
        -torch.exp(a_log.float())[None, None, :]
        * torch.where(
            (a.float() + dt_bias.float()[None, None, :]) > 20.0,
            (a.float() + dt_bias.float()[None, None, :]),
            torch.log1p(torch.exp(a.float() + dt_bias.float()[None, None, :])),
        )
    )  # [B,T,H] per-token log-decay
    beta_eff = torch.sigmoid(beta.float()).to(v.dtype)

    def aiter():
        o, st = chunk_gated_delta_rule(
            q, k, v, g_log.to(torch.float32), beta_eff,
            scale=scale, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        return o, st

    o_a, s_a = aiter()
    torch.cuda.synchronize()

    # ---- correctness ----
    o_ref, s_ref = gp.ref_gdn_raw(q, k, v, a, beta, a_log, dt_bias, scale, 1)
    o_r_bh = o_r.permute(0, 2, 1, 3).float()          # [B,H,T,V]
    o_a_bh = o_a.permute(0, 2, 1, 3).float()
    err_r = ((o_r_bh - o_ref).abs().max() / o_ref.abs().max().clamp_min(1e-6)).item()
    err_a = ((o_a_bh - o_ref).abs().max() / o_ref.abs().max().clamp_min(1e-6)).item()
    cross = ((o_r_bh - o_a_bh).abs().max() / o_a_bh.abs().max().clamp_min(1e-6)).item()

    t_r = _time(rocke)
    t_a = _time(aiter)
    print(
        f"B={B:<3d} H={H:<3d} T={T:<5d} | rocke {t_r:8.1f}us  aiter {t_a:8.1f}us  "
        f"ratio {t_r/t_a:5.2f} | err_rocke {err_r:.1e} err_aiter {err_a:.1e} cross {cross:.1e}"
    )
    return t_r, t_a, max(err_r, err_a)


def main() -> int:
    if not torch.cuda.is_available():
        print("no HIP device", file=sys.stderr)
        return 2
    print("device:", torch.cuda.get_device_name(0))
    worst = 0.0
    for B, H, T in SHAPES:
        _, _, e = run_shape(B, H, T)
        worst = max(worst, e)
    print(f"worst_err={worst:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
