# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""AITER's FlyDSL ``flash_attn_varlen_d192_gfx1250`` as a gfx1250 baseline.

A fixed kernel: bf16, head dims qk 192 / v 128, dense packed THD K / V,
causal (diagonal at the last key) or no mask, no FP8, softcap, sinks, ALiBi
or windows.
"""

from __future__ import annotations

from typing import Any

from benchmarks.common.attention_baselines import BaselineResult

from . import _inputs as I

__all__ = ["FLYDSL", "FlyDslGfx1250"]

HEAD_DIM_QK, HEAD_DIM_V = 192, 128


class FlyDslGfx1250(I.TorchBaseline):
    def __init__(self, name: str) -> None:
        self.name = name

    def supports(self, spec: Any, direction: str, arch: str) -> tuple[bool, str]:
        if direction != "fwd":
            return False, "forward only"
        if arch != "gfx1250":
            return False, f"{arch}: the kernel is gfx1250's"
        p = I.problem(spec)
        ok, why = I.refuse(
            p,
            **(
                {}
                if p is None
                else {
                    "fp8 K / V": p.fp8_kv,
                    "softcap": p.softcap,
                    "sinks": p.sinks,
                    "alibi": p.alibi,
                    "sliding window": p.mask == "sliding_window" and not p.causal,
                }
            ),
        )
        if not ok:
            return ok, why
        assert p is not None
        if p.causal and not p.bottom_right:
            return False, "top-left causal on a non-square problem"
        if (p.d_qk, p.d_v) != (HEAD_DIM_QK, HEAD_DIM_V):
            return (
                False,
                f"head_dim {p.d_qk}/{p.d_v} (the kernel is {HEAD_DIM_QK}/{HEAD_DIM_V})",
            )
        if p.dtype != "bf16":
            return False, f"dtype {p.dtype} (bf16 only)"
        return True, ""

    def run(self, spec, direction, *, arch, iters, warmup, batches, seed, check,
            inputs=None) -> BaselineResult:  # fmt: skip
        import torch
        from aiter.ops.flydsl.kernels.fmha_gfx1250.fmha_kernel import (  # type: ignore
            flash_attn_varlen_d192_gfx1250 as func,
        )

        p = I.problem(spec)
        assert p is not None and inputs is not None
        shapes = inputs.shapes
        q, k, v = I.tokens(inputs, "q"), I.tokens(inputs, "k"), I.tokens(inputs, "v")
        out = torch.empty(
            q.shape[0], shapes.heads_q, HEAD_DIM_V, dtype=q.dtype, device=q.device
        )
        cu_q, cu_kv = I.int_tensor(shapes.cu_q), I.int_tensor(shapes.cu_kv)

        def call():
            func(q, k, v, cu_q, cu_kv, shapes.max_q, shapes.max_kv,
                 softmax_scale=float(inputs.scale), causal=p.causal, out=out,
                 return_lse=False)  # fmt: skip

        return I.result(
            call, kernel_name="flydsl.flash_attn_varlen_d192_gfx1250",
            iters=iters, warmup=warmup, batches=batches, check=check,
            inputs=inputs, out=out,
        )  # fmt: skip


FLYDSL = FlyDslGfx1250("flydsl_gfx1250")
