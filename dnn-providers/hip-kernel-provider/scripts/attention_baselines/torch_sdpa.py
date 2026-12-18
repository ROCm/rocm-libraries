# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""torch ``scaled_dot_product_attention`` on its flash backend (AOTriton on
ROCm) as a baseline, forward and backward.

Dense ``[B, H, S, D]`` tensors of a fixed-length spec (paged K / V are read
from the same logical values, unpaged). SDPA's ``is_causal`` puts the diagonal
at the first key (top-left), so a causal spec must be top-left or square.
GQA K / V are repeated to the query heads outside the timed region. The
backward lane times ``torch.autograd.grad`` of O against ``do`` and is not
checked.
"""

from __future__ import annotations

from typing import Any

from benchmarks.common.attention_baselines import BaselineResult

from . import _inputs as I

__all__ = ["FLASH", "TorchSdpa"]


class TorchSdpa(I.TorchBaseline):
    def __init__(self, name: str) -> None:
        self.name = name

    def supports(self, spec: Any, direction: str, arch: str) -> tuple[bool, str]:
        p = I.problem(spec)
        ok, why = I.refuse(
            p,
            **(
                {}
                if p is None
                else {
                    "varlen (unequal sequence lengths)": len(set(p.lens_q)) > 1
                    or len(set(p.lens_kv)) > 1,
                    "fp8 K / V": p.fp8_kv,
                    "softcap": p.softcap,
                    "sinks": p.sinks,
                    "alibi": p.alibi,
                }
            ),
        )
        if not ok:
            return ok, why
        assert p is not None
        if p.mask == "sliding_window" and not p.causal:
            return False, "sliding window (SDPA has none)"
        if p.causal and not (p.top_left or p.square or p.decode):
            return (
                False,
                "bottom-right causal on a non-square problem (SDPA is top-left)",
            )
        if p.dtype not in ("bf16", "fp16"):
            return False, f"dtype {p.dtype}"
        return True, ""

    def run(self, spec, direction, *, arch, iters, warmup, batches, seed, check,
            inputs=None) -> BaselineResult:  # fmt: skip
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        p = I.problem(spec)
        assert p is not None and inputs is not None
        rep = p.heads_q // p.heads_kv

        def bhsd(name: str, repeat: int = 1):
            t = _dense(inputs, name).transpose(1, 2)
            return (
                t.repeat_interleave(repeat, dim=1).contiguous()
                if repeat > 1
                else t.contiguous()
            )

        q, k, v = bhsd("q"), bhsd("k", rep), bhsd("v", rep)
        # Bottom-right causal decode masks nothing; SDPA's causal is top-left.
        causal = p.causal and not (p.decode and not p.top_left)

        def sdpa():
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=causal, scale=float(inputs.scale)
                )

        if direction == "fwd":

            def out_tokens():
                o = sdpa().transpose(1, 2)  # [B, S, Hq, Dv]
                return o.reshape(-1, o.shape[2], o.shape[3])

            return I.result(
                sdpa, kernel_name="torch.sdpa[flash]", iters=iters, warmup=warmup,
                batches=batches, check=check, inputs=inputs, out=out_tokens,
            )  # fmt: skip
        for t in (q, k, v):
            t.requires_grad_(True)
        out = sdpa()
        do = bhsd("do")

        def grad():
            torch.autograd.grad(out, (q, k, v), do, retain_graph=True)

        return I.result(
            grad, kernel_name="torch.sdpa[flash] backward", iters=iters,
            warmup=warmup, batches=batches, check=False,
        )  # fmt: skip


def _dense(inputs, name: str):
    """Logical ``name`` as a dense ``[B, S, H, D]`` device tensor."""
    return I.bshd(inputs, name)


FLASH = TorchSdpa("torch_sdpa_flash")
