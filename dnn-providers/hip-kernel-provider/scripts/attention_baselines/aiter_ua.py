# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""AITER Triton ``unified_attention`` (the vLLM paged-KV attention) as a baseline.

``UA`` lets AITER choose its 2D or 3D kernel; ``UA_2D`` forces the 2D kernel
(the prefill scripts' Triton lane). K and V are paged: in the spec's page size
when it has a paged cache, else :data:`~._inputs.DEFAULT_PAGE`, through rocKE's
own shuffled block table. AITER's kernel is causal with the diagonal at the
last key (bottom-right), so the spec's mask must be causal or a causal window
of that alignment. FP8 K / V pass unit descales.
"""

from __future__ import annotations

from typing import Any

from benchmarks.common.attention_baselines import BaselineResult

from . import _inputs as I

__all__ = ["UA", "UA_2D", "AiterUnifiedAttention"]


class AiterUnifiedAttention(I.TorchBaseline):
    def __init__(self, name: str, *, force_2d: bool = False) -> None:
        self.name = name
        self.force_2d = force_2d

    def supports(self, spec: Any, direction: str, arch: str) -> tuple[bool, str]:
        if direction != "fwd":
            return False, "unified_attention has no backward"
        p = I.problem(spec)
        ok, why = I.refuse(p)
        if not ok:
            return ok, why
        assert p is not None
        if p.right != 0:
            return (
                False,
                f"mask {p.mask!r} with keys after the diagonal (AITER is causal)",
            )
        if not p.bottom_right:
            return (
                False,
                "top-left causal on a non-square problem (AITER is bottom-right)",
            )
        if p.d_qk != p.d_v:
            return False, f"head_dim qk {p.d_qk} != v {p.d_v}"
        if p.dtype not in ("bf16", "fp16"):
            return False, f"dtype {p.dtype}"
        return True, ""

    def run(self, spec, direction, *, arch, iters, warmup, batches, seed, check,
            inputs=None) -> BaselineResult:  # fmt: skip
        import torch

        uam = _module()
        p = I.problem(spec)
        assert p is not None and inputs is not None
        shapes = inputs.shapes
        page = int(p.page_size or I.DEFAULT_PAGE)
        q = I.tokens(inputs, "q")
        k_cache, table = I.paged(inputs, "k", page)
        v_cache, _ = I.paged(inputs, "v", page)
        out = torch.empty(
            q.shape[0], shapes.heads_q, shapes.d_v, dtype=q.dtype, device=q.device
        )
        descale = (
            torch.ones(1, dtype=torch.float32, device=q.device) if p.fp8_kv else None
        )
        sinks = I.optional(inputs, "sinks", q.dtype)
        slopes = I.optional(inputs, "alibi_slopes", torch.float32)
        left = -1 if p.left is None else int(p.left)
        args = dict(
            q=q, k=k_cache, v=v_cache, out=out,
            cu_seqlens_q=I.int_tensor(shapes.cu_q),
            seqused_k=I.int_tensor(shapes.lens_kv),
            max_seqlen_q=shapes.max_q, max_seqlen_k=shapes.max_kv,
            softmax_scale=float(inputs.scale), causal=True,
            window_size=(left, 0) if left >= 0 else (-1, -1),
            block_table=table, softcap=float(inputs.softcap or 0.0),
            q_descale=None, k_descale=descale, v_descale=descale,
            alibi_slopes=slopes, qq_bias=None, sinks=sinks,
        )  # fmt: skip
        original = uam.use_2d_kernel
        if self.force_2d:
            uam.use_2d_kernel = lambda *a, **kw: True
        try:
            return I.result(
                lambda: uam.unified_attention(**args),
                kernel_name=f"aiter.unified_attention{'[2d]' if self.force_2d else ''} page={page}",
                iters=iters, warmup=warmup, batches=batches, check=check,
                inputs=inputs, out=out,
            )  # fmt: skip
        finally:
            uam.use_2d_kernel = original


def _module():
    """AITER's ``unified_attention`` module (its path moved between releases)."""
    import importlib

    for path in (
        "aiter.ops.triton.unified_attention",
        "aiter.ops.triton.attention.unified_attention",
    ):
        try:
            return importlib.import_module(path)
        except ImportError:
            continue
    raise ImportError("aiter: no unified_attention module")


UA = AiterUnifiedAttention("aiter_ua")
UA_2D = AiterUnifiedAttention("aiter_ua_2d", force_2d=True)
