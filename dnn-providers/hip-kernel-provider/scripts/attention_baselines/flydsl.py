# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ROCm/FlyDSL flash attention (gfx942 / gfx950) as a baseline.

``FLYDSL_PATH`` names a FlyDSL checkout. FlyDSL's package is also called
``kernels``, as rocKE's is, so its modules are imported into a separate
``sys.modules`` snapshot and swapped in only around its calls.

Packed THD inputs; K / V paged through rocKE's block table when the spec's
paged cache has FlyDSL's page size (64), else dense. Causal (diagonal at the
last key) or no mask; D 64 or 128; bf16 / fp16; no FP8, softcap, sinks, ALiBi
or windows.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
from typing import Any

from benchmarks.common.attention_baselines import BaselineResult

from . import _inputs as I

__all__ = ["FLYDSL", "FlyDsl"]

PAGE_SIZE = 64  # FlyDSL's paged path


def _is_kernels(name: str) -> bool:
    return name == "kernels" or name.startswith("kernels.")


class _Modules:
    """FlyDSL's ``kernels.*`` modules, loaded once beside rocKE's."""

    func = None
    flydsl: dict = {}

    @classmethod
    def load(cls):
        if cls.func is not None:
            return cls.func
        path = os.environ.get("FLYDSL_PATH")
        if not path:
            raise RuntimeError("FLYDSL_PATH must name the ROCm/FlyDSL checkout")
        rocke = {k: sys.modules.pop(k) for k in list(sys.modules) if _is_kernels(k)}
        sys.path.insert(0, path)
        try:
            import kernels.attention.flash_attn_generic  # type: ignore  # noqa: F401
            import kernels.attention.flash_attn_gfx950  # type: ignore  # noqa: F401
            from kernels.attention.flash_attn_interface import (  # type: ignore
                flydsl_flash_attn_func,
            )

            cls.func = flydsl_flash_attn_func
            cls.flydsl = {k: v for k, v in sys.modules.items() if _is_kernels(k)}
        finally:
            sys.path.remove(path)
            for k in [k for k in sys.modules if _is_kernels(k)]:
                del sys.modules[k]
            sys.modules.update(rocke)
        return cls.func

    @classmethod
    @contextlib.contextmanager
    def active(cls):
        """FlyDSL's ``kernels.*`` in ``sys.modules`` for the ``with`` body.

        Entered once around the whole timed loop, not per launch, so the
        ``sys.modules`` scans stay out of the time; the check runs outside
        it, since it imports rocKE's ``kernels``."""
        rocke = {k: sys.modules.pop(k) for k in list(sys.modules) if _is_kernels(k)}
        sys.modules.update(cls.flydsl)
        try:
            yield
        finally:
            for k in [k for k in sys.modules if _is_kernels(k)]:
                del sys.modules[k]
            sys.modules.update(rocke)


class FlyDsl(I.TorchBaseline):
    def __init__(self, name: str) -> None:
        self.name = name

    def supports(self, spec: Any, direction: str, arch: str) -> tuple[bool, str]:
        if direction != "fwd":
            return False, "forward only"
        if arch not in ("gfx942", "gfx950"):
            return False, f"{arch}: FlyDSL's flash attention targets gfx942 / gfx950"
        p = I.problem(spec)
        if p is not None and not math.isclose(
            spec.softmax_scale, p.d_qk**-0.5, rel_tol=1e-6
        ):
            # the legacy scripts passed no scale either; FlyDSL's default is
            # 1/sqrt(head_dim)
            return False, "a softmax scale other than 1/sqrt(head_dim)"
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
        if p.d_qk != p.d_v or p.d_qk not in (64, 128):
            return False, f"head_dim {p.d_qk}/{p.d_v} (64 or 128)"
        if p.dtype not in ("bf16", "fp16"):
            return False, f"dtype {p.dtype}"
        return True, ""

    def run(self, spec, direction, *, arch, iters, warmup, batches, seed, check,
            inputs=None) -> BaselineResult:  # fmt: skip
        import torch

        func = _Modules.load()
        p = I.problem(spec)
        assert p is not None and inputs is not None
        shapes = inputs.shapes
        q = I.tokens(inputs, "q")
        out = torch.empty(
            q.shape[0], shapes.heads_q, shapes.d_v, dtype=q.dtype, device=q.device
        )
        cu_q, cu_kv = I.int_tensor(shapes.cu_q), I.int_tensor(shapes.cu_kv)
        common = dict(causal=p.causal, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv,
                      max_seqlen_q=shapes.max_q, cross_seqlen=True, out=out)  # fmt: skip
        if p.paged and p.page_size == PAGE_SIZE:
            k, table = I.paged(inputs, "k", PAGE_SIZE)
            v, _ = I.paged(inputs, "v", PAGE_SIZE)
            lens = I.int_tensor(shapes.lens_kv)
            call = lambda: func(
                q, k, v, block_table=table, seqlen_k=lens, **common
            )  # noqa: E731
            path = "paged"
        else:
            k, v = I.tokens(inputs, "k"), I.tokens(inputs, "v")
            call = lambda: func(
                q, k, v, max_seqlen_kv=shapes.max_kv, **common
            )  # noqa: E731
            path = "dense"
        with _Modules.active():
            call()
        errors = {}
        if check:
            torch.cuda.synchronize()
            errors = I.check_out(inputs, out)
        with _Modules.active():
            us, samples = I.time_us(call, iters=iters, warmup=warmup, batches=batches)
        return BaselineResult(
            status="ok", us=us, samples_us=samples,
            kernel_name=f"flydsl.flash_attn[{path}]", **errors,
        )  # fmt: skip


FLYDSL = FlyDsl("flydsl")
