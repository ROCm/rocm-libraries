# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What every baseline shares: the spec view ``supports`` reads (no torch),
the torch tensors of the harness' inputs, timing, and the output check."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from benchmarks.common.attention_baselines import BaselineResult

# The paged-cache block size a baseline uses on a spec without a KV cache.
DEFAULT_PAGE = 16


# --------------------------------------------------------------- the spec view


@dataclass(frozen=True)
class Problem:
    """The features of a Form A spec a baseline's ``supports`` decides on."""

    dtype: str
    heads_q: int
    heads_kv: int
    d_qk: int
    d_v: int
    lens_q: tuple[int, ...]
    lens_kv: tuple[int, ...]
    varlen: bool
    mask: str  # "none", "causal" or "sliding_window"
    left: int | None  # keys before the diagonal a query sees (None: all)
    right: int | None  # keys after it (None: all)
    top_left: bool
    paged: bool
    page_size: int | None
    fp8_kv: bool
    softcap: bool
    sinks: bool
    alibi: bool
    bias: bool
    dropout: bool
    explicit_strides: bool

    @property
    def square(self) -> bool:
        """Every sequence has as many queries as keys (top-left = bottom-right)."""
        return self.lens_q == self.lens_kv

    @property
    def causal(self) -> bool:
        """Plain causal: ``right`` 0 and no left limit."""
        return self.mask == "causal" or (
            self.mask == "sliding_window" and self.left is None and self.right == 0
        )

    @property
    def decode(self) -> bool:
        """One query per sequence: a bottom-right causal mask masks nothing."""
        return all(n == 1 for n in self.lens_q)

    @property
    def bottom_right(self) -> bool:
        """The diagonal ends at the last key (or the alignments coincide)."""
        return not self.top_left or self.square


def problem(spec: Any) -> Problem | None:
    """The :class:`Problem` of a Form A spec; ``None`` for a Form B request."""
    from dispatch.attention_spec.spec import AttentionSpec

    if not isinstance(spec, AttentionSpec):
        return None
    if spec.varlen is not None:
        lens_q = tuple(spec.varlen.seq_lens_q)
        lens_kv = tuple(spec.varlen.seq_lens_kv or spec.varlen.seq_lens_q)
    else:
        lens_q = (spec.seq_len.q,) * spec.batch
        lens_kv = (spec.seq_len.kv,) * spec.batch
    mask = spec.mask
    if mask.type == "none":
        left = right = None
    elif mask.type == "causal":
        left, right = None, 0
    else:
        left = None if mask.left is None else int(mask.left) - 1
        right = None if mask.right is None else int(mask.right)
    kv_cache = spec.kv_cache
    fp8 = getattr(spec, "fp8", None)
    return Problem(
        dtype=spec.dtype,
        heads_q=spec.heads.q,
        heads_kv=spec.heads.kv,
        d_qk=spec.head_dim.qk,
        d_v=spec.head_dim.v,
        lens_q=lens_q,
        lens_kv=lens_kv,
        varlen=spec.varlen is not None,
        mask=mask.type,
        left=left,
        right=right,
        top_left=mask.type != "none" and mask.align == "top_left",
        paged=bool(kv_cache is not None and kv_cache.paged),
        page_size=None if kv_cache is None else kv_cache.page_size,
        fp8_kv=bool(fp8 is not None and fp8.kv),
        softcap=spec.softcap is not None,
        sinks=bool(spec.sinks),
        alibi=bool(spec.alibi),
        bias=spec.bias is not None,
        dropout=spec.dropout is not None,
        explicit_strides=not isinstance(spec.layout, str),
    )


def refuse(p: Problem | None, **unsupported: bool) -> tuple[bool, str]:
    """``(False, reason)`` for the first named feature ``p`` has, else ``(True, "")``.
    Bias, dropout and explicit strides are refused everywhere."""
    if p is None:
        return False, "Form B request documents are not supported"
    common = {
        "bias": p.bias,
        "dropout": p.dropout,
        "explicit strides": p.explicit_strides,
    }
    for name, has in {**common, **unsupported}.items():
        if has:
            return False, f"{name} is not supported"
    return True, ""


# ---------------------------------------------------------------- the tensors

_TORCH_DTYPES = {
    "bf16": "bfloat16",
    "fp16": "float16",
    "fp32": "float32",
    "fp8e4m3": "float8_e4m3fn",
    "fp8e4m3fnuz": "float8_e4m3fnuz",
}


class TorchBaseline:
    """A baseline on torch: ``setup`` initializes torch's HIP runtime (the
    harness calls it first in the baselines' own process; torch finds no
    device when another HIP runtime initialized first)."""

    def setup(self) -> None:
        import torch

        torch.cuda.init()
        if not torch.cuda.is_available():
            raise RuntimeError("torch sees no GPU")


def torch_dtype(name: str):
    import torch

    return getattr(torch, _TORCH_DTYPES[name])


def device_tensor(values: np.ndarray, dtype: str):
    """``values`` (already rounded to ``dtype``) as a contiguous HIP tensor."""
    import torch

    host = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    return host.to("cuda").to(torch_dtype(dtype)).contiguous()


def optional(inputs, name: str, torch_type):
    """1-D logical array ``name`` (``sinks``, ``alibi_slopes``) on the device as
    ``torch_type``; ``None`` when the spec has no such input."""
    if name not in inputs.arrays:
        return None
    import torch

    host = torch.from_numpy(np.ascontiguousarray(inputs.arrays[name], dtype=np.float32))
    return host.to("cuda").to(torch_type).contiguous()


def int_tensor(values) -> Any:
    import torch

    return torch.tensor(list(values), dtype=torch.int32, device="cuda")


def tokens(inputs, name: str):
    """Logical array ``name`` as packed ``[T, H, D]`` token rows on the device."""
    return device_tensor(
        inputs.shapes.tokens(inputs.arrays[name], name), inputs.dtypes[name]
    )


def bshd(inputs, name: str):
    """Logical array ``name`` of a fixed-length spec as ``[B, S, H, D]``."""
    values = inputs.arrays[name]
    if inputs.shapes.layout == "bhsd":
        values = values.swapaxes(1, 2)
    return device_tensor(values, inputs.dtypes[name])


def paged(inputs, name: str, page: int):
    """``(cache [N, page, H, D], table [B, P + 1])`` of logical K or V, laid out by
    :func:`dispatch.attention_spec.run.paged_cache` (rocKE's own table)."""
    from dispatch.attention_spec.run import paged_cache

    cache, table = paged_cache(inputs.shapes, inputs.arrays[name], name, page)
    return device_tensor(cache, inputs.dtypes[name]), int_tensor_2d(table)


def int_tensor_2d(table: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(table, dtype=np.int32)).to("cuda")


def stream() -> int:
    import torch

    return int(torch.cuda.current_stream().cuda_stream)


# ------------------------------------------------------------- timing, checking


def time_us(
    launch: Callable[[], None], *, iters: int, warmup: int, batches: int
) -> tuple[float | None, tuple[float, ...]]:
    """``(us, samples_us)`` as the rocKE lane times: per-batch means, their
    median after discarding the first batch when there are several."""
    if iters <= 0:
        return None, ()
    from rocke.runtime import synchronize_and_release, time_launches

    s = stream()
    samples = tuple(
        float(time_launches(launch, warmup=warmup, iters=iters, stream=s)) * 1000.0
        for _ in range(batches)
    )
    synchronize_and_release(s)
    kept = samples[1:] if len(samples) > 1 else samples
    return float(statistics.median(kept)), samples


_REFERENCE: dict[int, tuple[Any, np.ndarray]] = {}


def reference_out(inputs) -> np.ndarray:
    """The float64 reference O of ``inputs`` (kept for the latest inputs, which
    every lane of one row shares)."""
    cached = _REFERENCE.get(id(inputs))
    if cached is None or cached[0] is not inputs:
        _REFERENCE.clear()
        cached = (inputs, inputs.reference_fwd()[0])
        _REFERENCE[id(inputs)] = cached
    return cached[1]


def check_out(inputs, out_tokens) -> dict[str, Mapping[str, float]]:
    """``max_abs`` / ``mean_err`` / ``rms_err`` of a ``[T, Hq, Dv]`` output O."""
    from dispatch.attention_spec.run import error_stats

    got = inputs.shapes.from_tokens(
        out_tokens.float().cpu().numpy().astype(np.float32), "out"
    )
    largest, mean, rms = error_stats(got, reference_out(inputs))
    return {
        "max_abs": {"out": largest},
        "mean_err": {"out": mean},
        "rms_err": {"out": rms},
    }


def result(
    launch: Callable[[], None],
    *,
    kernel_name: str,
    iters: int,
    warmup: int,
    batches: int,
    check: bool,
    inputs=None,
    out=None,
) -> BaselineResult:
    """Run ``launch`` once, check ``out`` (``[T, Hq, Dv]`` tokens, or a callable
    returning them) when ``check``, then time it."""
    launch()
    errors: dict[str, Mapping[str, float]] = {}
    if check and inputs is not None and out is not None:
        import torch

        torch.cuda.synchronize()
        errors = check_out(inputs, out() if callable(out) else out)
    us, samples = time_us(launch, iters=iters, warmup=warmup, batches=batches)
    return BaselineResult(
        status="ok", us=us, samples_us=samples, kernel_name=kernel_name, **errors
    )
