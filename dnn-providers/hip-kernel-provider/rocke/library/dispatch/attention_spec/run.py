# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run a spec: launch the kernel dispatch selects, optionally check and time it.

``run(spec)`` tailors each direction the spec runs (:func:`.tailor.tailor`),
dispatches it and launches the selection on the current HIP device. The caller
hands in **logical** arrays, host numpy arrays of real values in the shapes the
spec describes, and ``run`` rounds them to the storage type, packs them into the
selected kernel's own ABI on the host, uploads them as
:class:`rocke.runtime.DeviceArray` s, launches, and reads the outputs back:

==========  ==========================================  =====================
name        dense spec (``layout`` bshd / bhsd)          varlen spec (tokens)
==========  ==========================================  =====================
``q``       ``[B, Sq, Hq, Dqk]`` / ``[B, Hq, Sq, Dqk]``  ``[Tq, Hq, Dqk]``
``k``       ``[B, Skv, Hkv, Dqk]`` / bhsd                ``[Tkv, Hkv, Dqk]``
``v``       ``[B, Skv, Hkv, Dv]`` / bhsd                 ``[Tkv, Hkv, Dv]``
``out``     like ``q``, last axis ``Dv``                 ``[Tq, Hq, Dv]``
``lse``     ``[B, Hq, Sq]``                              ``[Tq, Hq]``
``sinks``   ``[Hq]`` (a spec with ``sinks: true``)
``do``      like ``out`` (backward input)
``dq/dk/dv`` like ``q`` / ``k`` / ``v`` (backward outputs only)
==========  ==========================================  =====================

``B`` is ``batch``, ``Sq`` / ``Skv`` ``seq_len.q`` / ``.kv``, ``Hq`` / ``Hkv``
``heads.q`` / ``.kv``, ``Dqk`` / ``Dv`` ``head_dim.qk`` / ``.v`` and ``Tq`` /
``Tkv`` the summed varlen lengths. The LSE is the natural log of each query
row's softmax denominator (the sinks' terms included). ``tensors`` takes the
inputs only (``q``, ``k``, ``v``, ``sinks``, and for backward ``do``, ``out``,
``lse``).

A paged spec (``kv_cache``) takes the same logical K / V; ``run`` writes them
into a paged cache of the spec's page size through a shuffled block table
(:func:`paged_cache`), not the identity table hipDNN's unified binding writes,
so ``check`` also covers the kernel's block-table indirection. An input not
given is random (``seed``); outputs come back as float32 arrays on each
result's ``outputs``, next to the inputs as the kernel saw them (rounded to the
storage type).

A spec with both blocks runs forward, then feeds its ``out`` and ``lse`` into
backward, so one file describes a training step. A backward-only spec without
``out`` / ``lse`` gets them from the float64 reference forward.

``check=True`` compares every output against :mod:`rocke.numeric.sdpa_reference`
(float64, hipDNN's semantics), the oracle the hipDNN tests use, with the
norm-relative bound of :func:`default_tolerance`, per tensor and per row.

``run`` launches on the local GPU only: a target arch other than the device's
is a :class:`SpecError` (``explain`` answers for any arch).

Not run yet (:class:`NotRunnable`, a ``NotImplementedError`` naming the field;
``explain`` still reports them): an ALiBi or bias backward (no backward kernel
takes one), a bias on a ragged batch, the RDNA WMMA kernels' paged
``dense_q`` and ``seqused_q`` forms, forward candidates without a tensor
builder here (gfx1250 WMMA, the strided-KV decode), a dense kernel on paged,
bhsd or explicitly strided tensors, explicit strides on any other forward but
the RDNA dense kernel's, a varlen spec whose dense selection builds
a non-varlen kernel spec, and the Form B fields the request cannot generate
data for (``use_qq_bias``, ``use_softcap``'s cap value). No forward kernel
reads ``packed_qkv``, so ``explain`` declines that forward. ``run`` checks
every wanted direction for these
before it launches anything.

The module is torch-free (rocKE's "No torch" rule): host data is numpy, device
data :class:`~rocke.runtime.DeviceArray`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np
from rocke.numeric.storage import round_to

from .request_input import RequestDoc, resolve_request_target
from .spec import AttentionSpec, SpecError
from .tailor import Tailored, wanted_directions, tailor
from .tailor_bwd import bwd_band_fields, paged_pool_pages
from .target import detected_arch, is_rdna, resolve_target

__all__ = [
    "BaselineInputs",
    "Buffer",
    "DirectionRun",
    "LogicalShapes",
    "NotRunnable",
    "baseline_inputs",
    "bwd_buffers",
    "default_tolerance",
    "error_stats",
    "fwd_buffers",
    "logical_shapes",
    "kv_growth",
    "paged_cache",
    "reference_band",
    "request_reference_band",
    "request_shapes",
    "row_problems",
    "run",
]


class NotRunnable(NotImplementedError):
    """A spec feature or selected kernel ``run`` cannot launch yet (``explain``
    still answers for it). Raised only by this module's own refusals, so a
    caller can tell them from a ``NotImplementedError`` out of a launcher."""


# ``check`` passes O and the gradients when, over the reference's finite
# cells, ``max|got - want| <= atol + r * max|want|``: the norm-relative bound
# of the hipDNN backward tests (``tests/sdpa/bwd_cases.py``, ``compare_bwd`` /
# ``TOLERANCE_BWD``), whose values both directions take. ``r`` is ``rtol``
# forward and ``min(rtol * g, 1/2)`` backward, ``g`` that test's KV growth
# ``max(1, sqrt(max_kv / 1024))`` (``max_kv`` the longest KV sequence): a
# gradient sums over the keys, while the forward O is a softmax-weighted
# average whose error does not grow with them. Scaling by the output's own
# size keeps a small output (long-KV decode averages many values) from passing
# whatever the kernel wrote; with ``r <= 1/2`` an all-zero output fails
# whenever ``max|want| > 2 * atol``. On top of the tensor-wide bound, each row
# (a query row of O / dq, a key row of dk / dv, per head, over the head dim)
# must satisfy ``max|got - want| <= atol + r * max(max|want_row|, f * max|want|)``
# (``f`` = :data:`_ROW_FLOOR`, ``compare_bwd``'s ``ROW_FLOOR_BWD``), which
# catches an error confined to one row (a dropped tail key zeroes a dk / dv
# row), and a fully masked query row must hold ``|O|, |dq| <= atol``. FP8 K / V
# takes its ``dtype``'s values: the reference reads the same e4m3-rounded K /
# V, so the kernel's own error is what is measured, and there is no FP8 entry
# in the hipDNN tables to take instead. ``test_run_layout.py`` pins these
# values to the hipDNN tables.
#
# What still passes: any error under these bounds. They are wide at long KV:
# on a random bf16 problem at KV 32K, a kernel that drops the last 1% of the
# keys stays under the O bound and the LSE bound, and an LSE off by 0.1 passes
# (the LSE there is about 10, so its bound is about 0.11).
_TOLERANCE = {"fp16": (1e-4, 4e-3), "bf16": (1e-3, 2.5e-2)}
_MAX_RELATIVE = 0.5
_ROW_FLOOR = 0.05

# LSE is log-domain and accumulated in fp32 whatever the input type, so it is
# graded per element, as the hipDNN forward tests grade it (``compare`` in
# ``tests/sdpa/helpers.py``, ``TOLERANCE_LSE``): ``|got - want| <= atol + rtol
# * |want|`` in every finite cell, with no KV growth.
_LSE_TOLERANCE = (1e-2, 1e-2)

# Input scales: K and V at 0.5 keep FP8 KV inside e4m3's range at a unit
# dequant scale and the scores well away from overflow.
_INPUT_STD = {"q": 1.0, "k": 0.5, "v": 0.5, "do": 1.0, "sinks": 1.0}


def _doc_dtype(spec: AttentionSpec | RequestDoc) -> str:
    if isinstance(spec, RequestDoc):
        if spec.fwd is not None:
            return spec.fwd.request.dtype.lower()
        assert spec.bwd is not None
        return spec.bwd.request.problem.dtype.lower()
    return spec.dtype


def _doc_alibi(spec: AttentionSpec | RequestDoc) -> bool:
    """Whether the forward adds ALiBi slopes (Form A ``alibi``, Form B
    ``use_alibi``)."""
    if isinstance(spec, RequestDoc):
        return spec.fwd is not None and bool(spec.fwd.request.use_alibi)
    return bool(spec.alibi)


def alibi_slopes(heads: int) -> np.ndarray:
    """The standard ALiBi slope per query head (Press et al. 2021): a geometric
    schedule ``2^(-8 i / n)`` for a power-of-two head count ``n``, and for
    other counts the nearest lower power's slopes then every other slope of
    the next power's (the usual open-source extension). fp32 ``[heads]``."""

    def power_of_two(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        return [start ** (i + 1) for i in range(n)]

    if heads <= 0:
        raise ValueError(f"alibi_slopes: heads must be positive, got {heads}")
    if math.log2(heads).is_integer():
        slopes = power_of_two(heads)
    else:
        closest = 2 ** math.floor(math.log2(heads))
        slopes = power_of_two(closest)
        slopes += power_of_two(2 * closest)[0::2][: heads - closest]
    return np.asarray(slopes, dtype=np.float32)


def alibi_bias(
    shapes: "LogicalShapes", slopes: np.ndarray, *, top_left: bool
) -> np.ndarray:
    """ALiBi as :func:`rocke.numeric.sdpa_reference`'s additive ``bias``
    ``[B, Hq, max_q, max_kv]``: ``slope[h] * (key - ctx)`` with the sequence's
    ``ctx = kv_len - q_len`` under a bottom-right mask and ``0`` otherwise, as
    the RDNA kernels add it (positions are sequence-local; the term does not
    depend on the query row)."""
    keys = np.arange(shapes.max_kv, dtype=np.float64)
    bias = np.zeros(
        (shapes.batch, shapes.heads_q, shapes.max_q, shapes.max_kv), np.float64
    )
    for b in range(shapes.batch):
        ctx = 0 if top_left else shapes.lens_kv[b] - shapes.lens_q[b]
        bias[b] = (
            np.asarray(slopes, np.float64)[:, None, None] * (keys - ctx)[None, None, :]
        )
    return bias


def _slopes(shapes: "LogicalShapes", given: Mapping[str, Any]) -> np.ndarray:
    """The ALiBi slopes ``[Hq]`` fp32: the caller's ``alibi_slopes``, else the
    standard schedule (:func:`alibi_slopes`). Not random: the term grows with
    the key position, so random slopes would swamp the scores."""
    if given.get("alibi_slopes") is None:
        return alibi_slopes(shapes.heads_q)
    values = np.asarray(given["alibi_slopes"], dtype=np.float32)
    if values.shape != (shapes.heads_q,):
        raise ValueError(
            f"tensors['alibi_slopes']: shape {values.shape}, want ({shapes.heads_q},)"
        )
    if not np.isfinite(values).all():
        raise ValueError("tensors['alibi_slopes']: must be finite")
    return values


# Which bias axes (batch, head) each ``bias.broadcast`` keeps at full extent.
_BIAS_AXES = {
    "full": (True, True),
    "per_batch": (True, False),
    "per_head": (False, True),
    "shared": (False, False),
}


def _doc_bias_dtype(spec: AttentionSpec | RequestDoc) -> str | None:
    """The additive bias's element type (``None``: no bias). A Form B forward
    names it in ``attn_bias_dtype`` (``f32`` or ``q``, the Q dtype)."""
    if isinstance(spec, RequestDoc):
        req = spec.fwd.request if spec.fwd is not None else None
        if req is None or not req.use_attn_bias:
            return None
        return "fp32" if str(req.attn_bias_dtype) == "f32" else _doc_dtype(spec)
    if spec.bias is None:
        return None
    return "fp32" if spec.bias.dtype == "fp32" else spec.dtype


def bias_shape(
    spec: AttentionSpec | RequestDoc, shapes: "LogicalShapes"
) -> tuple[int, ...]:
    """The ``[B|1, Hq|1, Sq, Skv]`` additive bias of ``spec`` (``bias.broadcast``;
    a Form B request, which names no broadcast, takes the full shape)."""
    broadcast = "full" if isinstance(spec, RequestDoc) else spec.bias.broadcast  # type: ignore[union-attr]
    full_b, full_h = _BIAS_AXES[broadcast]
    return (
        shapes.batch if full_b else 1,
        shapes.heads_q if full_h else 1,
        shapes.max_q,
        shapes.max_kv,
    )


def _attn_bias(
    spec: AttentionSpec | RequestDoc,
    shapes: "LogicalShapes",
    given: Mapping[str, Any],
    seed: int,
) -> np.ndarray | None:
    """The additive bias fp32 values (``None`` without a ``bias``): the
    caller's ``attn_bias``, else ``N(0, 1)`` with every key at or past
    ``inputs.bias_key_lengths[b]`` set to ``-inf`` (a padding bias), rounded to
    the bias dtype."""
    dtype = _doc_bias_dtype(spec)
    if dtype is None:
        return None
    if shapes.varlen:
        raise NotRunnable(
            "bias: a ragged batch's bias has no defined row / column origin per "
            "sequence; explain() covers it"
        )
    shape = bias_shape(spec, shapes)
    if given.get("attn_bias") is not None:
        values = np.asarray(given["attn_bias"], dtype=np.float32)
        if values.shape != shape:
            raise ValueError(
                f"tensors['attn_bias']: shape {values.shape}, want {shape}"
            )
    else:
        rng = np.random.default_rng([seed, 0xB1A5])
        values = rng.standard_normal(shape).astype(np.float32)
        lengths = (
            spec.inputs.bias_key_lengths
            if isinstance(spec, AttentionSpec) and spec.inputs is not None
            else None
        )
        if lengths is not None:
            if shape[0] == 1 and len(set(lengths)) > 1:
                raise NotRunnable(
                    "inputs.bias_key_lengths: a bias broadcast over the batch "
                    "has one key mask, not one per batch entry"
                )
            for b, n in enumerate(lengths[: shape[0]]):
                values[b, :, :, n:] = -np.inf
    if dtype != "fp32":
        values = round_to(values, dtype)
    return values


def _doc_sinks(spec: AttentionSpec | RequestDoc) -> bool:
    if isinstance(spec, RequestDoc):
        if spec.fwd is not None:
            return bool(spec.fwd.request.use_sinks)
        assert spec.bwd is not None
        return bool(getattr(spec.bwd.request.problem, "sinks", False))
    return spec.sinks


def _doc_softcap(spec: AttentionSpec | RequestDoc) -> float | None:
    if isinstance(spec, RequestDoc):
        return None
    return spec.softcap


def _doc_fp8(spec: AttentionSpec | RequestDoc) -> bool:
    if isinstance(spec, RequestDoc):
        if spec.fwd is not None:
            return bool(spec.fwd.request.use_fp8)
        assert spec.bwd is not None
        return bool(spec.bwd.request.problem.fp8)
    return spec.fp8 is not None


def _doc_paged(spec: AttentionSpec | RequestDoc) -> bool:
    if isinstance(spec, RequestDoc):
        if spec.fwd is not None:
            rt = spec.fwd.runtime
            return spec.fwd.request.layout == "paged" or (
                rt is not None and rt.layout in ("paged", "paged_varlen")
            )
        assert spec.bwd is not None
        return bool(spec.bwd.request.paged)
    return spec.kv_cache is not None


def default_tolerance(spec: AttentionSpec | RequestDoc) -> tuple[float, float]:
    """``(atol, rtol)`` of the bound ``check`` applies to O and the gradients of
    ``spec``, both directions (the direction enters through :func:`tolerance_bound`'s
    KV growth); FP8 K / V takes its ``dtype``'s values."""
    dtype = _doc_dtype(spec)
    if dtype not in _TOLERANCE:
        raise NotRunnable(f"dtype: run() supports {sorted(_TOLERANCE)}, not {dtype!r}")
    return _TOLERANCE[dtype]


def tolerance_bound(
    want: np.ndarray, tol: tuple[float, float], max_kv: int, direction: str = "fwd"
) -> float:
    """The largest ``|got - want|`` ``check`` accepts for O or a gradient with
    reference ``want``: ``atol + r * max|want|`` over its finite cells, ``r =
    rtol`` forward and ``min(rtol * g, 1/2)`` backward (``g`` the KV growth)."""
    want = np.asarray(want, np.float64)
    finite = want[np.isfinite(want)]
    scale = float(np.abs(finite).max()) if finite.size else 0.0
    atol, rtol = tol
    return atol + _relative(rtol, max_kv, direction) * scale


def kv_growth(max_kv: int) -> float:
    """The hipDNN backward tests' tolerance growth ``max(1, sqrt(max_kv / 1024))``
    (``tests/sdpa/bwd_cases.py`` ``kv_growth``)."""
    return max(1.0, math.sqrt(max_kv / 1024.0))


def _relative(rtol: float, max_kv: int, direction: str) -> float:
    """``r`` of the bound: ``rtol`` forward, ``min(rtol * g, 1/2)`` backward."""
    if direction == "bwd":
        return min(rtol * kv_growth(max_kv), _MAX_RELATIVE)
    return rtol


def lse_bounds(want: np.ndarray) -> np.ndarray:
    """Each LSE cell's bound, ``atol + rtol * |want|`` (``TOLERANCE_LSE``);
    ``inf`` where ``want`` is not finite (that cell must match exactly, see
    :func:`max_abs_error`)."""
    atol, rtol = _LSE_TOLERANCE
    want = np.asarray(want, np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(want), atol + rtol * np.abs(want), np.inf)


# --------------------------------------------------------------------------
# Storage types
# --------------------------------------------------------------------------


_INT_TYPES = {"i32": np.int32, "i64": np.int64, "u8": np.uint8}


def _encode(values: np.ndarray, dtype: str) -> np.ndarray:
    """``values`` as ``dtype``'s host storage (raw bits for bf16 / fp8).

    An index buffer must already hold ``dtype``'s width: an int64 array
    uploaded as i32 would be read as ``[v, 0, v, 0, ...]``."""
    if dtype in _INT_TYPES:
        want = np.dtype(_INT_TYPES[dtype])
        if np.asarray(values).dtype != want:
            raise ValueError(
                f"{dtype} buffer: holds {np.asarray(values).dtype} values, want {want}"
            )
        return np.ascontiguousarray(values)
    from rocke.numeric.storage import encode

    return encode(values, dtype)


def _decode(stored: np.ndarray, dtype: str) -> np.ndarray:
    """The float32 values of ``dtype``'s host storage."""
    from rocke.numeric.storage import decode

    return decode(stored, dtype)


def _kv_dtype(spec: AttentionSpec | RequestDoc, request) -> str:
    """K / V storage type: the spec dtype, or for ``fp8.kv`` the FP8 encoding
    the tailored request names (e4m3 FNUZ on gfx942, OCP e4m3 elsewhere), which
    a :class:`~rocke.runtime.DeviceArray` holds as raw bytes."""
    dtype = _doc_dtype(spec)
    if not _doc_fp8(spec):
        return dtype
    return "fp8e4m3fnuz" if request.fp8_fnuz else "fp8e4m3"


# --------------------------------------------------------------------------
# Logical shapes
# --------------------------------------------------------------------------

_Q_SIDE = frozenset({"q", "dq", "out", "do", "lse"})


def _cumsum(xs) -> tuple[int, ...]:
    out = [0]
    for x in xs:
        out.append(out[-1] + int(x))
    return tuple(out)


@dataclass(frozen=True)
class LogicalShapes:
    """The shapes of a spec's logical arrays (see the module table)."""

    batch: int
    heads_q: int
    heads_kv: int
    d_qk: int
    d_v: int
    lens_q: tuple[int, ...]
    lens_kv: tuple[int, ...]
    varlen: bool
    layout: str  # "bshd" or "bhsd"
    heads_v: int | None = None  # V / dV heads when they differ from K's
    # A spec's explicit element strides per operand (q / k / v / o, in
    # (b, h, s, d) order); the logical arrays are then bhsd.
    strides: Mapping[str, tuple[int, ...]] | None = None
    # ``packed_qkv``: the kernels read Q / K / V (and write dQ / dK / dV) as
    # views of one [B, S, 3, H, D] buffer; the logical arrays stay bshd.
    packed_qkv: bool = False

    @property
    def max_q(self) -> int:
        return max(self.lens_q)

    @property
    def max_kv(self) -> int:
        return max(self.lens_kv)

    @property
    def cu_q(self) -> tuple[int, ...]:
        return _cumsum(self.lens_q)

    @property
    def cu_kv(self) -> tuple[int, ...]:
        return _cumsum(self.lens_kv)

    def side(self, name: str) -> tuple[int, int, int]:
        """``(max seq, heads, dim)`` of array ``name``."""
        q_side = (self.max_q, self.heads_q)
        kv_side = (self.max_kv, self.heads_kv)
        v_side = (self.max_kv, self.heads_kv if self.heads_v is None else self.heads_v)
        return {
            "q": (*q_side, self.d_qk),
            "dq": (*q_side, self.d_qk),
            "out": (*q_side, self.d_v),
            "do": (*q_side, self.d_v),
            "k": (*kv_side, self.d_qk),
            "dk": (*kv_side, self.d_qk),
            "v": (*v_side, self.d_v),
            "dv": (*v_side, self.d_v),
        }[name]

    def shape(self, name: str) -> tuple[int, ...]:
        """The logical shape of array ``name``."""
        if name == "sinks":
            return (self.heads_q,)
        if name == "lse":
            if self.varlen:
                return (sum(self.lens_q), self.heads_q)
            return (self.batch, self.heads_q, self.max_q)
        seq, heads, dim = self.side(name)
        if self.varlen:
            return (sum(self.lens_q if name in _Q_SIDE else self.lens_kv), heads, dim)
        if self.layout == "bhsd":
            return (self.batch, heads, seq, dim)
        return (self.batch, seq, heads, dim)

    def rows(self, array: np.ndarray, name: str, b: int) -> np.ndarray:
        """Batch ``b``'s live rows of ``array`` as a ``[n, H, D]`` view."""
        n = (self.lens_q if name in _Q_SIDE else self.lens_kv)[b]
        if self.varlen:
            start = (self.cu_q if name in _Q_SIDE else self.cu_kv)[b]
            return array[start : start + n]
        if self.layout == "bhsd":
            return array[b, :, :n].swapaxes(0, 1)
        return array[b, :n]

    def tokens(self, array: np.ndarray, name: str) -> np.ndarray:
        """``array`` as packed ``[T, H, D]`` token rows (a copy)."""
        if self.varlen:
            return np.array(array)
        return np.concatenate([self.rows(array, name, b) for b in range(self.batch)])

    def from_tokens(self, tokens: np.ndarray, name: str) -> np.ndarray:
        """Packed ``[T, H, D]`` rows as a new logical array (zero padding)."""
        if self.varlen:
            return np.array(tokens)
        out = np.zeros(self.shape(name), dtype=tokens.dtype)
        cu = self.cu_q if name in _Q_SIDE else self.cu_kv
        for b in range(self.batch):
            self.rows(out, name, b)[...] = tokens[cu[b] : cu[b + 1]]
        return out

    def lse_tokens(self, lse: np.ndarray) -> np.ndarray:
        """Logical LSE as ``[Tq, Hq]`` rows."""
        if self.varlen:
            return np.array(lse)
        return np.concatenate(
            [lse[b, :, : self.lens_q[b]].T for b in range(self.batch)]
        )

    def lse_from_tokens(self, tokens: np.ndarray) -> np.ndarray:
        """``[Tq, Hq]`` rows as a logical LSE (``-inf`` padding)."""
        if self.varlen:
            return np.array(tokens)
        out = np.full(self.shape("lse"), -np.inf, dtype=tokens.dtype)
        cu = self.cu_q
        for b in range(self.batch):
            out[b, :, : self.lens_q[b]] = tokens[cu[b] : cu[b + 1]].T
        return out


def _explicit_strides(spec: AttentionSpec) -> dict[str, tuple[int, ...]] | None:
    """The spec's explicit strides by operand (``None`` for a named layout);
    :class:`NotRunnable` for strides that alias elements or are not unit-stride
    in D, which no kernel takes and distinct inputs cannot fill."""
    from kernels.common._strided_view_overlap import sorted_strides_prove_disjoint

    layout = spec.layout
    if isinstance(layout, str):
        return None
    out = {}
    for name, seq, heads, dim in (
        ("q", spec.max_seq_q, spec.heads.q, spec.head_dim.qk),
        ("k", spec.max_seq_kv, spec.heads.kv, spec.head_dim.qk),
        ("v", spec.max_seq_kv, spec.heads.kv, spec.head_dim.v),
        ("o", spec.max_seq_q, spec.heads.q, spec.head_dim.v),
    ):
        strides = tuple(int(x) for x in getattr(layout, name))
        dims = (spec.batch, heads, seq, dim)
        if strides[3] != 1 or not sorted_strides_prove_disjoint(dims, strides):
            raise NotRunnable(
                f"layout: {name} strides {strides} for (b, h, s, d) {dims} are not "
                "unit-stride in d or alias elements"
            )
        out[name] = strides
    return out


def logical_shapes(spec: AttentionSpec) -> LogicalShapes:
    """The logical array shapes of ``spec``; :class:`NotRunnable` for a
    layout ``run`` cannot take yet. Explicit strides give bhsd logical arrays
    that the kernel buffers lay out with those strides."""
    layout = spec.layout
    strides = _explicit_strides(spec)
    packed_qkv = layout == "packed_qkv"
    if strides is not None:
        layout = "bhsd"
    elif packed_qkv:
        layout = "bshd"
    elif layout not in ("bshd", "bhsd"):
        raise NotRunnable(f"layout: run() takes bshd / bhsd or strides, not {layout}")
    if spec.varlen is not None:
        lens_q = tuple(spec.varlen.seq_lens_q)
        lens_kv = tuple(spec.varlen.seq_lens_kv or lens_q)
    else:
        lens_q = (spec.seq_len.q,) * spec.batch  # type: ignore[union-attr,operator]
        lens_kv = (spec.seq_len.kv,) * spec.batch  # type: ignore[union-attr,operator]
    return LogicalShapes(
        batch=spec.batch_size,
        heads_q=spec.heads.q,
        heads_kv=int(spec.heads.kv),  # type: ignore[arg-type]
        d_qk=spec.head_dim.qk,
        d_v=int(spec.head_dim.v),  # type: ignore[arg-type]
        lens_q=lens_q,
        lens_kv=lens_kv,
        varlen=spec.varlen is not None,
        layout=layout,
        strides=strides,
        packed_qkv=packed_qkv,
    )


def _bwd_dense_layout(problem) -> str:
    """Infer ``bshd`` or ``bhsd`` from an ``AttnBwdRequest``'s strides."""
    if problem.strides is None:
        return "bhsd"
    bhsd_q = (
        problem.h_q * problem.s_q * problem.d_qk,
        problem.s_q * problem.d_qk,
        problem.d_qk,
        1,
    )
    bshd_q = (
        problem.s_q * problem.h_q * problem.d_qk,
        problem.d_qk,
        problem.h_q * problem.d_qk,
        1,
    )
    q_st = problem.strides.get("q")
    if q_st is None or q_st == bhsd_q:
        layout = "bhsd"
    elif q_st == bshd_q:
        layout = "bshd"
    else:
        raise NotRunnable(
            f"strides: run() takes standard bshd or bhsd strides, got q={q_st}"
        )
    for name in ("q", "k", "v", "o", "do", "dq", "dk", "dv"):
        if name not in problem.strides:
            continue
        h = problem.tensor_heads(name)
        s = problem.tensor_seq(name)
        d = problem.d_qk if name in ("q", "k", "dq", "dk") else problem.d_v
        want = (
            (h * s * d, s * d, d, 1) if layout == "bhsd" else (s * h * d, d, h * d, 1)
        )
        if problem.strides[name] != want:
            raise NotRunnable(
                f"strides: run() takes standard {layout} strides, got {name}={problem.strides[name]}"
            )
    return layout


def request_shapes(doc: RequestDoc) -> LogicalShapes:
    """The logical array shapes of a Form B :class:`RequestDoc`."""
    if doc.fwd is not None:
        req = doc.fwd.request
        rt = doc.fwd.runtime
        layout_kind = (
            rt.layout if (rt is not None and rt.layout is not None) else req.layout
        )
        if layout_kind == "ragged":
            assert rt is not None and rt.seq_lens_q and rt.seq_lens_kv
            return LogicalShapes(
                batch=req.batch,
                heads_q=req.nhead_q,
                heads_kv=req.nhead_k,
                d_qk=req.hdim_q,
                d_v=req.hdim_v,
                lens_q=rt.seq_lens_q,
                lens_kv=rt.seq_lens_kv,
                varlen=True,
                layout="bshd",
            )
        if layout_kind in ("paged", "paged_varlen"):
            assert rt is not None and rt.seq_lens_q and rt.seq_lens_kv
            uniform = all(x == req.seqlen_q for x in rt.seq_lens_q) and all(
                x == req.seqlen_k for x in rt.seq_lens_kv
            )
            return LogicalShapes(
                batch=req.batch,
                heads_q=req.nhead_q,
                heads_kv=req.nhead_k,
                d_qk=req.hdim_q,
                d_v=req.hdim_v,
                lens_q=rt.seq_lens_q,
                lens_kv=rt.seq_lens_kv,
                varlen=(layout_kind == "paged_varlen") or not uniform,
                layout="bshd",
            )
        if req.tensor_layout in ("bshd", "bhsd"):
            tensor_layout = req.tensor_layout
        elif layout_kind in ("bshd", "bhsd"):
            tensor_layout = layout_kind
        elif doc.bwd is not None and not doc.bwd.request.paged:
            tensor_layout = _bwd_dense_layout(doc.bwd.request.problem)
        else:
            tensor_layout = "bshd"
        return LogicalShapes(
            batch=req.batch,
            heads_q=req.nhead_q,
            heads_kv=req.nhead_k,
            d_qk=req.hdim_q,
            d_v=req.hdim_v,
            lens_q=(req.seqlen_q,) * req.batch,
            lens_kv=(req.seqlen_k,) * req.batch,
            varlen=False,
            layout=tensor_layout,
        )

    assert doc.bwd is not None
    if doc.bwd.request.paged:
        return _paged_bwd_shapes(doc.bwd.request.problem, doc.bwd.runtime)
    p = doc.bwd.request.problem
    heads_v = None if p.h_v == p.h_k else p.h_v
    if p.layout == "thd":
        rt = doc.bwd.runtime
        assert rt is not None and rt.seq_lens_q and rt.seq_lens_kv
        return LogicalShapes(
            batch=p.b,
            heads_q=p.h_q,
            heads_kv=p.h_k,
            d_qk=p.d_qk,
            d_v=p.d_v,
            lens_q=rt.seq_lens_q,
            lens_kv=rt.seq_lens_kv,
            varlen=True,
            layout="bshd",
            heads_v=heads_v,
        )
    layout = _bwd_dense_layout(p)
    return LogicalShapes(
        batch=p.b,
        heads_q=p.h_q,
        heads_kv=p.h_k,
        d_qk=p.d_qk,
        d_v=p.d_v,
        lens_q=(p.s_q,) * p.b,
        lens_kv=(p.s_kv,) * p.b,
        varlen=False,
        layout=layout,
        heads_v=heads_v,
    )


def _paged_bwd_shapes(p, rt) -> LogicalShapes:
    """The logical shapes of a Form B paged backward (``AttnBwdUnifiedRequest``):
    the runtime's per-sequence lengths, else equal ones (``total_q`` split
    evenly, every KV length ``max_seqlen_kv``)."""
    if rt is not None and rt.seq_lens_q and rt.seq_lens_kv:
        lens_q, lens_kv = tuple(rt.seq_lens_q), tuple(rt.seq_lens_kv)
    else:
        if p.total_q != p.num_seqs * p.max_seqlen_q:
            raise NotRunnable(
                "runtime.seq_lens_q: a paged backward with total_q "
                f"{p.total_q} != num_seqs * max_seqlen_q needs the per-sequence "
                "lengths"
            )
        lens_q = (p.max_seqlen_q,) * p.num_seqs
        lens_kv = (p.max_seqlen_kv,) * p.num_seqs
    uniform = len(set(lens_q)) == 1 and len(set(lens_kv)) == 1
    return LogicalShapes(
        batch=p.num_seqs,
        heads_q=p.h_q,
        heads_kv=p.h_kv,
        d_qk=p.d_qk,
        d_v=p.d_v,
        lens_q=lens_q,
        lens_kv=lens_kv,
        varlen=not uniform,
        layout="bshd",
    )


def _not_runnable(
    spec: AttentionSpec | RequestDoc, directions: Iterable[str] | None = None
) -> None:
    """:class:`NotRunnable` for a selected direction's unsupported features."""
    wanted = set(spec.directions if directions is None else directions)
    if isinstance(spec, RequestDoc):
        dtype = _doc_dtype(spec)
        if dtype not in _TOLERANCE:
            raise NotRunnable(
                f"dtype: run() supports {sorted(_TOLERANCE)}, not {dtype!r}"
            )
        if "fwd" in wanted and spec.fwd is not None:
            fq = spec.fwd.request
            for field_name, why in (
                (
                    "use_qq_bias",
                    "the attention spec has no QQ bias to generate it from",
                ),
                ("use_softcap", "the request does not carry the cap value"),
                ("dense_q", "run() builds the paged RDNA tensors without dense Q"),
                ("seqused_q", "run() builds the paged RDNA tensors without seqused_q"),
            ):
                if getattr(fq, field_name):
                    raise NotRunnable(f"{field_name}: {why}; explain() covers it")

            if fq.kv_layout == "strided":
                raise NotRunnable(
                    "kv_layout: run() does not launch strided KV decode yet; explain() covers it"
                )
        if "bwd" in wanted and spec.bwd is not None:
            bp = spec.bwd.request.problem
            for field_name, on in (
                ("alibi", bp.alibi),
                ("has_bias", bp.has_bias),
                ("want_dbias", bp.want_dbias),
                ("dropout", bp.dropout > 0.0),
                ("fp8", bp.fp8),
                ("padding", bool(getattr(bp, "padding", False))),
                ("other_features", bool(bp.other_features)),
            ):
                if on:
                    raise NotRunnable(
                        f"{field_name}: run() does not support {field_name} in backward yet; "
                        "explain() covers it"
                    )
        return
    if spec.alibi and "bwd" in wanted:
        raise NotRunnable(
            "alibi: run() does not check an ALiBi backward yet (the reference "
            "backward takes no bias); explain() covers it"
        )
    if spec.bias is not None and "bwd" in wanted:
        raise NotRunnable(
            "bias: no backward kernel takes a bias (the backward planners decline "
            "BIAS_IN_BACKWARD); explain() covers it"
        )
    if spec.bias is not None and spec.varlen is not None:
        raise NotRunnable(
            "bias: a ragged batch's bias has no defined row / column origin per "
            "sequence; explain() covers it"
        )


def _input_std(spec: AttentionSpec | RequestDoc) -> dict[str, float]:
    """The standard deviation of each random input: :data:`_INPUT_STD`, with the
    spec's ``inputs.std`` over it."""
    given = spec.inputs.std if spec.inputs is not None else None
    return {**_INPUT_STD, **dict(given or {})}


def _inputs(
    shapes: LogicalShapes,
    given: Mapping[str, Any],
    dtypes: Mapping[str, str],
    *,
    seed: int,
    std: Mapping[str, float] = _INPUT_STD,
) -> dict[str, np.ndarray]:
    """Logical inputs (``dtypes`` maps name -> storage type), rounded to their
    storage type: the caller's, else random from ``seed`` with standard
    deviation ``std[name]``."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, dtype in dtypes.items():
        shape = shapes.shape(name)
        if given.get(name) is not None:
            values = np.asarray(given[name], dtype=np.float32)
            if values.shape != shape:
                raise ValueError(
                    f"tensors[{name!r}]: shape {values.shape}, want {shape}"
                )
        else:
            values = rng.standard_normal(shape, dtype=np.float32) * std[name]
        out[name] = round_to(values, dtype)
    return out


# The seed of the block table's shuffle: fixed, so K and V share one table.
_TABLE_SEED = 0
# The value of the pages no table slot names: exact and finite in every K / V
# storage type (OCP e4m3 tops out at 448 and e4m3 FNUZ at 240, and neither has
# a NaN encoding the rounding accepts), and far outside the inputs (std 0.5),
# so a kernel that reads such a page gives an output ``check`` fails.
SPARE_PAGE_VALUE = 224.0


def block_table(shapes: LogicalShapes, page: int) -> tuple[np.ndarray, int, int]:
    """``(table [B, P + 1] int32, zero_page, num_pages)`` for :func:`paged_cache`.

    ``P = ceil(max_kv / page)``. Sequence ``b`` owns ``ceil(kv_len_b / page)``
    pages, at physical ids a seeded shuffle of the pool picks (not the
    identity). Every other slot of its row, including the spare last column,
    names ``zero_page``, an all-zero page: a valid id, so a kernel that reads a
    tile past the sequence's last page reads finite zeros. The pool also holds
    ``B`` pages no slot names, filled with :data:`SPARE_PAGE_VALUE`, so a
    kernel that ignores the table and reads the cache as contiguous
    ``[B, P * page]`` rows reads them. The spare column makes the table's row
    stride ``P + 1``, not ``P``, so a kernel that steps table rows by ``P``
    reads another sequence's pages.
    """
    owned = [-(-n // page) for n in shapes.lens_kv]
    width = max(1, -(-shapes.max_kv // page)) + 1
    num_pages = sum(owned) + 1 + shapes.batch
    ids = np.random.default_rng(_TABLE_SEED).permutation(num_pages)
    zero_page = int(ids[sum(owned)])
    table = np.full((shapes.batch, width), zero_page, dtype=np.int32)
    start = 0
    for b, n in enumerate(owned):
        table[b, :n] = ids[start : start + n]
        start += n
    return table, zero_page, num_pages


def paged_cache(
    shapes: LogicalShapes, kv: np.ndarray, name: str, page: int
) -> tuple[np.ndarray, np.ndarray]:
    """Logical K or V in a paged cache: ``(cache [N, page, H, D], table
    [B, P + 1] int32)`` through :func:`block_table`'s shuffled table.

    Zero past each sequence's length inside its last page, and in the zero
    page: some kernels read a KV tile's trailing rows (masked), so they must be
    finite. Pages no slot names hold :data:`SPARE_PAGE_VALUE`.
    """
    table, zero_page, num_pages = block_table(shapes, page)
    return _pack_paged_cache(shapes, kv, name, page, table, zero_page, num_pages), table


def _pack_paged_cache(shapes, kv, name, page, table, zero_page, num_pages):
    """Pack live rows into an already chosen pool and block table."""
    _seq, heads, dim = shapes.side(name)
    cache = np.full((num_pages, page, heads, dim), SPARE_PAGE_VALUE, dtype=kv.dtype)
    if zero_page is not None:
        cache[zero_page] = 0
    for b in range(shapes.batch):
        n = shapes.lens_kv[b]
        rows = shapes.rows(kv, name, b)
        for p in range(-(-n // page)):
            cache[table[b, p]] = 0
            chunk = rows[p * page : (p + 1) * page]
            cache[table[b, p], : len(chunk)] = chunk
    return cache


# --------------------------------------------------------------------------
# Kernel buffers
# --------------------------------------------------------------------------


def _dense_strides(shape) -> tuple[int, ...]:
    out, acc = [], 1
    for extent in reversed(shape):
        out.append(acc)
        acc *= int(extent)
    return tuple(reversed(out))


@dataclass(frozen=True)
class Buffer:
    """One kernel argument, built on the host.

    ``host`` holds the buffer's values (float32 for float types, integers for
    index types) in its own dense layout; ``dtype`` is the rocKE element type
    the kernel reads. ``shape`` / ``strides`` describe the view the kernel is
    given when it is not the dense buffer itself (a ``[B, H, S, D]`` view of a
    bshd buffer, an LSE in the request's own strides).
    """

    host: np.ndarray
    dtype: str
    shape: tuple[int, ...] | None = None
    strides: tuple[int, ...] | None = None
    # The view starts ``offset`` elements into the buffer. With ``base``, the
    # buffer is another entry's (``upload_buffers`` views that entry's device
    # array), so several kernel arguments share one allocation.
    offset: int = 0
    base: str | None = None

    @property
    def view_shape(self) -> tuple[int, ...]:
        return tuple(self.host.shape) if self.shape is None else self.shape

    @property
    def view_strides(self) -> tuple[int, ...]:
        if self.strides is None:
            return _dense_strides(self.host.shape)
        return self.strides

    def info(self, *, data_ptr: int = 0, device=None):
        """The :class:`rocke.runtime.device_array.ArrayInfo` of the view (a
        host stand-in: pointer 0, no device, unless given)."""
        from rocke.numeric.storage import host_dtype
        from rocke.runtime.device_array import ArrayInfo

        size = int(host_dtype(self.dtype).itemsize)
        return ArrayInfo(
            shape=self.view_shape,
            strides=self.view_strides,
            dtype=self.dtype,
            element_size=size,
            data_ptr=data_ptr + self.offset * size,
            device=device,
            backed_elements=int(self.host.size) - self.offset,
        )

    def upload(self):
        """A :class:`~rocke.runtime.DeviceArray` holding the encoded values,
        viewed as ``shape`` / ``strides``."""
        from rocke.runtime.device_array import DeviceArray

        array = DeviceArray(_encode(self.host, self.dtype), self.dtype)
        if self.shape is None and not self.offset:
            return array
        return array.view(self.view_shape, self.view_strides, offset=self.offset)


def upload_buffers(bufs: Mapping[str, Buffer]) -> dict[str, Any]:
    """Each buffer on the device; one with a ``base`` is a view of that
    entry's device array (the same memory)."""
    arrays = {n: b.upload() for n, b in bufs.items() if b.base is None}
    for n, b in bufs.items():
        if b.base is not None:
            arrays[n] = arrays[b.base].view(
                b.view_shape, b.view_strides, offset=b.offset
            )
    return arrays


def _float_buffer(values: np.ndarray, dtype: str, **kw) -> Buffer:
    return Buffer(np.ascontiguousarray(values, dtype=np.float32), dtype, **kw)


def strided_buffer(values: np.ndarray, dtype: str, strides) -> Buffer:
    """``values`` laid out with element ``strides`` in a buffer just large
    enough for the view (gaps zero), viewed as ``values.shape`` / ``strides``."""
    values = np.asarray(values, dtype=np.float32)
    strides = tuple(int(x) for x in strides)
    extent = 1 + sum((n - 1) * st for n, st in zip(values.shape, strides))
    flat = np.zeros(extent if values.size else 1, dtype=np.float32)
    if values.size:
        np.lib.stride_tricks.as_strided(
            flat, shape=values.shape, strides=tuple(st * 4 for st in strides)
        )[...] = values
    return Buffer(flat, dtype, shape=tuple(values.shape), strides=strides)


def _zeros(shape, dtype: str) -> Buffer:
    return Buffer(np.zeros(tuple(shape), dtype=np.float32), dtype)


def _ints(values, dtype: str = "i32", name: str = "index buffer") -> Buffer:
    """An index buffer; ``ValueError`` when a value does not fit ``dtype``
    (instead of wrapping into a negative or short offset)."""
    np_dtype = np.int64 if dtype == "i64" else np.int32
    wide = np.asarray(values, dtype=np.int64)
    limits = np.iinfo(np_dtype)
    if wide.size and (wide.min() < limits.min or wide.max() > limits.max):
        raise ValueError(
            f"{name}: values in [{int(wide.min())}, {int(wide.max())}] do not fit "
            f"{dtype}"
        )
    return Buffer(wide.astype(np_dtype), dtype)


_RDNA_ALGORITHMS = frozenset({"wmma_fmha_fwd_v2", "wmma_fmha_decode"})


def _rdna_abi(result) -> str:
    """``"rdna_<layout>"`` for an RDNA WMMA selection (prefill or decode): the
    resolved kernel spec's ``layout`` (dense / ragged / paged) is the tensor
    form its binding validates (``bind_rdna_prefill_torch``)."""
    candidate, spec = result.candidate, result.spec
    layout = str(getattr(spec, "layout", "") or "")
    if candidate.algorithm not in _RDNA_ALGORITHMS or layout not in (
        "dense",
        "ragged",
        "paged",
    ):
        raise NotRunnable(
            f"run(): no tensor builder for RDNA candidate {candidate.name!r} "
            f"(layout {layout!r}) yet; explain() reports it"
        )
    for flag in ("dense_q", "seqused_q"):
        if getattr(spec, flag, False):
            raise NotRunnable(
                f"run(): the RDNA {flag} tensor form of {candidate.name!r} is not "
                "built yet; explain() reports it"
            )
    return f"rdna_{layout}"


def _fwd_abi(result, arch: str) -> str:
    """Which buffer builder the dispatched forward candidate takes on ``arch``:
    ``unified_route`` / ``unified_tuned`` / ``dense`` on the band arches,
    ``rdna_dense`` / ``rdna_ragged`` / ``rdna_paged`` on RDNA."""
    from dispatch.attention import UNIFIED_ALGORITHMS

    candidate = result.candidate
    if is_rdna(arch):
        return _rdna_abi(result)
    if candidate.algorithm in UNIFIED_ALGORITHMS:
        return "unified_route"
    path = str(getattr(result.spec, "path", "") or "")
    if path in ("2d", "3d") and hasattr(result.spec, "kernel_spec"):
        return "unified_tuned"
    if path == "dense":
        return "dense"
    raise NotRunnable(
        f"run(): no tensor builder for candidate {candidate.name!r} yet; "
        "explain() reports it"
    )


def fwd_buffers(
    abi: str,
    spec: AttentionSpec | RequestDoc,
    shapes: LogicalShapes,
    request,
    logical: Mapping[str, np.ndarray],
) -> dict[str, Buffer]:
    """The forward kernel's arguments for ``abi`` (see :func:`_fwd_abi`), on the
    host; :class:`NotRunnable` for a spec feature ``run`` has no input for."""
    _not_runnable(spec, ("fwd",))
    q_type, kv_type = _doc_dtype(spec), _kv_dtype(spec, request)
    lse = bool(request.emit_lse)
    bufs: dict[str, Buffer] = {}
    token_major = _token_major(abi, shapes)
    _check_dense_tensors(abi, spec, shapes)
    if token_major:
        q = shapes.tokens(logical["q"], "q")
        bufs["q"] = _float_buffer(q, q_type)
        bufs["out"] = _zeros((q.shape[0], shapes.heads_q, shapes.d_v), q_type)
        bufs["cu_seqlens_q"] = _ints(shapes.cu_q, name="cu_seqlens_q")
    elif shapes.strides is not None:  # rdna_dense: the spec's own strides
        bufs["q"] = strided_buffer(logical["q"], q_type, shapes.strides["q"])
        bufs["out"] = strided_buffer(
            np.zeros(shapes.shape("out"), np.float32), q_type, shapes.strides["o"]
        )
    else:
        bufs["q"] = _float_buffer(logical["q"], q_type)
        bufs["out"] = _zeros(shapes.shape("out"), q_type)
    if _is_unified(abi) or abi == "rdna_paged":
        if abi == "rdna_paged":  # the RDNA request names its page size
            page = int(request.kv_block_size)
        else:
            from dispatch.attention.common import attention_problem

            page = int(attention_problem(request).block_size)
        k_cache, table = paged_cache(shapes, logical["k"], "k", page)
        v_cache, _ = paged_cache(shapes, logical["v"], "v", page)
        bufs["k"] = _float_buffer(k_cache, kv_type)
        bufs["v"] = _float_buffer(v_cache, kv_type)
        bufs["block_table"] = _ints(table, name="block_table")
        bufs["seqused_k"] = _ints(shapes.lens_kv, name="seqused_k")
    elif token_major:  # dense varlen, RDNA ragged
        bufs["k"] = _float_buffer(shapes.tokens(logical["k"], "k"), kv_type)
        bufs["v"] = _float_buffer(shapes.tokens(logical["v"], "v"), kv_type)
        cu_kv = "cu_seqlens_k" if abi == "rdna_ragged" else "cu_seqlens_kv"
        bufs[cu_kv] = _ints(shapes.cu_kv, name=cu_kv)
    elif shapes.strides is not None:
        for name in ("k", "v"):
            bufs[name] = strided_buffer(logical[name], kv_type, shapes.strides[name])
    else:
        bufs["k"] = _float_buffer(logical["k"], kv_type)
        bufs["v"] = _float_buffer(logical["v"], kv_type)
    if lse:
        if token_major:
            bufs["lse"] = _zeros((sum(shapes.lens_q), shapes.heads_q, 1), "fp32")
        elif abi == "rdna_dense":  # the RDNA binding's live-head [B, Hq, Sq]
            bufs["lse"] = _zeros(shapes.shape("lse"), "fp32")
        else:  # dense: validate_dense_lse's [B, Hq, Sq, 1]
            bufs["lse"] = _zeros((*shapes.shape("lse"), 1), "fp32")
    if "sinks" in logical:
        bufs["sinks"] = _float_buffer(logical["sinks"], q_type)
    if "alibi_slopes" in logical:  # [Hq] fp32, the kernels' slope operand
        bufs["alibi_slopes"] = _float_buffer(logical["alibi_slopes"], "fp32")
    if "attn_bias" in logical:  # [B|1, Hq|1, Sq, Skv], fp32 or the Q dtype
        bias_type = _doc_bias_dtype(spec)
        assert bias_type is not None
        bufs["attn_bias"] = _float_buffer(logical["attn_bias"], bias_type)
    return bufs


def _check_dense_tensors(
    abi: str, spec: AttentionSpec | RequestDoc, shapes: LogicalShapes
):
    """:class:`NotRunnable` for forward tensors ``run`` does not build: a dense
    kernel on a paged cache, bhsd or explicit strides (the request's layout is
    ``auto`` on the band arches, so paging is read off the spec), and explicit
    strides on any forward but the RDNA dense kernel's (the unified and RDNA
    paged / ragged kernels read packed tokens or a paged cache)."""
    if abi == "dense" and (_doc_paged(spec) or shapes.layout != "bshd"):
        raise NotRunnable(
            "the dense kernels read bshd (or packed varlen) Q / K / V only, not "
            "a paged cache, bhsd or explicit strides"
        )
    if shapes.strides is not None and abi != "rdna_dense":
        raise NotRunnable(
            f"layout: the {abi} forward reads packed tokens or a paged cache, "
            "not explicit strides (run builds them for the RDNA dense forward "
            "and the backward); explain() covers it"
        )


def _dense_varlen(selected) -> bool:
    """Whether a dense selection's kernel spec takes packed varlen tensors."""
    kernel_spec = getattr(selected, "kernel_spec", selected)
    return bool(getattr(kernel_spec, "varlen", False))


def _is_unified(abi: str) -> bool:
    """Whether ``abi`` is a unified kernel's (the route or a pinned tuned one)."""
    return abi in ("unified_route", "unified_tuned")


def _token_major(abi: str, shapes: LogicalShapes) -> bool:
    """Whether the kernel reads Q / O as packed ``[total, H, D]`` tokens and
    writes LSE as ``[total_q, Hq, 1]``: the unified kernels always, dense
    kernels on varlen, the RDNA kernels on ragged and paged tensors."""
    return (
        _is_unified(abi)
        or abi in ("rdna_ragged", "rdna_paged")
        or (abi == "dense" and bool(shapes.varlen))
    )


def _fwd_outputs(abi, shapes, host: Mapping[str, np.ndarray]):
    """Kernel outputs (decoded host arrays) -> logical ``out`` and ``lse``."""
    token_major = _token_major(abi, shapes)
    out = shapes.from_tokens(host["out"], "out") if token_major else host["out"]
    lse = host.get("lse")
    if lse is not None:
        if abi != "rdna_dense":  # the others write a trailing unit dim
            lse = lse[..., 0]
        if token_major:
            lse = shapes.lse_from_tokens(lse)
    return out, lse


def _bwd_view(shapes: LogicalShapes, buffer_shape) -> tuple[tuple, tuple] | None:
    """``(shape, strides)`` of the ``[B, H, S, D]`` view of a bshd buffer
    (``None``: the buffer is already in the request's order)."""
    if shapes.varlen or shapes.layout == "bhsd":
        return None
    b, s, h, d = buffer_shape
    return (b, h, s, d), (s * h * d, d, h * d, 1)


def bwd_buffers(
    spec: AttentionSpec | RequestDoc,
    shapes: LogicalShapes,
    problem,
    logical: Mapping[str, np.ndarray],
) -> dict[str, Buffer]:
    """The general backward's arguments by role, on the host."""
    from kernels.common.attention_bwd_plan import lse_kernarg_strides

    _not_runnable(spec, ("bwd",))
    dtype = _doc_dtype(spec)
    bufs: dict[str, Buffer] = {}
    if shapes.packed_qkv:  # Q / K / V in one buffer, dQ / dK / dV in another
        qkv = np.stack([logical[n] for n in ("q", "k", "v")], axis=2)
        bufs["qkv"] = _float_buffer(qkv, dtype)
        bufs["dqkv"] = _zeros(qkv.shape, dtype)
        b, seq, _three, h, d = qkv.shape
        for i, (role, base) in enumerate(
            (("q", "qkv"), ("k", "qkv"), ("v", "qkv"),
             ("dq", "dqkv"), ("dk", "dqkv"), ("dv", "dqkv"))
        ):  # fmt: skip
            bufs[role] = Buffer(
                bufs[base].host,
                dtype,
                shape=(b, h, seq, d),
                strides=tuple(problem.strides[role]),
                offset=(i % 3) * h * d,
                base=base,
            )
    for role, name in (
        ("q", "q"), ("k", "k"), ("v", "v"), ("o", "out"), ("do", "do"),
        ("dq", "dq"), ("dk", "dk"), ("dv", "dv"),
    ):  # fmt: skip
        if role in bufs:
            continue
        values = logical.get(name)
        if values is None:
            values = np.zeros(shapes.shape(name), dtype=np.float32)
        if shapes.strides is not None:  # the request carries the spec's strides
            bufs[role] = strided_buffer(values, dtype, problem.strides[role])
            continue
        view = _bwd_view(shapes, values.shape)
        shape, strides = (None, None) if view is None else view
        bufs[role] = _float_buffer(values, dtype, shape=shape, strides=strides)
    lb, lh, lt = lse_kernarg_strides(problem)
    lse = np.asarray(logical["lse"], dtype=np.float32)
    shape, strides = (
        (lse.shape, (lt, lh)) if shapes.varlen else (lse.shape, (lb, lh, lt))
    )
    bufs["lse"] = strided_buffer(lse, "fp32", strides)
    if shapes.varlen:
        off = "i64" if problem.ragged_offset_dtype == "int64" else "i32"
        for name, cu, role in (
            ("offsets_q", shapes.cu_q, "q"),
            ("offsets_kv", shapes.cu_kv, "k"),
        ):
            token_stride = bufs[role].view_strides[0]
            bufs[name] = _ints([c * token_stride for c in cu], off, name=name)
        check_bwd_offsets(problem, shapes, bufs)
    return bufs


def check_bwd_offsets(problem, shapes: LogicalShapes, bufs: Mapping[str, Buffer]):
    """The backward kernels' own length check (``check_attn_bwd_lengths``) on a
    THD run's ``offsets_q`` / ``offsets_kv``: non-decreasing whole tokens, each
    span within the request's maximum and every sequence inside its tensor's
    token extent. ``RAGGED_RANGE`` errors raise as the launcher's would."""
    from kernels.common.attention_bwd_run import check_attn_bwd_lengths

    check_attn_bwd_lengths(
        problem,
        offsets_q=bufs["offsets_q"].host.tolist(),
        offsets_kv=bufs["offsets_kv"].host.tolist(),
        tokens_q=sum(shapes.lens_q),
        tokens_kv=sum(shapes.lens_kv),
    )


_META_DTYPES = {
    "bf16": "bf16",
    "fp16": "fp16",
    "fp32": "fp32",
    "i32": "int32",
    "i64": "int64",
}


def bwd_tensor_meta(bufs: Mapping[str, Buffer]) -> dict[str, Any]:
    """The backward check's :class:`TensorMeta` of each buffer's view."""
    from kernels.common.attention_bwd_run import ELEM_BYTES, TensorMeta

    bases = {buf.base for buf in bufs.values() if buf.base is not None}
    out = {}
    for name, buf in bufs.items():
        if name in bases:  # a shared allocation, not a kernel argument
            continue
        dtype = _META_DTYPES[buf.dtype]
        out[name] = TensorMeta(
            shape=buf.view_shape,
            strides=buf.view_strides,
            dtype=dtype,
            nbytes=(int(buf.host.size) - buf.offset) * ELEM_BYTES[dtype],
        )
    return out


# --------------------------------------------------------------------------
# Launch
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectionRun:
    """One direction's launch: what ran, how fast and how close.

    ``candidate`` / ``kernels`` name the selection; ``path`` is the path the
    launch took (``"2d"`` / ``"3d"`` / ``"scalar"`` on the unified route, the
    backward algorithm otherwise) and ``fallback`` is true when that is the
    unified route's scalar fallback rather than a tiled kernel.
    ``samples_us`` holds one mean time per launch per timed batch of ``iters``
    launches; ``us`` is their median, the first batch discarded when there are
    several (``None`` when not timed). It covers the launch alone: on the
    split-KV path the execution, workspace included, is prepared once before
    timing (see :func:`_unified_route_launch`). ``max_abs`` is the largest
    error against the float64 reference per output and ``tolerance`` the
    tensor-wide bound each must stay within (:func:`tolerance_bound`; for
    ``lse``, graded cell by cell, the bound of its worst cell; both empty when
    not checked). ``problems`` names each failed check, the per-row and
    fully-masked-row checks included; ``passed`` is ``None`` when not checked.
    ``outputs`` holds the logical inputs as the kernel read them and the
    outputs, as float32 host arrays.
    """

    direction: str
    candidate: str
    algorithm: str
    path: str
    kernels: tuple[str, ...]
    us: float | None
    max_abs: Mapping[str, float]
    tolerance: Mapping[str, float]
    passed: bool | None
    outputs: Mapping[str, np.ndarray] = field(repr=False, default_factory=dict)
    samples_us: tuple[float, ...] = ()
    mean_err: Mapping[str, float] = field(default_factory=dict)
    rms_err: Mapping[str, float] = field(default_factory=dict)
    tuning_id: str | None = None
    fallback: bool = False
    problems: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "candidate": self.candidate,
            "algorithm": self.algorithm,
            "path": self.path,
            "fallback": self.fallback,
            "kernels": list(self.kernels),
            "tuning_id": self.tuning_id,
            "us": self.us,
            "samples_us": list(self.samples_us),
            "max_abs": dict(self.max_abs),
            "mean_err": dict(self.mean_err),
            "rms_err": dict(self.rms_err),
            "tolerance": dict(self.tolerance),
            "passed": self.passed,
            "problems": list(self.problems),
        }


def _sync() -> None:
    from rocke.runtime.hip_module import Runtime

    Runtime().sync()


def _time(
    launch, *, iters: int, warmup: int, batches: int
) -> tuple[float | None, tuple[float, ...]]:
    """``(us, samples_us)``: per-batch means and their median, the first batch
    discarded when there are several (it absorbs cold caches and clocks)."""
    if iters <= 0:
        return None, ()
    from rocke.runtime import time_launches

    samples = tuple(
        float(time_launches(launch, warmup=warmup, iters=iters, stream=0)) * 1000.0
        for _ in range(batches)
    )
    kept = sorted(samples[1:] if len(samples) > 1 else samples)
    mid = len(kept) // 2
    us = kept[mid] if len(kept) % 2 else (kept[mid - 1] + kept[mid]) / 2
    return us, samples


TIMINGS = ("events", "graph")


def _time_graph(
    make_launch, *, iters: int, warmup: int, batches: int
) -> tuple[float | None, tuple[float, ...]]:
    """:func:`_time` with HIP-graph replay: ``(us, samples_us)``.

    ``make_launch(stream)`` returns ``(launch, close)``: one launch of the
    direction on ``stream`` (``close`` releases what it prepared, or ``None``).
    On a new stream it launches once outside the capture (module loads and
    first-use allocations), captures ``iters`` launches into one graph, replays
    it ``warmup`` times, then times one replay per batch with device events.
    The per-launch time leaves out host enqueue cost, as the gfx1151 SDPA
    benchmark measured it. A launch path that cannot be captured (it waits on
    the device or allocates) raises :class:`RuntimeError` naming it."""
    if iters <= 0:
        return None, ()
    from rocke.runtime.hip_module import HipError, Runtime
    from rocke.runtime.launcher import no_fence

    rt = Runtime()
    stream = rt.create_stream(non_blocking=True)
    graph = close = None
    try:
        launch, close = make_launch(stream)
        launch()
        rt.sync()
        with no_fence():

            def enqueue() -> None:
                for _ in range(iters):
                    launch()

            try:
                graph = rt.capture_graph(stream, enqueue)
            except (HipError, RuntimeError) as exc:
                raise RuntimeError(
                    f"timing='graph': this launch path cannot be captured into a "
                    f"HIP graph ({exc}); use timing='events'"
                ) from exc
            for _ in range(warmup):
                graph.launch(stream)
            rt.sync()
            samples = []
            for _ in range(batches):
                start, stop = rt.event(), rt.event()
                try:
                    start.record(stream=stream)
                    graph.launch(stream)
                    stop.record(stream=stream)
                    stop.synchronize()
                    samples.append(start.elapsed_to(stop) * 1000.0 / iters)
                finally:
                    start.destroy()
                    stop.destroy()
    finally:
        rt.sync()
        if graph is not None:
            graph.destroy()
        if close is not None:
            close()
        rt.wait_stream(stream)
        rt.destroy_stream(stream)
    kept = sorted(samples[1:] if len(samples) > 1 else samples)
    mid = len(kept) // 2
    us = kept[mid] if len(kept) % 2 else (kept[mid - 1] + kept[mid]) / 2
    return us, tuple(samples)


def _timed(
    make_launch, launch, *, iters: int, warmup: int, batches: int, timing: str
) -> tuple[float | None, tuple[float, ...]]:
    """``(us, samples_us)`` of ``launch`` (events) or of ``make_launch``'s
    launches replayed from a HIP graph (``timing="graph"``)."""
    if timing == "graph":
        return _time_graph(make_launch, iters=iters, warmup=warmup, batches=batches)
    return _time(launch, iters=iters, warmup=warmup, batches=batches)


def _download(arrays, bufs, names) -> dict[str, np.ndarray]:
    from rocke.runtime.device_array import host_values

    return {
        n: _decode(host_values(arrays[n]), bufs[n].dtype) for n in names if n in arrays
    }


def _owner(tailored: Tailored) -> AttentionSpec | RequestDoc:
    owner = tailored.doc if tailored.source == "request" else tailored.spec
    assert owner is not None
    return owner


def _fwd_selection(tailored: Tailored, shapes: LogicalShapes):
    """``(result, abi)`` of the forward dispatch; :class:`NotRunnable`, before
    anything is built or launched, for a selection ``run`` cannot launch."""
    from dispatch.attention import dispatch_attention

    spec, request = _owner(tailored), tailored.request
    result = dispatch_attention(request)
    abi = _fwd_abi(result, request.arch)
    if abi == "dense" and shapes.varlen and not _dense_varlen(result.spec):
        raise NotRunnable(
            f"varlen: {result.candidate.name} selects a non-varlen dense kernel "
            "spec for a varlen request"
        )
    _kv_dtype(spec, request)
    _check_dense_tensors(abi, spec, shapes)
    return result, abi


def _bwd_runnable(tailored: Tailored) -> None:
    """:class:`NotRunnable` for a backward ``run`` cannot launch yet: a paged
    (unified) request whose tensors are not the packed ones ``run`` builds."""
    if not tailored.request.paged:
        return
    p = tailored.request.problem
    packed = dataclasses.replace(p, strides=None, lse_strides=(), cache_dims=None)
    for name in ("q", "o", "do", "dq", "k", "v", "dk", "dv"):
        if p.tensor_strides(name) != packed.tensor_strides(name):
            raise NotRunnable(
                f"strides: run() builds packed paged-backward tensors, the request "
                f"gives {name} strides {p.tensor_strides(name)}"
            )
    if p.cache_dims or (p.lse_strides and tuple(p.lse_strides) != (p.h_q, 1)):
        raise NotRunnable(
            "strides: run() builds packed caches and a packed [total_q, h_q] LSE"
        )
    for name in ("block_table_dtype", "cu_seqlens_dtype", "seq_lens_dtype"):
        if getattr(p, name) != "int32":
            raise NotRunnable(
                f"{name}: run() builds int32 index tensors, the request gives "
                f"{getattr(p, name)!r}"
            )
    if tuple(p.block_table_dims) not in ((), (p.num_seqs, p.max_blocks_per_seq)):
        raise NotRunnable(
            f"block_table_dims: run() builds a [num_seqs, max_blocks_per_seq] = "
            f"[{p.num_seqs}, {p.max_blocks_per_seq}] block table, the request "
            f"gives {list(p.block_table_dims)}"
        )
    if p.d_v != p.d_qk:
        raise NotRunnable("head_dim.v: the paged backward takes d_v == d_qk")
    if tailored.source == "request":
        _check_paged_pool(p, request_shapes(_owner(tailored)))


def _table_width(problem) -> int:
    """Slots per block-table row ``run`` builds for a Form B request. With one
    sequence the row stride is unused and may be below the row width."""
    return max(problem.table_stride, problem.max_blocks_per_seq)


def _check_paged_pool(problem, shapes: LogicalShapes) -> None:
    """A Form B paged backward's fixed pool must hold every sequence's live
    pages, disjoint, plus one zero page when the table has unused slots
    (:func:`.tailor_bwd.paged_pool_pages`)."""
    live = sum(-(-n // problem.page) for n in shapes.lens_kv)
    need = paged_pool_pages(shapes.lens_kv, problem.page, _table_width(problem))
    if problem.num_blocks < need:
        zero = " plus one zero page for unused table slots" if need > live else ""
        raise NotRunnable(
            f"num_blocks: run() needs {live} disjoint pages for the logical K/V "
            f"inputs{zero} ({need}), but the request fixes a pool of "
            f"{problem.num_blocks}"
        )


def _request_bwd_table(problem, shapes: LogicalShapes):
    """A shuffled table within a Form B request's declared pool and row stride."""
    _check_paged_pool(problem, shapes)
    owned = [-(-n // problem.page) for n in shapes.lens_kv]
    width = _table_width(problem)
    ids = np.random.default_rng(_TABLE_SEED).permutation(problem.num_blocks)
    # Only a table with unused slots names a zero page (_check_paged_pool then
    # keeps one page free); otherwise live pages fill every slot.
    zero_page = int(ids[sum(owned)]) if any(o < width for o in owned) else None
    table = np.full(
        (shapes.batch, width), -1 if zero_page is None else zero_page, dtype=np.int32
    )
    start = 0
    for b, n in enumerate(owned):
        table[b, :n] = ids[start : start + n]
        start += n
    return table, zero_page, problem.num_blocks


def _run_fwd(
    tailored: Tailored,
    shapes: LogicalShapes,
    given: Mapping[str, Any],
    *,
    seed: int,
    iters: int,
    warmup: int,
    batches: int,
    selection=None,
    timing: str = "events",
) -> DirectionRun:
    from .explain import kernel_name

    spec, request = _owner(tailored), tailored.request
    result, abi = selection or _fwd_selection(tailored, shapes)
    kv_type = _kv_dtype(spec, request)
    q_type = _doc_dtype(spec)
    names = {"q": q_type, "k": kv_type, "v": kv_type}
    if _doc_sinks(spec):
        names["sinks"] = q_type
    logical = _inputs(shapes, given, names, seed=seed, std=_input_std(spec))
    if _doc_alibi(spec):
        logical["alibi_slopes"] = _slopes(shapes, given)
    attn_bias = _attn_bias(spec, shapes, given, seed)
    if attn_bias is not None:
        logical["attn_bias"] = attn_bias
    bufs = fwd_buffers(abi, spec, shapes, request, logical)
    arrays = upload_buffers(bufs)
    scalars: dict[str, Any] = {"softmax_scale": float(tailored.scale)}
    softcap = _doc_softcap(spec)
    if softcap is not None:
        scalars["softcap"] = float(softcap)
    if _doc_fp8(spec):
        scalars.update(k_scale=1.0, v_scale=1.0)
    path = str(getattr(result.spec, "path", "") or "")
    kernel = kernel_name(result, path, sum(shapes.lens_q))
    close = None

    def make_launch(stream: int):
        if abi == "unified_route":
            launch, close, _ = _unified_route_launch(
                request, shapes, arrays, scalars, stream=stream
            )
            return launch, close
        return (
            _bound_launch(abi, result, request, shapes, arrays, scalars, stream),
            None,
        )

    if abi == "unified_route":
        launch, close, path = _unified_route_launch(request, shapes, arrays, scalars)
    else:
        launch = _bound_launch(abi, result, request, shapes, arrays, scalars)
    try:
        launch()
        _sync()
        host = _download(arrays, bufs, ("out", "lse"))
        out, lse = _fwd_outputs(abi, shapes, host)
        us, samples = _timed(
            make_launch, launch, iters=iters, warmup=warmup, batches=batches,
            timing=timing,
        )  # fmt: skip
    finally:
        if close is not None:
            close()
    outputs = dict(logical, out=out)
    if lse is not None:
        outputs["lse"] = lse
    return DirectionRun(
        direction="fwd",
        candidate=result.candidate.name,
        algorithm=result.candidate.algorithm,
        path=path,
        fallback=path == "scalar",
        kernels=(kernel,),
        tuning_id=getattr(result.spec, "tuning_id", None) or None,
        us=us,
        samples_us=samples,
        max_abs={},
        tolerance={},
        passed=None,
        outputs=outputs,
    )


def _unified_problem(request, total_q: int):
    from dispatch.attention.common import attention_problem

    return dataclasses.replace(attention_problem(request), total_q=int(total_q))


def _unified_route_launch(request, shapes, arrays, scalars, *, stream: int = 0):
    """``(launch, close, path)`` for the production unified route
    (``run_unified_attention_torch`` with ``backend="auto"``, the route hipDNN's
    SDPA binding calls); ``path`` is the one that route takes
    (``auto_launch_path``: ``"3d"``, ``"2d"`` or ``"scalar"``).

    ``run`` has already checked that ``request.arch`` is the device's arch, the
    arch the route resolves its path from. The uploaded buffers first pass the
    unified binding's own gate (``validate_tuning_attention_tensors``, contents
    included), as hipDNN's binding checks them. When the path is split-KV, the
    execution is prepared once (``prepare_unified_attention_torch``), as
    ``strided_decode`` and the decode benchmarks do, so timed launches reuse its
    workspace. hipDNN's SDPA binding (``dispatch.sdpa.bind_unified``) still
    allocates and zero-fills that workspace on every split-KV launch, so a
    ``run`` time leaves out a cost the hipDNN path pays. ``close`` releases the
    execution; call it after the last launch. A split-KV execution is bound to
    the ``stream`` it is prepared on, so each stream prepares its own.
    """
    from dispatch.attention.bindings import validate_tuning_attention_tensors
    from kernels.common.attention_unified import (
        auto_launch_path,
        prepare_unified_attention_torch,
        run_unified_attention_torch,
    )

    problem = _unified_problem(request, sum(shapes.lens_q))
    arguments = {
        "problem": problem,
        **{
            n: arrays[n]
            for n in ("q", "k", "v", "out", "cu_seqlens_q", "seqused_k", "block_table")
        },
        "softmax_scale": scalars["softmax_scale"],
        "softcap": scalars.get("softcap", 0.0),
        "k_scale": scalars.get("k_scale", 1.0),
        "v_scale": scalars.get("v_scale", 1.0),
        "sinks": arrays.get("sinks"),
        "lse": arrays.get("lse"),
        "backend": "auto",
        "stream": stream,
        **_route_bias(arrays.get("attn_bias")),
    }
    # The checks hipDNN's unified binding runs: shapes, dtypes, strides, and
    # the table / length / offset contents. Once, outside the timed loop.
    validate_tuning_attention_tensors(problem, arrays, validate_contents=True)
    path = auto_launch_path(problem, request.arch)
    if path == "3d":
        execution = prepare_unified_attention_torch(**arguments)
        return (lambda: execution.launch()), execution.close, path

    def launch() -> None:
        run_unified_attention_torch(**arguments)

    return launch, None, path


def _route_bias(attn_bias) -> dict[str, Any]:
    """The unified route's additive-bias arguments for a dense
    ``[B|1, Hq|1, Sq, Skv]`` bias (a size-1 axis broadcasts: stride 0); the
    runner validates them."""
    if attn_bias is None:
        return {}
    from rocke.runtime.device_array import array_info

    info = array_info(attn_bias)
    batch, head, query = (
        0 if n == 1 else int(st) for n, st in zip(info.shape[:3], info.strides[:3])
    )
    return {
        "additive_bias": attn_bias,
        "additive_bias_batch_stride": batch,
        "additive_bias_head_stride": head,
        "additive_bias_sq_stride": query,
    }


def _bound_launch(abi, result, request, shapes, arrays, scalars, stream: int = 0):
    """A candidate's own ``bind_torch`` over the uploaded arrays, launching on
    ``stream``."""
    tensors: dict[str, Any] = dict(arrays)
    kwargs = dict(scalars, stream=stream)
    if abi == "unified_tuned":
        tensors["problem"] = _unified_problem(request, sum(shapes.lens_q))
    elif abi == "dense":
        kwargs["scale"] = kwargs.pop("softmax_scale")
        kwargs.pop("softcap", None)
    binding = result.bind_torch(tensors, **kwargs)

    def launch() -> None:
        binding.launch(stream=stream)

    return launch


def paged_bwd_buffers(
    spec: AttentionSpec | RequestDoc,
    shapes: LogicalShapes,
    request,
    logical: Mapping[str, np.ndarray],
):
    """``(buffers by plan role, request)`` for the paged (unified) backward:
    packed ``[total_q, h_q, D]`` Q / O / dO / dQ and LSE ``[total_q, h_q]``, K /
    V in :func:`paged_cache`'s shuffled pool, zero dK / dV caches of the same
    pool, ``cu_seqlens_q``, ``seq_lens_kv`` and the block table. Form A is
    re-planned for its generated pool; Form B keeps its declared pool and
    table geometry unchanged."""
    _not_runnable(spec, ("bwd",))
    p = request.problem
    dtype = _doc_dtype(spec)
    page = int(p.page)
    bufs: dict[str, Buffer] = {}
    for role, name in (("q", "q"), ("o", "out"), ("do", "do")):
        bufs[role] = _float_buffer(shapes.tokens(logical[name], name), dtype)
    bufs["dq"] = _zeros((sum(shapes.lens_q), shapes.heads_q, shapes.d_qk), dtype)
    bufs["lse"] = _float_buffer(shapes.lse_tokens(logical["lse"]), "fp32")
    geometry = (
        _request_bwd_table(p, shapes)
        if isinstance(spec, RequestDoc)
        else block_table(shapes, page)
    )
    table = geometry[0]
    k_cache = _pack_paged_cache(shapes, logical["k"], "k", page, *geometry)
    v_cache = _pack_paged_cache(shapes, logical["v"], "v", page, *geometry)
    bufs["k_cache"] = _float_buffer(k_cache, dtype)
    bufs["v_cache"] = _float_buffer(v_cache, dtype)
    bufs["dk_cache"] = _zeros(k_cache.shape, dtype)
    bufs["dv_cache"] = _zeros(v_cache.shape, dtype)
    bufs["cu_seqlens_q"] = _ints(shapes.cu_q, name="cu_seqlens_q")
    bufs["seq_lens_kv"] = _ints(shapes.lens_kv, name="seq_lens_kv")
    bufs["block_table"] = _ints(table, name="block_table")
    if not isinstance(spec, RequestDoc):
        request = dataclasses.replace(
            request,
            problem=dataclasses.replace(
                p, num_blocks=int(k_cache.shape[0]), bt_stride=int(table.shape[1])
            ),
        )
    from kernels.common.attention_bwd_unified_run import check_attn_bwd_unified_inputs

    check_attn_bwd_unified_inputs(
        request.problem,
        cu_seqlens_q=bufs["cu_seqlens_q"].host,
        seq_lens_kv=bufs["seq_lens_kv"].host,
        block_table=table,
    )
    return bufs, request, table


def unpage(
    shapes: LogicalShapes, cache: np.ndarray, table: np.ndarray, name: str
) -> np.ndarray:
    """A paged cache's live rows as logical array ``name`` (zero padding):
    :func:`paged_cache` inverted through ``table``."""
    page = cache.shape[1]
    out = np.zeros(shapes.shape(name), dtype=np.float32)
    for b in range(shapes.batch):
        n = shapes.lens_kv[b]
        rows = shapes.rows(out, name, b)
        for j in range(-(-n // page)):
            chunk = cache[table[b, j], : min(page, n - j * page)]
            rows[j * page : j * page + len(chunk)] = chunk
    return out


def _run_bwd(
    tailored: Tailored,
    shapes: LogicalShapes,
    given: Mapping[str, Any],
    fwd: DirectionRun | None,
    *,
    seed: int,
    iters: int,
    warmup: int,
    batches: int,
    timing: str = "events",
) -> DirectionRun:
    from dispatch.attention_bwd.registry import (
        check_attention_bwd_tensors,
        dispatch_attention_bwd,
        launch_attention_bwd,
    )
    from kernels.common.attention_bwd_run import WORKSPACE_ALIGN
    from rocke.runtime.device_array import DeviceArray

    spec, request = _owner(tailored), tailored.request
    _bwd_runnable(tailored)
    have = dict(fwd.outputs) if fwd is not None else {}
    have.update({k: v for k, v in given.items() if v is not None})
    dtype = _doc_dtype(spec)
    logical = _inputs(
        shapes, have, {"q": dtype, "k": dtype, "v": dtype, "do": dtype},
        seed=seed + 1, std=_input_std(spec),
    )  # fmt: skip
    if have.get("out") is None or have.get("lse") is None:
        band = (
            request_reference_band(tailored)
            if isinstance(spec, RequestDoc)
            else reference_band(spec)
        )
        o, lse = _reference_fwd(spec, shapes, logical, tailored.scale, band=band)
        have.setdefault("out", shapes.from_tokens(o.astype(np.float32), "out"))
        have.setdefault("lse", shapes.lse_from_tokens(lse.astype(np.float32)))
    for name in ("out", "lse"):
        got = np.asarray(have[name], dtype=np.float32)
        if got.shape != shapes.shape(name):
            raise ValueError(
                f"tensors[{name!r}]: shape {got.shape}, want {shapes.shape(name)}"
            )
    logical["out"] = round_to(np.asarray(have["out"], np.float32), dtype)
    logical["lse"] = np.asarray(have["lse"], dtype=np.float32)
    table = None
    if request.paged:
        bufs, request, table = paged_bwd_buffers(spec, shapes, request, logical)
    else:
        bufs = bwd_buffers(spec, shapes, request.problem, logical)
    result = dispatch_attention_bwd(request)
    check_attention_bwd_tensors(result, bwd_tensor_meta(bufs))
    arrays = upload_buffers(bufs)
    ws_bytes = int(result.spec.workspace_bytes)
    workspace = DeviceArray.zeros((ws_bytes + WORKSPACE_ALIGN,), "u8")
    base = workspace.data_ptr()
    ws_ptr = base + (-base) % WORKSPACE_ALIGN
    ptrs = {n: int(a.data_ptr()) for n, a in arrays.items()}
    kernel_cache: dict = {}
    launched: list = []

    def launch_on(stream: int) -> None:
        launched[:] = launch_attention_bwd(
            result,
            tensors=ptrs,
            workspace=ws_ptr,
            workspace_size=ws_bytes,
            stream=stream,
            cache=kernel_cache,
        )

    def launch() -> None:
        launch_on(0)

    def make_launch(stream: int):
        return (lambda: launch_on(stream)), None

    launch()
    _sync()
    grads = {}
    if table is not None:  # paged: token-major dQ, dK / dV in the pool
        dq = _decode(_raw_view(arrays["dq"]), bufs["dq"].dtype)
        grads["dq"] = shapes.from_tokens(dq, "dq")
        for name in ("dk", "dv"):
            role = f"{name}_cache"
            pool = _decode(_raw_view(arrays[role]), bufs[role].dtype)
            grads[name] = unpage(shapes, pool, table, name)
    else:
        for name in ("dq", "dk", "dv"):
            values = _decode(_raw_view(arrays[name]), bufs[name].dtype)
            if not (shapes.varlen or shapes.layout == "bhsd"):
                values = values.transpose(0, 2, 1, 3)  # [B, H, S, D] -> bshd
            grads[name] = np.ascontiguousarray(values)
    us, samples = _timed(
        make_launch, launch, iters=iters, warmup=warmup, batches=batches,
        timing=timing,
    )  # fmt: skip
    return DirectionRun(
        direction="bwd",
        candidate=result.candidate.name,
        algorithm=result.candidate.algorithm,
        path=result.candidate.algorithm,
        kernels=tuple(str(k) for k in launched),
        us=us,
        samples_us=samples,
        max_abs={},
        tolerance={},
        passed=None,
        outputs=dict(logical, **grads),
    )


def _raw_view(array) -> np.ndarray:
    from rocke.runtime.device_array import host_values

    return host_values(array)


# --------------------------------------------------------------------------
# Reference
# --------------------------------------------------------------------------


def reference_band(spec: AttentionSpec) -> dict[str, Any]:
    """The spec's mask as :func:`rocke.numeric.sdpa_reference` bounds: the
    backward requests' band (:func:`.tailor_bwd.bwd_band_fields`, the one place
    the spec's window converts), with ``top_left`` for its alignment."""
    band = bwd_band_fields(spec.mask)
    return {
        "left_bound": band["left_bound"],
        "right_bound": band["right_bound"],
        "top_left": not band["bottom_right"],
    }


def request_reference_band(tailored: Tailored) -> dict[str, Any]:
    """The Form B request's own band as :func:`rocke.numeric.sdpa_reference` bounds."""
    req = tailored.request
    if tailored.direction == "fwd":
        from dispatch.attention.common import Alignment
        from rocke.numeric.sdpa_reference import hipdnn_left_to_window

        from .explain import asked_band_for_request

        band = asked_band_for_request(req)
        return {
            "left_bound": hipdnn_left_to_window(
                -1 if band.left_bound is None else band.left_bound
            ),
            "right_bound": -1 if band.right_bound is None else int(band.right_bound),
            "top_left": band.alignment is Alignment.TOP_LEFT,
        }
    problem = req.problem
    if hasattr(problem, "resolved_band"):
        left, right, bottom_right = problem.resolved_band()
    else:
        left, right, bottom_right = (
            int(problem.left_bound),
            int(problem.right_bound),
            bool(problem.bottom_right),
        )
    return {
        "left_bound": int(left),
        "right_bound": int(right),
        "top_left": not bool(bottom_right),
    }


def _reference_fwd(spec, shapes, logical, scale, *, band=None):
    """Float64 ``(O [Tq, Hq, Dv], LSE [Tq, Hq])`` of the logical inputs."""
    from rocke.numeric.sdpa_reference import sdpa_reference

    sinks = logical.get("sinks")
    softcap = _doc_softcap(spec)
    if band is None:
        band = reference_band(spec)
    slopes = logical.get("alibi_slopes")
    bias = (
        None
        if slopes is None
        else alibi_bias(shapes, slopes, top_left=bool(band["top_left"]))
    )
    attn_bias = logical.get("attn_bias")
    if attn_bias is not None:
        attn_bias = np.asarray(attn_bias, np.float64)
        bias = attn_bias if bias is None else bias + attn_bias
    return sdpa_reference(
        shapes.tokens(logical["q"], "q"),
        shapes.tokens(logical["k"], "k"),
        shapes.tokens(logical["v"], "v"),
        scale=scale,
        q_offsets=shapes.cu_q,
        kv_offsets=shapes.cu_kv,
        softcap=0.0 if softcap is None else float(softcap),
        sinks=None if sinks is None else np.asarray(sinks, np.float64),
        bias=bias,
        **band,
    )


def max_abs_error(got: np.ndarray, want: np.ndarray) -> float:
    """Largest ``|got - want|`` over the reference's finite cells; ``inf`` when
    a finite reference cell is not finite in ``got``, or a cell the reference
    leaves non-finite (an empty row's ``-inf`` LSE) holds anything else in
    ``got`` (a finite value, NaN or ``+inf``)."""
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    finite = np.isfinite(want)
    if not np.isfinite(got[finite]).all():
        return float("inf")
    if not (got[~finite] == want[~finite]).all():
        return float("inf")
    if not finite.any():
        return 0.0
    return float(np.abs(got[finite] - want[finite]).max())


def error_stats(got: np.ndarray, want: np.ndarray) -> tuple[float, float, float]:
    """``(max, mean, rms)`` of ``|got - want|`` over the reference's finite cells
    (all ``inf`` when the finite cells differ, as :func:`max_abs_error`)."""
    largest = max_abs_error(got, want)
    if not math.isfinite(largest):
        return largest, largest, largest
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    finite = np.isfinite(want)
    if not finite.any():
        return 0.0, 0.0, 0.0
    diff = np.abs(got[finite] - want[finite])
    return largest, float(diff.mean()), float(np.sqrt((diff * diff).mean()))


def _lse_check(got: np.ndarray, want: np.ndarray) -> tuple[bool, float]:
    """``(passed, bound)`` of the per-element LSE check (:func:`lse_bounds`);
    ``bound`` is the one of the cell nearest to (or furthest past) its bound."""
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    if not math.isfinite(max_abs_error(got, want)):
        return False, float(_LSE_TOLERANCE[0])
    finite = np.isfinite(want)
    if not finite.any():
        return True, float(_LSE_TOLERANCE[0])
    err = np.abs(got[finite] - want[finite])
    bounds = lse_bounds(want[finite])
    worst = int(np.argmax(err / bounds))
    return bool((err <= bounds).all()), float(bounds[worst])


def _dead_query_rows(
    spec: AttentionSpec | RequestDoc,
    shapes: LogicalShapes,
    *,
    band: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """``[Tq]`` bool: the query rows the mask leaves no key (none with sinks,
    whose logit every row sees); :func:`rocke.numeric.sdpa_reference`'s band."""
    if _doc_sinks(spec):
        return np.zeros(sum(shapes.lens_q), dtype=bool)
    if band is None:
        band = reference_band(spec)  # type: ignore[arg-type]
    left, right = band["left_bound"], band["right_bound"]
    rows = []
    for lq, lkv in zip(shapes.lens_q, shapes.lens_kv):
        pos = np.arange(lq) + (0 if band["top_left"] else lkv - lq)
        first = np.zeros(lq, dtype=np.int64) if left < 0 else np.maximum(pos - left, 0)
        last = np.full(lq, lkv - 1) if right < 0 else np.minimum(pos + right, lkv - 1)
        rows.append(first > last)
    return np.concatenate(rows) if rows else np.zeros(0, dtype=bool)


def row_problems(
    name: str,
    got: np.ndarray,
    want: np.ndarray,
    tol: tuple[float, float],
    max_kv: int,
    direction: str,
    dead: np.ndarray | None = None,
) -> list[str]:
    """The per-row checks of ``compare_bwd`` on ``[T, H, D]`` token rows: each
    ``(token, head)`` row's ``max_D|got - want| <= atol + r * max(max_D|want|,
    f * max|want|)``, and ``|got| <= atol`` in the ``dead`` (fully masked)
    token rows. Empty when both hold."""
    atol, rtol = tol
    r = _relative(rtol, max_kv, direction)
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    if got.size == 0 or not np.isfinite(got).all() or not np.isfinite(want).all():
        return []  # non-finite cells already fail max_abs_error
    out = []
    if dead is not None and dead.any():
        worst = float(np.abs(got[dead]).max())
        if worst > atol:
            out.append(
                f"{name}: fully masked rows are not zero (max |{name}| {worst:.3g} "
                f"> {atol:.3g})"
            )
    diff = np.abs(got - want).max(axis=-1)
    scale = np.abs(want).max(axis=-1)
    bound = atol + r * np.maximum(scale, _ROW_FLOOR * float(scale.max()))
    bad = diff > bound
    if bad.any():
        token, head = np.unravel_index(int(np.argmax(diff / bound)), diff.shape)
        out.append(
            f"{name}: {int(bad.sum())} of {bad.size} rows past their bound, worst "
            f"row {token} head {head}: {diff[token, head]:.3g} > "
            f"{bound[token, head]:.3g}"
        )
    return out


def _checked(
    run: DirectionRun,
    pairs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    tol: tuple[float, float],
    max_kv: int,
    direction: str,
    dead: Mapping[str, np.ndarray] | None = None,
) -> DirectionRun:
    """``run`` with each output's error, bound and verdict: O and the gradients
    against :func:`tolerance_bound` and :func:`row_problems`, the LSE cell by
    cell (:func:`lse_bounds`; its reported bound is the worst cell's)."""
    stats = {name: error_stats(got, want) for name, (got, want) in pairs.items()}
    bounds, problems = {}, []
    for name, (got, want) in pairs.items():
        if name == "lse":
            ok, bounds[name] = _lse_check(got, want)
            if not ok:
                problems.append("lse: a cell is past its bound or -inf differs")
            continue
        bounds[name] = tolerance_bound(want, tol, max_kv, direction)
        if not stats[name][0] <= bounds[name]:
            problems.append(
                f"{name}: max_abs {stats[name][0]:.3g} > {bounds[name]:.3g}"
            )
            continue
        problems += row_problems(
            name, got, want, tol, max_kv, direction, (dead or {}).get(name)
        )
    return dataclasses.replace(
        run,
        max_abs={n: s[0] for n, s in stats.items()},
        mean_err={n: s[1] for n, s in stats.items()},
        rms_err={n: s[2] for n, s in stats.items()},
        tolerance=bounds,
        passed=not problems,
        problems=tuple(problems),
    )


def _check_fwd(spec, shapes, run: DirectionRun, scale, *, band=None) -> DirectionRun:
    out = run.outputs
    o_ref, lse_ref = _reference_fwd(spec, shapes, out, scale, band=band)
    pairs = {"out": (shapes.tokens(out["out"], "out"), o_ref)}
    if "lse" in out:
        pairs["lse"] = (shapes.lse_tokens(out["lse"]), lse_ref)
    dead = {"out": _dead_query_rows(spec, shapes, band=band)}
    return _checked(run, pairs, default_tolerance(spec), shapes.max_kv, "fwd", dead)


def _check_bwd(spec, shapes, run: DirectionRun, scale, *, band=None) -> DirectionRun:
    from rocke.numeric.sdpa_reference import sdpa_reference_bwd

    out = run.outputs
    if band is None:
        band = reference_band(spec)
    ref = sdpa_reference_bwd(
        shapes.tokens(out["q"], "q"),
        shapes.tokens(out["k"], "k"),
        shapes.tokens(out["v"], "v"),
        shapes.tokens(out["out"], "out"),
        shapes.tokens(out["do"], "do"),
        shapes.lse_tokens(out["lse"]),
        scale=scale,
        q_offsets=shapes.cu_q,
        kv_offsets=shapes.cu_kv,
        **band,
    )
    pairs = {
        name: (shapes.tokens(out[name], name), want)
        for name, want in (("dq", ref.dq), ("dk", ref.dk), ("dv", ref.dv))
    }
    dead = {"dq": _dead_query_rows(spec, shapes, band=band)}
    return _checked(run, pairs, default_tolerance(spec), shapes.max_kv, "bwd", dead)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _given_tensors(
    spec: AttentionSpec | RequestDoc, directions: set[str], tensors: Mapping[str, Any]
) -> dict[str, Any]:
    """``tensors`` as a dict; ``ValueError`` for a name the run does not read
    (a typo, ``sinks`` on a spec without sinks, a backward input on a forward
    run) or a ``None`` value, which would otherwise be replaced by random data."""
    allowed = {"q", "k", "v"}
    if _doc_sinks(spec):
        allowed.add("sinks")
    if _doc_alibi(spec):
        allowed.add("alibi_slopes")
    if _doc_bias_dtype(spec) is not None:
        allowed.add("attn_bias")
    if "bwd" in directions:
        allowed |= {"do", "out", "lse"}
    for name, value in tensors.items():
        if name not in allowed:
            raise ValueError(
                f"tensors[{name!r}]: not an input of this run (it reads "
                f"{', '.join(sorted(allowed))})"
            )
        if value is None:
            raise ValueError(f"tensors[{name!r}]: None (leave it out for random data)")
    return dict(tensors)


@dataclass(frozen=True)
class BaselineInputs:
    """The logical inputs :func:`run` launches one direction of ``spec`` with,
    for another implementation (a benchmark baseline) to run on the same data.

    ``arrays`` are float32 host arrays in the logical layout (see the module
    table), each already rounded to its storage type (``dtypes``): ``q`` /
    ``k`` / ``v``, ``sinks`` and ``alibi_slopes`` when the spec has them, and
    ``do`` for ``bwd``. ``band`` is the mask as :func:`reference_band`'s
    ``left_bound`` / ``right_bound`` / ``top_left``; ``softcap`` is ``None``
    without one. :meth:`reference_fwd` is the float64 forward reference the
    ``check`` of :func:`run` compares against.
    """

    spec: AttentionSpec | RequestDoc = field(repr=False)
    direction: str
    shapes: LogicalShapes
    arrays: Mapping[str, np.ndarray] = field(repr=False)
    dtypes: Mapping[str, str]
    scale: float
    softcap: float | None
    band: Mapping[str, Any]
    seed: int

    def reference_fwd(self) -> tuple[np.ndarray, np.ndarray]:
        """Float64 ``(O, LSE)`` in the logical layout (LSE ``-inf`` padded)."""
        o, lse = _reference_fwd(
            self.spec, self.shapes, self.arrays, self.scale, band=dict(self.band)
        )
        return (
            self.shapes.from_tokens(np.asarray(o, np.float64), "out"),
            self.shapes.lse_from_tokens(np.asarray(lse, np.float64)),
        )


def baseline_inputs(
    spec: AttentionSpec | RequestDoc,
    direction: str,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    seed: int | None = None,
) -> BaselineInputs:
    """The :class:`BaselineInputs` of ``run(spec, directions=[direction],
    seed=seed)``: the same random draw, storage rounding, scale and mask band.
    Needs no device."""
    if direction not in spec.directions:
        raise SpecError("directions", f"{direction!r}: the spec has no such block")
    if seed is None:
        seed = spec.inputs.seed if spec.inputs and spec.inputs.seed is not None else 0
    shape_spec = (
        dataclasses.replace(spec, fwd=None)
        if isinstance(spec, RequestDoc) and direction == "bwd"
        else spec
    )
    shapes = (
        request_shapes(shape_spec)
        if isinstance(shape_spec, RequestDoc)
        else logical_shapes(shape_spec)
    )
    tailored = tailor(spec, arch=arch, num_cus=num_cus, directions=(direction,))[
        direction
    ]
    dtype = _doc_dtype(spec)
    if direction == "fwd":
        kv_type = _kv_dtype(spec, tailored.request)
        dtypes = {"q": dtype, "k": kv_type, "v": kv_type}
        if _doc_sinks(spec):
            dtypes["sinks"] = dtype
        arrays = _inputs(shapes, {}, dtypes, seed=seed, std=_input_std(spec))
        if _doc_alibi(spec):
            arrays["alibi_slopes"] = _slopes(shapes, {})
            dtypes["alibi_slopes"] = "fp32"
        attn_bias = _attn_bias(spec, shapes, {}, seed)
        if attn_bias is not None:
            arrays["attn_bias"] = attn_bias
            dtypes["attn_bias"] = str(_doc_bias_dtype(spec))
    else:  # run()'s backward draw: seed + 1, every input in the spec's dtype
        dtypes = {"q": dtype, "k": dtype, "v": dtype, "do": dtype}
        arrays = _inputs(shapes, {}, dtypes, seed=seed + 1, std=_input_std(spec))
    band = (
        request_reference_band(tailored)
        if isinstance(spec, RequestDoc)
        else reference_band(spec)
    )
    return BaselineInputs(
        spec=spec,
        direction=direction,
        shapes=shapes,
        arrays=arrays,
        dtypes=dtypes,
        scale=float(tailored.scale),
        softcap=_doc_softcap(spec),
        band=dict(band),
        seed=int(seed),
    )


def _check_device(
    spec: AttentionSpec | RequestDoc, arch: str | None, num_cus: int | None
) -> None:
    """:class:`SpecError` unless the target arch is the local device's: the
    launchers resolve their path from the device, so a run tailored for
    another arch would report a kernel that did not run."""
    if isinstance(spec, RequestDoc):
        resolved = resolve_request_target(spec, arch=arch, num_cus=num_cus)
        target = (
            resolved.fwd.request.arch
            if resolved.fwd is not None
            else resolved.bwd.request.arch  # type: ignore[union-attr]
        )
    else:
        target, _ = resolve_target(spec, arch, num_cus)
    device = detected_arch()
    if device is None:
        raise SpecError(
            "target.arch",
            f"{target}: run() launches on the local GPU and found none; "
            "use explain() for an arch without a device",
        )
    if target != device:
        raise SpecError(
            "target.arch",
            f"{target}: run() launches on the local device ({device}); "
            "use explain() for another arch",
        )


def run(
    spec: AttentionSpec | RequestDoc,
    tensors: Mapping[str, Any] | None = None,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
    check: bool = False,
    iters: int = 0,
    warmup: int = 3,
    batches: int = 1,
    seed: int | None = None,
    directions: Iterable[str] | None = None,
    timing: str = "events",
) -> dict[str, DirectionRun]:
    """Launch every direction ``spec`` (Form A or Form B) runs; ``{"fwd": ..., "bwd": ...}``.

    ``timing``: ``"events"`` times each launch from the host with device
    events; ``"graph"`` replays ``iters`` launches captured in one HIP graph
    (no host enqueue cost; see :func:`_time_graph`)."""
    from .explain import explain

    if seed is None:
        seed = spec.inputs.seed if spec.inputs and spec.inputs.seed is not None else 0
    for name, value, least in (("iters", iters, 0), ("warmup", warmup, 0),
                               ("batches", batches, 1), ("seed", seed, 0)):  # fmt: skip
        if type(value) is not int or value < least:  # a bool is not a count
            raise ValueError(f"{name}: {value!r}, want an int >= {least}")
    if timing not in TIMINGS:
        raise ValueError(f"timing: {timing!r}, want one of {TIMINGS}")
    wanted = set(wanted_directions(spec, directions))
    _not_runnable(spec, wanted)
    shape_spec = (
        dataclasses.replace(spec, fwd=None)
        if isinstance(spec, RequestDoc) and wanted == {"bwd"}
        else spec
    )
    shapes = (
        request_shapes(shape_spec)
        if isinstance(shape_spec, RequestDoc)
        else logical_shapes(shape_spec)
    )
    given = _given_tensors(spec, wanted, tensors or {})
    _check_device(spec, arch, num_cus)
    for direction, info in explain(
        spec, arch=arch, num_cus=num_cus, directions=wanted
    ).items():
        if not info["supported"]:
            raise SpecError(direction, info["reason"])
    tailored = tailor(spec, arch=arch, num_cus=num_cus, directions=wanted)
    # Refuse what cannot launch before launching anything.
    selection = _fwd_selection(tailored["fwd"], shapes) if "fwd" in tailored else None
    if "bwd" in tailored:
        _bwd_runnable(tailored["bwd"])
    results: dict[str, DirectionRun] = {}
    if "fwd" in tailored:
        res = _run_fwd(
            tailored["fwd"],
            shapes,
            given,
            seed=seed,
            iters=iters,
            warmup=warmup,
            batches=batches,
            selection=selection,
            timing=timing,
        )
        if check:
            band = (
                request_reference_band(tailored["fwd"])
                if isinstance(spec, RequestDoc)
                else reference_band(spec)
            )
            res = _check_fwd(spec, shapes, res, tailored["fwd"].scale, band=band)
        results["fwd"] = res
    if "bwd" in tailored:
        res = _run_bwd(
            tailored["bwd"], shapes, given, results.get("fwd"),
            seed=seed, iters=iters, warmup=warmup, batches=batches, timing=timing,
        )  # fmt: skip
        if check:
            band = (
                request_reference_band(tailored["bwd"])
                if isinstance(spec, RequestDoc)
                else reference_band(spec)
            )
            res = _check_bwd(spec, shapes, res, tailored["bwd"].scale, band=band)
        results["bwd"] = res
    return results
