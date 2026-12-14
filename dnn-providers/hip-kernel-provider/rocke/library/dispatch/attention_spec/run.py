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
``dq/dk/dv`` like ``q`` / ``k`` / ``v`` (backward outputs)
==========  ==========================================  =====================

A paged spec (``kv_cache``) takes the same logical K / V; ``run`` writes them
into a paged cache of the spec's page size with an identity block table, as
hipDNN's unified binding does (``dispatch.sdpa.bind_unified``). An input not
given is random (``seed``); outputs come back as float32 arrays on each
result's ``outputs``, next to the inputs as the kernel saw them (rounded to the
storage type).

A spec with both blocks runs forward, then feeds its ``out`` and ``lse`` into
backward, so one file describes a training step. A backward-only spec without
``out`` / ``lse`` gets them from the float64 reference forward.

``check=True`` compares every output against :mod:`rocke.numeric.sdpa_reference`
(float64, hipDNN's semantics), the oracle the hipDNN tests use.

Not run yet (``NotImplementedError`` naming the field; ``explain`` still
reports them): ``alibi``, ``bias``, the ``packed_qkv`` / explicit-stride
layouts, paged backward, and forward candidates without a tensor builder here
(gfx1250 WMMA, the strided-KV decode).

The module is torch-free (rocKE's "No torch" rule): host data is numpy, device
data :class:`~rocke.runtime.DeviceArray`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import numpy as np

from .spec import AttentionSpec, SpecError
from .tailor import Tailored, tailor

__all__ = [
    "Buffer",
    "DirectionRun",
    "LogicalShapes",
    "bwd_buffers",
    "default_tolerance",
    "error_stats",
    "fwd_buffers",
    "logical_shapes",
    "paged_cache",
    "reference_band",
    "run",
]

# Max-abs error a launch may show against the float64 reference, per dtype
# (outputs and gradients are rounded to the storage dtype; FP8 KV loses more).
_TOLERANCE = {"bf16": 3e-2, "fp16": 5e-3}
_FP8_TOLERANCE = 1e-1
_BWD_TOLERANCE = {"bf16": 6e-2, "fp16": 1e-2}

# Input scales: K and V at 0.5 keep FP8 KV inside e4m3's range at a unit
# dequant scale and the scores well away from overflow.
_INPUT_STD = {"q": 1.0, "k": 0.5, "v": 0.5, "do": 1.0, "sinks": 1.0}


def default_tolerance(spec: AttentionSpec, direction: str) -> float:
    """The max-abs tolerance ``check`` applies to ``direction`` of ``spec``."""
    if direction == "bwd":
        return _BWD_TOLERANCE[spec.dtype]
    if spec.fp8 is not None:
        return _FP8_TOLERANCE
    return _TOLERANCE[spec.dtype]


# --------------------------------------------------------------------------
# Storage types
# --------------------------------------------------------------------------


def _encode(values: np.ndarray, dtype: str) -> np.ndarray:
    """``values`` as ``dtype``'s host storage (raw bits for bf16 / fp8)."""
    if dtype in ("i32", "i64", "u8"):
        return np.ascontiguousarray(values)
    from rocke.numeric.storage import encode

    return encode(values, dtype)


def _decode(stored: np.ndarray, dtype: str) -> np.ndarray:
    """The float32 values of ``dtype``'s host storage."""
    from rocke.numeric.storage import decode

    return decode(stored, dtype)


def _rounded(values: np.ndarray, dtype: str) -> np.ndarray:
    """``values`` rounded to ``dtype`` and back, as float32: what a kernel reads."""
    return _decode(_encode(values, dtype), dtype)


def _kv_dtype(spec: AttentionSpec, request) -> str:
    """K / V storage type: the spec dtype, or OCP e4m3 for ``fp8.kv``.

    FNUZ FP8 (gfx942) raises ``NotImplementedError``: a torch-free
    :class:`~rocke.runtime.DeviceArray` has no FNUZ element type yet
    (``ArrayInfo``: only a torch tensor holds one).
    """
    if spec.fp8 is None:
        return spec.dtype
    if request.fp8_fnuz:
        raise NotImplementedError(
            f"fp8: run() cannot hold FNUZ FP8 K / V on {request.arch} yet "
            "(DeviceArray has no FNUZ element type)"
        )
    return "fp8e4m3"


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
        return {
            "q": (*q_side, self.d_qk),
            "dq": (*q_side, self.d_qk),
            "out": (*q_side, self.d_v),
            "do": (*q_side, self.d_v),
            "k": (*kv_side, self.d_qk),
            "dk": (*kv_side, self.d_qk),
            "v": (*kv_side, self.d_v),
            "dv": (*kv_side, self.d_v),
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


def logical_shapes(spec: AttentionSpec) -> LogicalShapes:
    """The logical array shapes of ``spec``; ``NotImplementedError`` for a
    layout ``run`` cannot take yet."""
    layout = spec.layout
    if not isinstance(layout, str) or layout not in ("bshd", "bhsd"):
        what = layout if isinstance(layout, str) else "explicit strides"
        raise NotImplementedError(f"layout: run() takes bshd / bhsd, not {what}")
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
    )


def _not_runnable(spec: AttentionSpec) -> None:
    """``NotImplementedError`` for a spec feature ``run`` cannot launch yet."""
    for name, on in (("alibi", spec.alibi), ("bias", spec.bias is not None)):
        if on:
            raise NotImplementedError(
                f"{name}: run() does not build {name} inputs yet; explain() covers it"
            )


def _inputs(
    spec: AttentionSpec,
    shapes: LogicalShapes,
    given: Mapping[str, Any],
    dtypes: Mapping[str, str],
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    """Logical inputs (``dtypes`` maps name -> storage type), rounded to their
    storage type: the caller's, else random from ``seed``."""
    rng = np.random.default_rng(int(seed))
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
            values = rng.standard_normal(shape, dtype=np.float32) * _INPUT_STD[name]
        out[name] = _rounded(values, dtype)
    return out


def paged_cache(
    shapes: LogicalShapes, kv: np.ndarray, name: str, page: int
) -> tuple[np.ndarray, np.ndarray]:
    """Logical K or V in a paged cache: ``(cache [B * P, page, H, D], table
    [B, P] int32)``, ``P = ceil(max_kv / page)``, identity block table.

    Zero past each sequence's length: some kernels read a KV tile's trailing
    rows (masked), so they must be finite.
    """
    pages = max(1, -(-shapes.max_kv // page))
    _seq, heads, dim = shapes.side(name)
    cache = np.zeros((shapes.batch, pages * page, heads, dim), dtype=kv.dtype)
    for b in range(shapes.batch):
        cache[b, : shapes.lens_kv[b]] = shapes.rows(kv, name, b)
    table = np.arange(shapes.batch * pages, dtype=np.int32).reshape(shapes.batch, pages)
    return cache.reshape(shapes.batch * pages, page, heads, dim), table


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

        return ArrayInfo(
            shape=self.view_shape,
            strides=self.view_strides,
            dtype=self.dtype,
            element_size=int(host_dtype(self.dtype).itemsize),
            data_ptr=data_ptr,
            device=device,
            backed_elements=int(self.host.size),
        )

    def upload(self):
        """A :class:`~rocke.runtime.DeviceArray` holding the encoded values,
        viewed as ``shape`` / ``strides``."""
        from rocke.runtime.device_array import DeviceArray

        array = DeviceArray(_encode(self.host, self.dtype), self.dtype)
        if self.shape is None:
            return array
        return array.view(self.shape, self.strides)


def _float_buffer(values: np.ndarray, dtype: str, **kw) -> Buffer:
    return Buffer(np.ascontiguousarray(values, dtype=np.float32), dtype, **kw)


def _zeros(shape, dtype: str) -> Buffer:
    return Buffer(np.zeros(tuple(shape), dtype=np.float32), dtype)


def _ints(values, dtype: str = "i32") -> Buffer:
    np_dtype = np.int64 if dtype == "i64" else np.int32
    return Buffer(np.asarray(values, dtype=np_dtype), dtype)


def _fwd_abi(result) -> str:
    """Which buffer builder the dispatched forward candidate takes."""
    from dispatch.attention import UNIFIED_ALGORITHMS

    candidate = result.candidate
    if candidate.algorithm in UNIFIED_ALGORITHMS:
        return "unified_route"
    path = str(getattr(result.spec, "path", "") or "")
    if path in ("2d", "3d") and hasattr(result.spec, "kernel_spec"):
        return "unified_tuned"
    if path == "dense":
        return "dense"
    rdna_prefix = ("attention_rdna", "attention_gfx11", "attention_gfx12")
    if candidate.name.startswith(rdna_prefix) and (
        "wmma_prefill" in candidate.name or "wmma_decode" in candidate.name
    ):
        return "rdna"
    raise NotImplementedError(
        f"run(): no tensor builder for candidate {candidate.name!r} yet; "
        "explain() reports it"
    )


def fwd_buffers(
    abi: str,
    spec: AttentionSpec,
    shapes: LogicalShapes,
    request,
    logical: Mapping[str, np.ndarray],
) -> dict[str, Buffer]:
    """The forward kernel's arguments for ``abi`` (see :func:`_fwd_abi`), on the host."""
    q_type, kv_type = spec.dtype, _kv_dtype(spec, request)
    lse = bool(request.emit_lse)
    layout = str(request.layout)
    bufs: dict[str, Buffer] = {}
    token_major = _token_major(abi, request, shapes)
    # The request's layout is "auto" on band arches, so read paging off the spec.
    if abi == "dense" and (spec.kv_cache is not None or shapes.layout != "bshd"):
        raise NotImplementedError(
            "run(): dense kernels take non-paged bshd (or varlen) tensors"
        )
    if token_major:
        q = shapes.tokens(logical["q"], "q")
        bufs["q"] = _float_buffer(q, q_type)
        bufs["out"] = _zeros((q.shape[0], shapes.heads_q, shapes.d_v), q_type)
        bufs["cu_seqlens_q"] = _ints(shapes.cu_q)
    else:
        bufs["q"] = _float_buffer(logical["q"], q_type)
        bufs["out"] = _zeros(shapes.shape("out"), q_type)
    paged = abi.startswith("unified") or layout == "paged"
    if paged:
        page = int(request.kv_block_size)
        if abi.startswith("unified"):
            from dispatch.attention.common import attention_problem

            page = int(attention_problem(request).block_size)
        k_cache, table = paged_cache(shapes, logical["k"], "k", page)
        v_cache, _ = paged_cache(shapes, logical["v"], "v", page)
        bufs["k"] = _float_buffer(k_cache, kv_type)
        bufs["v"] = _float_buffer(v_cache, kv_type)
        bufs["block_table"] = _ints(table)
        bufs["seqused_k"] = _ints(shapes.lens_kv)
    elif token_major:  # RDNA ragged, dense varlen
        bufs["k"] = _float_buffer(shapes.tokens(logical["k"], "k"), kv_type)
        bufs["v"] = _float_buffer(shapes.tokens(logical["v"], "v"), kv_type)
        name = "cu_seqlens_kv" if abi == "dense" else "cu_seqlens_k"
        bufs[name] = _ints(shapes.cu_kv)
    else:
        bufs["k"] = _float_buffer(logical["k"], kv_type)
        bufs["v"] = _float_buffer(logical["v"], kv_type)
    if lse:
        total_q = sum(shapes.lens_q)
        if _lse_token_rows(abi, shapes):
            bufs["lse"] = _zeros((total_q, shapes.heads_q, 1), "fp32")
        elif token_major:
            bufs["lse"] = _zeros((shapes.heads_q, total_q), "fp32")
        else:
            bufs["lse"] = _zeros((shapes.batch, shapes.heads_q, shapes.max_q), "fp32")
    if "sinks" in logical:
        bufs["sinks"] = _float_buffer(logical["sinks"], q_type)
    return bufs


def _dense_varlen(selected) -> bool:
    """Whether a dense selection's kernel spec takes packed varlen tensors."""
    kernel_spec = getattr(selected, "kernel_spec", selected)
    return bool(getattr(kernel_spec, "varlen", False))


def _token_major(abi: str, request, shapes: LogicalShapes) -> bool:
    """Whether the kernel reads Q / O as packed ``[total, H, D]`` tokens: the
    unified kernels always, RDNA off its dense layout, dense kernels on varlen."""
    if abi.startswith("unified"):
        return True
    if abi == "rdna":
        return str(request.layout) != "dense"
    return abi == "dense" and bool(shapes.varlen)


def _lse_token_rows(abi: str, shapes: LogicalShapes) -> bool:
    """Whether the kernel writes LSE as ``[total_q, Hq, 1]``."""
    return abi.startswith("unified") or (abi == "dense" and bool(shapes.varlen))


def _fwd_outputs(abi, shapes, request, host: Mapping[str, np.ndarray]):
    """Kernel outputs (decoded host arrays) -> logical ``out`` and ``lse``."""
    token_major = _token_major(abi, request, shapes)
    out = shapes.from_tokens(host["out"], "out") if token_major else host["out"]
    lse = host.get("lse")
    if lse is not None:
        if _lse_token_rows(abi, shapes):
            lse = shapes.lse_from_tokens(lse[..., 0])
        elif token_major:
            lse = shapes.lse_from_tokens(lse.T)
    return out, lse


def _bwd_view(shapes: LogicalShapes, buffer_shape) -> tuple[tuple, tuple] | None:
    """``(shape, strides)`` of the ``[B, H, S, D]`` view of a bshd buffer
    (``None``: the buffer is already in the request's order)."""
    if shapes.varlen or shapes.layout == "bhsd":
        return None
    b, s, h, d = buffer_shape
    return (b, h, s, d), (s * h * d, d, h * d, 1)


def bwd_buffers(
    spec: AttentionSpec,
    shapes: LogicalShapes,
    problem,
    logical: Mapping[str, np.ndarray],
) -> dict[str, Buffer]:
    """The general backward's arguments by role, on the host.

    Q / K / V / O / dO / dQ / dK / dV keep their logical buffers and are given
    as ``[B, H, S, D]`` (or THD ``[T, H, D]``) views whose strides are the
    request's (:func:`.tailor_bwd.bwd_strides` of a bshd / bhsd / varlen spec);
    the LSE is laid out in the strides the request's prep reads
    (``_lse_kernarg_strides``); THD adds the token offsets (element offsets of
    each sequence's first row).
    """
    from kernels.common.attention_bwd_plan import _lse_kernarg_strides

    dtype = spec.dtype
    bufs: dict[str, Buffer] = {}
    for role, name in (
        ("q", "q"), ("k", "k"), ("v", "v"), ("o", "out"), ("do", "do"),
        ("dq", "dq"), ("dk", "dk"), ("dv", "dv"),
    ):  # fmt: skip
        values = logical.get(name)
        if values is None:
            values = np.zeros(shapes.shape(name), dtype=np.float32)
        view = _bwd_view(shapes, values.shape)
        shape, strides = (None, None) if view is None else view
        bufs[role] = _float_buffer(values, dtype, shape=shape, strides=strides)
    lb, lh, lt = _lse_kernarg_strides(problem)
    lse = np.asarray(logical["lse"], dtype=np.float32)
    shape, strides = (
        (lse.shape, (lt, lh)) if shapes.varlen else (lse.shape, (lb, lh, lt))
    )
    extent = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    flat = np.zeros(extent, dtype=np.float32)
    np.lib.stride_tricks.as_strided(
        flat, shape=shape, strides=tuple(s * 4 for s in strides)
    )[...] = lse
    bufs["lse"] = Buffer(flat, "fp32", shape=tuple(shape), strides=tuple(strides))
    if shapes.varlen:
        off = "i64" if problem.ragged_offset_dtype == "int64" else "i32"
        for name, cu, role in (
            ("offsets_q", shapes.cu_q, "q"),
            ("offsets_kv", shapes.cu_kv, "k"),
        ):
            token_stride = bufs[role].view_strides[0]
            bufs[name] = _ints([c * token_stride for c in cu], off)
    return bufs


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

    out = {}
    for name, buf in bufs.items():
        dtype = _META_DTYPES[buf.dtype]
        out[name] = TensorMeta(
            shape=buf.view_shape,
            strides=buf.view_strides,
            dtype=dtype,
            nbytes=int(buf.host.size) * ELEM_BYTES[dtype],
        )
    return out


# --------------------------------------------------------------------------
# Launch
# --------------------------------------------------------------------------


class _CudaView:
    """A :class:`DeviceArray` with the torch-style ``device.type`` the RDNA
    bindings check (as ``benchmarks/gfx1151/attention/candidate.py`` does)."""

    device = SimpleNamespace(type="cuda", index=0)
    is_cuda = True

    def __init__(self, array) -> None:
        self._array = array
        self.shape = tuple(array.shape)
        self.dtype = array.dtype
        self.ndim = len(self.shape)

    def stride(self, dim: int | None = None):
        return self._array.stride(dim)

    def data_ptr(self) -> int:
        return self._array.data_ptr()

    def element_size(self) -> int:
        return self._array.element_size()

    def numel(self) -> int:
        return self._array.numel()

    def is_contiguous(self) -> bool:
        return self._array.is_contiguous()


@dataclass(frozen=True)
class DirectionRun:
    """One direction's launch: what ran, how fast and how close.

    ``candidate`` / ``kernels`` name the selection. ``samples_us`` holds one mean
    time per launch per timed batch of ``iters`` launches; ``us`` is their median,
    the first batch discarded when there are several (``None`` when not timed).
    ``max_abs`` is the largest
    error against the float64 reference per output (empty when not checked);
    ``passed`` is ``None`` when not checked. ``outputs`` holds the logical
    inputs as the kernel read them and the outputs, as float32 host arrays.
    """

    direction: str
    candidate: str
    algorithm: str
    path: str
    kernels: tuple[str, ...]
    us: float | None
    max_abs: Mapping[str, float]
    tolerance: float | None
    passed: bool | None
    outputs: Mapping[str, np.ndarray] = field(repr=False, default_factory=dict)
    samples_us: tuple[float, ...] = ()
    mean_err: Mapping[str, float] = field(default_factory=dict)
    rms_err: Mapping[str, float] = field(default_factory=dict)
    tuning_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "candidate": self.candidate,
            "algorithm": self.algorithm,
            "path": self.path,
            "kernels": list(self.kernels),
            "tuning_id": self.tuning_id,
            "us": self.us,
            "samples_us": list(self.samples_us),
            "max_abs": dict(self.max_abs),
            "mean_err": dict(self.mean_err),
            "rms_err": dict(self.rms_err),
            "tolerance": self.tolerance,
            "passed": self.passed,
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
        for _ in range(max(1, batches))
    )
    kept = sorted(samples[1:] if len(samples) > 1 else samples)
    mid = len(kept) // 2
    us = kept[mid] if len(kept) % 2 else (kept[mid - 1] + kept[mid]) / 2
    return us, samples


def _download(arrays, bufs, names) -> dict[str, np.ndarray]:
    from rocke.runtime.device_array import host_values

    return {
        n: _decode(host_values(arrays[n]), bufs[n].dtype) for n in names if n in arrays
    }


def _run_fwd(
    tailored: Tailored,
    shapes: LogicalShapes,
    given: Mapping[str, Any],
    *,
    seed: int,
    iters: int,
    warmup: int,
    batches: int,
) -> DirectionRun:
    from dispatch.attention import dispatch_attention
    from .explain import _kernel_name

    spec, request = tailored.spec, tailored.request
    result = dispatch_attention(request)
    abi = _fwd_abi(result)
    if abi == "dense" and shapes.varlen and not _dense_varlen(result.spec):
        # The dense candidates admit a ragged request but build a non-varlen
        # kernel spec; their runner then refuses cu_seqlens. A dispatch gap.
        raise NotImplementedError(
            f"varlen: {result.candidate.name} selects a non-varlen dense kernel "
            "spec for a varlen request"
        )
    kv_type = _kv_dtype(spec, request)
    names = {"q": spec.dtype, "k": kv_type, "v": kv_type}
    if spec.sinks:
        names["sinks"] = spec.dtype
    logical = _inputs(spec, shapes, given, names, seed=seed)
    bufs = fwd_buffers(abi, spec, shapes, request, logical)
    arrays = {n: b.upload() for n, b in bufs.items()}
    scalars: dict[str, Any] = {"softmax_scale": float(tailored.scale)}
    if spec.softcap is not None:
        scalars["softcap"] = float(spec.softcap)
    if spec.fp8 is not None:
        scalars.update(k_scale=1.0, v_scale=1.0)
    path = str(getattr(result.spec, "path", "") or "")
    close = None
    if abi == "unified_route":
        launch, close = _unified_route_launch(request, shapes, arrays, scalars)
    else:
        launch = _bound_launch(abi, result, request, shapes, arrays, scalars)
    try:
        launch()
        _sync()
        host = _download(arrays, bufs, ("out", "lse"))
        out, lse = _fwd_outputs(abi, shapes, request, host)
        us, samples = _time(launch, iters=iters, warmup=warmup, batches=batches)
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
        kernels=(_kernel_name(result, path),),
        tuning_id=getattr(result.spec, "tuning_id", None) or None,
        us=us,
        samples_us=samples,
        max_abs={},
        tolerance=None,
        passed=None,
        outputs=outputs,
    )


def _unified_problem(request, total_q: int):
    from dispatch.attention.common import attention_problem

    return dataclasses.replace(attention_problem(request), total_q=int(total_q))


def _unified_route_launch(request, shapes, arrays, scalars):
    """``(launch, close)`` for the production unified route
    (``run_unified_attention_torch``, ``backend="auto"``), as hipDNN's SDPA
    binding launches it.

    When that route takes split-KV (``auto_launch_path`` is ``"3d"``), the
    execution is prepared once (``prepare_unified_attention_torch``), as
    production callers and the decode benchmark do, so timed launches reuse its
    workspace instead of allocating and zero-filling one per call. ``close``
    releases it; call it after the last launch.
    """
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
        "stream": 0,
    }
    if auto_launch_path(problem, request.arch) == "3d":
        execution = prepare_unified_attention_torch(**arguments)
        return (lambda: execution.launch()), execution.close

    def launch() -> None:
        run_unified_attention_torch(**arguments)

    return launch, None


def _bound_launch(abi, result, request, shapes, arrays, scalars):
    """A candidate's own ``bind_torch`` over the uploaded arrays."""
    tensors: dict[str, Any] = dict(arrays)
    kwargs = dict(scalars, stream=0)
    if abi == "unified_tuned":
        tensors["problem"] = _unified_problem(request, sum(shapes.lens_q))
    elif abi == "rdna":
        tensors = {n: _CudaView(a) for n, a in arrays.items()}
    elif abi == "dense":
        kwargs["scale"] = kwargs.pop("softmax_scale")
        kwargs.pop("softcap", None)
    binding = result.bind_torch(tensors, **kwargs)

    def launch() -> None:
        binding.launch(stream=0)

    return launch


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
) -> DirectionRun:
    from dispatch.attention_bwd.registry import (
        check_attention_bwd_tensors,
        dispatch_attention_bwd,
        launch_attention_bwd,
    )
    from kernels.common.attention_bwd_run import WORKSPACE_ALIGN
    from rocke.runtime.device_array import DeviceArray

    spec, request = tailored.spec, tailored.request
    if request.paged:
        raise NotImplementedError("kv_cache: run() does not launch paged backward yet")
    have = dict(fwd.outputs) if fwd is not None else {}
    have.update({k: v for k, v in given.items() if v is not None})
    dtype = spec.dtype
    logical = _inputs(
        spec, shapes, have, {"q": dtype, "k": dtype, "v": dtype, "do": dtype},
        seed=seed + 1,
    )  # fmt: skip
    if have.get("out") is None or have.get("lse") is None:
        o, lse = _reference_fwd(spec, shapes, logical, tailored.scale)
        have.setdefault("out", shapes.from_tokens(o.astype(np.float32), "out"))
        have.setdefault("lse", shapes.lse_from_tokens(lse.astype(np.float32)))
    for name in ("out", "lse"):
        got = np.asarray(have[name], dtype=np.float32)
        if got.shape != shapes.shape(name):
            raise ValueError(
                f"tensors[{name!r}]: shape {got.shape}, want {shapes.shape(name)}"
            )
    logical["out"] = _rounded(np.asarray(have["out"], np.float32), dtype)
    logical["lse"] = np.asarray(have["lse"], dtype=np.float32)
    bufs = bwd_buffers(spec, shapes, request.problem, logical)
    result = dispatch_attention_bwd(request)
    check_attention_bwd_tensors(result, bwd_tensor_meta(bufs))
    arrays = {n: b.upload() for n, b in bufs.items()}
    ws_bytes = int(result.spec.workspace_bytes)
    workspace = DeviceArray.zeros((ws_bytes + WORKSPACE_ALIGN,), "u8")
    base = workspace.data_ptr()
    ws_ptr = base + (-base) % WORKSPACE_ALIGN
    ptrs = {n: int(a.data_ptr()) for n, a in arrays.items()}
    cache: dict = {}
    launched: list = []

    def launch() -> None:
        launched[:] = launch_attention_bwd(
            result,
            tensors=ptrs,
            workspace=ws_ptr,
            workspace_size=ws_bytes,
            stream=0,
            cache=cache,
        )

    launch()
    _sync()
    grads = {}
    for name, role in (("dq", "dq"), ("dk", "dk"), ("dv", "dv")):
        values = _decode(_raw_view(arrays[role]), bufs[role].dtype)
        if not (shapes.varlen or shapes.layout == "bhsd"):
            values = values.transpose(0, 2, 1, 3)  # [B, H, S, D] -> bshd
        grads[name] = np.ascontiguousarray(values)
    us, samples = _time(launch, iters=iters, warmup=warmup, batches=batches)
    return DirectionRun(
        direction="bwd",
        candidate=result.candidate.name,
        algorithm=result.candidate.algorithm,
        path=result.candidate.algorithm,
        kernels=tuple(str(k) for k in launched),
        us=us,
        samples_us=samples,
        max_abs={},
        tolerance=None,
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
    """The spec's mask as :func:`rocke.numeric.sdpa_reference` bounds.

    The reference's ``left = W`` keeps ``W + 1`` keys; the spec's ``left = L``
    keeps ``L`` (the diagonal included), so ``W = L - 1``.
    """
    mask = spec.mask
    if mask.type == "none":
        return {"left_bound": -1, "right_bound": -1, "top_left": True}
    left = -1 if mask.left is None else int(mask.left) - 1
    right = 0 if mask.type == "causal" else (-1 if mask.right is None else mask.right)
    return {
        "left_bound": left,
        "right_bound": int(right),
        "top_left": mask.align == "top_left",
    }


def _reference_fwd(spec, shapes, logical, scale):
    """Float64 ``(O [Tq, Hq, Dv], LSE [Tq, Hq])`` of the logical inputs."""
    from rocke.numeric.sdpa_reference import sdpa_reference

    sinks = logical.get("sinks")
    return sdpa_reference(
        shapes.tokens(logical["q"], "q"),
        shapes.tokens(logical["k"], "k"),
        shapes.tokens(logical["v"], "v"),
        scale=scale,
        q_offsets=shapes.cu_q,
        kv_offsets=shapes.cu_kv,
        softcap=0.0 if spec.softcap is None else float(spec.softcap),
        sinks=None if sinks is None else np.asarray(sinks, np.float64),
        **reference_band(spec),
    )


def max_abs_error(got: np.ndarray, want: np.ndarray) -> float:
    """Largest ``|got - want|`` over the reference's finite cells; ``inf`` when
    a cell the reference leaves non-finite (an empty row's ``-inf`` LSE) is
    finite in ``got``, or a finite reference cell is not."""
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    finite = np.isfinite(want)
    if (np.isfinite(got) != finite).any():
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


def _checked(
    run: DirectionRun, pairs: Mapping[str, tuple[np.ndarray, np.ndarray]], tol: float
) -> DirectionRun:
    stats = {name: error_stats(got, want) for name, (got, want) in pairs.items()}
    return dataclasses.replace(
        run,
        max_abs={n: s[0] for n, s in stats.items()},
        mean_err={n: s[1] for n, s in stats.items()},
        rms_err={n: s[2] for n, s in stats.items()},
        tolerance=tol,
        passed=all(s[0] <= tol for s in stats.values()),
    )


def _check_fwd(spec, shapes, run: DirectionRun, scale) -> DirectionRun:
    out = run.outputs
    o_ref, lse_ref = _reference_fwd(spec, shapes, out, scale)
    pairs = {"out": (shapes.tokens(out["out"], "out"), o_ref)}
    if "lse" in out:
        pairs["lse"] = (shapes.lse_tokens(out["lse"]), lse_ref)
    return _checked(run, pairs, default_tolerance(spec, "fwd"))


def _check_bwd(spec, shapes, run: DirectionRun, scale) -> DirectionRun:
    from rocke.numeric.sdpa_reference import sdpa_reference_bwd

    out = run.outputs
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
        **reference_band(spec),
    )
    pairs = {
        name: (shapes.tokens(out[name], name), want)
        for name, want in (("dq", ref.dq), ("dk", ref.dk), ("dv", ref.dv))
    }
    return _checked(run, pairs, default_tolerance(spec, "bwd"))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def run(
    spec: AttentionSpec,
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
) -> dict[str, DirectionRun]:
    """Launch every direction ``spec`` runs; ``{"fwd": ..., "bwd": ...}``.

    ``tensors`` are logical host arrays by name (module table); missing inputs
    are random from ``seed`` (else ``spec.inputs.seed``, else 0). ``check``
    compares the outputs against the float64 reference; ``iters > 0`` also
    times ``batches`` batches of ``iters`` launches after ``warmup``.
    ``directions`` (default: every block the spec has) picks the ones to run; a
    backward run without the forward uses the reference forward's O and LSE.
    Raises :class:`SpecError` when a
    direction is declined (the reason ``explain`` gives) and
    ``NotImplementedError`` for a spec feature ``run`` cannot launch yet.
    """
    from .explain import explain

    _not_runnable(spec)
    shapes = logical_shapes(spec)
    if seed is None:
        seed = spec.inputs.seed if spec.inputs and spec.inputs.seed is not None else 0
    given = dict(tensors or {})
    wanted = set(spec.directions if directions is None else directions)
    unknown = wanted - set(spec.directions)
    if unknown:
        raise SpecError("directions", f"{sorted(unknown)}: the spec has no such block")
    for direction, info in explain(spec, arch=arch, num_cus=num_cus).items():
        if direction in wanted and not info["supported"]:
            raise SpecError(direction, info["reason"])
    tailored = {
        d: t for d, t in tailor(spec, arch=arch, num_cus=num_cus).items() if d in wanted
    }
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
        )
        if check:
            res = _check_fwd(spec, shapes, res, tailored["fwd"].scale)
        results["fwd"] = res
    if "bwd" in tailored:
        res = _run_bwd(
            tailored["bwd"], shapes, given, results.get("fwd"),
            seed=seed, iters=iters, warmup=warmup, batches=batches,
        )  # fmt: skip
        if check:
            res = _check_bwd(spec, shapes, res, tailored["bwd"].scale)
        results["bwd"] = res
    return results
