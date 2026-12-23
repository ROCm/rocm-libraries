# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared half of the bf16 weight-absorbed MLA decode family.

The arch main kernels (``mla_decode_gfx942`` / ``mla_decode_gfx950``), the merge
kernel (``mla_decode_merge``), the host runner and the dispatch plan all build on
this one module, so the kernel ABI and the work-assignment arithmetic cannot
drift between them.

**Problem.** One latent KV head, ``H`` query heads, query length 1. Per batch row
``b`` the kernel reads ``len_b`` KV rows of 576 bf16 (512 nope + 64 rope, 1152 B,
page size 1, addressed through ``kv_indices``), ``S = q . K^T`` over 576 dims,
softmax over tokens, ``O = P . V`` with ``V = K[:, :512]``. Outputs: ``out`` bf16
``[B, H, 512]`` and ``lse`` f32 ``[B, H]`` (natural log, ``sm_scale`` applied,
``lse = ln(sum_t exp(sm_scale * s_t))``). An empty sequence gives ``out = 0``,
``lse = -inf``.

**Kernel ABI** (:data:`MLA_DECODE_ARGS`, fixed order)::

    q, kv, kv_indptr, kv_indices, out, lse, part_o, part_lse,
    sm_scale (f32), kv_row_stride (i32, elements), num_batches (i32),
    num_splits (i32: S for route split, P for route streamk)

``kv`` row ``r`` starts at element ``r * kv_row_stride``; ``kv_row_stride * 2``
must be a multiple of 16 bytes. The table drives both ``b.param`` and the host
launch signature.

**Partials.** ``part_o`` ``[slots, H, 512]`` (each ``O`` normalised by its own
``l``; f32, or bf16 rounded to nearest even when ``spec.partial_dtype == "bf16"``,
which halves the partial traffic of the merge) and ``part_lse`` f32 ``[slots, H]``
(natural log, ``sm_scale`` applied; always f32; the kernel ABI declares ``part_o``
with the spec's dtype, :func:`mla_decode_args`).
An empty token range writes ``part_lse = -inf``; ``part_o`` of such a slot is
never read. A ``direct`` workgroup (its range is the whole batch row) writes
``out`` / ``lse`` itself and no partial; a ``direct`` workgroup with an empty
range (``len_b == 0``) writes ``out = 0``, ``lse = -inf``.

**Route split.** Grid ``(head_groups, B, S)``. Split ``s`` of batch ``b`` covers
the token range ``[min(s * chunk_b, len_b), min((s + 1) * chunk_b, len_b))``
with ``chunk_b = roundup(ceil(len_b / S), BN) = ceil(len_b / (S * BN)) * BN``
(the two forms are equal: nested ceiling divisions compose). Every split but the
last non-empty one is a whole number of ``BN``-token tiles, trailing splits may
be empty. Slot of ``(b, s)`` is ``b * S + s``. ``S == 1`` makes every workgroup
``direct`` and the merge kernel is not launched.

**Route streamk** (persistent, planner free). Grid ``(head_groups, P, 1)``;
workgroup ``p`` (``wg``) owns a share of the batch rows' KV tiles taken as one
global tile sequence. With ``tiles_b = ceil(len_b / BN)``, ``Tb`` the tiles of the
rows before ``b`` and ``T`` the total, ``wg`` takes the global tile range
``[g0, g1) = [floor(wg * T / P), floor((wg + 1) * T / P))`` and walks the rows it
overlaps in order (:func:`emit_stream_segments`; every workgroup scans
``kv_indptr`` itself, there is no planner kernel). Per overlapped non-empty row the
segment is tiles ``[max(Tb, g0), min(Tb + tiles_b, g1))``, as the token range
``[(s0 - Tb) * BN, min(len_b, (s1 - Tb) * BN))``.

* A segment that is the whole row is ``direct`` (writes ``out`` / ``lse``).
* Any other segment is a partial in slot ``2 * wg + which``: ``which = 0`` when the
  row started strictly before ``g0`` (it continues an earlier workgroup's row),
  else ``1`` (it starts the row and runs into the next workgroup). A workgroup has
  at most one segment of each kind, so the slots never collide.
* A row of length 0 has no tiles. It is a ``direct`` segment with an empty range
  (writes ``out = 0``, ``lse = -inf``) owned by the workgroup whose position range
  contains ``Tb``: ``[g0, g1)``, and for the last workgroup ``[g0, T]``.

A split row's first tile lies in workgroup ``pf = owner(Tb)`` and its last in
``pl = owner(Tb + tiles_b - 1)`` with ``owner(x) = ceil((x + 1) * P / T) - 1``; the
row needs the merge kernel iff ``pf != pl``, and its slots are
``{2 * pf + 1} U {2 * p : pf < p <= pl, g0(p) < g1(p)}`` (:func:`stream_merge_slots`;
a workgroup with an empty tile range, possible when ``P > T``, writes nothing and
is skipped).
:func:`stream_segments` is the Python model of the walk. Index products
``(wg + 1) * T`` and ``(x + 1) * P`` must stay below 2**31
(:func:`stream_index_extent_ok`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import ceil

from rocke.core.ir import BF16, F32, I32, IRBuilder, PtrType, Value
from rocke.helpers.attention_fwd_ext import LN2, LOG2E
from rocke.helpers.spec import SignatureBuilder

__all__ = [  # noqa: RUF022 -- grouped by section, as in the module
    "QK_DIM",
    "V_DIM",
    "ROPE_DIM",
    "ROW_BYTES",
    "MAX_LAZY_TAU",
    "LOG2E",
    "LN2",
    "IrIndex",
    "loaded_llvm_major",
    "lse_from_log2_state",
    "ARCHS",
    "ROUTES",
    "PARTIAL_DTYPES",
    "ARCH_PARTIAL_DTYPES",
    "partial_dtype_bytes",
    "PART_LSE_DTYPE_BYTES",
    "MlaDecodeSpec",
    "DecodeArg",
    "MLA_DECODE_ARGS",
    "mla_decode_args",
    "mla_decode_signature",
    "DecodeParams",
    "declare_args",
    "declare_decode_params",
    "open_decode_kernel",
    "SplitWork",
    "emit_split_work",
    "RouteWork",
    "enter_route_work",
    "pinned_lane",
    "leave_route_work",
    "split_chunk",
    "split_ranges",
    "num_partial_slots",
    "workspace_bytes",
    "decode_grid",
    "decode_block",
    "StreamSegment",
    "SegmentWork",
    "emit_stream_segments",
    "stream_tiles",
    "stream_bounds",
    "stream_owner",
    "stream_segments",
    "stream_merge_slots",
    "stream_index_extent_ok",
]

QK_DIM = 576
V_DIM = 512
ROPE_DIM = 64
ROW_BYTES = QK_DIM * 2

ARCHS = ("gfx942", "gfx950")
ROUTES = ("split", "streamk")
#: Storage dtypes of ``part_o`` (``part_lse`` is always f32), and the ones each arch's main
#: kernel epilogue writes (a kernel opts in by listing its arch's dtype here).
PARTIAL_DTYPES = ("f32", "bf16")
ARCH_PARTIAL_DTYPES = {"gfx942": ("f32", "bf16"), "gfx950": ("f32", "bf16")}
PART_LSE_DTYPE_BYTES = 4  # part_lse is f32


def partial_dtype_bytes(dtype: str) -> int:
    """Bytes per element of ``part_o`` stored as ``dtype``."""
    if dtype not in PARTIAL_DTYPES:
        raise ValueError(f"partial_dtype={dtype!r}, expected one of {PARTIAL_DTYPES}")
    return 4 if dtype == "f32" else 2


# Per-arch defaults: tokens per step (one MFMA tile of keys) and LDS ring depth.
_ARCH_BLOCK_N = {"gfx942": 16, "gfx950": 32}
_ARCH_KV_SLOTS = {"gfx942": 3, "gfx950": 4}

_WAVE_SIZE = 64
# ``LOG2E`` and ``LN2`` (log2(e) and ln(2) at double precision: the exp2-domain softmax scale and the
# lse conversion ``lse = m * LN2 + ln(l)`` for ``m`` in the log2 domain) are imported above from the
# attention helpers; the arch kernels and the merge kernel take them from this module, so there is
# one definition for the IR and for :func:`lse_from_log2_state`.

_ALLOWED_HPW = (16, 32)
_ALLOWED_WAVES = (1, 2, 4, 8)
#: ``lazy_tau`` upper bound: the kernels hold ``exp2(s - m_stale)``, up to ``2^tau``, in fp32 and
#: accumulate ``l`` and ``O`` at that scale; ``2^128`` alone overflows, and the row sums and the
#: values of V need headroom below that.
MAX_LAZY_TAU = 64.0


def loaded_llvm_major() -> int | None:
    """LLVM major of the compiler the next compile uses (``None``: not queryable)."""
    from rocke.runtime.comgr import loaded_compiler_info

    info = loaded_compiler_info()
    return info.llvm_version[0] if info is not None and info.llvm_version else None


class IrIndex:
    """An i32 IR value with Python's integer operators, so that one expression gives both the
    model (plain ``int``) and the emitted address arithmetic.

    The layout functions of the arch kernels (``swizzle``, ``nope_elem``, ``rope_xor``) are
    written with ``+ * // % & ^`` only. Called with ints they are the Python model the LDS tests
    read; called with ``IrIndex`` operands the emitter gets the same expression as IR, so the test
    covers what the kernel emits. Each operator emits one op (``add``, ``mul``, ``div``, ``mod``,
    ``land``, ``xor``) in evaluation order, with an ``int`` operand as an i32 constant on the right.
    """

    __slots__ = ("b", "value")

    def __init__(self, b: IRBuilder, value: Value) -> None:
        self.b = b
        self.value = value

    def _rhs(self, other: IrIndex | int) -> Value:
        return other.value if isinstance(other, IrIndex) else self.b.const_i32(other)

    def __add__(self, other: IrIndex | int) -> IrIndex:
        return IrIndex(self.b, self.b.add(self.value, self._rhs(other)))

    def __mul__(self, other: IrIndex | int) -> IrIndex:
        return IrIndex(self.b, self.b.mul(self.value, self._rhs(other)))

    def __floordiv__(self, other: IrIndex | int) -> IrIndex:
        return IrIndex(self.b, self.b.div(self.value, self._rhs(other)))

    def __mod__(self, other: IrIndex | int) -> IrIndex:
        return IrIndex(self.b, self.b.mod(self.value, self._rhs(other)))

    def __and__(self, other: IrIndex | int) -> IrIndex:
        return IrIndex(self.b, self.b.land(self.value, self._rhs(other)))

    def __xor__(self, other: IrIndex | int) -> IrIndex:
        return IrIndex(self.b, self.b.xor(self.value, self._rhs(other)))


@dataclass(frozen=True)
class MlaDecodeSpec:
    """One decode kernel configuration (both routes, both archs).

    ``block_n`` / ``kv_slots`` of 0 select the arch default; read the effective
    values through :meth:`bn` / :meth:`slots`. A new knob is a new field here; its
    default must keep every existing :meth:`kernel_name` unchanged.

    ``lazy_tau`` is in ``[0, MAX_LAZY_TAU]`` and must print exactly with ``%g`` (it is part of the
    kernel name, so two different values never share a symbol).
    """

    arch: str
    num_heads: int
    heads_per_wave: int = 16
    waves: int = 4
    block_n: int = 0
    kv_slots: int = 0
    route: str = "split"
    lazy_tau: float = 0.0
    kv_nt: bool = (
        False  # non-temporal cache policy of the KV loads (gfx942; ignored by gfx950)
    )
    partial_dtype: str = "f32"  # storage dtype of part_o (see ARCH_PARTIAL_DTYPES)

    def __post_init__(self) -> None:
        if self.arch not in ARCHS:
            raise ValueError(f"arch={self.arch!r}, expected one of {ARCHS}")
        if self.route not in ROUTES:
            raise ValueError(f"route={self.route!r}, expected one of {ROUTES}")
        if self.heads_per_wave not in _ALLOWED_HPW:
            raise ValueError(
                f"heads_per_wave={self.heads_per_wave}, expected one of {_ALLOWED_HPW}"
            )
        if self.waves not in _ALLOWED_WAVES:
            raise ValueError(f"waves={self.waves}, expected one of {_ALLOWED_WAVES}")
        if self.num_heads <= 0 or self.num_heads % 16:
            raise ValueError(
                f"num_heads={self.num_heads} must be a positive multiple of 16"
            )
        hpwg = self.heads_per_wg()
        if self.num_heads % hpwg:
            raise ValueError(
                f"num_heads={self.num_heads} is not a multiple of waves * "
                f"heads_per_wave = {hpwg}"
            )
        if self.block_n < 0 or self.block_n % 16:
            raise ValueError(f"block_n={self.block_n} must be 0 or a multiple of 16")
        if self.kv_slots < 0 or self.kv_slots == 1:
            raise ValueError(f"kv_slots={self.kv_slots} must be 0 or >= 2")
        if not 0.0 <= self.lazy_tau <= MAX_LAZY_TAU:
            raise ValueError(
                f"lazy_tau={self.lazy_tau} must be in [0, {MAX_LAZY_TAU:g}]"
            )
        if float(f"{self.lazy_tau:g}") != self.lazy_tau:
            raise ValueError(
                f"lazy_tau={self.lazy_tau!r} is not exactly representable with 6 "
                "significant digits (the kernel name encodes it)"
            )
        if self.partial_dtype not in ARCH_PARTIAL_DTYPES[self.arch]:
            raise ValueError(
                f"partial_dtype={self.partial_dtype!r}: the {self.arch} kernel writes "
                f"{ARCH_PARTIAL_DTYPES[self.arch]}"
            )

    def heads_per_wg(self) -> int:
        """Heads one workgroup owns: ``waves * heads_per_wave``."""
        return self.waves * self.heads_per_wave

    def head_groups(self) -> int:
        """Workgroups per (batch, split) along the head dimension."""
        return self.num_heads // self.heads_per_wg()

    def bn(self) -> int:
        """Tokens per step (``block_n``, or the arch default)."""
        return self.block_n or _ARCH_BLOCK_N[self.arch]

    def slots(self) -> int:
        """LDS ring depth in KV tiles (``kv_slots``, or the arch default)."""
        return self.kv_slots or _ARCH_KV_SLOTS[self.arch]

    def threads(self) -> int:
        """Workgroup size."""
        return _WAVE_SIZE * self.waves

    def kernel_name(self) -> str:
        """Stable kernel symbol; encodes only the knobs that differ from the default.

        Effective values are compared, so ``block_n=0`` and the arch default
        ``block_n`` name the same kernel.
        """
        name = f"mla_decode_{self.route}_{self.arch}_h{self.num_heads}"
        if self.heads_per_wave != 16:
            name += f"_hpw{self.heads_per_wave}"
        if self.waves != 4:
            name += f"_w{self.waves}"
        if self.bn() != _ARCH_BLOCK_N[self.arch]:
            name += f"_bn{self.bn()}"
        if self.slots() != _ARCH_KV_SLOTS[self.arch]:
            name += f"_s{self.slots()}"
        if self.lazy_tau:
            name += f"_tau{self.lazy_tau:g}".replace(".", "p")
        if self.kv_nt:
            name += "_nt"
        if self.partial_dtype != "f32":
            name += f"_p{self.partial_dtype}"
        return name


# ---------------------------------------------------------------------------
# Kernel ABI
# ---------------------------------------------------------------------------

_IR_DTYPES = {"bf16": BF16, "f32": F32, "i32": I32}
_ROLES = ("out", "in", "index", "scalar")


@dataclass(frozen=True)
class DecodeArg:
    """One kernel argument.

    ``role`` fixes the LLVM attributes, as for the prefill ``KernelArg``: ``out``
    is a write-only and ``in`` a read-only tensor (both ``noalias``, 16 B
    aligned); ``index`` a read-only i32 table (4 B aligned, ``noalias`` on
    request so the backend may fetch it with scalar loads); ``scalar`` a by-value
    scalar.
    """

    name: str
    dtype: str
    role: str

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise ValueError(
                f"{self.name}: role={self.role!r}, expected one of {_ROLES}"
            )
        if self.dtype not in _IR_DTYPES:
            raise ValueError(
                f"{self.name}: dtype={self.dtype!r}, expected one of {tuple(_IR_DTYPES)}"
            )


def mla_decode_args(partial_dtype: str = "f32") -> tuple[DecodeArg, ...]:
    """The main kernel's arguments in ABI order; ``part_o`` has the dtype ``partial_dtype``."""
    partial_dtype_bytes(partial_dtype)  # validates
    return (
        DecodeArg("q", "bf16", "in"),
        DecodeArg("kv", "bf16", "in"),
        DecodeArg("kv_indptr", "i32", "index"),
        DecodeArg("kv_indices", "i32", "index"),
        DecodeArg("out", "bf16", "out"),
        DecodeArg("lse", "f32", "out"),
        DecodeArg("part_o", partial_dtype, "out"),
        DecodeArg("part_lse", "f32", "out"),
        DecodeArg("sm_scale", "f32", "scalar"),
        DecodeArg("kv_row_stride", "i32", "scalar"),
        DecodeArg("num_batches", "i32", "scalar"),
        DecodeArg("num_splits", "i32", "scalar"),
    )


#: The ABI of a spec with f32 partials (the default).
MLA_DECODE_ARGS: tuple[DecodeArg, ...] = mla_decode_args("f32")


def mla_decode_signature(spec: MlaDecodeSpec | None = None) -> list[dict]:
    """Host launch signature (kernarg packing) of the main kernel.

    Only the dtype of ``part_o`` depends on ``spec`` (``spec.partial_dtype``).
    """
    sig = SignatureBuilder()
    for a in mla_decode_args(spec.partial_dtype if spec is not None else "f32"):
        if a.role == "scalar":
            sig.scalar(a.name, a.dtype)
        else:
            sig.ptr(a.name, a.dtype)
    return sig.build()


@dataclass(slots=True)
class DecodeParams:
    """The declared kernel argument values, one field per :func:`mla_decode_args` name."""

    q: Value
    kv: Value
    kv_indptr: Value
    kv_indices: Value
    out: Value
    lse: Value
    part_o: Value
    part_lse: Value
    sm_scale: Value
    kv_row_stride: Value
    num_batches: Value
    num_splits: Value


def declare_args(
    b: IRBuilder, args: Sequence[DecodeArg], *, index_noalias: bool
) -> dict[str, Value]:
    """Declare ``args`` on ``b`` in order; returns ``{arg.name: value}``.

    The roles set the LLVM attributes (see :class:`DecodeArg`); ``index_noalias``
    applies to the ``index`` role.
    """
    vals: dict[str, Value] = {}
    for a in args:
        t = _IR_DTYPES[a.dtype]
        if a.role == "out":
            v = b.param(
                a.name, PtrType(t, "global"), noalias=True, writeonly=True, align=16
            )
        elif a.role == "in":
            v = b.param(
                a.name, PtrType(t, "global"), noalias=True, readonly=True, align=16
            )
        elif a.role == "index":
            na = {"noalias": True} if index_noalias else {}
            v = b.param(a.name, PtrType(t, "global"), readonly=True, align=4, **na)
        else:
            v = b.param(a.name, t)
        vals[a.name] = v
    return vals


def declare_decode_params(
    b: IRBuilder, spec: MlaDecodeSpec, *, index_noalias: bool = True
) -> DecodeParams:
    """Declare the main kernel's parameters on ``b`` in ABI order.

    ``index_noalias`` marks ``kv_indptr`` / ``kv_indices`` ``noalias`` so the
    backend may load them with scalar loads (never written by any kernel here).
    """
    return DecodeParams(
        **declare_args(
            b, mla_decode_args(spec.partial_dtype), index_noalias=index_noalias
        )
    )


def open_decode_kernel(
    spec: MlaDecodeSpec, *, index_noalias: bool = True
) -> tuple[IRBuilder, DecodeParams]:
    """New builder named :meth:`MlaDecodeSpec.kernel_name`, sized to ``spec.threads()``."""
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads()
    return b, declare_decode_params(b, spec, index_noalias=index_noalias)


# ---------------------------------------------------------------------------
# Route split: work assignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitWork:
    """Work of one (batch, split) workgroup, all i32 except ``direct`` (i1)."""

    batch: Value
    kv_row0: Value  # index into kv_indices where the batch starts
    t0: Value  # token range [t0, t1) within the batch; empty when t0 == t1
    t1: Value
    len_b: Value
    slot: Value  # batch * S + split
    direct: Value  # S == 1: the workgroup covers the whole batch row


def emit_split_work(
    b: IRBuilder, p: DecodeParams, spec: MlaDecodeSpec, batch: Value, split: Value
) -> SplitWork:
    """Emit the route-split range arithmetic (the IR twin of :func:`split_ranges`).

    ``batch`` and ``split`` are i32 values (``block_id_y`` / ``block_id_z``).
    ``len_b`` is read from ``kv_indptr``. ``chunk = ceil(len_b / (S * BN)) * BN``.
    """
    if spec.route != "split":
        raise ValueError(f"emit_split_work serves route 'split', not {spec.route!r}")
    one = b.const_i32(1)
    bn = b.const_i32(spec.bn())
    kv_row0 = b.global_load_i32(p.kv_indptr, batch)
    row_end = b.global_load_i32(p.kv_indptr, b.add(batch, one))
    len_b = b.sub(row_end, kv_row0)
    step = b.mul(p.num_splits, bn)
    tiles_per_split = b.div(b.sub(b.add(len_b, step), one), step)
    chunk = b.mul(tiles_per_split, bn)
    t0_raw = b.mul(split, chunk)
    t1_raw = b.add(t0_raw, chunk)
    t0 = b.select(b.cmp_lt(t0_raw, len_b), t0_raw, len_b)
    t1 = b.select(b.cmp_lt(t1_raw, len_b), t1_raw, len_b)
    slot = b.add(b.mul(batch, p.num_splits), split)
    direct = b.cmp_eq(p.num_splits, one)
    return SplitWork(
        batch=batch,
        kv_row0=kv_row0,
        t0=t0,
        t1=t1,
        len_b=len_b,
        slot=slot,
        direct=direct,
    )


# ---------------------------------------------------------------------------
# Python model (tests, runner, merge, plan)
# ---------------------------------------------------------------------------


def split_chunk(len_b: int, num_splits: int, bn: int) -> int:
    """Tokens per split of a batch row of ``len_b`` tokens: ``roundup(ceil(len_b / S), BN)``."""
    if num_splits < 1 or bn < 1 or len_b < 0:
        raise ValueError(f"split_chunk(len_b={len_b}, S={num_splits}, bn={bn})")
    return ceil(len_b / (num_splits * bn)) * bn


def split_ranges(lens: Sequence[int], S: int, bn: int) -> list[list[tuple[int, int]]]:
    """Per batch, per split ``(t0, t1)`` token range; empty splits have ``t0 == t1``.

    Exactly what :func:`emit_split_work` computes: the splits are contiguous, in
    order, cover ``[0, len_b)`` once, and every range start is a multiple of ``bn``.
    """
    out: list[list[tuple[int, int]]] = []
    for n in lens:
        chunk = split_chunk(n, S, bn)
        out.append([(min(s * chunk, n), min((s + 1) * chunk, n)) for s in range(S)])
    return out


# ---------------------------------------------------------------------------
# Route streamk: work assignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentWork:
    """One (workgroup, batch row) segment of route streamk, as IR values.

    All i32 except ``direct`` (i1). ``kv_row0`` is the row's offset in
    ``kv_indices``; ``[t0, t1)`` its token range (empty for a length-0 row);
    ``slot`` the partial slot (``2 * wg + which``), meaningful when not ``direct``.
    """

    batch: Value
    kv_row0: Value
    t0: Value
    t1: Value
    len_b: Value
    slot: Value
    direct: Value


#: Rows of ``kv_indptr`` one step of :func:`_scan_rows` reads with a single scalar load.
_SCAN_BLOCK = 8


def _scan_rows(
    b: IRBuilder,
    p: DecodeParams,
    bn: Value,
    carried: Sequence[Value],
    step: Callable[[list[Value], Value, Value], list[Value]],
    tag: str,
) -> tuple[Value, list[Value]]:
    """Fold ``step`` over the batch rows in order, reading ``kv_indptr`` ``_SCAN_BLOCK`` rows at a time.

    ``step(carried, tb, te)`` sees the tiles before the row (``tb``) and through it (``te``) and returns
    the new carried values. Returns ``(T, carried)``: the tiles of all rows and the final carried values.
    Every value is wave uniform and the loads are scalar loads, one per block instead of one per row,
    so the scan costs ``ceil(B / _SCAN_BLOCK)`` load round trips and no vector register. A tail of
    fewer rows than a block goes row by row.
    """
    c0, one = b.const_i32(0), b.const_i32(1)
    blk = b.const_i32(_SCAN_BLOCK)
    B = p.num_batches

    def tiles_of(n: Value) -> Value:
        return b.div(b.sub(b.add(n, bn), one), bn)

    full = b.div(B, blk)
    names = [(f"sk_{tag}_pre", c0)] + [
        (f"sk_{tag}_c{i}", v) for i, v in enumerate(carried)
    ]
    blocks = b.scf_for_iter(c0, full, one, names, iv_name=f"sk_{tag}_blk")
    with blocks as (k, state):
        pre, acc = state[0], list(state[1:])
        base = b.mul(k, blk)
        xs = b.global_load_vN(p.kv_indptr, base, I32, _SCAN_BLOCK, align=4)
        x_end = b.global_load_i32(p.kv_indptr, b.add(base, blk))
        for j in range(_SCAN_BLOCK):
            lo = b.vec_extract(xs, j)
            hi = b.vec_extract(xs, j + 1) if j + 1 < _SCAN_BLOCK else x_end
            te = b.add(pre, tiles_of(b.sub(hi, lo)))
            acc = step(acc, pre, te)
            pre = te
        b.scf_yield(pre, *acc)
    names = [(f"sk_{tag}_tpre", blocks.results[0])] + [
        (f"sk_{tag}_t{i}", v) for i, v in enumerate(blocks.results[1:])
    ]
    tail = b.scf_for_iter(b.mul(full, blk), B, one, names, iv_name=f"sk_{tag}_row")
    with tail as (i, state):
        pre, acc = state[0], list(state[1:])
        lo = b.global_load_i32(p.kv_indptr, i)
        hi = b.global_load_i32(p.kv_indptr, b.add(i, one))
        te = b.add(pre, tiles_of(b.sub(hi, lo)))
        b.scf_yield(te, *step(acc, pre, te))
    return tail.results[0], list(tail.results[1:])


@contextmanager
def emit_stream_segments(
    b: IRBuilder, p: DecodeParams, spec: MlaDecodeSpec, wg: Value
) -> Iterator[SegmentWork]:
    """Emit the route-streamk segment walk of workgroup ``wg`` (the IR twin of :func:`stream_segments`).

    A context manager: the ``with`` body is emitted once, inside a loop over the
    batch rows and a guard that is true only for the rows ``wg`` owns a segment
    of, with the :class:`SegmentWork` of that segment::

        with emit_stream_segments(b, p, spec, b.block_id_y()) as seg:
            ...  # one segment: load Q of seg.batch, walk [seg.t0, seg.t1), write

    The body runs for the segments in row order; code that must not carry state
    between segments (Q, softmax state) is re-initialised inside it. ``num_splits``
    is ``P``.

    Locating the rows of the workgroup takes two scalar scans of ``kv_indptr``
    (:func:`_scan_rows`, a block of rows per load): the first sums the tiles of all rows
    (``T``), the second counts the rows before the workgroup's tile range (``r0``, with
    their tiles) and the rows that start before its end (``r1``); the guarded walk then
    visits only the rows ``[r0, r1)``. Identical in every wave.
    """
    if spec.route != "streamk":
        raise ValueError(
            f"emit_stream_segments serves route 'streamk', not {spec.route!r}"
        )
    c0, one = b.const_i32(0), b.const_i32(1)
    bn = b.const_i32(spec.bn())
    two = b.const_i32(2)
    P = p.num_splits

    total, _ = _scan_rows(b, p, bn, [], lambda acc, tb, te: acc, "t")

    wg1 = b.add(wg, one)
    g0 = b.div(b.mul(wg, total), P)
    g1 = b.div(b.mul(wg1, total), P)
    # Position range of the empty rows: the last workgroup also owns position T.
    pos_end = b.select(b.cmp_eq(wg1, P), b.add(g1, one), g1)

    def locate(acc: list[Value], tb: Value, te: Value) -> list[Value]:
        """Count the rows behind the range (``te <= g0``, ``tb < g0``: no tile of it and no
        empty row of it) with their tiles, and the rows starting before its end."""
        r0, tb0, r1 = acc
        before = b.land(b.cmp_lt(tb, g0), b.cmp_le(te, g0))
        return [
            b.add(r0, b.select(before, one, c0)),
            b.add(tb0, b.select(before, b.sub(te, tb), c0)),
            b.add(r1, b.select(b.cmp_lt(tb, pos_end), one, c0)),
        ]

    _, (r0, tb0, r1) = _scan_rows(b, p, bn, [c0, c0, c0], locate, "w")

    walk = b.scf_for_iter(r0, r1, one, [("sk_tb", tb0)], iv_name="sk_b")
    with walk as (bi, (tb,)):
        row0 = b.global_load_i32(p.kv_indptr, bi)
        row_end = b.global_load_i32(p.kv_indptr, b.add(bi, one))
        len_b = b.sub(row_end, row0)
        tiles = b.div(b.sub(b.add(len_b, bn), one), bn)
        te = b.add(tb, tiles)
        s0 = b.smax(tb, g0)
        s1 = b.select(b.cmp_lt(te, g1), te, g1)
        # Every row of the window starts before the end of the range and is not behind its start,
        # so a row of no tiles is the workgroup's (the empty rows at ``tb`` in ``[g0, pos_end)``),
        # and a row of tiles is its segment unless the range itself is empty.
        with b.scf_if(b.lor(b.cmp_eq(tiles, c0), b.cmp_lt(s0, s1))):
            t0 = b.mul(b.sub(s0, tb), bn)
            t1_raw = b.mul(b.sub(s1, tb), bn)
            t1 = b.select(b.cmp_lt(t1_raw, len_b), t1_raw, len_b)
            direct = b.land(b.cmp_eq(s0, tb), b.cmp_eq(s1, te))
            which = b.select(b.cmp_lt(tb, g0), c0, one)
            slot = b.add(b.mul(wg, two), which)
            yield SegmentWork(
                batch=bi,
                kv_row0=row0,
                t0=t0,
                t1=t1,
                len_b=len_b,
                slot=slot,
                direct=direct,
            )
        b.scf_yield(te)


#: The work of one workgroup visit, whichever route: ``batch``, ``kv_row0``, ``t0``, ``t1``, ``len_b``,
#: ``slot`` and ``direct`` (:class:`SplitWork` and :class:`SegmentWork` carry the same fields).
RouteWork = SplitWork | SegmentWork


def enter_route_work(
    b: IRBuilder, p: DecodeParams, spec: MlaDecodeSpec, scope: ExitStack
) -> RouteWork:
    """Emit the work assignment of ``spec.route`` and return what the workgroup computes.

    The arch main kernels write their per-(batch row, token range) body once and run
    it for either route through this call. Route split: the range of the workgroup's
    ``(batch, split)`` is computed and the body runs once. Route streamk: the segment walk
    (:func:`emit_stream_segments`) is entered on ``scope``, so everything the kernel emits
    until :func:`leave_route_work` closes ``scope`` is the body of one segment, repeated
    for every segment of the workgroup. ``scope`` keeps the body at one indentation level
    for both routes (no nested ``with`` around a body of several hundred lines).

    A body that reads ``block_id_y`` / ``block_id_z`` itself must take the batch row from
    the returned work instead: under route streamk ``block_id_y`` is the workgroup index.
    """
    if spec.route == "split":
        batch = b.block_id_y()
        return emit_split_work(b, p, spec, batch, b.block_id_z())
    return scope.enter_context(emit_stream_segments(b, p, spec, b.block_id_y()))


def pinned_lane(b: IRBuilder, tid: Value) -> Value:
    """The lane index (``tid & 63``) as an opaque value, for the top of a route-streamk segment body.

    Route streamk runs the body in a loop. Without this, every address the body derives from the
    lane index (the epilogue's staging addresses, the LDS read bases, ...) is loop invariant, and
    the compiler hoists all of them out of the segment loop, to the kernel entry, where they stay
    live across the hot tile loop and push a register-tight kernel into scratch. A lane index
    taken from an opaque copy of ``tid`` keeps every derived address inside the segment, where
    route split computes it too. The ``and`` keeps the range (``0 <= lane < 64``) the compiler
    needs to turn the divisions by 16 into shifts; a plain opaque lane loses it.
    """
    pinned = b.inline_asm("", "=v,0", [tid], I32, sideeffect=True)
    return b.land(pinned, b.const_i32(_WAVE_SIZE - 1))


def leave_route_work(b: IRBuilder, spec: MlaDecodeSpec, scope: ExitStack) -> None:
    """Close the scope :func:`enter_route_work` opened (the end of the segment body).

    Route streamk: a segment ends with every store issued and complete (``vmcnt``) and every
    LDS access of every wave done (``lgkmcnt`` and a barrier), so the next segment starts
    with no DMA, no store and no LDS read in flight and its prologue may overwrite the whole
    ring. Route split ends the kernel here and needs neither.
    """
    if spec.route == "streamk":
        b.s_waitcnt(vmcnt=0, lgkmcnt=0)
        b.s_barrier_bare(fence="compiler")
    scope.close()


# ---------------------------------------------------------------------------
# Route streamk: Python model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamSegment:
    """Model of one :class:`SegmentWork`: ``slot`` is ``2 * wg + which`` (also set when ``direct``)."""

    batch: int
    t0: int
    t1: int
    len_b: int
    slot: int
    direct: bool


def stream_tiles(lens: Sequence[int], bn: int) -> list[int]:
    """KV tiles of every row: ``ceil(len_b / bn)``."""
    if bn < 1 or any(n < 0 for n in lens):
        raise ValueError(f"stream_tiles(lens={list(lens)}, bn={bn})")
    return [ceil(n / bn) for n in lens]


def stream_bounds(wg: int, total: int, P: int) -> tuple[int, int]:
    """Global tile range ``[floor(wg * T / P), floor((wg + 1) * T / P))`` of workgroup ``wg``."""
    if not 0 <= wg < P:
        raise ValueError(f"stream_bounds(wg={wg}, P={P})")
    return (wg * total // P, (wg + 1) * total // P)


def stream_owner(x: int, total: int, P: int) -> int:
    """The workgroup whose tile range contains global tile ``x`` (``0 <= x < T``)."""
    if not 0 <= x < total:
        raise ValueError(f"stream_owner(x={x}, T={total})")
    return ((x + 1) * P + total - 1) // total - 1


def stream_segments(lens: Sequence[int], P: int, bn: int) -> list[list[StreamSegment]]:
    """Per workgroup, the segments :func:`emit_stream_segments` visits, in row order."""
    if P < 1:
        raise ValueError(f"stream_segments(P={P})")
    tiles = stream_tiles(lens, bn)
    total = sum(tiles)
    out: list[list[StreamSegment]] = []
    for wg in range(P):
        g0, g1 = stream_bounds(wg, total, P)
        pos_end = g1 + 1 if wg == P - 1 else g1
        segs: list[StreamSegment] = []
        tb = 0
        for b, (n, nt) in enumerate(zip(lens, tiles)):
            te = tb + nt
            s0, s1 = max(tb, g0), min(te, g1)
            if (nt > 0 and s0 < s1) or (nt == 0 and g0 <= tb < pos_end):
                segs.append(
                    StreamSegment(
                        batch=b,
                        t0=(s0 - tb) * bn,
                        t1=min(n, (s1 - tb) * bn),
                        len_b=n,
                        slot=2 * wg + (0 if tb < g0 else 1),
                        direct=(s0 == tb and s1 == te),
                    )
                )
            tb = te
        out.append(segs)
    return out


def stream_merge_slots(lens: Sequence[int], P: int, bn: int) -> dict[int, list[int]]:
    """Slots of every row that needs the merge kernel, ``{batch: [2*pf+1, 2*(pf+1), ..., 2*pl]}``.

    A row needs it iff its first and last tiles are owned by different
    workgroups (``pf != pl``). The first slot is the head fragment, the rest the
    continuation fragments of the workgroups with a non-empty tile range, in
    token order.
    """
    tiles = stream_tiles(lens, bn)
    total = sum(tiles)
    slots: dict[int, list[int]] = {}
    tb = 0
    for b, nt in enumerate(tiles):
        if nt:
            pf, pl = stream_owner(tb, total, P), stream_owner(tb + nt - 1, total, P)
            if pf != pl:
                slots[b] = [2 * pf + 1] + [
                    2 * q
                    for q in range(pf + 1, pl + 1)
                    if stream_bounds(q, total, P)[0] < stream_bounds(q, total, P)[1]
                ]
        tb += nt
    return slots


def stream_index_extent_ok(total_tiles: int, P: int) -> bool:
    """True when ``(P + 1) * T`` and ``(T + 1) * P`` fit 32-bit signed arithmetic."""
    return max((P + 1) * total_tiles, (total_tiles + 1) * P) <= (1 << 31) - 1


def decode_grid(spec: MlaDecodeSpec, B: int, S_or_P: int) -> tuple[int, int, int]:
    """Main kernel grid: ``(head_groups, B, S)`` for route split, ``(head_groups, P, 1)`` for streamk."""
    if B < 1 or S_or_P < 1:
        raise ValueError(f"decode_grid(B={B}, S_or_P={S_or_P})")
    if spec.route == "split":
        return (spec.head_groups(), B, S_or_P)
    return (spec.head_groups(), S_or_P, 1)


def decode_block(spec: MlaDecodeSpec) -> tuple[int, int, int]:
    """Main kernel workgroup size: ``(64 * waves, 1, 1)``."""
    return (spec.threads(), 1, 1)


def num_partial_slots(spec: MlaDecodeSpec, B: int, S_or_P: int) -> int:
    """Partial slots the route needs: ``B * S`` (split; 0 when ``S == 1``) or ``2 * P`` (streamk)."""
    if B < 0 or S_or_P < 1:
        raise ValueError(f"num_partial_slots(B={B}, S_or_P={S_or_P})")
    if spec.route == "split":
        return 0 if S_or_P == 1 else B * S_or_P
    return 2 * S_or_P


def workspace_bytes(spec: MlaDecodeSpec, B: int, S_or_P: int) -> dict[str, int]:
    """Byte sizes of ``part_o`` (``[slots, H, 512]`` in ``spec.partial_dtype``) and ``part_lse`` (f32 ``[slots, H]``)."""
    slots = num_partial_slots(spec, B, S_or_P)
    return {
        "part_o": slots
        * spec.num_heads
        * V_DIM
        * partial_dtype_bytes(spec.partial_dtype),
        "part_lse": slots * spec.num_heads * PART_LSE_DTYPE_BYTES,
    }


def lse_from_log2_state(m_log2: float, l: float) -> float:
    """Natural-log lse of a softmax state held as running max ``m_log2`` (log2 domain, scale folded)
    and sum ``l`` of ``2^(x - m_log2)``: ``m_log2 * ln 2 + ln l`` (``-inf`` for an empty range, ``l == 0``).
    The Python model of what the kernel epilogues emit (the same two constants)."""
    import math

    return -math.inf if l <= 0.0 else m_log2 * LN2 + math.log(l)
