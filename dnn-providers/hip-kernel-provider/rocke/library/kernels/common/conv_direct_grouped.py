# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Direct grouped convolution kernel — streaming row-by-row pipeline.

A DSL-native direct grouped-convolution kernel: each output row is
computed by streaming the input row through MFMAs without ever
materialising an im2col or implicit-GEMM tile. The 16-channel
(`cpg=kpg=16`) and 4-channel (`cpg=kpg=4`) variants share the
authoring surface; they differ only in `BLOCK_GROUPS` and the choice
of MFMA atom.

Correctness note: the earlier apparent correctness drift was a host
reference bug. The shared launcher compared grouped convolution output
against a dense convolution reference. `rocke.run_manifest` now verifies
with a grouped NumPy fp32-accum reference, and both 16c and 4c paths pass
with `bad=0` at the bake-off tolerance.

Why direct conv (vs implicit GEMM) for small channels:
  - For `C=K=4` or `C=K=16` 3x3 group conv, the implicit-GEMM packs
    the work as a `M = N*Ho*Wo, N_gemm = K, K_gemm = R*S*C = {36, 144}`
    GEMM. `N_gemm` is far below the natural 16x16 MFMA tile shape;
    most of the MFMA's M dimension is wasted. The shape is also
    extremely elongated and spatially structured.
  - Direct conv keeps the spatial structure and the small channels
    aligned to MFMA naturally: per wave, process one group, with
    `M = K_filter = cpg`, `N = BLOCK_Q`, `K = cpg`.

Kernel structure (16c variant):
  - 8 waves per workgroup (`BLOCK_GROUPS = 8`), each handling one
    group. `BLOCK_GROUPS * WAVE = 512` threads per block.
  - `BLOCK_Q = 16` output W positions per block; the kernel iterates
    H output rows in series.
  - LDS double-buffered: at row `y`, wave reads from `lds_a` while
    threads prefetch row `y+1` into `lds_b` (and ping-pong).
  - 3-accumulator circular pipeline along H: accumulator slot
    `(y - r) % 3` holds the contribution from output row
    `y - r`, with `r ∈ {0, 1, 2}` for a 3x3 conv. After 3
    rows fill, the oldest slot is *flushed* to D and reset to zero.

Coordinate-transform DAG (described as CK Tile transforms — kept here
as documentation, not as a runtime object, because direct conv's
addressing is structurally per-row rather than per-(M, K) point):

    A_nhwc (input):
      naive: (n, h, w, c)
      pad(h, lo=0, hi=H), pad(w, lo=0, hi=W)        boundary
      embed(("y", "r") -> "h", strides=(1, 1),       row-row
            offset=-pad, lo=0, hi=H)
      embed(("q", "s") -> "w", strides=(1, 1),       col-col
            offset=-pad, lo=0, hi=W)
      unmerge(c -> (group, ch_block, channel),       chan unpack
              dims=(groups, cpg/load_vec, load_vec))

    B_krsc (weight):
      naive: (k_out, r, s, c)
      unmerge(k_out -> (group, k_in_group), dims=(groups, kpg))

    D_nhwk (output):
      naive: (n, h, w, k_out)
      unmerge(k_out -> (group, k_in_group), dims=(groups, kpg))

The 16c kernel uses `mfma_f32_16x16x16_f16` once per (R, S). The 4c
kernel uses `mfma_f32_4x4x4_f16` which emits 16 independent 4x4x4
matmuls per wave — letting one wave process 16 groups simultaneously
(perfect fit for cpg=4).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rocke.core.arch import MmaOp
from rocke.core.ir import (
    BF16,
    I16,
    CPOL_ATOMIC_CASCADE_DEV,
    F16,
    F32,
    I32,
    I64,
    TF32,
    IRBuilder,
    KernelDef,
    PtrType,
    Value,
    VectorType,
)
from kernels.common._conv_layouts import ConvKOuterFragmentReader
from kernels.common.conv_abi import conv_direct_arg_names
from rocke.helpers.fuse import dtype_to_ir
from rocke.helpers.spec import bool_flag_reason, ceil_div, require_annotated_bool_fields
from rocke.helpers.grid import NUM_XCDS_GFX950, chiplet_transform_chunked_runtime
from rocke.helpers.io import concat_tree, smem_load_fragment
from rocke.helpers.transforms import (
    DynamicTensorDescriptor,
    TensorDescriptor,
    embed,
    embed_dynamic,
    unmerge_magic,
)


# ---------------------------------------------------------------------
# AOT plumbing shared by every direct-conv variant
# ---------------------------------------------------------------------


def emit_direct_params(
    b: IRBuilder,
    *,
    direction: str = "fwd",
    io_type=F16,
    d16: bool = False,
    d16_atomic: bool = False,
) -> Dict[str, Value]:
    """Declare the direct-conv kernarg block in :mod:`conv_abi` order.

    Kernargs are packed positionally from the launch signature, so emitting
    them from the same ordered list the signature is built from is what keeps
    the two from drifting. See ``library/tests/test_conv_abi.py``.

    ``direction="dgrad"`` selects the variant whose A/D stride triples follow
    the reversed tensor layouts. ``io_type`` is the element type of the
    operand pointers (``F16`` or ``BF16``).

    ``direction="wgrad"`` binds dY to A and X to B, and D is the fp32 dW the
    kernel ``global_atomic_add``s into: an atomic reads its target, so it is
    not ``writeonly``, and a scalar f32 atomic only needs dword alignment.
    WIP: ``d16`` makes a wgrad D the ``io_type`` dW a kernel stores whole,
    ``d16_atomic`` the one it adds packed pairs into.
    """
    out: Dict[str, Value] = {}
    for name, kind in conv_direct_arg_names(direction=direction):
        if kind == "i32":
            out[name] = b.param(name, I32)
        elif kind == "d" and direction == "wgrad" and d16_atomic:
            out[name] = b.param(name, PtrType(io_type, "global"), noalias=True, align=4)
        elif kind == "d" and direction == "wgrad" and d16:
            out[name] = b.param(
                name, PtrType(io_type, "global"), noalias=True, writeonly=True, align=2
            )
        elif kind == "d" and direction == "wgrad":
            out[name] = b.param(name, PtrType(F32, "global"), noalias=True, align=4)
        elif kind == "d":
            out[name] = b.param(
                name, PtrType(io_type, "global"), noalias=True, writeonly=True, align=16
            )
        else:
            out[name] = b.param(
                name, PtrType(io_type, "global"), noalias=True, readonly=True, align=16
            )
    return out


def direct_a_descriptor_dynamic(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    pad: int,
    stride: int,
    w_upper: Tuple[str, str] = ("q_pos", "W_lds_pos"),
):
    """Input descriptor ``A[N, H, W, total_c]`` with runtime extents.

    Two embeds fold the conv-spatial algebra in, exactly as the compile-time
    version did; only the bounds and the base strides become kernargs:

    * ``embed(("y_iter",) -> "h", strides=(1,), offset=-PAD, lo=0, hi=H)``
      turns the per-iteration row index into the input row and carries the
      ``0 <= h < H`` check that makes the halo rows zero-fill.
    * ``embed(w_upper -> "w", strides=(stride, 1), offset=-PAD, lo=0, hi=W)``
      does the same for the column. The LDS-staged variants name that pair
      ``(q_pos, W_lds_pos)``; the 4c variant reads straight from DRAM and
      names it ``(wo, s)``.

    ``PAD`` and ``stride`` stay build-time: they shape the LDS row and the
    filter-tap offsets, so they are kernel capabilities rather than shape.
    """
    return DynamicTensorDescriptor.create(
        "A_nhwc_direct",
        coord_names=["n", "h", "w", "c"],
        strides=[
            params["p_A_stride_n"],
            params["p_A_stride_hi"],
            params["p_A_stride_wi"],
            b.const_i32(1),
        ],
    ).transform(
        embed_dynamic(
            upper=("y_iter",),
            lower="h",
            strides=(1,),
            offset=-pad,
            lo=0,
            hi=params["p_Hi"],
        ),
        embed_dynamic(
            upper=w_upper,
            lower="w",
            strides=(stride, 1),
            offset=-pad,
            lo=0,
            hi=params["p_Wi"],
        ),
    )


def direct_d_descriptor_dynamic(b: IRBuilder, params: Dict[str, Value]):
    """Output descriptor ``D[N, Ho, Wo, total_k]`` with runtime extents."""
    return DynamicTensorDescriptor.create(
        "D_nhwk_direct",
        coord_names=["n", "h", "w", "k"],
        strides=[
            params["p_D_stride_n"],
            params["p_D_stride_ho"],
            params["p_D_stride_wo"],
            b.const_i32(1),
        ],
    )


def direct_row_loop_unroll(kh: int, *, lds_ping_pong: bool = True) -> int:
    """How many row steps one ``scf.for`` body covers.

    The row loop has build-time-periodic pieces that a runtime induction
    variable would otherwise break:

    * the accumulator slot ``(y - r) % KH`` rotates with period ``KH``;
    * where the variant stages rows through LDS, the ping-pong buffer
      alternates with period 2, and an LDS allocation is a build-time SSA
      value that cannot be selected by a runtime index.

    Unrolling the body by the least common multiple of those periods lines
    them all up with the body boundary, so every buffer choice and slot index
    inside it is a Python constant again while ``y`` itself stays runtime.
    Because the step is a multiple of ``KH``, the loop variable is always
    ``0 mod KH`` at the top of the body, which is what makes the slot indices
    reduce to the unrolled position ``j``.

    ``lds_ping_pong=False`` is for the variants that read straight from DRAM
    (4c), where ``KH`` alone is enough.
    """
    from math import gcd

    return 2 * kh // gcd(2, kh) if lds_ping_pong else kh


# Problem dtype -> storage dtype. ``"tf32"`` is fp32 tensors with the MMA fed
# TF32 operands (native XF32 on gfx942, BF16x3 emulation on gfx950); ``"fp32"``
# is fp32 tensors with exact fp32 math. Scalar-FMA kernels serve both with
# fp32 math, which is at least TF32 precision. The one copy: the direct AOT
# cache (kernels.conv.direct_aot_jobs.direct_storage_dtype) reads it too.
_DIRECT_STORAGE = {"fp16": "fp16", "bf16": "bf16", "fp32": "fp32", "tf32": "fp32"}


def _storage_dtype(dtype: str) -> str:
    """The in-memory dtype of a direct-conv problem ``dtype``."""
    try:
        return _DIRECT_STORAGE[dtype]
    except KeyError:
        raise ValueError(
            f"unsupported direct_conv dtype: {dtype!r}; expected one of "
            f"{sorted(_DIRECT_STORAGE)}"
        ) from None


def _elem_bytes(dtype: str) -> int:
    """Bytes per stored element of a direct-conv problem ``dtype``."""
    return 4 if _storage_dtype(dtype) == "fp32" else 2


def _io_type(dtype: str):
    """Return the IR *storage* type for a direct-conv ``dtype`` string.

    ``"fp16"`` -> F16, ``"bf16"`` -> BF16, ``"fp32"`` / ``"tf32"`` -> F32.
    """
    return {"fp16": F16, "bf16": BF16, "fp32": F32}[_storage_dtype(dtype)]


def _buf_load_half(
    b: IRBuilder, dtype: str, rsrc: Value, voff: Value, soff: Value
) -> Value:
    """Dtype-dispatch for a scalar 16-bit buffer load."""
    if dtype == "bf16":
        return b.buffer_load_bf16(rsrc, voff, soff)
    return b.buffer_load_f16(rsrc, voff, soff)


def _buf_load_vN(
    b: IRBuilder, dtype: str, rsrc: Value, voff: Value, soff: Value, dwords: int
) -> Value:
    """Dtype-dispatch for vectorised buffer load.

    ``dwords`` matches the ``dwords`` parameter of ``buffer_load_vN_f16`` /
    ``buffer_load_vN_bf16``: each dword holds two 16-bit elements (dwords=1 ->
    2 elements, dwords=2 -> 4 elements, dwords=4 -> 8 elements).
    Uses the type-specific op names to stay byte-identical with the C++ engine.
    """
    if dtype == "bf16":
        return b.buffer_load_vN_bf16(rsrc, voff, soff, dwords)
    return b.buffer_load_vN_f16(rsrc, voff, soff, dwords)


def _buf_store_vN(
    b: IRBuilder,
    dtype: str,
    rsrc: Value,
    voff: Value,
    soff: Value,
    val: Value,
    dwords: int,
    *,
    cachepolicy: int = 0,
) -> None:
    """Dtype-dispatch for vectorised buffer store.

    ``dwords`` matches the ``dwords`` parameter of ``buffer_store_vN_f16`` /
    ``buffer_store_vN_bf16``: each dword holds two 16-bit elements.
    ``cachepolicy`` is passed through (the intrinsic's aux immediate).
    """
    if dtype == "bf16":
        b.buffer_store_vN_bf16(rsrc, voff, soff, val, dwords, cachepolicy=cachepolicy)
    else:
        b.buffer_store_vN_f16(rsrc, voff, soff, val, dwords, cachepolicy=cachepolicy)


def _trunc_f32(b: IRBuilder, dtype: str, val: Value) -> Value:
    """Truncate a vector of f32 accumulators to the output dtype."""
    if dtype == "bf16":
        return b.vec_trunc_f32_to_bf16(val)
    return b.vec_trunc_f32_to_f16(val)


def _trunc_f32_elem(b: IRBuilder, dtype: str, val: Value) -> Value:
    """Truncate one f32 value to the output dtype."""
    if dtype == "bf16":
        return b.trunc_f32_to_bf16(val)
    return b.trunc_f32_to_f16(val)


def _pack_dot2_weights(
    b: IRBuilder,
    dtype: str,
    io_type,
    raw_w: List[List[Value]],
    zero_f32: Value,
) -> List[List[Value]]:
    """Pack KH x KW unwidened 16-bit weights into (s, s + 1) fdot2 tap pairs.

    An odd KW pads the last pair of every row with a single shared 16-bit zero.
    """
    kw = len(raw_w[0]) if raw_w else 0
    n_pairs = (kw + 1) // 2
    zero_half = _trunc_f32_elem(b, dtype, zero_f32) if (kw % 2) else None
    return [
        [
            b.vec_pack(
                [row[2 * k], row[2 * k + 1] if 2 * k + 1 < kw else zero_half],
                io_type,
            )
            for k in range(n_pairs)
        ]
        for row in raw_w
    ]


def _dot2_tail_pair(b: IRBuilder, io_type, val: Value) -> Value:
    """Pack an odd-KW tail element as ``(val, 0)`` via 16-to-32-bit zext.

    The u16 buffer load already zero-fills the high half, so no pack is
    issued and the zero weight only ever multiplies ``+0.0``.
    """
    return b.vec_bitcast(
        b.zext(b.bitcast(val, I16), I32),
        VectorType(io_type, 2),
    )


def _dot2_pair_order(kw: int) -> List[int]:
    """Return fdot2 pair indices, putting an odd-KW tail pair first.

    Issuing the tail pair first lets the raw column it reads die before
    the full pairs run (fewer live VGPRs).
    """
    n_pairs = (kw + 1) // 2
    order = list(range(n_pairs))
    if kw % 2:
        order = order[-1:] + order[:-1]
    return order


def _mfma(
    b: IRBuilder,
    dtype: str,
    shape: str,
    a: Value,
    b_val: Value,
    acc: Value,
) -> Value:
    """Dtype-dispatch for a single MFMA call.

    ``shape`` is the size suffix without the dtype, e.g. ``"16x16x16"``,
    ``"16x16x32"``, or ``"32x32x8"``.
    """
    if dtype == "bf16":
        fn = getattr(b, f"mfma_f32_{shape}_bf16")
    else:
        fn = getattr(b, f"mfma_f32_{shape}_f16")
    return fn(a, b_val, acc)


# ---------------------------------------------------------------------
# fp32 / TF32 helpers. The 16-bit paths above stay exactly as they were;
# these are the fp32-storage siblings, keyed on element counts (not dwords).
# ---------------------------------------------------------------------

# Widest single fp32 buffer access: one dwordx4.
_F32_IO_MAX = 4


def _load_elems(
    b: IRBuilder, dtype: str, rsrc: Value, voff: Value, soff: Value, n: int
) -> Value:
    """Load ``n`` contiguous elements of a direct-conv ``dtype`` from a buffer.

    16-bit dtypes go through :func:`_buf_load_vN` (``n // 2`` dwords). fp32
    storage is issued as dwordx4 (or narrower) chunks at consecutive byte
    offsets and concatenated, so 8 fp32 elements are two ``buffer_load_dwordx4``.
    """
    if _storage_dtype(dtype) != "fp32":
        if n % 2:
            raise ValueError(f"16-bit direct-conv load of {n} elements is not dwords")
        return _buf_load_vN(b, dtype, rsrc, voff, soff, n // 2)
    if n <= _F32_IO_MAX:
        return b.buffer_load_vN(rsrc, voff, soff, F32, n)
    if n % _F32_IO_MAX:
        raise ValueError(f"fp32 direct-conv load of {n} elements: not a multiple of 4")
    parts = [
        b.buffer_load_vN(
            rsrc,
            voff if i == 0 else b.add(voff, b.const_i32(4 * i)),
            soff,
            F32,
            _F32_IO_MAX,
        )
        for i in range(0, n, _F32_IO_MAX)
    ]
    return concat_tree(b, parts)


def _store_from_f32(
    b: IRBuilder,
    dtype: str,
    rsrc: Value,
    voff: Value,
    soff: Value,
    acc: Value,
    n: int,
) -> None:
    """Store ``n`` fp32 accumulators as a direct-conv ``dtype`` output.

    16-bit dtypes truncate and go through :func:`_buf_store_vN`; fp32 storage
    is stored as is, in dwordx4 (or narrower) chunks.
    """
    if _storage_dtype(dtype) != "fp32":
        _buf_store_vN(b, dtype, rsrc, voff, soff, _trunc_f32(b, dtype, acc), n // 2)
        return
    _store_elems(b, dtype, rsrc, voff, soff, acc, n)


def _acc_to_storage(b: IRBuilder, dtype: str, acc: Value) -> Value:
    """fp32 accumulators in the storage type of a direct-conv ``dtype``.

    16-bit dtypes truncate (:func:`_trunc_f32`); fp32 storage keeps them as
    they are. For a store that is not a global one (an LDS tile); global
    output goes through :func:`_store_from_f32`.
    """
    if _is_f32_storage(dtype):
        return acc
    return _trunc_f32(b, dtype, acc)


def _store_elems(
    b: IRBuilder,
    dtype: str,
    rsrc: Value,
    voff: Value,
    soff: Value,
    val: Value,
    n: int,
) -> None:
    """Store ``n`` contiguous elements already in the storage type of ``dtype``.

    The store-side sibling of :func:`_load_elems` (a copy, no conversion):
    16-bit dtypes go through :func:`_buf_store_vN` (``n // 2`` dwords); fp32
    storage in dwordx4 (or narrower) chunks at consecutive byte offsets.
    """
    if _storage_dtype(dtype) != "fp32":
        if n % 2:
            raise ValueError(f"16-bit direct-conv store of {n} elements is not dwords")
        _buf_store_vN(b, dtype, rsrc, voff, soff, val, n // 2)
        return
    if n <= _F32_IO_MAX:
        b.buffer_store_vN_f32(rsrc, voff, soff, val, n)
        return
    if n % _F32_IO_MAX:
        raise ValueError(f"fp32 direct-conv store of {n} elements: not a multiple of 4")
    for i in range(0, n, _F32_IO_MAX):
        chunk = b.vec_pack([b.vec_extract(val, i + j) for j in range(_F32_IO_MAX)], F32)
        b.buffer_store_vN_f32(
            rsrc,
            voff if i == 0 else b.add(voff, b.const_i32(4 * i)),
            soff,
            chunk,
            _F32_IO_MAX,
        )


def _is_f32_storage(dtype: str) -> bool:
    """True for the fp32-storage dtypes (``"fp32"`` and ``"tf32"``)."""
    return _storage_dtype(dtype) == "fp32"


#: The channel-packed (``cpl > 1``) depthwise kernels move 16-bit channel
#: pairs; fp32 / tf32 storage runs one channel per lane.
_CPL_16BIT_ONLY = "cpl > 1 packs 16-bit channel pairs; fp32 and tf32 need cpl=1"


def _mfma_dtype_flags(dtype: str) -> Dict[str, bool]:
    """Kernel-name flags of an MFMA direct-conv kernel's fp32-storage dtype.

    ``"fp32"`` (exact fp32 atoms) and ``"tf32"`` (TF32 atoms) emit different
    MMAs over the same storage, so each gets its own flag; fp16 / bf16 get
    none and keep their names.
    """
    return {"f32": dtype == "fp32", "tf32": dtype == "tf32"}


def _smem_load_elems(
    b: IRBuilder, dtype: str, lds: Value, row: Value, idx: Value, n: int
) -> Value:
    """LDS read of ``n`` contiguous elements of ``dtype`` at ``[row, idx]``.

    16-bit dtypes issue the one ``smem_load_vN`` the f16 path always did. fp32
    storage is read by :func:`~rocke.helpers.io.smem_load_fragment` in
    ``<= 4``-element (16-byte, ds_read_b128) pieces, so no LDS access asks for
    more than 16-byte alignment.
    """
    return smem_load_fragment(
        b,
        lds,
        row,
        idx,
        dtype=_io_type(dtype),
        n=n,
        max_elems=_F32_IO_MAX if _is_f32_storage(dtype) else n,
    )


def _smem_store_elems(
    b: IRBuilder, dtype: str, lds: Value, row: Value, idx: Value, val: Value, n: int
) -> None:
    """LDS write of ``n`` contiguous elements; the sibling of :func:`_smem_load_elems`."""
    if not _is_f32_storage(dtype) or n <= _F32_IO_MAX:
        b.smem_store_vN(lds, [row, idx], val, n)
        return
    if n % _F32_IO_MAX:
        raise ValueError(
            f"fp32 direct-conv LDS write of {n} elements: not a multiple of 4"
        )
    for i in range(0, n, _F32_IO_MAX):
        chunk = b.vec_pack([b.vec_extract(val, i + j) for j in range(_F32_IO_MAX)], F32)
        b.smem_store_vN(
            lds,
            [row, idx if i == 0 else b.add(idx, b.const_i32(i))],
            chunk,
            _F32_IO_MAX,
        )


@lru_cache(maxsize=None)
def _f32_mma_ops(arch: str, dtype: str, m: int):
    """Catalog MMA ops of size ``m x m`` that serve fp32-storage ``dtype``.

    ``"tf32"`` -> the arch's TF32 atoms; ``"fp32"`` -> the exact fp32 atoms
    (16x16x4 / 32x32x2). Sorted by fragment length, narrowest first. Cached:
    the kernel builders ask once per emitted MMA with loop-invariant
    arguments, and the catalog never changes within a process.
    """
    from rocke.core.arch import ArchTarget

    mma_dt = "tf32" if dtype == "tf32" else "fp32"
    ops = [
        op
        for op in ArchTarget.from_gfx(arch).mma.ops
        if op.family == "mma"
        and op.a_dtype == mma_dt
        and op.b_dtype == mma_dt
        and op.c_dtype == "fp32"
        and op.m == m
        and op.n == m
    ]
    return tuple(sorted(ops, key=lambda op: op.a_frag_len))


@lru_cache(maxsize=None)
def _f32_mma_plan(arch: str, dtype: str, m: int, frag: int):
    """How one logical ``m x m`` MMA with ``frag`` K-elements per lane is issued.

    Returns ``(op, chunks, pad)``: ``chunks`` physical MMAs on ``op`` over
    consecutive ``op.a_frag_len``-wide slices of the fragment, after zero-padding
    the fragment by ``pad`` elements; or ``None`` when no atom of size ``m``
    serves ``dtype`` on ``arch``. Prefers an exact split (no padding); else the
    narrowest atom wider than the fragment, padded.

    Every 16x16 / 32x32 MFMA layout -- the f16, bf16, fp32 and TF32 ones alike --
    groups lanes the same way: ``lane // m`` picks the K group and the slot
    indexes within it, and they share one accumulator layout. K is a reduction,
    so issuing a lane's fragment as slices (or as one zero-padded atom) applies
    the same K permutation to A and B and gives the same sum.
    """
    ops = _f32_mma_ops(arch, dtype, m)
    for op in reversed(ops):
        if frag % op.a_frag_len == 0:
            return op, frag // op.a_frag_len, 0
    for op in ops:
        if op.a_frag_len > frag:
            return op, 1, op.a_frag_len - frag
    return None


def _frag_width(v: Value) -> int:
    """Elements per lane of an operand fragment (a scalar counts as one)."""
    return v.type.count if isinstance(v.type, VectorType) else 1


def _zero_pad_operands(
    b: IRBuilder, a: Value, b_val: Value, pad: int
) -> Tuple[Value, Value]:
    """Both MMA operands as ``<frag + pad x float>``, zero-filled at the same K.

    The one place an fp32-storage fragment is widened to an atom. Padding is
    only correct when it is symmetric: the padded K slots must be zero in A
    *and* B, so each padded product is ``0 * 0``. Pad one operand alone and its
    zeros meet the other's real values, and ``0 * Inf`` / ``0 * NaN`` turns the
    sum into NaN. Taking both operands here, and refusing fragments of different
    widths, keeps a caller from padding only one side.
    """
    frag = _frag_width(a)
    if _frag_width(b_val) != frag:
        raise ValueError(
            f"MMA operand fragments differ in width: A {frag}, "
            f"B {_frag_width(b_val)}"
        )
    if frag == 1:
        a = b.vec_pack([a], F32)
        b_val = b.vec_pack([b_val], F32)
    if pad:
        zeros = [b.const_f32(0.0)] * pad
        a = b.vec_pack([b.vec_extract(a, i) for i in range(frag)] + zeros, F32)
        b_val = b.vec_pack([b.vec_extract(b_val, i) for i in range(frag)] + zeros, F32)
    return a, b_val


def _mma_f32_logical(
    b: IRBuilder,
    arch: str,
    dtype: str,
    m: int,
    a: Value,
    b_val: Value,
    acc: Value,
) -> Value:
    """One logical ``m x m`` MMA on fp32-storage operands of ``dtype``.

    ``a`` / ``b_val`` are ``<frag x float>`` per lane (K-contiguous, the layout
    the f16 path already builds). The fragment is split into (or zero-padded up
    to) the catalog atom's fragment -- see :func:`_f32_mma_plan` -- and, for
    ``"tf32"``, each piece is reinterpreted as ``vec<tf32xN>`` (a free bitcast:
    gfx942 hardware drops the low 13 mantissa bits, gfx950 splits the full
    payload into BF16x3). Padding goes through :func:`_zero_pad_operands`,
    which pads A and B together.
    """
    frag = _frag_width(a)
    plan = _f32_mma_plan(arch, dtype, m, frag)
    if plan is None:
        raise ValueError(f"no {m}x{m} {dtype} MMA atom on {arch}")
    op, chunks, pad = plan
    a, b_val = _zero_pad_operands(b, a, b_val, pad)
    n = op.a_frag_len

    def _piece(v: Value, i: int) -> Value:
        if n == 1 and dtype != "tf32":
            # The exact fp32 atoms (16x16x4 / 32x32x2) take one scalar.
            return b.vec_extract(v, i)
        if chunks == 1:
            piece = v
        else:
            piece = b.vec_pack([b.vec_extract(v, i * n + j) for j in range(n)], F32)
        if dtype == "tf32":
            return b.bitcast(piece, VectorType(TF32, n))
        return piece

    for i in range(chunks):
        acc = b.mma(op, _piece(a, i), _piece(b_val, i), acc)
    return acc


def _mma_f32_chain(
    b: IRBuilder,
    arch: str,
    dtype: str,
    m: int,
    operands: List[Tuple[Value, Value]],
    acc: Value,
) -> Value:
    """Accumulate several logical ``m x m`` MMAs into one accumulator.

    ``operands`` is the ordered list of ``(a, b)`` fragments the f16 path would
    chain on ``acc``, all the same width. Where that width needs zero padding
    but twice it is an exact atom (gfx950 TF32: a 4-wide fragment against the
    8-wide emulated atom), consecutive pairs are concatenated into one atom
    instead -- the same K-permutation argument as :func:`_f32_mma_plan`, since
    both operands are concatenated alike. That halves the physical MMAs and
    removes the padding; an odd one out is padded as usual.
    """
    if not operands:
        return acc
    frag = _frag_width(operands[0][0])
    plan = _f32_mma_plan(arch, dtype, m, frag)
    wide = _f32_mma_plan(arch, dtype, m, 2 * frag)
    fuse = plan is not None and plan[2] > 0 and wide is not None and wide[2] == 0
    i = 0
    while i < len(operands):
        if fuse and i + 1 < len(operands):
            a = b.vec_concat(operands[i][0], operands[i + 1][0])
            bv = b.vec_concat(operands[i][1], operands[i + 1][1])
            i += 2
        else:
            a, bv = operands[i]
            i += 1
        acc = _mma_f32_logical(b, arch, dtype, m, a, bv, acc)
    return acc


def _f32_mma_reason(arch: str, dtype: str, m: int, frag: int) -> Optional[str]:
    """Why no ``m x m`` MMA serves fp32-storage ``dtype`` on ``arch``, or None.

    ``arch`` must be a known target: every caller is a spec validator that
    resolves it through ``ArchTarget.from_gfx`` first and reports an unknown
    arch itself.
    """
    plan = _f32_mma_plan(arch, dtype, m, frag)
    if plan is None:
        mma = "TF32" if dtype == "tf32" else "fp32"
        return f"no {m}x{m} {mma} MFMA atom on {arch}"
    return None


@dataclass(frozen=True)
class DirectConvProblem:
    """The grouped direct-conv shape parameters.

    Layouts:
      A: NHWC, `[N, H, W, groups*cpg]`
      B: KRSC, `[groups*kpg, KH, KW, cpg]`
      D: NHWK, `[N, H, W, groups*kpg]`
    """

    N: int
    H: int
    W: int
    groups: int
    cpg: int  # channels per group
    kpg: int  # filters per group (= cpg in the bake-off)
    KH: int = 3
    KW: int = 3
    PAD: int = 1
    stride: int = 1
    dtype: str = "fp16"  # "fp16", "bf16", "fp32" or "tf32" (see _DIRECT_STORAGE)
    # Filter dilation per axis. The variants that compute a dilated
    # convolution take it (direct_nongrouped, direct_fwd_wmma,
    # direct_fwd_tapouter_wmma and direct_dgrad_wmma); every other refuses one
    # (see forward_padding_reason and dilation_reason).
    dil_h: int = 1
    dil_w: int = 1
    # Column padding when it differs from the row padding (-1: PAD). Only the
    # variants of PER_AXIS_PAD_VARIANTS (kernels.conv.direct_variants) take
    # such a problem; every other variant is refused one in
    # direct_spec_for_problem. Values below -1 are no padding (pad_w_reason).
    pad_w: int = -1

    @property
    def PAD_W(self) -> int:
        return self.PAD if self.pad_w < 0 else self.pad_w

    @property
    def total_c(self) -> int:
        return self.groups * self.cpg

    @property
    def total_k(self) -> int:
        return self.groups * self.kpg

    @property
    def is_dilated(self) -> bool:
        return self.dil_h != 1 or self.dil_w != 1

    @property
    def Ho(self) -> int:
        """Output height for a strided, dilated convolution."""
        return (
            self.H + 2 * self.PAD - (self.KH - 1) * self.dil_h - 1
        ) // self.stride + 1

    @property
    def Wo(self) -> int:
        """Output width for a strided, dilated convolution."""
        return (
            self.W + 2 * self.PAD_W - (self.KW - 1) * self.dil_w - 1
        ) // self.stride + 1

    @property
    def flops(self) -> int:
        return (
            2
            * self.N
            * self.Ho
            * self.Wo
            * self.groups
            * self.kpg
            * self.KH
            * self.KW
            * self.cpg
        )

    def short(self) -> str:
        return f"N{self.N}H{self.H}W{self.W}_g{self.groups}_c{self.cpg}k{self.kpg}"


@dataclass(frozen=True)
class DirectConvProblem3d(DirectConvProblem):
    """A cubic ``KD x KH x KW`` grouped problem for the 4c / 8c / 16c / 32c kernels.

    Layouts: A ``[N, D, H, W, groups*cpg]``, B ``[groups*kpg, KD, KH, KW, cpg]``,
    D ``[N, Do, Ho, Wo, groups*kpg]``. ``PAD`` and ``stride`` hold for all three
    axes. A separate class rather than fields of :class:`DirectConvProblem`, so
    every 2-D kernel identity stays what it is.

    ``up > 0`` is the transposed problem of a dgrad with stride ``up`` (forward
    padding ``PAD``): A is dY, which the kernel reads as if ``up - 1`` zeros sat
    between its planes, rows and columns, D is dX, whose extents are
    ``out_dhw``, and the taps of B run backwards.
    """

    D: int = 1
    KD: int = 3
    up: int = 0
    out_dhw: Tuple[int, int, int] = (0, 0, 0)

    def _out(self, axis: int, n: int, k: int) -> int:
        if self.up:
            return self.out_dhw[axis]
        return (n + 2 * self.PAD - k) // self.stride + 1

    @property
    def Do(self) -> int:
        return self._out(0, self.D, self.KD)

    @property
    def Ho(self) -> int:
        return self._out(1, self.H, self.KH)

    @property
    def Wo(self) -> int:
        return self._out(2, self.W, self.KW)

    def short(self) -> str:
        up = f"up{self.up}" if self.up else f"s{self.stride}"
        return (
            f"N{self.N}D{self.D}H{self.H}W{self.W}_g{self.groups}"
            f"_c{self.cpg}k{self.kpg}_z{self.KD}{up}"
        )


def _depth(p: "DirectConvProblem") -> int:
    """Filter planes of ``p``: 1 for a 2-D problem."""
    return getattr(p, "KD", 1)


def _upsample(p: "DirectConvProblem") -> int:
    """Zero-dilation of A (a dgrad's stride), 0 for a forward problem."""
    return getattr(p, "up", 0)


def _depth_reason(p: "DirectConvProblem") -> Optional[str]:
    """Why the fixed-width kernels cannot stream the 3-D problem ``p``."""
    if not isinstance(p, DirectConvProblem3d):
        return None
    if (p.KD, p.KH, p.KW, p.PAD) != (3, 3, 3, 1):
        return "the 3-D kernels compute a 3x3x3 filter with padding 1"
    if p.dtype not in ("fp16", "bf16"):
        return f"the 3-D kernels take fp16 / bf16 (got {p.dtype!r})"
    if p.stride not in (1, 2) or p.up not in (0, 1, 2) or (p.up and p.stride != 1):
        return f"unsupported stride {p.stride} / upsampling {p.up}"
    return None


def _tile_h_reason(spec) -> Optional[str]:
    """Why ``spec.tile_h`` is not a row band of a 3-D kernel (0: whole planes)."""
    if spec.tile_h and _depth(spec.problem) == 1:
        return "tile_h applies to the 3-D kernels only"
    if spec.tile_h < 0 or spec.tile_h % max(1, _upsample(spec.problem)):
        return f"tile_h must be a multiple of the upsampling (got {spec.tile_h})"
    return None


class _DepthStream:
    """What a 3-D problem adds to a row-streaming builder.

    The planes of A and D are contiguous, so the ``n`` coordinate of the 2-D
    descriptors becomes the plane index ``n * depth + d`` and block id z walks
    output planes (times the ``tile_h``-row bands of a plane, the band running
    fastest). Every staged row holds the ``KD`` input planes of the output plane
    one after the other. Row indices of the builder are relative to the band.
    """

    def __init__(self, b: IRBuilder, p: "DirectConvProblem3d", params, tile_h: int):
        self.b, self.p, self.params = b, p, params
        self.up = max(1, p.up)
        self.p_Di = b.param("p_Di", I32)
        self.p_Do = b.param("p_Do", I32)
        #: Output rows the row loop walks, in the coordinates of its flush row.
        self.p_rows = params["p_Ho"] if p.up else params["p_Hi"]
        self.plane = b.block_id_z()
        self.y0 = self.ho0 = b.const_i32(0)
        if tile_h:
            c_th = b.const_i32(tile_h)
            bands = b.div(b.add(params["p_Ho"], b.const_i32(tile_h - 1)), c_th)
            self.ho0 = b.mul(b.mod(self.plane, bands), c_th)
            self.plane = b.div(self.plane, bands)
            self.y0 = b.mul(self.ho0, b.const_i32(p.stride))
            left = b.sub(self.p_rows, self.y0)
            c_rows = b.const_i32(tile_h * p.stride)
            self.p_rows = b.select(b.cmp_lt(left, c_rows), left, c_rows)
        n = b.div(self.plane, self.p_Do)
        d = b.mod(self.plane, self.p_Do)
        self.first = b.mul(n, self.p_Di)
        self.d0 = b.sub(b.mul(d, b.const_i32(p.stride)), b.const_i32(p.PAD))

    def _undilate(self, x: Value, extent: Value) -> Tuple[Value, Value]:
        """``x`` on the zero-dilated axis -> (index into A, holds an element)."""
        b = self.b
        ok = b.cmp_ge(x, b.const_i32(0))
        if self.up > 1:
            c_up = b.const_i32(self.up)
            ok = b.land(ok, b.cmp_eq(b.mod(x, c_up), b.const_i32(0)))
            x = b.div(x, c_up)
        return x, b.land(ok, b.cmp_lt(x, extent))

    def a_offset(self, *, z, y_iter, q_pos, W_lds_pos, c) -> Tuple[Value, Value]:
        """Element offset of A for a staged element, and whether it exists."""
        b, p, params = self.b, self.p, self.params
        pad = b.const_i32(p.PAD)
        d, d_ok = self._undilate(b.add(self.d0, z), self.p_Di)
        h, h_ok = self._undilate(b.sub(b.add(y_iter, self.y0), pad), params["p_Hi"])
        w, w_ok = self._undilate(
            b.sub(b.add(b.mul(q_pos, b.const_i32(p.stride)), W_lds_pos), pad),
            params["p_Wi"],
        )
        off = b.add(
            b.add(
                b.mul(b.add(self.first, d), params["p_A_stride_n"]),
                b.mul(h, params["p_A_stride_hi"]),
            ),
            b.add(b.mul(w, params["p_A_stride_wi"]), c),
        )
        return off, b.land(d_ok, b.land(h_ok, w_ok))

    def row_is_zero(self, j: int) -> bool:
        """Input row ``j`` of the unrolled body falls between two dY rows."""
        return (j - self.p.PAD) % self.up != 0

    def tap_is_dead(self, j: int, r: int) -> bool:
        """Row ``j`` through tap ``r`` adds to nothing: a row of zeros, or an
        output row a strided convolution does not have."""
        return self.row_is_zero(j) or (j - r) % self.p.stride != 0


def _tap_rows(p: "DirectConvProblem") -> List[Tuple[int, int, int]]:
    """``(z, r, row)``: tap plane and row, and its row in B's flattened
    ``KD * KH`` tap rows (reversed for a transposed problem)."""
    kd = _depth(p)
    last = kd * p.KH - 1
    return [
        (z, r, last - (z * p.KH + r) if _upsample(p) else z * p.KH + r)
        for z in range(kd)
        for r in range(p.KH)
    ]


def _tap_col(p: "DirectConvProblem", s: int) -> int:
    """Column of B that tap ``s`` reads."""
    return p.KW - 1 - s if _upsample(p) else s


@dataclass(frozen=True)
class DirectConv16cSpec:
    """Direct grouped convolution kernel for `cpg = kpg = 16`.

    Block geometry:
      - `BLOCK_Q = 16` output W positions per block (one MFMA's N tile).
      - `BLOCK_GROUPS = 8` groups per workgroup.
      - `WAVE = 64` threads per wave, `BLOCK_GROUPS * WAVE = 512`
        threads per block.
      - Each wave owns one group.

    MFMA atom: `mfma_f32_16x16x16_f16` with per-warp tile
      M = K_filter = kpg = 16,
      N = BLOCK_Q       = 16,
      K = cpg           = 16
    so the inner loop is exactly 9 MFMAs (R*S) per output row.

    Pipeline knobs:
      - `double_buffer`: ping-pong two LDS regions; prefetch input row
        y+1 while computing on row y.
      - `accumulator_pipeline_depth`: number of circular accumulators
        (KH for a 3x3 conv).
    """

    problem: DirectConvProblem
    name: str = "direct_conv_16c"
    block_q: int = 16
    block_groups: int = 8
    wave_size: int = 64
    double_buffer: bool = True
    fold_k32: bool = True
    # 3-D only: output rows per block (0: a block streams the whole plane).
    tile_h: int = 0

    @property
    def threads_per_block(self) -> int:
        return self.block_groups * self.wave_size

    @property
    def n_acc_slots(self) -> int:
        return self.problem.KH

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"bq{self.block_q}",
            f"bg{self.block_groups}" + (f"_th{self.tile_h}" if self.tile_h else ""),
            "db" if self.double_buffer else "sb",
            flags={
                "k32": self.fold_k32,
                "bf16": p.dtype == "bf16",
                **_mfma_dtype_flags(p.dtype),
            },
        )

    def validate(self) -> None:
        p = self.problem
        if p.dtype not in _DIRECT_STORAGE:
            raise ValueError(f"DirectConv16cSpec: unsupported dtype {p.dtype!r}")
        if p.cpg != 16 or p.kpg != 16:
            raise ValueError(
                f"DirectConv16cSpec expects cpg=kpg=16 (got {p.cpg}, {p.kpg})"
            )
        if p.groups % self.block_groups != 0:
            raise ValueError(
                f"groups {p.groups} not divisible by block_groups {self.block_groups}"
            )


# The largest i32: byte offsets, block ids and the channel totals the kernels
# (and their C++ builders) keep in 32 bits must not exceed it.
I32_MAX = (1 << 31) - 1

#: Hardware cap on gridDim.y and gridDim.z. The scalar depthwise forward and the
#: depthwise dgrad validators (scalar, streaming, windowed) refuse a problem
#: whose grid Z (batch, times the row tiles where the kernel tiles rows)
#: exceeds it.
DIRECT_MAX_GRID_DIM = 65535


def _grid_z_reason(grid_z: int) -> Optional[str]:
    """Why a launch grid Z of ``grid_z`` blocks does not fit, or None."""
    if grid_z > DIRECT_MAX_GRID_DIM:
        return f"grid Z {grid_z} exceeds the hardware cap of {DIRECT_MAX_GRID_DIM}"
    return None


def channel_totals_reason(
    p: "DirectConvProblem", *, takes_3d: bool = False
) -> Optional[str]:
    """Why ``p``'s channel totals (``groups * cpg``, ``groups * kpg``) do not
    fit the i32 the direct-conv kernels keep them in. Every validator whose
    C++ builder stores a total in an ``int`` checks this first. A 3-D problem
    is refused unless the kernel says it ``takes_3d``."""
    if isinstance(p, DirectConvProblem3d) and not takes_3d:
        return "this kernel computes a 2-D convolution"
    if p.total_c > I32_MAX or p.total_k > I32_MAX:
        return (
            f"groups * cpg = {p.total_c} and groups * kpg = {p.total_k} "
            f"must fit in i32"
        )
    return None


PROBLEM_DIMS = ("N", "H", "W", "groups", "cpg", "kpg", "KH", "KW")


def problem_dims_reason(p: "DirectConvProblem") -> Optional[str]:
    """Why ``p`` is not a convolution the forward WMMA kernels can launch:
    every extent of :data:`PROBLEM_DIMS` must be at least 1. A zero or
    negative one passes the divisibility and tensor-size checks (zero bytes)
    but gives an empty or negative grid, so those validators check this
    before any of them."""
    if isinstance(p, DirectConvProblem3d):
        return "this kernel computes a 2-D convolution"
    for name in PROBLEM_DIMS:
        value = getattr(p, name)
        if value < 1:
            return f"{name} must be >= 1 (got {value})"
    return None


def direct_lds_dma_mfma_caps_reason(
    target: Any,
    arch: str,
    *,
    family: str,
    bf16: bool,
    wave_size: int = 64,
    needs_ds_read_tr: bool = False,
) -> Optional[str]:
    """Why an arch lacks what the LDS-DMA MFMA direct kernels need, or ``None``.

    One gate for every kernel that stages through the 16-byte LDS DMA and runs
    ``mfma_f32_16x16x32`` (fwd pp / flex / rr / rowstream / tap1d, dgrad pp,
    tiled and gather wgrad). Checked in
    this order: wave64 target and kernel, the transposing LDS read when
    ``needs_ds_read_tr``, the 16-byte LDS DMA, then the 16x16x32 MFMA of the
    operand dtype. ``family`` names the kernel in the reasons. The caller has
    already checked the dtype is fp16 or bf16. C twin:
    ``rocke_direct_lds_dma_mfma_caps_reason``.
    """
    if target.wave_size != 64 or wave_size != 64:
        return f"{family} is a wave64 MFMA kernel"
    if needs_ds_read_tr and not target.memory.has_ds_read_tr:
        return f"{family} needs ds_read_b64_tr_b16 (absent on {arch})"
    if target.async_lds_max_dwords < 4:
        return f"{family} needs the 16-byte LDS DMA (absent on {arch})"
    ab = "bf16" if bf16 else "f16"
    if not target.mma.has_shape(
        a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=16, n=16, k=32
    ):
        return f"missing mfma_f32_16x16x32_{ab} on {arch}"
    return None


def dilation_reason(p: "DirectConvProblem") -> Optional[str]:
    """Why a direct-conv kernel without dilation support cannot compute ``p``."""
    if p.is_dilated:
        return f"this direct conv kernel has no dilation (got {p.dil_h}x{p.dil_w})"
    return None


def pad_w_reason(p: "DirectConvProblem") -> Optional[str]:
    """Why ``p.pad_w`` is not a column padding: only ``-1`` (PAD) or a value
    of at least 0 is one."""
    if p.pad_w < -1:
        return (
            f"pad_w must be -1 (PAD) or a column padding of at least 0 "
            f"(got {p.pad_w})"
        )
    return None


def one_padding_reason(p: "DirectConvProblem") -> Optional[str]:
    """Why ``p`` is not one padding for both axes: the kernels that offset
    columns by ``PAD`` compute no per-axis padding."""
    why = pad_w_reason(p)
    if why is None and p.PAD_W != p.PAD:
        why = f"one padding for both axes (got PAD={p.PAD}x{p.PAD_W})"
    return why


def forward_padding_reason(p: "DirectConvProblem") -> Optional[str]:
    """Why a forward direct-conv kernel cannot compute ``p``, or ``None``.

    Every forward direct-conv kernel streams input rows and flushes output
    row ``y - (KH-1)`` while it is below ``H`` -- i.e. it indexes output rows
    by input rows. That is only right when the output is exactly as tall as
    the input divided by the stride, which is the "same" padding
    ``PAD == (KH-1)/2`` with an odd filter. Any other padding makes the
    kernel write wrong rows, including rows of the next image in the batch,
    rather than fail -- so it has to be refused here, before a binary for it
    is built or cached.

    The dgrad kernels are not bound by this: they bound their rows against
    ``p_Ho`` explicitly. None of these kernels is dilated either.
    """
    why = dilation_reason(p) or _depth_reason(p)
    if why is not None:
        return why
    if p.KH % 2 == 0 or p.KW % 2 == 0:
        return f"forward direct conv needs odd filter extents (got {p.KH}x{p.KW})"
    if p.PAD != (p.KH - 1) // 2:
        return (
            f"forward direct conv needs 'same' padding PAD == (KH-1)/2 = "
            f"{(p.KH - 1) // 2} (got PAD={p.PAD}); the row stream indexes "
            f"output rows by input rows"
        )
    return None


def _fixed_cpg_f32_reason(spec, arch: str, *, m: int, frag: int) -> Optional[str]:
    """fp32-storage legality of a fixed-cpg (8c / 16c / 32c) spec, or None.

    The MMA has to be issuable (:func:`_f32_mma_plan`), and the input row
    ring has to fit LDS at 4 bytes an element: the loaders stage the row in
    4-element chunks over ``PASSES * threads`` slots, twice when double
    buffered -- the same sizing the builders allocate.
    """
    from rocke.core.arch import ArchTarget

    why = _f32_mma_reason(arch, spec.problem.dtype, m, frag)
    if why is not None:
        return why
    p = spec.problem
    lds_w = (spec.block_q - 1) * p.stride + p.KW
    num_vec4 = lds_w * spec.block_groups * p.cpg // 4
    threads = spec.threads_per_block
    passes = (num_vec4 + threads - 1) // threads
    lds_bytes = (
        passes * threads * 4 * _elem_bytes(p.dtype) * (2 if spec.double_buffer else 1)
    )
    target = ArchTarget.from_gfx(arch)
    if not target.fits_lds(lds_bytes):
        return (
            f"fp32 input row ring needs {lds_bytes} bytes of LDS, over the "
            f"{target.lds_capacity_bytes} on {arch}; lower block_q or block_groups"
        )
    return None


def is_valid_spec_16c(
    spec: DirectConv16cSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a 16c spec on ``arch``.

    The 16c kernel's inner MFMA shape depends on ``fold_k32``:
      - ``fold_k32=True`` (default) folds S=0/1 into one ``16x16x32``
        f16 MFMA (the wide K-packed atom). That atom only exists on
        gfx950; requesting it on gfx942 would crash comgr
        (``LLVM ERROR: Cannot select intrinsic
        ...mfma.f32.16x16x32.f16``), so it is rejected here with a clean
        structured reason. Use ``fold_k32=False`` for a gfx942-capable
        kernel (it issues only ``16x16x16`` f16 MFMAs).
      - ``fold_k32=False`` uses only the ``16x16x16`` f16 atom, which is
        present on both gfx942 and gfx950.
    The atom legality is sourced from
    :class:`rocke.core.arch.ArchTarget`.

    fp32 storage (``dtype`` ``"fp32"`` / ``"tf32"``) keeps the same lane
    layout and issues each logical atom through :func:`_mma_f32_logical`, so
    both ``fold_k32`` settings are legal on both arches. Per filter row,
    gfx950 TF32 costs two emulated 16x16x32 atoms either way (the non-fold
    taps are paired, see :func:`_mma_f32_chain`); on gfx942 TF32 and for
    exact fp32 the non-fold kernel issues fewer MFMAs (fold_k32 zero-pads the
    s=2 residual).
    """
    why = channel_totals_reason(spec.problem, takes_3d=True)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    if p.dtype not in _DIRECT_STORAGE:
        return False, (
            f"unsupported dtype {p.dtype!r}; expected 'fp16', 'bf16', 'fp32' or 'tf32'"
        )
    why = forward_padding_reason(p) or _tile_h_reason(spec)
    if why is not None:
        return False, why
    # the fold_k32 16c kernel folds taps s=0/1 into one MFMA atom and handles s=2 as a
    # separate residual, so the filter has to be exactly three wide.
    if spec.fold_k32 and p.KW != 3:
        return (
            False,
            f"the fold_k32 16c kernel is built for a 3-wide filter (got KW={p.KW})",
        )
    if p.stride != 1 and _depth(p) == 1:
        return False, f"stride > 1 is not supported (got {p.stride})"
    if p.cpg != 16 or p.kpg != 16:
        return False, f"DirectConv16cSpec expects cpg=kpg=16 (got {p.cpg}, {p.kpg})"
    if p.groups % spec.block_groups != 0:
        return False, (
            f"groups {p.groups} not divisible by block_groups {spec.block_groups}"
        )
    if _is_f32_storage(p.dtype):
        why = _fixed_cpg_f32_reason(spec, arch, m=16, frag=8 if spec.fold_k32 else 4)
        return (False, why) if why else (True, "ok")
    ab_dtype = "bf16" if p.dtype == "bf16" else "f16"
    if not target.mma.has_shape(
        a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=16, n=16, k=16
    ):
        return False, f"missing 16x16x16 {ab_dtype} MFMA atom on {arch}"
    if spec.fold_k32 and not target.mma.has_shape(
        a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=16, n=16, k=32
    ):
        return False, (
            f"fold_k32=True needs the 16x16x32 {ab_dtype} MFMA atom, absent on "
            f"{arch}; use fold_k32=False for a {arch}-capable kernel"
        )
    return True, "ok"


def build_direct_conv_16c(
    spec: DirectConv16cSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for one direct conv 16c kernel instance.

    See the module docstring for the kernel structure. The Python
    builder unrolls every Python `for` loop at IR-build time; the
    only runtime loop is the H-row streaming `scf.for`.

    ``arch`` (``"gfx942"`` / ``"gfx950"``) selects the target GPU. When
    ``spec.fold_k32`` is True the inner loop emits the wide
    ``16x16x32`` f16 MFMA, which only exists on gfx950; requesting
    ``gfx942`` then fails with a clean structured error (via
    :func:`is_valid_spec_16c`) instead of crashing comgr. Set
    ``fold_k32=False`` for a gfx942-capable instance.
    """
    spec.validate()
    ok, why = is_valid_spec_16c(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid direct_conv_16c spec for {arch}: {why}")
    p = spec.problem
    io_type = _io_type(p.dtype)
    BLOCK_Q = spec.block_q
    BLOCK_GROUPS = spec.block_groups
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    Ho = p.Ho
    Wo = p.Wo
    LDS_W = (BLOCK_Q - 1) * p.stride + p.KW
    LDS_ROW_FP16 = _depth(p) * LDS_W * BLOCK_GROUPS * p.cpg
    LOAD_VEC = 4
    NUM_VEC4 = LDS_ROW_FP16 // LOAD_VEC

    if NUM_VEC4 == 0:
        raise ValueError("LDS row too small for one vec4 per thread")
    PASSES = (NUM_VEC4 + THREADS - 1) // THREADS
    c_stride = p.stride  # Python int, used in emit-time guards below

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Wo = params["p_Wo"]

    c0 = b.const_i32(0)
    c_wave = b.const_i32(WAVE)
    c_BG = b.const_i32(BLOCK_GROUPS)
    c_BQ = b.const_i32(BLOCK_Q)
    c_cpg = b.const_i32(p.cpg)
    c_kpg = b.const_i32(p.kpg)
    c_W = p_Wo  # output-width bound for the store guard (runtime)

    # The address constants previously hand-rolled here
    # (``c_W_totalC``, ``c_H_W_totalC``, …) are now folded into the
    # per-axis ``TensorDescriptor`` lookups below. Keep the LDS
    # geometry constant (``c_BG_cpg``) because that one names a
    # workgroup-shaped LDS stride and isn't part of any DRAM
    # descriptor.
    c_BG_cpg = b.const_i32(BLOCK_GROUPS * p.cpg)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    c4 = b.div(lane, b.const_i32(16))  # 0..3
    q_in_lane = b.mod(lane, b.const_i32(16))  # 0..15
    # K=32 folded direct-conv mapping:
    #   c4=0,1 -> S=0 with channel blocks 0..7 and 8..15
    #   c4=2,3 -> S=1 with channel blocks 0..7 and 8..15
    # S=2 remains a residual K=16 MFMA using the original c4*4 mapping.
    s_lane_k32 = b.div(c4, b.const_i32(2))
    ch_lane_k32 = b.mul(b.mod(c4, b.const_i32(2)), b.const_i32(8))
    ch_lane_k16 = b.mul(c4, b.const_i32(4))

    # Grid layout:
    #   bx = Q-tile index (0..ceil(W/BQ)-1)
    #   by = group-tile index (0..groups/BG - 1)
    #   bz = batch index n
    bx = b.block_id_x()
    by = b.block_id_y()
    # 3-D: a block computes one output plane from KD staged input planes.
    KD = _depth(p)
    depth = _DepthStream(b, p, params, spec.tile_h) if KD > 1 else None
    n = b.block_id_z() if depth is None else depth.plane
    p_rows = p_Hi if depth is None else depth.p_rows

    g_tile = by
    g = b.add(b.mul(g_tile, c_BG), wave_id)  # absolute group for this wave
    q_tile_start = b.mul(bx, c_BQ)

    # LDS: two ping-pong rows for the input. Use 2D shape `[1, ROW]`
    # to keep the smem_load/store_vN_f16 ABIs happy (they always emit
    # a 2D GEP — `[i32 0, i32 row, i32 col]`).
    #
    # IMPORTANT: the LDS is sized to fit *every* chunk a thread might
    # ever address, not just the in-bounds chunks. With THREADS=512
    # and NUM_VEC4=576 we have PASSES=2 passes; the second pass has
    # 448 threads whose `chunk_idx >= NUM_VEC4` and would write past
    # the end of a `[ROW]`-sized allocation. Even though those threads
    # write zeros (after the validity mask), an LDS store past the
    # allocation is undefined behaviour and gets either dropped or
    # miscompiled. We over-allocate to `PASSES * THREADS * LOAD_VEC`
    # halves so the OOB-zeroed writes land in the slack region of the
    # allocation and never alias a valid chunk.
    lds_total_fp16 = PASSES * THREADS * LOAD_VEC
    A_smem = b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_a")
    B_smem = (
        b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_b")
        if spec.double_buffer
        else A_smem
    )

    # Buffer rsrcs.
    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # Bytes per element (2 for fp16 / bf16, 4 for fp32 storage); every
    # address below stays in elements.
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))
    oob_sentinel = b.const_i32((1 << 31) - 1)
    fp16x4_zero = b.zero_vec(io_type, 4)
    zero_acc = b.zero_vec_f32(4)

    # ---- weight loads (constant across H-loop) ----
    # Build a `TensorDescriptor` for B[K_OUT, KH, KW, CPG] -- the
    # weight layout. Lower coords (k_out, r, s, c) compose into the
    # naive linear offset
    #   k_out * KH * KW * cpg + r * KW * cpg + s * cpg + c
    # which is exactly what the hand-rolled math computed below. Using
    # the transform DAG instead of stringing together ``add``/``mul``
    # SSA ops keeps the addressing in one place and makes future
    # fusion / boundary-check additions easier.
    b_desc = TensorDescriptor.naive(
        "B",
        lengths=[p.total_k, KD * p.KH, p.KW, p.cpg],
        coord_names=("k_out", "r", "s", "c"),
    )
    k_out_val = b.add(b.mul(g, c_kpg), q_in_lane)
    weights: List[Value] = []
    weights_k32: List[Value] = []
    weights_s2_k32: List[Value] = []
    # ``lane_in_lo_half`` is true for the two lane groups (c4 in {0, 1})
    # that carry the low 16 K of a folded K=32 atom. The S=2 residual is
    # promoted to a *second* wide K=32 atom whose upper 16 K (lane groups
    # c4 in {2, 3}) are zero-padded, so its accumulator chain stays the
    # same width as the S=0/1 atom (see the MFMA comment below).
    lane_in_lo_half = b.cmp_lt(c4, b.const_i32(2))
    fp16x8_zero = b.zero_vec(io_type, 8)
    if spec.fold_k32:
        s_main = (
            s_lane_k32 if not _upsample(p) else b.sub(b.const_i32(p.KW - 1), s_lane_k32)
        )
        for _, _, tap_row in _tap_rows(p):
            r_i = b.const_i32(tap_row)
            # Fold S=0 and S=1 into one K=32 MFMA. Each lane reads
            # <8 x half> at s_lane_k32*cpg + ch_lane_k32.
            w_off_k32, _ = b_desc.offset(
                b,
                k_out=k_out_val,
                r=r_i,
                s=s_main,
                c=ch_lane_k32,
            )
            weights_k32.append(
                _load_elems(b, p.dtype, b_rsrc, b.mul(w_off_k32, c_half_bytes), c0, 8)
            )
            # Residual S=2 promoted to a zero-padded K=32 atom. The low
            # half (c4 in {0,1}) carries B[k_out, r, 2, 0:8] / [8:16]; the
            # high half (c4 in {2,3}) is zeroed so it contributes nothing.
            w_off_s2, _ = b_desc.offset(
                b,
                k_out=k_out_val,
                r=r_i,
                s=b.const_i32(_tap_col(p, 2)),
                c=ch_lane_k32,
            )
            w_s2 = _load_elems(b, p.dtype, b_rsrc, b.mul(w_off_s2, c_half_bytes), c0, 8)
            weights_s2_k32.append(b.select(lane_in_lo_half, w_s2, fp16x8_zero))
    else:
        for _, _, tap_row in _tap_rows(p):
            for s_const in range(p.KW):
                r_i = b.const_i32(tap_row)
                s_i = b.const_i32(_tap_col(p, s_const))
                w_off, _ = b_desc.offset(
                    b,
                    k_out=k_out_val,
                    r=r_i,
                    s=s_i,
                    c=ch_lane_k16,
                )
                weights.append(
                    _load_elems(b, p.dtype, b_rsrc, b.mul(w_off, c_half_bytes), c0, 4)
                )

    # ---- LDS load helper ----
    # Each thread loads a vec4 of `cpg=16` halves of input from DRAM
    # at (n, hi, wi, c) -> LDS at index `chunk_idx * 4`.
    # The per-thread chunk decomposition used to be five hand-rolled
    # div/mod/mul/add chains:
    #   ch_block    = chunk_idx % 4
    #   gw_idx      = chunk_idx // 4
    #   group_in_wg = gw_idx % BLOCK_GROUPS
    #   W_lds       = gw_idx // BLOCK_GROUPS
    #   W_in        = q_tile_start + W_lds - PAD
    #   abs_group   = g_tile * BLOCK_GROUPS + group_in_wg
    #   c_val       = abs_group * cpg + ch_block * 4
    # which is exactly the CK Tile pattern "unmerge then embed" — a
    # flat per-wave chunk index split into (W_lds, group_in_wg,
    # ch_block) via ``unmerge``, then the per-axis embed maps
    # (group_in_wg, ch_block) -> c and (q_tile_start, W_lds) -> w (with
    # the -PAD shift folded in). We use that algebra via a
    # :class:`TensorDescriptor` chain so the ad-hoc SSA disappears
    # behind one ``a_desc.offset(...)`` call per chunk.
    # The per-wave chunk index splits into (W_lds, group_in_wg,
    # ch_block) -- a ``merge((LDS_W, BLOCK_GROUPS, 4))`` whose inverse is
    # the CK Tile default magic-division unmerge
    # (``merge_v2_magic_division`` -> :class:`UnmergeMagicDiv`). Driving
    # the split through the descriptor's :meth:`unmerge_lower` (instead
    # of the prior inline ``b.div`` / ``b.mod`` chain) removes the two
    # integer divisions per chunk from the loader's address path and
    # turns the documentation-only ``chunk_desc`` into the live decode.
    chunk_desc = TensorDescriptor.naive(
        "chunk_unmerge",
        lengths=[KD * LDS_W, BLOCK_GROUPS, 4],
        coord_names=("W_lds", "group_in_wg", "ch_block"),
    ).transform(
        unmerge_magic(
            "chunk_idx",
            into=("W_lds", "group_in_wg", "ch_block"),
            dims=[KD * LDS_W, BLOCK_GROUPS, 4],
        ),
    )
    chunk_meta = []
    for pass_idx in range(PASSES):
        chunk_idx = b.add(tid, b.const_i32(pass_idx * THREADS))
        decoded = chunk_desc.unmerge_lower(b, chunk_idx=chunk_idx)
        ch_block = decoded["ch_block"]
        group_in_wg = decoded["group_in_wg"]
        W_lds = decoded["W_lds"]
        in_bounds = b.cmp_lt(chunk_idx, b.const_i32(NUM_VEC4))
        abs_group = b.add(b.mul(g_tile, c_BG), group_in_wg)
        chunk_meta.append(
            {
                "chunk_idx": chunk_idx,
                "ch_block": ch_block,
                "group_in_wg": group_in_wg,
                "W_lds": W_lds,
                "in_bounds": in_bounds,
                "abs_group": abs_group,
            }
        )

    # Input descriptor: A[N, H, W, total_c] in NHWC. Two embeds fold
    # the conv-spatial coord algebra into the descriptor so the loader
    # body no longer carries hand-rolled add/sub chains for h and w:
    #
    #   * ``embed(("y_iter",) -> "h", strides=(1,), offset=-PAD,
    #            lo=0, hi=H)``  — folds the per-iter ``hi = y - PAD``
    #     and the (0 <= hi < H) boundary check that used to live in
    #     the ``pad("h", ...)`` transform.
    #   * ``embed(("q_pos","W_lds_pos") -> "w", strides=(1,1),
    #            offset=-PAD, lo=0, hi=W)`` — folds ``wi =
    #     q_tile_start + W_lds - PAD`` plus the (0 <= wi < W) check
    #     that used to live in ``pad("w", ...)``. The lifted scalar
    #     ``W_in = q_tile_start + W_lds - PAD`` chain in the previous
    #     version was redundant once the descriptor carried this.
    #
    # The remaining ``c`` coord stays manual: ``c = abs_group * cpg +
    # ch_block * 4`` is in [0, total_c) by construction (abs_group <
    # groups, ch_block < 4), so wrapping it in an ``embed`` with
    # ``lo=0, hi=total_c`` would add a redundant bounds-check
    # (``cmp_ge`` / ``cmp_lt`` / ``land``) per chunk — the
    # transforms.Embed always emits its bounds AND, regardless of how
    # trivially provable the range is. We skip the embed and pass
    # ``c=c_val`` directly to keep the SSA count tight on a hot path.
    a_desc = direct_a_descriptor_dynamic(b, params, pad=p.PAD, stride=p.stride)

    def issue_dram_load(y_iter_val: Value):
        """Per-thread DRAM read of one vec4 of A.

        Returns `(vec4, lds_idx)` pairs; the caller decides when to
        store them to LDS. This is important for the v6 pipeline:
        issue DRAM reads for row y+1 before the MFMAs on row y, then
        write those prefetched registers to the next LDS buffer after
        the MFMAs. That preserves the read-before-write ordering on
        the current buffer while overlapping the VMEM latency with
        compute.

        ``y_iter_val`` is the input-row index (descriptor embed folds
        the ``- PAD`` and the (0 <= h < H) boundary check). The
        per-thread spatial coords (``q_pos``, ``W_lds_pos``) flow
        through the ``w`` embed; only the ``c`` coord (cheap mul-add
        with statically-known range) is computed inline to keep the
        descriptor from emitting a redundant bounds AND.
        """
        out = []
        for cm in chunk_meta:
            c_val = b.add(
                b.mul(cm["abs_group"], c_cpg),
                b.mul(cm["ch_block"], b.const_i32(4)),
            )
            if depth is not None:
                c_lds_w = b.const_i32(LDS_W)
                a_off_elems, addr_valid = depth.a_offset(
                    z=b.div(cm["W_lds"], c_lds_w),
                    y_iter=y_iter_val,
                    q_pos=q_tile_start,
                    W_lds_pos=b.mod(cm["W_lds"], c_lds_w),
                    c=c_val,
                )
            else:
                a_off_elems, addr_valid = a_desc.offset(
                    b,
                    n=n,
                    y_iter=y_iter_val,
                    q_pos=q_tile_start,
                    W_lds_pos=cm["W_lds"],
                    c=c_val,
                )
            valid = b.land(addr_valid, cm["in_bounds"])
            a_off_bytes = b.mul(a_off_elems, c_half_bytes)
            safe_off = b.select(valid, a_off_bytes, oob_sentinel)
            a_vec = _load_elems(b, p.dtype, a_rsrc, safe_off, c0, 4)
            a_vec = b.select(valid, a_vec, fp16x4_zero)
            # LDS index in halves: chunk_idx * 4. Allocation is 2D
            # `[1, ROW]` so we pass (row=0, col=lds_idx).
            lds_idx = b.mul(cm["chunk_idx"], b.const_i32(4))
            out.append((a_vec, lds_idx))
        return out

    def store_to_lds(loads, lds: Value) -> None:
        for a_vec, lds_idx in loads:
            b.smem_store_vN(lds, [c0, lds_idx], a_vec, 4)

    q_subtiles = BLOCK_Q // 16

    def lds_read_input(q_subtile: int, s_const: int, lds: Value, z: int = 0) -> Value:
        """Per-lane <4 x half> read from LDS for the s-th filter column.

        LDS layout: (W_lds, group_in_wg, channel) row-major, stride BG*cpg
        per W_lds position. Lane ``q_in_lane`` owns output column
        ``q_tile_start + q_subtile*16 + q_in_lane``; the input column for
        filter tap ``s`` is at LDS offset ``q_in_lane * stride + s`` (within
        the subtile block starting at ``q_subtile * 16 * stride``).
        """
        W_lds_idx = b.add(
            b.mul(b.add(q_in_lane, b.const_i32(q_subtile * 16)), b.const_i32(c_stride)),
            b.const_i32(z * LDS_W + s_const),
        )
        lds_idx = b.add(
            b.add(
                b.mul(W_lds_idx, c_BG_cpg),
                b.mul(wave_id, c_cpg),
            ),
            b.mul(c4, b.const_i32(4)),
        )
        return b.smem_load_vN(lds, c0, lds_idx, dtype=io_type, n=4)

    def lds_read_input_k32(q_subtile: int, lds: Value, z: int = 0) -> Value:
        """Per-lane <8 x half> read for the folded K=32 MFMA.

        ``s_lane_k32 = c4 // 2`` selects filter column 0 or 1 within the
        folded pair. The LDS offset for output lane ``q_in_lane`` and filter
        tap ``s_lane_k32`` is ``(q_in_lane + q_subtile*16) * stride + s_lane_k32``.
        """
        W_lds_idx = b.add(
            b.mul(b.add(q_in_lane, b.const_i32(q_subtile * 16)), b.const_i32(c_stride)),
            s_lane_k32 if z == 0 else b.add(s_lane_k32, b.const_i32(z * LDS_W)),
        )
        lds_idx = b.add(
            b.add(
                b.mul(W_lds_idx, c_BG_cpg),
                b.mul(wave_id, c_cpg),
            ),
            ch_lane_k32,
        )
        return _smem_load_elems(b, p.dtype, lds, c0, lds_idx, 8)

    def lds_read_input_s2_k32(q_subtile: int, lds: Value, z: int = 0) -> Value:
        """Per-lane <8 x half> input read for the S=2 residual, promoted to
        a zero-padded K=32 atom.

        The low half (c4 in {0,1}) reads filter column s=2 at LDS offset
        ``(q_in_lane + q_subtile*16) * stride + 2``; the high half (c4 in
        {2,3}) is zeroed so the wide atom's upper 16 K contribute nothing.
        Promoting S=2 to a wide atom keeps the per-(r) MFMA chain
        homogeneous-width (wide -> wide on one accumulator), which avoids
        the cross-width MFMA read-after-write accumulator hazard.
        """
        W_lds_idx = b.add(
            b.mul(b.add(q_in_lane, b.const_i32(q_subtile * 16)), b.const_i32(c_stride)),
            b.const_i32(z * LDS_W + 2),
        )
        lds_idx = b.add(
            b.add(
                b.mul(W_lds_idx, c_BG_cpg),
                b.mul(wave_id, c_cpg),
            ),
            ch_lane_k32,
        )
        vec = _smem_load_elems(b, p.dtype, lds, c0, lds_idx, 8)
        return b.select(lane_in_lo_half, vec, fp16x8_zero)

    # ---- prologue: prefetch row 0 (= -PAD..-PAD+1 = -1) into A_smem ----
    # The first iter's input row is hi = 0 - PAD = -1 for PAD=1, which
    # is invalid (above the image). The descriptor's embed("y_iter",
    # offset=-PAD, lo=0, hi=H) flips the validity to false; the loader
    # then replaces the byte offset with the OOB sentinel + zero-fill
    # so the prologue effectively zero-fills A_smem for iter 0.
    store_to_lds(issue_dram_load(c0), A_smem)
    b.sync()

    # ---- the H-row streaming loop ----
    # Streams input rows y = 0 .. H + KH - 2. Each input row contributes to
    # KH accumulator slots; slot ``(y - (KH-1)) % KH`` is complete at the end
    # of iteration y and is flushed to D when that row maps to a real output
    # row.
    #
    # AOT: H is a kernarg, so the row count is runtime. Two things in the body
    # are build-time-periodic and would break under a runtime induction
    # variable -- the LDS ping-pong (period 2, and an LDS allocation cannot be
    # selected by a runtime index) and the accumulator slot rotation (period
    # KH). Unrolling the body lcm(2, KH) times aligns both periods with the
    # body boundary: the step is a multiple of KH, so the loop variable is
    # always 0 mod KH at the top and every buffer choice and slot index inside
    # reduces to a Python constant again.
    #
    # The trip count rounds up, so the last body may run past H + KH - 2.
    # That costs nothing and needs no guard: the A descriptor's
    # ``0 <= h < H`` bound zero-fills those loads, and the flush predicate
    # below drops any row outside ``[0, H)``.
    UNROLL = direct_row_loop_unroll(p.KH)
    c_unroll = b.const_i32(UNROLL)
    n_iters_v = b.add(p_rows, b.const_i32(p.KH - 1))

    # Output descriptor: D[N, Ho, Wo, total_k] in NHWK. Built ONCE outside
    # the loop so each iteration only pays one ``d_desc.offset`` emission.
    d_desc = direct_d_descriptor_dynamic(b, params)

    # One accumulator per (q_subtile, KH slot), carried across the loop.
    acc_args = [
        (f"acc_q{qt}_p{pi}", zero_acc) for qt in range(q_subtiles) for pi in range(p.KH)
    ]

    def _acc_index(qt: int, pi: int) -> int:
        return qt * p.KH + pi

    for_op = b.scf_for_iter(c0, n_iters_v, c_unroll, acc_args, iv_name="y_row")
    with for_op as (y_base, loop_accs):
        accs_flat = list(loop_accs)

        for j in range(UNROLL):
            cur = A_smem if (j % 2 == 0 or not spec.double_buffer) else B_smem
            nxt = B_smem if (j % 2 == 0 or not spec.double_buffer) else A_smem

            # Read inputs from the current buffer first; no writes to `cur`
            # are issued until the next time it becomes `nxt`.
            if spec.fold_k32:
                inputs_by_q = [
                    [
                        (
                            lds_read_input_k32(qt, cur, z),
                            lds_read_input_s2_k32(qt, cur, z),
                        )
                        for z in range(KD)
                    ]
                    for qt in range(q_subtiles)
                ]
            else:
                inputs_by_q = [
                    [
                        [lds_read_input(qt, s, cur, z) for s in range(p.KW)]
                        for z in range(KD)
                    ]
                    for qt in range(q_subtiles)
                ]

            # Issue DRAM reads for the next row into registers before the
            # MFMAs, and commit them to the next LDS buffer afterwards, so the
            # VMEM latency overlaps this row's compute. Rows past the image
            # zero-fill through the descriptor bound, so this is unconditional.
            loads_next = (
                []
                if depth is not None and depth.row_is_zero(j + 1)
                else issue_dram_load(b.add(y_base, b.const_i32(j + 1)))
            )

            for qt in range(q_subtiles):
                for tap, (z, r_const, _) in enumerate(_tap_rows(p)):
                    if depth is not None and depth.tap_is_dead(j, r_const):
                        continue
                    # y_base is 0 mod KH (the step is a multiple of KH), so
                    # the rotating slot index collapses to a constant.
                    p_idx = (j - r_const) % p.KH
                    flat = _acc_index(qt, p_idx)
                    acc_in = accs_flat[flat]
                    if _is_f32_storage(p.dtype):
                        # fp32 storage: the same K-contiguous fragments,
                        # issued through the catalog's fp32 / TF32 atoms.
                        # Every physical MFMA of a kernel is one atom, so the
                        # same-width accumulator rule below holds too.
                        if spec.fold_k32:
                            input_k32, input_s2 = inputs_by_q[qt][z]
                            pairs = [
                                (weights_k32[tap], input_k32),
                                (weights_s2_k32[tap], input_s2),
                            ]
                        else:
                            pairs = [
                                (weights[tap * p.KW + s], inputs_by_q[qt][z][s])
                                for s in range(p.KW)
                            ]
                        acc_in = _mma_f32_chain(b, arch, p.dtype, 16, pairs, acc_in)
                    elif spec.fold_k32:
                        input_k32, input_s2 = inputs_by_q[qt][z]
                        # CORRECTNESS-CRITICAL: both folded MFMAs are the
                        # *same* width (wide K=32). S=0/1 fold into one
                        # 16x16x32 atom; the S=2 residual is promoted to a
                        # SECOND 16x16x32 atom with its upper 16 K zero-padded
                        # (``weights_s2_k32`` / ``lds_read_input_s2_k32`` zero
                        # the c4 in {2,3} lane groups). Chaining two same-width
                        # atoms on one accumulator matches the mfma_gemm hero
                        # path. Mixing a 16x16x16 residual into the same
                        # accumulator as a 16x16x32 atom is a read-after-write
                        # accumulator hazard that both the comgr LLVM-direct
                        # backend and hipcc miscompile here, silently
                        # corrupting the H-edge output rows in a
                        # shape-dependent way.
                        acc_in = _mfma(
                            b,
                            p.dtype,
                            "16x16x32",
                            weights_k32[tap],
                            input_k32,
                            acc_in,
                        )
                        acc_in = _mfma(
                            b,
                            p.dtype,
                            "16x16x32",
                            weights_s2_k32[tap],
                            input_s2,
                            acc_in,
                        )
                    else:
                        inputs = inputs_by_q[qt][z]
                        for s_const in range(p.KW):
                            w_idx = tap * p.KW + s_const
                            acc_in = _mfma(
                                b,
                                p.dtype,
                                "16x16x16",
                                weights[w_idx],
                                inputs[s_const],
                                acc_in,
                            )
                    accs_flat[flat] = acc_in

            # Single-buffer correctness barrier. When ``double_buffer`` is
            # False, ``cur`` and ``nxt`` are the SAME allocation, so the store
            # below overwrites the row this iteration just read. With more than
            # one wave per workgroup the end-of-iteration barrier alone lets a
            # fast wave start storing row y+1 while a slower wave is still
            # issuing ds_reads for row y -- a read-after-write race. The
            # next-row DRAM loads are already in registers, so this barrier
            # only orders the LDS access, and the MFMAs above still hide the
            # ds_read latency. The double-buffer path targets the other
            # ping-pong buffer and needs no extra barrier.
            if not spec.double_buffer:
                b.sync()
            store_to_lds(loads_next, nxt)
            b.sync()

            # Flush the slot completed by this row, then ALWAYS reset it.
            #
            # The unconditional reset is load-bearing: the first KH-1
            # iterations have a negative flush row and would otherwise leak
            # their r = KH-1 contributions into the slot that a later, real
            # output row flushes, silently adding an extra term.
            P_FLUSH = (j - (p.KH - 1)) % p.KH
            p_flush_v = b.add(y_base, b.const_i32(j - (p.KH - 1)))
            # Row is real when 0 <= p_flush < H, and for stride > 1 only when
            # it lands on an output position.
            row_ok = b.land(b.cmp_ge(p_flush_v, c0), b.cmp_lt(p_flush_v, p_rows))
            if c_stride > 1:
                c_stride_v = b.const_i32(c_stride)
                row_ok = b.land(row_ok, b.cmp_eq(b.mod(p_flush_v, c_stride_v), c0))
                ho_row_v = b.div(p_flush_v, c_stride_v)
            else:
                ho_row_v = p_flush_v
            # Clamp the row index so an out-of-range flush cannot build a
            # wild descriptor offset before the store predicate drops it.
            if depth is not None:
                ho_row_v = b.add(ho_row_v, depth.ho0)
            ho_row_v = b.select(row_ok, ho_row_v, c0)

            for qt in range(q_subtiles):
                flat = _acc_index(qt, P_FLUSH)
                acc_to_flush = accs_flat[flat]
                out_q = b.add(b.add(q_tile_start, b.const_i32(qt * 16)), q_in_lane)
                store_ok = b.land(row_ok, b.cmp_lt(out_q, c_W))
                k_val = b.add(b.mul(g, c_kpg), b.mul(c4, b.const_i32(4)))
                d_base, _ = d_desc.offset(
                    b,
                    n=n,
                    h=ho_row_v,
                    w=out_q,
                    k=k_val,
                )
                d_base_bytes = b.mul(d_base, c_half_bytes)
                safe_d_off = b.select(store_ok, d_base_bytes, oob_sentinel)
                # The 4 per-lane output elements are contiguous in NHWK:
                # k_out = g*kpg + c4*4 + [0..3]. Store them as one 64-bit
                # vector instead of four scalar buffer_store_short ops.
                _store_from_f32(b, p.dtype, d_rsrc, safe_d_off, c0, acc_to_flush, 4)
                accs_flat[flat] = zero_acc

        b.scf_yield(*accs_flat)

    return b.kernel


@dataclass(frozen=True)
class DirectConv4cSpec:
    """Direct grouped convolution kernel for `cpg = kpg = 4`.

    Uses `mfma_f32_4x4x4_f16` (fp16) or `mfma_f32_4x4x4_bf16` (bf16),
    whose wave64 form computes 16 independent 4x4x4 matmuls per wave. We
    map those 16 independent batches to 16 convolution groups, so a single
    wave processes 16 groups at once.
    """

    problem: DirectConvProblem
    name: str = "direct_conv_4c"
    block_q: int = 4
    block_groups: int = 16
    wave_size: int = 64
    # Dgrad only (spec from make_dgrad_4c_spec): B is the ORIGINAL dgrad
    # weight W[groups*cpg, KH, KW, kpg] (in this transposed problem's terms);
    # the prologue gathers each lane's fragment with flipped taps and k<->c
    # transposed addressing, so no weight pre-pass kernel or workspace.
    dgrad_fused_weights: bool = False
    # With dgrad_fused_weights: stage the workgroup's raw W slice in LDS with
    # 16-byte loads and build each tap's fragment with one ds_read_b64_tr_b16
    # instead of four scalar gathers. Needs transpose LDS reads (gfx950).
    dgrad_weights_lds: bool = False
    # Row-staged dgrad form (needs dgrad_fused_weights + dgrad_weights_lds and
    # a stride-1 'same'-padded filter). Once per input row every thread copies
    # 16-byte vectors of the workgroup's row (block_q + KW - 1 columns x
    # block_groups*cpg channels) into a double-buffered, padded LDS row, one
    # row ahead through registers; each wave then reads its MFMA B fragments
    # with ds_read_b64. This replaces the direct 8-byte per-lane global loads,
    # whose lanes sit on pixels a whole channel row apart. The rows stream
    # through a runtime loop bounded by p_Hi.
    stage_rows: bool = False
    # stage_rows only: waves per workgroup along q (4 columns each), so
    # block_q == 4 * waves_q. Every wave reads the shared staged row.
    waves_q: int = 1
    # 3-D only: output rows per block (0: a block streams the whole plane).
    tile_h: int = 0

    @property
    def threads_per_block(self) -> int:
        return (self.block_groups // 16) * self.waves_q * self.wave_size

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"bq{self.block_q}",
            f"bg{self.block_groups}" + (f"_th{self.tile_h}" if self.tile_h else ""),
            flags={
                "bf16": p.dtype == "bf16",
                "fw": self.dgrad_fused_weights and not self.dgrad_weights_lds,
                "fwl": self.dgrad_fused_weights and self.dgrad_weights_lds,
                f"sr{self.waves_q}": self.stage_rows,
            },
        )

    def validate(self) -> None:
        p = self.problem
        if p.dtype in ("fp32", "tf32"):
            raise ValueError(_DIRECT_4C_F32_WHY.format(dtype=p.dtype))
        if p.dtype not in ("fp16", "bf16"):
            raise ValueError(f"DirectConv4cSpec: unsupported dtype {p.dtype!r}")
        if p.cpg != 4 or p.kpg != 4:
            raise ValueError(
                f"DirectConv4cSpec expects cpg=kpg=4 (got {p.cpg}, {p.kpg})"
            )
        if self.block_groups % 16 != 0:
            raise ValueError("DirectConv4cSpec block_groups must be a multiple of 16")
        if self.block_q % 4 != 0:
            raise ValueError("DirectConv4cSpec block_q must be a multiple of 4")
        if p.groups % self.block_groups != 0:
            raise ValueError(
                f"groups {p.groups} not divisible by block_groups {self.block_groups}"
            )
        if self.dgrad_weights_lds and not self.dgrad_fused_weights:
            raise ValueError(
                "DirectConv4cSpec dgrad_weights_lds requires dgrad_fused_weights"
            )
        why = _stage_rows_reject_reason(self)
        if why:
            raise ValueError(f"DirectConv4cSpec {why}")


#: Most threads in one 4c workgroup (``stage_rows`` with ``waves_q > 1``).
DCONV4C_MAX_THREADS = 1024

#: Upper bound on the 4c fused-dgrad LDS staging passes
#: ``ceil(block_groups * cpg*KH*KW*kpg / 8 / threads)`` (3x3 needs <= 5);
#: mirrors ``ROCKE_DCONV4C_MAX_WL_PASSES`` in the C++ engine.
DCONV4C_MAX_WL_PASSES = 32

#: Upper bound on the 4c filter taps ``KH * KW`` (one weight fragment per
#: tap is held in registers); mirrors ``ROCKE_DCONV4C_MAX_TAPS`` in the C++
#: engine, whose builder sizes its per-tap arrays with it.
DCONV4C_MAX_TAPS = 16

#: Upper bound on the ``stage_rows`` input-row staging passes
#: ``ceil((block_q + KW - 1) * block_groups*cpg/8 / threads)`` (3x3 needs 1);
#: mirrors ``ROCKE_DCONV4C_MAX_ROW_PASSES`` in the C++ engine.
DCONV4C_MAX_ROW_PASSES = 8


def _stage_rows_reject_reason(spec: DirectConv4cSpec) -> str:
    """Why ``stage_rows`` / ``waves_q`` are illegal on ``spec`` ("" = legal).

    Shared by :meth:`DirectConv4cSpec.validate` and :func:`is_valid_spec_4c`;
    the C++ engine mirrors it (``rocke_dconv4c_stage_rows_reject``) with the
    same reason text. Every rule reads the knobs or a capability (filter,
    padding, stride), never an extent.
    """
    p = spec.problem
    if spec.waves_q < 1:
        return f"waves_q must be >= 1 (got {spec.waves_q})"
    if not spec.stage_rows:
        if spec.waves_q != 1:
            return f"waves_q > 1 needs stage_rows (got waves_q={spec.waves_q})"
        return ""
    if not (spec.dgrad_fused_weights and spec.dgrad_weights_lds):
        return "stage_rows needs dgrad_fused_weights and dgrad_weights_lds"
    if spec.block_q != 4 * spec.waves_q:
        return (
            f"stage_rows needs block_q == 4*waves_q "
            f"(got block_q={spec.block_q}, waves_q={spec.waves_q})"
        )
    if p.stride != 1 or p.KH != 2 * p.PAD + 1 or p.KW != 2 * p.PAD + 1:
        return (
            "stage_rows needs stride 1 and 'same' padding (Ho == H, Wo == W: "
            f"KH == KW == 2*PAD+1; got stride={p.stride}, KH={p.KH}, "
            f"KW={p.KW}, PAD={p.PAD})"
        )
    if spec.threads_per_block > DCONV4C_MAX_THREADS:
        return (
            f"stage_rows needs threads_per_block <= {DCONV4C_MAX_THREADS} "
            f"(got {spec.threads_per_block})"
        )
    return ""


def _staged_4c_geometry(spec: DirectConv4cSpec) -> dict:
    """LDS geometry of the ``stage_rows`` 4c kernel (element counts in io dtype).

    ``row_stride`` pads every staged column by 32 elements (64 bytes), so the
    4 q columns one fragment read touches fall in different bank quarters.
    ``lds_bytes`` is the sum of the weight slice and both row buffers (an
    upper bound: the pool may overlay the weight slice, which is dead once
    the fragments are in registers). Only knobs and capabilities enter it.
    """
    p = spec.problem
    threads = spec.threads_per_block
    bc = spec.block_groups * p.cpg
    lds_w = spec.block_q + p.KW - 1
    vpc = bc // 8
    row_stride = bc + 32
    nchunk = lds_w * vpc
    passes = -(-nchunk // threads)
    row_elems = (-(-(passes * threads) // vpc)) * row_stride
    wl_vecs = spec.block_groups * p.cpg * p.KH * p.KW * p.kpg // 8
    wl_elems = -(-wl_vecs // threads) * threads * 8
    return {
        "bc": bc,
        "lds_w": lds_w,
        "vpc": vpc,
        "row_stride": row_stride,
        "nchunk": nchunk,
        "passes": passes,
        "row_elems": row_elems,
        "lds_bytes": (2 * row_elems + wl_elems) * 2,
    }


_DIRECT_4C_F32_WHY = (
    "direct_conv_4c: no 4x4 TF32/fp32 MFMA atom exists (dtype {dtype!r}); use "
    "the generic DirectConvSpec, which runs cpg=4 as a partial 16x16 K-atom"
)


def is_valid_spec_4c(spec: DirectConv4cSpec, arch: str = "gfx950") -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a 4c spec on ``arch``.

    The 4c kernel uses the tiny ``mfma_f32_4x4x4_f16`` atom, or
    ``mfma_f32_4x4x4_bf16`` (the ``_1k`` intrinsic) for bf16 I/O (16
    independent 4x4x4 matmuls per wave). Both intrinsics are selectable on
    gfx942 and gfx950, so the kernel is arch-neutral: ``arch`` is
    validated against :class:`rocke.core.arch.ArchTarget` (unknown gfx
    names rejected) but does not change the emitted MFMA. The 4x4x4 atom
    is deliberately not gated through the MMA catalog ``has_shape`` check
    because the catalog lists only the warp-tile (16x16 / 32x32) shapes,
    while comgr selects the 4x4x4 intrinsic directly on both targets.
    fp32 / tf32 are not supported: there is no 4x4 TF32 or fp32 atom in the
    MMA catalog of any arch, so those requests belong to the generic
    :class:`DirectConvSpec` (cpg=4 as a partial K-atom).
    """
    why = channel_totals_reason(spec.problem, takes_3d=True)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    if p.dtype in ("fp32", "tf32"):
        return False, _DIRECT_4C_F32_WHY.format(dtype=p.dtype)
    if p.dtype not in ("fp16", "bf16"):
        return False, f"unsupported dtype {p.dtype!r}; expected 'fp16' or 'bf16'"
    why = forward_padding_reason(p) or _tile_h_reason(spec)
    if why is not None:
        return False, why
    if p.stride != 1 and _depth(p) == 1:
        return False, f"stride > 1 is not supported (got {p.stride})"
    if _depth(p) > 1 and (
        p.stride != 1 or _upsample(p) > 1 or spec.dgrad_fused_weights or spec.stage_rows
    ):
        return (
            False,
            "the 3-D 4c kernel computes stride 1 with neither weight nor row staging",
        )
    if p.cpg != 4 or p.kpg != 4:
        return False, f"DirectConv4cSpec expects cpg=kpg=4 (got {p.cpg}, {p.kpg})"
    if spec.block_groups % 16 != 0:
        return False, "DirectConv4cSpec block_groups must be a multiple of 16"
    if spec.block_q % 4 != 0:
        return False, "DirectConv4cSpec block_q must be a multiple of 4"
    if p.groups % spec.block_groups != 0:
        return False, (
            f"groups {p.groups} not divisible by block_groups {spec.block_groups}"
        )
    if p.KH * p.KW > DCONV4C_MAX_TAPS:
        return False, (
            f"DirectConv4cSpec supports KH*KW <= {DCONV4C_MAX_TAPS} "
            f"(got {p.KH * p.KW})"
        )
    why = _stage_rows_reject_reason(spec)
    if why:
        return False, why
    if spec.dgrad_weights_lds:
        if not spec.dgrad_fused_weights:
            return False, "dgrad_weights_lds requires dgrad_fused_weights"
        if not ArchTarget.from_gfx(arch).memory.has_ds_read_tr:
            return (
                False,
                f"dgrad_weights_lds needs ds_read_b64_tr_b16 (absent on {arch})",
            )
        wl_vecs = spec.block_groups * p.cpg * p.KH * p.KW * p.kpg // 8
        wl_passes = -(-wl_vecs // spec.threads_per_block)
        if wl_passes > DCONV4C_MAX_WL_PASSES:
            return False, (
                f"dgrad_weights_lds needs {wl_passes} staging passes "
                f"(max {DCONV4C_MAX_WL_PASSES})"
            )
    if spec.stage_rows:
        geo = _staged_4c_geometry(spec)
        if geo["passes"] > DCONV4C_MAX_ROW_PASSES:
            return False, (
                f"stage_rows needs {geo['passes']} row staging passes "
                f"(max {DCONV4C_MAX_ROW_PASSES})"
            )
        cap = ArchTarget.from_gfx(arch).lds_capacity_bytes
        if geo["lds_bytes"] > cap:
            return False, (
                f"stage_rows needs {geo['lds_bytes']} bytes of LDS "
                f"(more than {cap} on {arch})"
            )
    return True, "ok"


def _4c_stage_weights_lds(
    b: IRBuilder,
    spec: DirectConv4cSpec,
    *,
    tid: Value,
    by: Value,
    b_rsrc: Value,
    c0: Value,
    c_half_bytes: Value,
    oob_sentinel: Value,
):
    """Issue the 16-byte loads of the workgroup's raw W slice for the fused
    LDS weight form; returns ``(wl_lds, [(vec, lds_idx), ...])``. The stores
    to LDS are the caller's, so it can overlap them with other loads."""
    p = spec.problem
    io_type = _io_type(p.dtype)
    threads = spec.threads_per_block
    wl_group = p.cpg * p.KH * p.KW * p.kpg
    wl_vecs = spec.block_groups * wl_group // 8
    wl_passes = (wl_vecs + threads - 1) // threads
    wl_lds = b.smem_alloc(io_type, [1, wl_passes * threads * 8], name_hint="lds_w")
    wl_base = b.mul(by, b.const_i32(spec.block_groups * wl_group))
    wl_loads = []
    for pi in range(wl_passes):
        wl_v = b.add(tid, b.const_i32(pi * threads))
        wl_off = b.mul(b.add(wl_base, b.mul(wl_v, b.const_i32(8))), c_half_bytes)
        if (pi + 1) * threads > wl_vecs:
            wl_off = b.select(
                b.cmp_lt(wl_v, b.const_i32(wl_vecs)), wl_off, oob_sentinel
            )
        wl_loads.append(
            (
                _buf_load_vN(b, p.dtype, b_rsrc, wl_off, c0, 4),
                b.mul(wl_v, b.const_i32(8)),
            )
        )
    return wl_lds, wl_loads


def _4c_read_weights_lds(
    b: IRBuilder,
    spec: DirectConv4cSpec,
    wl_lds: Value,
    *,
    wave_c: Value,
    lane: Value,
    c0: Value,
) -> list[Value]:
    """One ``ds_read_b64_tr_b16`` per tap from the staged W slice.

    The transpose read hands lane 16h+4a+b element b of lane 16h+4j+a's
    8-byte read, so lane 16h+4j+a reads the kpg-run
    W[g(4h+a)*cpg + j, KH-1-r, KW-1-s, 0:4] and lane (batch, lane_q) ends up
    with W[g*cpg + e, ., ., lane_q] -- the flipped, k<->c transposed fragment.
    ``wave_c`` is the wave's 16-group block within the workgroup.
    """
    p = spec.problem
    io_type = _io_type(p.dtype)
    wl_group = p.cpg * p.KH * p.KW * p.kpg
    wl_grp = b.add(
        b.add(
            b.mul(wave_c, b.const_i32(16)),
            b.mul(b.div(lane, b.const_i32(16)), b.const_i32(4)),
        ),
        b.mod(lane, b.const_i32(4)),
    )
    wl_lane_base = b.add(
        b.mul(wl_grp, b.const_i32(wl_group)),
        b.mul(
            b.mod(b.div(lane, b.const_i32(4)), b.const_i32(4)),
            b.const_i32(p.KH * p.KW * p.kpg),
        ),
    )
    weights: list[Value] = []
    for r_const in range(p.KH):
        for s_const in range(p.KW):
            tap = (p.KH - 1 - r_const) * p.KW + (p.KW - 1 - s_const)
            weights.append(
                b.ds_read_tr16_b64(
                    wl_lds,
                    c0,
                    b.add(wl_lane_base, b.const_i32(tap * p.kpg)),
                    dtype=io_type,
                )
            )
    return weights


def _build_direct_conv_4c_staged(spec: DirectConv4cSpec) -> KernelDef:
    """Row-staged 4c dgrad kernel (``stage_rows``) with fused LDS weights.

    Workgroup = ``block_groups/16`` channel waves x ``waves_q`` q waves. Per
    input row every thread issues the next row's 16-byte loads (registers),
    the waves run their KH*KW 4x4x4 MFMAs from the current LDS row, then the
    next row is committed to the other LDS buffer and a barrier publishes it.

    AOT: the image extents are kernargs, so the rows stream through a runtime
    ``scf.for`` over the padded row index ``y`` (input row ``y - PAD``,
    output row ``y - (KH - 1)``), from ``PAD`` -- the first row with input --
    to ``p_Hi + KH - 1``. The body is unrolled ``lcm(KH, 2)`` times
    (:func:`direct_row_loop_unroll`), so the ping-pong buffer and the
    accumulator slots are build-time constants per unrolled row. Rows outside
    ``[0, p_Hi)`` load zeros through the out-of-range sentinel (the MFMAs then
    add nothing) and output rows outside it drop their stores the same way.
    Row and pixel offsets come from the stride kernargs. The caller
    (:func:`build_direct_conv_4c`) has validated the spec; the C++ engine
    mirrors this builder op for op (``rocke_dconv4c_build_staged``).
    """
    p = spec.problem
    io_type = _io_type(p.dtype)
    NWC = spec.block_groups // 16
    THREADS = spec.threads_per_block
    geo = _staged_4c_geometry(spec)
    BC = geo["bc"]
    VPC = geo["vpc"]
    ROW_STRIDE = geo["row_stride"]
    NCHUNK = geo["nchunk"]
    PASSES = geo["passes"]
    ROW_ELEMS = geo["row_elems"]

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    p_Hi = params["p_Hi"]

    c0 = b.const_i32(0)
    c_half_bytes = b.const_i32(2)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    tid = b.thread_id_x()
    wave_id = b.div(tid, b.const_i32(spec.wave_size))
    lane = b.mod(tid, b.const_i32(spec.wave_size))
    batch = b.div(lane, b.const_i32(4))
    lane_q = b.mod(lane, b.const_i32(4))
    wave_c = b.mod(wave_id, b.const_i32(NWC))
    wave_q = b.div(wave_id, b.const_i32(NWC))

    bx = b.block_id_x()
    by = b.block_id_y()
    n = b.block_id_z()
    q0 = b.mul(bx, b.const_i32(spec.block_q))
    group_in_wg = b.add(b.mul(wave_c, b.const_i32(16)), batch)
    g = b.add(b.mul(by, b.const_i32(spec.block_groups)), group_in_wg)

    a_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    b_rsrc = b.buffer_rsrc(Bp, params["B_bytes"])
    d_rsrc = b.buffer_rsrc(D, params["D_bytes"])
    zero_acc = b.zero_vec_f32(4)

    # ---- fused dgrad weights via LDS (the wave's group block is wave_c).
    wl_lds, wl_loads = _4c_stage_weights_lds(
        b,
        spec,
        tid=tid,
        by=by,
        b_rsrc=b_rsrc,
        c0=c0,
        c_half_bytes=c_half_bytes,
        oob_sentinel=oob_sentinel,
    )

    # ---- input row loader: chunk -> (column, 16-byte channel vector). The
    # image and pixel offsets are row-independent; a row adds h * row bytes.
    # Same padding: the input width is the output width.
    c_W = params["p_Wi"]
    a_img = b.mul(n, params["p_A_stride_n"])
    a_row_bytes = b.mul(params["p_A_stride_hi"], c_half_bytes)
    chunk_meta = []
    for pi in range(PASSES):
        chunk = b.add(tid, b.const_i32(pi * THREADS))
        col = b.div(chunk, b.const_i32(VPC))
        cv = b.mod(chunk, b.const_i32(VPC))
        w_in = b.add(q0, b.const_i32(-p.PAD))
        w_in = b.add(w_in, col)
        ok = b.land(b.cmp_ge(w_in, c0), b.cmp_lt(w_in, c_W))
        if (pi + 1) * THREADS > NCHUNK:
            ok = b.land(ok, b.cmp_lt(chunk, b.const_i32(NCHUNK)))
        elem = b.add(
            b.add(a_img, b.mul(w_in, params["p_A_stride_wi"])),
            b.add(b.mul(by, b.const_i32(BC)), b.mul(cv, b.const_i32(8))),
        )
        base_bytes = b.mul(elem, c_half_bytes)
        lds_idx = b.add(b.mul(col, b.const_i32(ROW_STRIDE)), b.mul(cv, b.const_i32(8)))
        chunk_meta.append((ok, base_bytes, lds_idx))

    def issue_row(h: Value):
        """16-byte loads of input row ``h`` (runtime); rows outside
        ``[0, p_Hi)`` read the sentinel, i.e. zeros."""
        row_ok = b.land(b.cmp_ge(h, c0), b.cmp_lt(h, p_Hi))
        row_off = b.mul(h, a_row_bytes)
        out = []
        for ok, base_bytes, lds_idx in chunk_meta:
            off = b.select(b.land(ok, row_ok), b.add(base_bytes, row_off), oob_sentinel)
            out.append((_buf_load_vN(b, p.dtype, a_rsrc, off, c0, 4), lds_idx))
        return out

    def commit_row(loads, buf):
        for vec, lds_idx in loads:
            b.smem_store_vN(buf, [c0, lds_idx], vec, 8)

    # The first streamed row y = PAD is input row 0.
    first_loads = issue_row(c0)
    for wl_vec, wl_idx in wl_loads:
        b.smem_store_vN(wl_lds, [c0, wl_idx], wl_vec, 8)
    b.sync()
    weights = _4c_read_weights_lds(b, spec, wl_lds, wave_c=wave_c, lane=lane, c0=c0)
    # The transpose reads finish before the (pool-overlaid) row buffers are
    # written.
    b.sync()
    bufs = [
        b.smem_alloc(io_type, [1, ROW_ELEMS], name_hint="lds_row_a"),
        b.smem_alloc(io_type, [1, ROW_ELEMS], name_hint="lds_row_b"),
    ]
    commit_row(first_loads, bufs[p.PAD % 2])
    b.sync()

    # Per-lane LDS fragment offset (column wave_q*4 + lane_q, + s per tap).
    x_col = b.add(b.mul(wave_q, b.const_i32(4)), lane_q)
    x_base = b.add(
        b.mul(x_col, b.const_i32(ROW_STRIDE)), b.mul(group_in_wg, b.const_i32(p.cpg))
    )
    out_q = b.add(q0, x_col)
    out_q_ok = b.cmp_lt(out_q, params["p_Wo"])
    d_base = b.mul(
        b.add(
            b.add(
                b.mul(n, params["p_D_stride_n"]),
                b.mul(out_q, params["p_D_stride_wo"]),
            ),
            b.mul(g, b.const_i32(p.kpg)),
        ),
        c_half_bytes,
    )
    d_row_bytes = b.mul(params["p_D_stride_ho"], c_half_bytes)

    # ---- the runtime row stream. y_base is PAD mod lcm(KH, 2), so the
    # buffer parity and the accumulator slots of unrolled row j are those of
    # y = PAD + j.
    UNROLL = direct_row_loop_unroll(p.KH, lds_ping_pong=True)
    y_end = b.add(p_Hi, b.const_i32(p.KH - 1))
    acc_args = [(f"acc_p{pi}", zero_acc) for pi in range(p.KH)]
    for_op = b.scf_for_iter(
        b.const_i32(p.PAD),
        y_end,
        b.const_i32(UNROLL),
        acc_args,
        iv_name="y_row",
        elide_trailing_barrier=False,
    )
    with for_op as (y_base, loop_accs):
        accs = list(loop_accs)
        for j in range(UNROLL):
            y_c = p.PAD + j
            y = b.add(y_base, b.const_i32(j))
            cur = bufs[y_c % 2]
            nxt_loads = issue_row(b.add(y, b.const_i32(1 - p.PAD)))
            xs = [
                b.smem_load_vN(
                    cur,
                    c0,
                    b.add(x_base, b.const_i32(s_c * ROW_STRIDE)),
                    dtype=io_type,
                    n=4,
                )
                for s_c in range(p.KW)
            ]
            for s_c in range(p.KW):
                for r_c in range(p.KH):
                    slot = (y_c - r_c) % p.KH
                    accs[slot] = _mfma(
                        b,
                        p.dtype,
                        "4x4x4",
                        weights[r_c * p.KW + s_c],
                        xs[s_c],
                        accs[slot],
                    )
            commit_row(nxt_loads, bufs[(y_c + 1) % 2])
            b.sync()
            # Flush output row y - (KH - 1) when it is inside the image, then
            # ALWAYS reset its slot.
            P_FLUSH = (y_c - (p.KH - 1)) % p.KH
            p_flush = b.add(y, b.const_i32(-(p.KH - 1)))
            flush_ok = b.land(b.cmp_ge(p_flush, c0), b.cmp_lt(p_flush, p_Hi))
            acc_h = _trunc_f32(b, p.dtype, accs[P_FLUSH])
            off = b.select(
                b.land(out_q_ok, flush_ok),
                b.add(d_base, b.mul(p_flush, d_row_bytes)),
                oob_sentinel,
            )
            _buf_store_vN(b, p.dtype, d_rsrc, off, c0, acc_h, 2)
            accs[P_FLUSH] = zero_acc
        b.scf_yield(*accs)
    return b.kernel


def build_direct_conv_4c(spec: DirectConv4cSpec, *, arch: str = "gfx950") -> KernelDef:
    """Build the direct grouped 4c kernel using MFMA 4x4x4.

    Each lane has:
      - batch = lane / 4 -> group within the workgroup (0..15)
      - lane_q = lane % 4 -> output W position and output channel row

    The MFMA output vector `<4 x f32>` maps to output channels
    `k_in_group = 0..3` at fixed output W position `lane_q`.

    ``arch`` (``"gfx942"`` / ``"gfx950"``) selects the target GPU. The
    ``mfma_f32_4x4x4_{f16,bf16}`` atom this kernel uses is selectable on both
    targets, so the kernel is arch-neutral; ``arch`` is validated (via
    :func:`is_valid_spec_4c`) but does not change the emitted IR.
    """
    spec.validate()
    ok, why = is_valid_spec_4c(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid direct_conv_4c spec for {arch}: {why}")
    if spec.stage_rows:
        return _build_direct_conv_4c_staged(spec)
    p = spec.problem
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block

    io_type = _io_type(p.dtype)

    params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]

    c0 = b.const_i32(0)
    c_W = params["p_Wo"]  # output-width bound for the store guard (runtime)
    c_cpg = b.const_i32(p.cpg)
    c_kpg = b.const_i32(p.kpg)
    # Same addressing convention as the 16c kernel: the per-axis
    # strides are encoded in the input/weight/output ``TensorDescriptor``s
    # below, so the per-iteration body no longer carries pre-multiplied
    # i32 constants like ``c_W_totalC``.
    c_half_bytes = b.const_i32(2)
    oob_sentinel = b.const_i32((1 << 31) - 1)

    tid = b.thread_id_x()
    wave_id = b.div(tid, b.const_i32(spec.wave_size))
    lane = b.mod(tid, b.const_i32(spec.wave_size))
    batch = b.div(lane, b.const_i32(4))
    lane_q = b.mod(lane, b.const_i32(4))

    bx = b.block_id_x()
    by = b.block_id_y()
    # 3-D: a block computes one output plane from KD staged input planes.
    KD = _depth(p)
    depth = _DepthStream(b, p, params, spec.tile_h) if KD > 1 else None
    n = b.block_id_z() if depth is None else depth.plane
    p_rows = p_Hi if depth is None else depth.p_rows
    q_tile_start = b.mul(bx, b.const_i32(spec.block_q))
    group_in_wg = b.add(b.mul(wave_id, b.const_i32(16)), batch)
    g = b.add(b.mul(by, b.const_i32(spec.block_groups)), group_in_wg)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)
    io_vec4_zero = b.zero_vec(io_type, 4)
    zero_acc = b.zero_vec_f32(4)

    # Weights: per (r, s), per lane: B[g*kpg + lane_q, r, s, 0:4].
    # Same descriptor algebra as the 16c kernel but with the kpg=4
    # layout; the leading channel coord is fixed at 0 because the
    # 4c kernel's MFMA 4x4x4 atom processes all 4 channels of one
    # group per lane.
    b_desc = TensorDescriptor.naive(
        "B",
        lengths=[p.total_k, KD * p.KH, p.KW, p.cpg],
        coord_names=("k_out", "r", "s", "c"),
    )
    weights: List[Value] = []
    if spec.dgrad_weights_lds:
        # Fused dgrad weights via LDS: copy the raw slice
        # W[(by*BG .. +BG)*cpg, KH, KW, kpg] (contiguous) with 16-byte loads,
        # then one ds_read_b64_tr_b16 per tap.
        wl_lds, wl_loads = _4c_stage_weights_lds(
            b,
            spec,
            tid=tid,
            by=by,
            b_rsrc=b_rsrc,
            c0=c0,
            c_half_bytes=c_half_bytes,
            oob_sentinel=oob_sentinel,
        )
        for wl_vec, wl_idx in wl_loads:
            b.smem_store_vN(wl_lds, [c0, wl_idx], wl_vec, 8)
        b.sync()
        weights = _4c_read_weights_lds(
            b, spec, wl_lds, wave_c=wave_id, lane=lane, c0=c0
        )
    elif spec.dgrad_fused_weights:
        # Fused dgrad weights: B = W[groups*cpg, KH, KW, kpg] and the lane's
        # fragment element e is W[g*cpg + e, KH-1-r, KW-1-s, lane_q]
        # (= W_T[g*kpg + lane_q, r, s, e]): four scalar loads per tap, once.
        # The leading extent only bounds the descriptor; the offsets read the
        # baked KH, KW and kpg strides alone.
        fw_desc = TensorDescriptor.naive(
            "B",
            lengths=[p.groups * p.cpg, p.KH, p.KW, p.kpg],
            coord_names=("k", "r", "s", "c"),
        )
        fw_k_base = b.mul(g, c_cpg)
        fw_k_stride = p.KH * p.KW * p.kpg
        for r_const in range(p.KH):
            for s_const in range(p.KW):
                fw_off, _ = fw_desc.offset(
                    b,
                    k=fw_k_base,
                    r=b.const_i32(p.KH - 1 - r_const),
                    s=b.const_i32(p.KW - 1 - s_const),
                    c=lane_q,
                )
                elems = []
                for e in range(p.cpg):
                    e_off = b.mul(
                        b.add(fw_off, b.const_i32(e * fw_k_stride)), c_half_bytes
                    )
                    if p.dtype == "bf16":
                        elems.append(b.buffer_load_bf16(b_rsrc, e_off, c0))
                    else:
                        elems.append(b.buffer_load_f16(b_rsrc, e_off, c0))
                weights.append(b.vec_pack(elems, io_type))
    else:
        k_out_val = b.add(b.mul(g, c_kpg), lane_q)
        for _, _, tap_row in _tap_rows(p):
            for s_const in range(p.KW):
                w_off, _ = b_desc.offset(
                    b,
                    k_out=k_out_val,
                    r=b.const_i32(tap_row),
                    s=b.const_i32(_tap_col(p, s_const)),
                    c=c0,
                )
                weights.append(
                    _buf_load_vN(b, p.dtype, b_rsrc, b.mul(w_off, c_half_bytes), c0, 2)
                )

    q_tiles_per_wave = spec.block_q // 4
    acc_tiles: List[List[Value]] = [
        [zero_acc, zero_acc, zero_acc] for _ in range(q_tiles_per_wave)
    ]
    c_stride_4c = p.stride  # build-time capability: shapes the tap offsets

    # Input descriptor: A[N, H, W, total_c] in NHWC.
    # y_iter is the input row index; wo is the output W position.
    # h = y_iter - PAD  (stride-1 in H: the loop walks input rows)
    # w = wo * stride + s - PAD  (stride in W from output column)
    a_desc = direct_a_descriptor_dynamic(
        b, params, pad=p.PAD, stride=p.stride, w_upper=("wo", "s")
    )

    # Output descriptor: D[N, Ho, Wo, total_k] in NHWK.
    d_desc = direct_d_descriptor_dynamic(b, params)

    c_val_groupc = b.mul(g, c_cpg)
    # ``q_pos = q_base + lane_q`` (= ``wo`` for the embed) is the same
    # across all KW values within a qt iter, and ``q_base`` only
    # depends on the unrolled Python ``qt`` index, so we precompute it
    # per qt outside the s-loop. Per-(qt, s) the loader then passes
    # ``wo=q_pos`` and ``s=const`` straight to the descriptor.
    s_consts = [b.const_i32(s) for s in range(p.KW)]

    # ---- the H-row streaming loop ----
    # AOT: H is a kernarg, so the trip count is runtime. The only build-time
    # periodicity in this variant is the accumulator slot rotation (period
    # KH) -- 4c reads straight from DRAM, with no LDS ping-pong -- so the body
    # is unrolled KH times. The step is then a multiple of KH, which keeps the
    # loop variable at 0 mod KH and every slot index a Python constant.
    #
    # The trip count rounds up; rows past the image zero-fill through the A
    # descriptor's ``0 <= h < H`` bound and the flush predicate drops them.
    UNROLL = direct_row_loop_unroll(p.KH, lds_ping_pong=False)
    c_unroll = b.const_i32(UNROLL)
    n_iters_v = b.add(p_rows, b.const_i32(p.KH - 1))

    acc_args = [
        (f"acc_q{qt}_p{pi}", zero_acc)
        for qt in range(q_tiles_per_wave)
        for pi in range(p.KH)
    ]

    def _acc_index(qt: int, pi: int) -> int:
        return qt * p.KH + pi

    for_op = b.scf_for_iter(c0, n_iters_v, c_unroll, acc_args, iv_name="y_row")
    with for_op as (y_base, loop_accs):
        accs_flat = list(loop_accs)

        for j in range(UNROLL):
            y_iter = b.add(y_base, b.const_i32(j))

            inputs_by_qtile: List[List[Value]] = []
            for qt in range(q_tiles_per_wave):
                q_base = b.add(q_tile_start, b.const_i32(qt * 4))
                q_pos = b.add(q_base, lane_q)
                inputs: List[Value] = []
                for z, s_val in ((z, s) for z in range(KD) for s in s_consts):
                    if depth is not None:
                        a_off, valid = depth.a_offset(
                            z=b.const_i32(z),
                            y_iter=y_iter,
                            q_pos=q_pos,
                            W_lds_pos=s_val,
                            c=c_val_groupc,
                        )
                    else:
                        a_off, valid = a_desc.offset(
                            b,
                            n=n,
                            y_iter=y_iter,
                            wo=q_pos,
                            s=s_val,
                            c=c_val_groupc,
                        )
                    safe_a = b.select(valid, b.mul(a_off, c_half_bytes), oob_sentinel)
                    vec = _buf_load_vN(b, p.dtype, a_rsrc, safe_a, c0, 2)
                    vec = b.select(valid, vec, io_vec4_zero)
                    inputs.append(vec)
                inputs_by_qtile.append(inputs)

            for qt in range(q_tiles_per_wave):
                inputs = inputs_by_qtile[qt]
                for tap, (z, r_const, _) in enumerate(_tap_rows(p)):
                    # y_base is 0 mod KH, so the rotating slot collapses to j.
                    p_idx = (j - r_const) % p.KH
                    flat = _acc_index(qt, p_idx)
                    acc = accs_flat[flat]
                    for s_const in range(p.KW):
                        acc = _mfma(
                            b,
                            p.dtype,
                            "4x4x4",
                            weights[tap * p.KW + s_const],
                            inputs[z * p.KW + s_const],
                            acc,
                        )
                    accs_flat[flat] = acc

            # Flush the slot this row completed, then ALWAYS reset it: the
            # first KH-1 rows have a negative flush index and would otherwise
            # leak their r = KH-1 term into a slot a later real output row
            # flushes.
            P_FLUSH = (j - (p.KH - 1)) % p.KH
            p_flush_v = b.add(y_base, b.const_i32(j - (p.KH - 1)))
            row_ok = b.land(b.cmp_ge(p_flush_v, c0), b.cmp_lt(p_flush_v, p_rows))
            if c_stride_4c > 1:
                c_stride_v = b.const_i32(c_stride_4c)
                row_ok = b.land(row_ok, b.cmp_eq(b.mod(p_flush_v, c_stride_v), c0))
                ho_row_v = b.div(p_flush_v, c_stride_v)
            else:
                ho_row_v = p_flush_v
            if depth is not None:
                ho_row_v = b.add(ho_row_v, depth.ho0)
            ho_row_v = b.select(row_ok, ho_row_v, c0)

            k_out_base = b.mul(g, c_kpg)
            for qt in range(q_tiles_per_wave):
                flat = _acc_index(qt, P_FLUSH)
                acc = accs_flat[flat]
                q_base = b.add(q_tile_start, b.const_i32(qt * 4))
                out_q = b.add(q_base, lane_q)
                store_ok = b.land(row_ok, b.cmp_lt(out_q, c_W))
                d_base, _ = d_desc.offset(
                    b,
                    n=n,
                    h=ho_row_v,
                    w=out_q,
                    k=k_out_base,
                )
                safe_d = b.select(store_ok, b.mul(d_base, c_half_bytes), oob_sentinel)
                # MFMA 4x4x4 wave64 per-lane output layout:
                #   acc[i] -> D[n, ho_row, out_q, g*kpg + i]  for i in 0..3
                acc_h = _trunc_f32(b, p.dtype, acc)
                _buf_store_vN(b, p.dtype, d_rsrc, safe_d, c0, acc_h, 2)
                accs_flat[flat] = zero_acc

        b.scf_yield(*accs_flat)

    return b.kernel


# ---------------------------------------------------------------------------
# 8c kernel — cpg = kpg = 8, mfma_f32_16x16x16_f16, one group per wave
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectConv8cSpec:
    """Direct grouped convolution kernel for ``cpg = kpg = 8``.

    Uses the same ``mfma_f32_16x16x16_f16`` atom as the 16c kernel, but
    with ``cpg = kpg = 8``.  Because cpg (8) is half of the K tile width (16),
    two filter columns ``s=0`` and ``s=1`` are folded into the K=16 dimension
    of a single MFMA call, and the residual ``s=2`` column is handled as a
    zero-padded K=16 atom (upper 8 K lanes carry zeros).

    Lane layout (wave64, ``mfma_f32_16x16x16_f16``):
      ``q_in_lane = lane % 16`` — N (output W position) and M (k_out row within group)
      ``c4        = lane // 16`` — K-block selector (0..3)

    K-fold mapping:
      c4 = 0 → s = 0, ch = 0..3   (valid)
      c4 = 1 → s = 0, ch = 4..7   (valid)
      c4 = 2 → s = 1, ch = 0..3   (valid for main atom; zero for s=2 residual)
      c4 = 3 → s = 1, ch = 4..7   (valid for main atom; zero for s=2 residual)

    Output (M dimension): M rows 0..kpg-1 (``q_in_lane < 8``) are valid.
    Rows 8..15 are produced by the MFMA but correspond to out-of-group k_out
    values and are never stored (gated by ``c4 < kpg // 4``).

    Block geometry:
      ``BLOCK_Q = 16`` (N=16 output W positions per block).
      ``BLOCK_GROUPS`` waves per block, each wave owns one group.
      ``threads_per_block = block_groups * 64``.

    Architecture: gfx942 and gfx950 (uses only ``mfma_f32_16x16x16_f16``).
    """

    problem: DirectConvProblem
    name: str = "direct_conv_8c"
    block_q: int = 16
    block_groups: int = 8
    wave_size: int = 64
    double_buffer: bool = True
    # 3-D only: output rows per block (0: a block streams the whole plane).
    tile_h: int = 0

    @property
    def threads_per_block(self) -> int:
        return self.block_groups * self.wave_size

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"bq{self.block_q}",
            f"bg{self.block_groups}" + (f"_th{self.tile_h}" if self.tile_h else ""),
            "db" if self.double_buffer else "sb",
            flags={"bf16": p.dtype == "bf16", **_mfma_dtype_flags(p.dtype)},
        )

    def validate(self) -> None:
        p = self.problem
        if p.dtype not in _DIRECT_STORAGE:
            raise ValueError(f"DirectConv8cSpec: unsupported dtype {p.dtype!r}")
        if p.cpg != 8 or p.kpg != 8:
            raise ValueError(
                f"DirectConv8cSpec expects cpg=kpg=8 (got {p.cpg}, {p.kpg})"
            )
        if p.groups % self.block_groups != 0:
            raise ValueError(
                f"groups {p.groups} not divisible by block_groups {self.block_groups}"
            )
        if self.block_q % 16 != 0:
            raise ValueError("DirectConv8cSpec block_q must be a multiple of 16")


def is_valid_spec_8c(spec: DirectConv8cSpec, arch: str = "gfx950") -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for an 8c spec on ``arch``.

    The 8c kernel folds two S-positions into the K=16 dimension of
    ``mfma_f32_16x16x16_f16`` (or the bf16 counterpart), which is present on
    both gfx942 and gfx950.

    fp32 storage (``"fp32"`` / ``"tf32"``) issues the same two 4-wide logical
    atoms per filter row through :func:`_mma_f32_chain`: on gfx950 TF32 they
    pair into one emulated 16x16x32 atom (s=0/1 and s=2, no padding).
    """
    why = channel_totals_reason(spec.problem, takes_3d=True)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    if p.dtype not in _DIRECT_STORAGE:
        return False, (
            f"unsupported dtype {p.dtype!r}; expected 'fp16', 'bf16', 'fp32' or 'tf32'"
        )
    why = forward_padding_reason(p) or _tile_h_reason(spec)
    if why is not None:
        return False, why
    # the 8c kernel folds taps s=0/1 into one MFMA atom and handles s=2 as a
    # separate residual, so the filter has to be exactly three wide.
    if p.KW != 3:
        return False, f"the 8c kernel is built for a 3-wide filter (got KW={p.KW})"
    if p.stride != 1 and _depth(p) == 1:
        return False, f"stride > 1 is not supported (got {p.stride})"
    if p.cpg != 8 or p.kpg != 8:
        return False, f"DirectConv8cSpec expects cpg=kpg=8 (got {p.cpg}, {p.kpg})"
    if p.groups % spec.block_groups != 0:
        return (
            False,
            f"groups {p.groups} not divisible by block_groups {spec.block_groups}",
        )
    if spec.block_q % 16 != 0:
        return False, "DirectConv8cSpec block_q must be a multiple of 16"
    if _is_f32_storage(p.dtype):
        why = _fixed_cpg_f32_reason(spec, arch, m=16, frag=4)
        return (False, why) if why else (True, "ok")
    ab_dtype = "bf16" if p.dtype == "bf16" else "f16"
    if not target.mma.has_shape(
        a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=16, n=16, k=16
    ):
        return False, f"missing 16x16x16 {ab_dtype} MFMA atom on {arch}"
    return True, "ok"


def build_direct_conv_8c(spec: DirectConv8cSpec, arch: str = "gfx950") -> KernelDef:
    """Build the IR for one direct conv 8c kernel instance.

    Kernel structure:
      - ``BLOCK_Q = 16``, ``BLOCK_GROUPS`` waves per block, each wave owns
        one convolution group (cpg = kpg = 8).
      - Inner MFMA atom: ``mfma_f32_16x16x16_f16``.  Since cpg=8 < K=16, two
        filter columns (s=0 and s=1) are folded into the K=16 dimension; the
        residual s=2 column is handled as a zero-padded K=16 atom (same trick
        as the fold_k32 S=2 residual in the 16c kernel, but at K=16 scale).
      - Output M rows 8..15 are wasted (kpg=8 < M=16); only c4 in {0,1}
        produce valid k_out addresses and are stored.
      - LDS double-buffered (same ping-pong scheme as the 16c kernel).

    MFMA lane layout (``mfma_f32_16x16x16_f16``, wave64):
      ``q_in_lane = lane % 16``:
        - A operand: M row (k_out within group, valid 0..7; rows 8..15 → zeros)
        - B operand: N column (output W position)
        - C output:  N column
      ``c4 = lane // 16``:
        - A/B operand: K block (c4 in {0,1} → s=0 channels; c4 in {2,3} → s=1 channels)
        - C output: selects 4 consecutive M rows (c4*4 .. c4*4+3); only c4 in {0,1}
          correspond to valid k_out (0..3 and 4..7); c4 in {2,3} are never stored.
    """
    spec.validate()
    ok, why = is_valid_spec_8c(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid direct_conv_8c spec for {arch}: {why}")
    p = spec.problem
    io_type = _io_type(p.dtype)

    BLOCK_Q = spec.block_q
    BLOCK_GROUPS = spec.block_groups
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    Ho = p.Ho
    Wo = p.Wo
    LDS_W = (BLOCK_Q - 1) * p.stride + p.KW
    # LDS row: (LDS_W positions) × (BLOCK_GROUPS groups) × (cpg=8 channels)
    LDS_ROW_FP16 = _depth(p) * LDS_W * BLOCK_GROUPS * p.cpg
    LOAD_VEC = 4
    NUM_VEC4 = LDS_ROW_FP16 // LOAD_VEC
    PASSES = (NUM_VEC4 + THREADS - 1) // THREADS

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Wo = params["p_Wo"]

    c0 = b.const_i32(0)
    c_wave = b.const_i32(WAVE)
    c_BG = b.const_i32(BLOCK_GROUPS)
    c_BQ = b.const_i32(BLOCK_Q)
    c_cpg = b.const_i32(p.cpg)
    c_kpg = b.const_i32(p.kpg)
    c_W = p_Wo  # output-width bound for the store guard (runtime)
    c_BG_cpg = b.const_i32(BLOCK_GROUPS * p.cpg)
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))  # bytes per element
    oob_sentinel = b.const_i32((1 << 31) - 1)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    # Lane decomposition: identical to 16c kernel.
    # c4: K-block index (0..3); selects s-position and channel block.
    # q_in_lane: M row (k_out within group) and N column (output W position).
    c4 = b.div(lane, b.const_i32(16))
    q_in_lane = b.mod(lane, b.const_i32(16))

    # K-fold mapping (mirrors fold_k32 in 16c but at K=16 scale):
    #   c4 in {0,1} → s=0, ch_block = (c4 % 2) * 4 ∈ {0, 4}
    #   c4 in {2,3} → s=1, ch_block = (c4 % 2) * 4 ∈ {0, 4}
    s_lane = b.div(c4, b.const_i32(2))  # 0, 0, 1, 1
    ch_lane = b.mul(b.mod(c4, b.const_i32(2)), b.const_i32(4))  # 0, 4, 0, 4

    # Lanes in the "low half" (c4 ∈ {0,1}) carry valid data for the s=2
    # residual atom; lanes in the "high half" (c4 ∈ {2,3}) are zeroed.
    lane_in_lo_half = b.cmp_lt(c4, b.const_i32(2))

    # Grid: bx=Q-tile, by=group-tile, bz=batch
    bx = b.block_id_x()
    by = b.block_id_y()
    # 3-D: a block computes one output plane from KD staged input planes.
    KD = _depth(p)
    depth = _DepthStream(b, p, params, spec.tile_h) if KD > 1 else None
    n = b.block_id_z() if depth is None else depth.plane
    p_rows = p_Hi if depth is None else depth.p_rows
    g_tile = by
    g = b.add(b.mul(g_tile, c_BG), wave_id)
    q_tile_start = b.mul(bx, c_BQ)

    # LDS allocation (same over-allocation scheme as 16c to absorb OOB writes).
    lds_total_fp16 = PASSES * THREADS * LOAD_VEC
    A_smem = b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_a")
    B_smem = (
        b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_b")
        if spec.double_buffer
        else A_smem
    )

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    fp16x4_zero = b.zero_vec(io_type, 4)
    zero_acc = b.zero_vec_f32(4)

    # Weight loads (constant across the H-loop).
    # For the folded main atom (s=0 + s=1 → K=16):
    #   each lane loads 4 f16 at weight[k_out_val, r, s_lane, ch_lane..ch_lane+3].
    # For the s=2 residual (zero-padded K=16 atom):
    #   c4 in {0,1}: load 4 f16 at weight[k_out_val, r, 2, ch_lane..ch_lane+3].
    #   c4 in {2,3}: load zero vec4.
    #
    # k_out_val = g*kpg + q_in_lane, with q_in_lane ∈ {0..15}.
    # For q_in_lane ≥ kpg=8 the address is out of range for this group, but
    # the corresponding C rows (c4 in {2,3}) are never stored, so the garbage
    # load values never reach the output.
    b_desc = TensorDescriptor.naive(
        "B",
        lengths=[p.total_k, KD * p.KH, p.KW, p.cpg],
        coord_names=("k_out", "r", "s", "c"),
    )
    k_out_val = b.add(b.mul(g, c_kpg), q_in_lane)

    weights_main: List[Value] = []  # one per r: s=0+s=1 folded into K=16
    weights_s2: List[Value] = []  # one per r: s=2 zero-padded residual

    s_main = s_lane if not _upsample(p) else b.sub(b.const_i32(p.KW - 1), s_lane)
    for _, _, tap_row in _tap_rows(p):
        r_i = b.const_i32(tap_row)
        # Main atom: s_lane selects s=0 (c4 ∈ {0,1}) or s=1 (c4 ∈ {2,3}).
        w_off_main, _ = b_desc.offset(b, k_out=k_out_val, r=r_i, s=s_main, c=ch_lane)
        weights_main.append(
            _load_elems(b, p.dtype, b_rsrc, b.mul(w_off_main, c_half_bytes), c0, 4)
        )
        # Residual s=2: valid only for c4 ∈ {0,1} (lower half of K).
        w_off_s2, _ = b_desc.offset(
            b, k_out=k_out_val, r=r_i, s=b.const_i32(_tap_col(p, 2)), c=ch_lane
        )
        w_s2 = _load_elems(b, p.dtype, b_rsrc, b.mul(w_off_s2, c_half_bytes), c0, 4)
        weights_s2.append(b.select(lane_in_lo_half, w_s2, fp16x4_zero))

    # LDS loader (same chunk-decomposition algebra as 16c but with cpg=8).
    # chunk_idx decomposes into (W_lds, group_in_wg, ch_block) where ch_block
    # selects 4 out of 8 channels — hence 2 ch_blocks (not 4 as in 16c).
    chunk_desc = TensorDescriptor.naive(
        "chunk_unmerge",
        lengths=[KD * LDS_W, BLOCK_GROUPS, 2],
        coord_names=("W_lds", "group_in_wg", "ch_block"),
    ).transform(
        unmerge_magic(
            "chunk_idx",
            into=("W_lds", "group_in_wg", "ch_block"),
            dims=[KD * LDS_W, BLOCK_GROUPS, 2],
        ),
    )
    chunk_meta = []
    for pass_idx in range(PASSES):
        chunk_idx = b.add(tid, b.const_i32(pass_idx * THREADS))
        decoded = chunk_desc.unmerge_lower(b, chunk_idx=chunk_idx)
        ch_block = decoded["ch_block"]
        group_in_wg = decoded["group_in_wg"]
        W_lds = decoded["W_lds"]
        in_bounds = b.cmp_lt(chunk_idx, b.const_i32(NUM_VEC4))
        abs_group = b.add(b.mul(g_tile, c_BG), group_in_wg)
        chunk_meta.append(
            {
                "chunk_idx": chunk_idx,
                "ch_block": ch_block,
                "group_in_wg": group_in_wg,
                "W_lds": W_lds,
                "in_bounds": in_bounds,
                "abs_group": abs_group,
            }
        )

    a_desc = direct_a_descriptor_dynamic(b, params, pad=p.PAD, stride=p.stride)

    c_stride_8c = p.stride

    def issue_dram_load(y_iter_val):
        out = []
        for cm in chunk_meta:
            c_val = b.add(
                b.mul(cm["abs_group"], c_cpg),
                b.mul(cm["ch_block"], b.const_i32(4)),
            )
            if depth is not None:
                c_lds_w = b.const_i32(LDS_W)
                a_off_elems, addr_valid = depth.a_offset(
                    z=b.div(cm["W_lds"], c_lds_w),
                    y_iter=y_iter_val,
                    q_pos=q_tile_start,
                    W_lds_pos=b.mod(cm["W_lds"], c_lds_w),
                    c=c_val,
                )
            else:
                a_off_elems, addr_valid = a_desc.offset(
                    b,
                    n=n,
                    y_iter=y_iter_val,
                    q_pos=q_tile_start,
                    W_lds_pos=cm["W_lds"],
                    c=c_val,
                )
            valid = b.land(addr_valid, cm["in_bounds"])
            a_off_bytes = b.mul(a_off_elems, c_half_bytes)
            safe_off = b.select(valid, a_off_bytes, oob_sentinel)
            a_vec = _load_elems(b, p.dtype, a_rsrc, safe_off, c0, 4)
            a_vec = b.select(valid, a_vec, fp16x4_zero)
            lds_idx = b.mul(cm["chunk_idx"], b.const_i32(4))
            out.append((a_vec, lds_idx))
        return out

    def store_to_lds(loads, lds):
        for a_vec, lds_idx in loads:
            b.smem_store_vN(lds, [c0, lds_idx], a_vec, 4)

    q_subtiles = BLOCK_Q // 16

    def lds_read_input_main(q_subtile: int, lds, z: int = 0) -> Value:
        """Per-lane <4 x half> read from LDS for the s-folded K=16 main atom.

        Lane ``q_in_lane`` owns output column ``q_subtile*16 + q_in_lane``.
        ``s_lane`` (0 or 1) selects the filter column encoded in the K-fold.
        LDS offset: ``(q_in_lane + q_subtile*16) * stride + s_lane``.
        """
        W_lds_idx = b.add(
            b.mul(
                b.add(q_in_lane, b.const_i32(q_subtile * 16)), b.const_i32(c_stride_8c)
            ),
            s_lane if z == 0 else b.add(s_lane, b.const_i32(z * LDS_W)),
        )
        ch_block_idx = b.div(ch_lane, b.const_i32(4))
        lds_idx = b.add(
            b.add(
                b.mul(W_lds_idx, c_BG_cpg),
                b.mul(wave_id, c_cpg),
            ),
            b.mul(ch_block_idx, b.const_i32(4)),
        )
        return b.smem_load_vN(lds, c0, lds_idx, dtype=io_type, n=4)

    def lds_read_input_s2(q_subtile: int, lds, z: int = 0) -> Value:
        """Per-lane <4 x half> read from LDS for the s=2 residual.

        LDS offset: ``(q_in_lane + q_subtile*16) * stride + 2``.
        Valid only for c4 ∈ {0,1}; upper K half is zeroed.
        """
        W_lds_idx = b.add(
            b.mul(
                b.add(q_in_lane, b.const_i32(q_subtile * 16)), b.const_i32(c_stride_8c)
            ),
            b.const_i32(z * LDS_W + 2),
        )
        ch_block_idx = b.div(ch_lane, b.const_i32(4))
        lds_idx = b.add(
            b.add(
                b.mul(W_lds_idx, c_BG_cpg),
                b.mul(wave_id, c_cpg),
            ),
            b.mul(ch_block_idx, b.const_i32(4)),
        )
        vec = b.smem_load_vN(lds, c0, lds_idx, dtype=io_type, n=4)
        return b.select(lane_in_lo_half, vec, fp16x4_zero)

    # Prologue: prefetch row 0 into A_smem.
    store_to_lds(issue_dram_load(c0), A_smem)
    b.sync()

    # ---- the H-row streaming loop ----
    # AOT: H is a kernarg. The body is unrolled lcm(2, KH) times so the LDS
    # ping-pong (period 2) and the accumulator slot rotation (period KH) both
    # line up with the body boundary and stay Python constants while y is
    # runtime. See direct_row_loop_unroll.
    UNROLL = direct_row_loop_unroll(p.KH)
    c_unroll = b.const_i32(UNROLL)
    n_iters_v = b.add(p_rows, b.const_i32(p.KH - 1))

    d_desc = direct_d_descriptor_dynamic(b, params)

    acc_args = [
        (f"acc_q{qt}_p{pi}", zero_acc) for qt in range(q_subtiles) for pi in range(p.KH)
    ]

    def _acc_index(qt: int, pi: int) -> int:
        return qt * p.KH + pi

    for_op = b.scf_for_iter(c0, n_iters_v, c_unroll, acc_args, iv_name="y_row")
    with for_op as (y_base, loop_accs):
        accs_flat = list(loop_accs)

        for j in range(UNROLL):
            cur = A_smem if (j % 2 == 0 or not spec.double_buffer) else B_smem
            nxt = B_smem if (j % 2 == 0 or not spec.double_buffer) else A_smem

            inputs_main_by_q = [
                [lds_read_input_main(qt, cur, z) for z in range(KD)]
                for qt in range(q_subtiles)
            ]
            inputs_s2_by_q = [
                [lds_read_input_s2(qt, cur, z) for z in range(KD)]
                for qt in range(q_subtiles)
            ]

            # Rows past the image zero-fill through the descriptor bound, so
            # the next-row prefetch needs no guard.
            loads_next = (
                []
                if depth is not None and depth.row_is_zero(j + 1)
                else issue_dram_load(b.add(y_base, b.const_i32(j + 1)))
            )

            for qt in range(q_subtiles):
                for w_idx, (z, r_const, _) in enumerate(_tap_rows(p)):
                    if depth is not None and depth.tap_is_dead(j, r_const):
                        continue
                    inp_main = inputs_main_by_q[qt][z]
                    inp_s2 = inputs_s2_by_q[qt][z]
                    # y_base is 0 mod KH, so the rotating slot collapses to j.
                    p_idx = (j - r_const) % p.KH
                    flat = _acc_index(qt, p_idx)
                    acc_in = accs_flat[flat]
                    if _is_f32_storage(p.dtype):
                        # Same two logical atoms on fp32 / TF32 MFMAs; gfx950
                        # TF32 pairs them into one emulated 16x16x32 atom.
                        acc_in = _mma_f32_chain(
                            b,
                            arch,
                            p.dtype,
                            16,
                            [
                                (weights_main[w_idx], inp_main),
                                (weights_s2[w_idx], inp_s2),
                            ],
                            acc_in,
                        )
                        accs_flat[flat] = acc_in
                        continue
                    # Main atom: s=0 and s=1 folded into K=16.
                    acc_in = _mfma(
                        b, p.dtype, "16x16x16", weights_main[w_idx], inp_main, acc_in
                    )
                    # Residual atom: s=2, zero-padded to K=16 (upper lanes zero).
                    acc_in = _mfma(
                        b, p.dtype, "16x16x16", weights_s2[w_idx], inp_s2, acc_in
                    )
                    accs_flat[flat] = acc_in

            # Single-buffer read-after-write guard; see the 16c builder.
            if not spec.double_buffer:
                b.sync()
            store_to_lds(loads_next, nxt)
            b.sync()

            P_FLUSH = (j - (p.KH - 1)) % p.KH
            p_flush_v = b.add(y_base, b.const_i32(j - (p.KH - 1)))
            row_ok = b.land(b.cmp_ge(p_flush_v, c0), b.cmp_lt(p_flush_v, p_rows))
            if c_stride_8c > 1:
                c_stride_v = b.const_i32(c_stride_8c)
                row_ok = b.land(row_ok, b.cmp_eq(b.mod(p_flush_v, c_stride_v), c0))
                ho_row_v = b.div(p_flush_v, c_stride_v)
            else:
                ho_row_v = p_flush_v
            if depth is not None:
                ho_row_v = b.add(ho_row_v, depth.ho0)
            ho_row_v = b.select(row_ok, ho_row_v, c0)

            for qt in range(q_subtiles):
                flat = _acc_index(qt, P_FLUSH)
                acc_to_flush = accs_flat[flat]
                out_q = b.add(b.add(q_tile_start, b.const_i32(qt * 16)), q_in_lane)
                out_q_valid = b.cmp_lt(out_q, c_W)
                # C output layout for mfma_f32_16x16x16_f16 (wave64):
                #   row = c4 * 4 + slot (slot in 0..3), col = q_in_lane.
                # Valid k_out rows: c4 * 4 in {0,4} (c4 in {0,1}, since kpg=8).
                # c4 in {2,3} -> rows 8..15 are out-of-group; never stored.
                k_val = b.add(b.mul(g, c_kpg), b.mul(c4, b.const_i32(4)))
                c4_valid = b.cmp_lt(c4, b.const_i32(p.kpg // 4))
                d_base, _ = d_desc.offset(
                    b,
                    n=n,
                    h=ho_row_v,
                    w=out_q,
                    k=k_val,
                )
                d_base_bytes = b.mul(d_base, c_half_bytes)
                store_valid = b.land(b.land(out_q_valid, c4_valid), row_ok)
                safe_d_off = b.select(store_valid, d_base_bytes, oob_sentinel)
                _store_from_f32(b, p.dtype, d_rsrc, safe_d_off, c0, acc_to_flush, 4)
                accs_flat[flat] = zero_acc

        b.scf_yield(*accs_flat)

    return b.kernel


# ---------------------------------------------------------------------------
# 32c kernel — cpg = kpg = 32, mfma_f32_32x32x8_f16, one group per wave
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectConv32cSpec:
    """Direct grouped convolution kernel for ``cpg = kpg = 32``.

    Uses ``mfma_f32_32x32x8_f16`` (gfx950 only, wave64).  Each wave processes
    one convolution group:
      M = kpg = 32  — fully covers all output channels per group.
      N = BLOCK_Q   — output W positions per block (default 32).
      K = 8 per atom — cpg=32 channels split across 4 atoms per (r, s) step.

    Lane layout (``mfma_f32_32x32x8_f16``, wave64):
      ``q_in_lane = lane % 32`` — M row (k_out within group) and N column (output W).
      ``k_blk     = lane // 32`` — K-block selector (0 or 1).

    Per (r, s), 4 MFMA calls cover all 32 input channels:
      atom 0: ch = 0..7   (k_blk=0 → ch=0..3, k_blk=1 → ch=4..7)
      atom 1: ch = 8..15  (k_blk=0 → ch=8..11, k_blk=1 → ch=12..15)
      atom 2: ch = 16..23 (k_blk=0 → ch=16..19, k_blk=1 → ch=20..23)
      atom 3: ch = 24..31 (k_blk=0 → ch=24..27, k_blk=1 → ch=28..31)

    C output (16 f32 per lane, wave64 32×32 layout):
      For slot i ∈ {0..15}:
        row = (i // 4) * 8 + (lane // 32) * 4 + (i % 4)
        col = lane % 32
      Slots 0..3 produce rows 0,1,2,3 (k_blk=0) or 4,5,6,7 (k_blk=1) per octant.

    Architecture: gfx942 and gfx950 (``mfma_f32_32x32x8_f16`` is in the MMA
    catalog for both).
    """

    problem: DirectConvProblem
    name: str = "direct_conv_32c"
    block_q: int = 32
    block_groups: int = 4
    wave_size: int = 64
    double_buffer: bool = True
    # 3-D only: output rows per block (0: a block streams the whole plane).
    tile_h: int = 0
    # 3-D only: 16-column tiles on the 16x16x32 atom, two waves per group (16
    # filters each), for images much narrower than the 32x32x8 atom's 32 columns.
    narrow_q: bool = False

    @property
    def threads_per_block(self) -> int:
        return self.block_groups * self.wave_size * (2 if self.narrow_q else 1)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"bq{self.block_q}",
            f"bg{self.block_groups}"
            + (f"_th{self.tile_h}" if self.tile_h else "")
            + ("_nq" if self.narrow_q else ""),
            "db" if self.double_buffer else "sb",
            flags={"bf16": p.dtype == "bf16", **_mfma_dtype_flags(p.dtype)},
        )

    def validate(self) -> None:
        p = self.problem
        if p.dtype not in _DIRECT_STORAGE:
            raise ValueError(f"DirectConv32cSpec: unsupported dtype {p.dtype!r}")
        if p.cpg != 32 or p.kpg != 32:
            raise ValueError(
                f"DirectConv32cSpec expects cpg=kpg=32 (got {p.cpg}, {p.kpg})"
            )
        if p.groups % self.block_groups != 0:
            raise ValueError(
                f"groups {p.groups} not divisible by block_groups {self.block_groups}"
            )
        if self.block_q % (16 if self.narrow_q else 32) != 0:
            raise ValueError("DirectConv32cSpec block_q must be a multiple of 32")


def is_valid_spec_32c(
    spec: DirectConv32cSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a 32c spec on ``arch``.

    The 32c kernel uses ``mfma_f32_32x32x8_f16`` or ``mfma_f32_32x32x8_bf16``,
    which are present in the rocke MMA catalog for both gfx942 and gfx950.

    fp32 storage (``"fp32"`` / ``"tf32"``) issues the same 4-wide logical
    32x32 atoms through :func:`_mma_f32_chain`; on gfx950 TF32 consecutive
    channel atoms pair into one emulated 32x32x16 atom (no padding).
    """
    why = channel_totals_reason(spec.problem, takes_3d=True)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    if p.dtype not in _DIRECT_STORAGE:
        return False, (
            f"unsupported dtype {p.dtype!r}; expected 'fp16', 'bf16', 'fp32' or 'tf32'"
        )
    why = forward_padding_reason(p) or _tile_h_reason(spec)
    if why is not None:
        return False, why
    if spec.narrow_q and _depth(p) == 1:
        return False, "narrow_q applies to the 3-D kernels only"
    if p.stride != 1 and _depth(p) == 1:
        return False, f"stride > 1 is not supported (got {p.stride})"
    if p.cpg != 32 or p.kpg != 32:
        return False, f"DirectConv32cSpec expects cpg=kpg=32 (got {p.cpg}, {p.kpg})"
    if p.groups % spec.block_groups != 0:
        return (
            False,
            f"groups {p.groups} not divisible by block_groups {spec.block_groups}",
        )
    if spec.block_q % (16 if spec.narrow_q else 32) != 0:
        return False, "DirectConv32cSpec block_q must be a multiple of 32"
    if _is_f32_storage(p.dtype):
        why = _fixed_cpg_f32_reason(spec, arch, m=32, frag=4)
        return (False, why) if why else (True, "ok")
    ab_dtype = "bf16" if p.dtype == "bf16" else "f16"
    if not target.mma.has_shape(
        a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=32, n=32, k=8
    ):
        return False, f"missing 32x32x8 {ab_dtype} MFMA atom on {arch}"
    return True, "ok"


def build_direct_conv_32c(spec: DirectConv32cSpec, arch: str = "gfx950") -> KernelDef:
    """Build the IR for one direct conv 32c kernel instance.

    Kernel structure:
      - BLOCK_Q = 32 (N=32 output W positions), BLOCK_GROUPS waves per block,
        each wave owns one convolution group (cpg = kpg = 32).
      - MFMA atom: ``mfma_f32_32x32x8_f16`` — M=32 matches kpg exactly.
      - Per (r, s): 4 consecutive MFMA calls cover all cpg=32 channels in
        K-chunks of 8 (ch_start = 0, 8, 16, 24).
      - C output: 16 f32 per lane (32×32 / 64 lanes).
        For slot i: row = (i//4)*8 + (lane//32)*4 + (i%4), col = lane%32.
        The 16 slots are stored as 8 pairs of consecutive k_out values
        (2 slots per store → 4 halves = 1 dwordx2 store).
      - LDS double-buffered (same ping-pong scheme as 16c).

    MFMA lane layout (``mfma_f32_32x32x8_f16``, wave64):
      ``q_in_lane = lane % 32``: M row and N column simultaneously.
      ``k_blk     = lane // 32``: K-block (0 → ch=0..3, 1 → ch=4..7 within atom).
    """
    spec.validate()
    ok, why = is_valid_spec_32c(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid direct_conv_32c spec for {arch}: {why}")
    p = spec.problem
    io_type = _io_type(p.dtype)

    BLOCK_Q = spec.block_q
    BLOCK_GROUPS = spec.block_groups
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    Ho = p.Ho
    Wo = p.Wo
    LDS_W = (BLOCK_Q - 1) * p.stride + p.KW
    LDS_ROW_FP16 = _depth(p) * LDS_W * BLOCK_GROUPS * p.cpg
    LOAD_VEC = 4
    NUM_VEC4 = LDS_ROW_FP16 // LOAD_VEC
    PASSES = (NUM_VEC4 + THREADS - 1) // THREADS
    N_CH_BLOCKS = p.cpg // LOAD_VEC  # = 8 for cpg=32

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Wo = params["p_Wo"]

    c0 = b.const_i32(0)
    c_wave = b.const_i32(WAVE)
    c_BG = b.const_i32(BLOCK_GROUPS)
    c_BQ = b.const_i32(BLOCK_Q)
    c_cpg = b.const_i32(p.cpg)
    c_kpg = b.const_i32(p.kpg)
    c_W = p_Wo  # output-width bound for the store guard (runtime)
    c_BG_cpg = b.const_i32(BLOCK_GROUPS * p.cpg)
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))  # bytes per element
    oob_sentinel = b.const_i32((1 << 31) - 1)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    # Lane decomposition for mfma_f32_32x32x8_{f16,bf16} (wave64):
    #   q_in_lane = lane % 32 → M row (k_out within group) and N col (output W)
    #   k_blk     = lane // 32 → K-block (0 → ch=0..3, 1 → ch=4..7 within each atom)
    # narrow_q (16x16x32): q_in_lane = lane % 16, k_blk = lane // 16 selects 8
    # channels, and the two waves of a group take filters 0..15 and 16..31.
    Q_ATOM, N_ATOMS, FRAG = (16, 1, 8) if spec.narrow_q else (32, 4, 4)
    q_in_lane = b.mod(lane, b.const_i32(Q_ATOM))
    k_blk = b.div(lane, b.const_i32(Q_ATOM))
    m_base = None
    if spec.narrow_q:
        m_base = b.mul(b.mod(wave_id, b.const_i32(2)), b.const_i32(16))
        wave_id = b.div(wave_id, b.const_i32(2))

    bx = b.block_id_x()
    by = b.block_id_y()
    # 3-D: a block computes one output plane from KD staged input planes.
    KD = _depth(p)
    depth = _DepthStream(b, p, params, spec.tile_h) if KD > 1 else None
    n = b.block_id_z() if depth is None else depth.plane
    p_rows = p_Hi if depth is None else depth.p_rows
    g_tile = by
    g = b.add(b.mul(g_tile, c_BG), wave_id)
    q_tile_start = b.mul(bx, c_BQ)

    lds_total_fp16 = PASSES * THREADS * LOAD_VEC
    A_smem = b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_a")
    B_smem = (
        b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_b")
        if spec.double_buffer
        else A_smem
    )

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    fp16x4_zero = b.zero_vec(io_type, 4)
    zero_acc = b.zero_vec_f32(4 if spec.narrow_q else 16)

    # Weight loads: per (r, s, atom_idx), each lane loads 4 elements at
    #   weight[k_out_val, r, s, ch_start + k_blk*4 .. ch_start + k_blk*4 + 3]
    # where ch_start = atom_idx * 8, k_out_val = g*kpg + q_in_lane.
    b_desc = TensorDescriptor.naive(
        "B",
        lengths=[p.total_k, KD * p.KH, p.KW, p.cpg],
        coord_names=("k_out", "r", "s", "c"),
    )
    k_out_val = b.add(b.mul(g, c_kpg), q_in_lane)
    if m_base is not None:
        k_out_val = b.add(k_out_val, m_base)
    ch_in_atom = b.mul(k_blk, b.const_i32(FRAG))  # 0 or 4 within the 8-ch atom

    weights: List[List[List[Value]]] = []
    for _, _, tap_row in _tap_rows(p):
        weights_r = []
        for s_const in range(p.KW):
            weights_rs = []
            for atom_idx in range(N_ATOMS):
                ch_start = atom_idx * 8
                ch_off = b.add(b.const_i32(ch_start), ch_in_atom)
                w_off, _ = b_desc.offset(
                    b,
                    k_out=k_out_val,
                    r=b.const_i32(tap_row),
                    s=b.const_i32(_tap_col(p, s_const)),
                    c=ch_off,
                )
                weights_rs.append(
                    _load_elems(
                        b, p.dtype, b_rsrc, b.mul(w_off, c_half_bytes), c0, FRAG
                    )
                )
            weights_r.append(weights_rs)
        weights.append(weights_r)

    # LDS loader: chunk_idx → (W_lds, group_in_wg, ch_block) with ch_block ∈ {0..7}.
    chunk_desc = TensorDescriptor.naive(
        "chunk_unmerge",
        lengths=[KD * LDS_W, BLOCK_GROUPS, N_CH_BLOCKS],
        coord_names=("W_lds", "group_in_wg", "ch_block"),
    ).transform(
        unmerge_magic(
            "chunk_idx",
            into=("W_lds", "group_in_wg", "ch_block"),
            dims=[KD * LDS_W, BLOCK_GROUPS, N_CH_BLOCKS],
        ),
    )
    chunk_meta = []
    for pass_idx in range(PASSES):
        chunk_idx = b.add(tid, b.const_i32(pass_idx * THREADS))
        decoded = chunk_desc.unmerge_lower(b, chunk_idx=chunk_idx)
        ch_block = decoded["ch_block"]
        group_in_wg = decoded["group_in_wg"]
        W_lds = decoded["W_lds"]
        in_bounds = b.cmp_lt(chunk_idx, b.const_i32(NUM_VEC4))
        abs_group = b.add(b.mul(g_tile, c_BG), group_in_wg)
        chunk_meta.append(
            {
                "chunk_idx": chunk_idx,
                "ch_block": ch_block,
                "group_in_wg": group_in_wg,
                "W_lds": W_lds,
                "in_bounds": in_bounds,
                "abs_group": abs_group,
            }
        )

    a_desc = direct_a_descriptor_dynamic(b, params, pad=p.PAD, stride=p.stride)

    c_stride_32c = p.stride

    def issue_dram_load(y_iter_val):
        out = []
        for cm in chunk_meta:
            c_val = b.add(
                b.mul(cm["abs_group"], c_cpg),
                b.mul(cm["ch_block"], b.const_i32(4)),
            )
            if depth is not None:
                c_lds_w = b.const_i32(LDS_W)
                a_off_elems, addr_valid = depth.a_offset(
                    z=b.div(cm["W_lds"], c_lds_w),
                    y_iter=y_iter_val,
                    q_pos=q_tile_start,
                    W_lds_pos=b.mod(cm["W_lds"], c_lds_w),
                    c=c_val,
                )
            else:
                a_off_elems, addr_valid = a_desc.offset(
                    b,
                    n=n,
                    y_iter=y_iter_val,
                    q_pos=q_tile_start,
                    W_lds_pos=cm["W_lds"],
                    c=c_val,
                )
            valid = b.land(addr_valid, cm["in_bounds"])
            a_off_bytes = b.mul(a_off_elems, c_half_bytes)
            safe_off = b.select(valid, a_off_bytes, oob_sentinel)
            a_vec = _load_elems(b, p.dtype, a_rsrc, safe_off, c0, 4)
            a_vec = b.select(valid, a_vec, fp16x4_zero)
            lds_idx = b.mul(cm["chunk_idx"], b.const_i32(4))
            out.append((a_vec, lds_idx))
        return out

    def store_to_lds(loads, lds):
        for a_vec, lds_idx in loads:
            b.smem_store_vN(lds, [c0, lds_idx], a_vec, 4)

    def lds_read_input(
        q_subtile: int, s_const: int, atom_idx: int, lds, z: int = 0
    ) -> Value:
        """Per-lane <4 x half/bfloat> read from LDS for one K-atom of the 32c kernel.

        Lane ``q_in_lane`` owns output column ``q_subtile*32 + q_in_lane``.
        LDS offset: ``(q_in_lane + q_subtile*32) * stride + s_const``.
        atom_idx selects ch_start = atom_idx*8; k_blk selects the 4-ch half.
        """
        ch_start = atom_idx * 8
        W_lds_idx = b.add(
            b.mul(
                b.add(q_in_lane, b.const_i32(q_subtile * Q_ATOM)),
                b.const_i32(c_stride_32c),
            ),
            b.const_i32(z * LDS_W + s_const),
        )
        ch_off = b.add(b.const_i32(ch_start), b.mul(k_blk, b.const_i32(FRAG)))
        lds_idx = b.add(
            b.add(
                b.mul(W_lds_idx, c_BG_cpg),
                b.mul(wave_id, c_cpg),
            ),
            ch_off,
        )
        return b.smem_load_vN(lds, c0, lds_idx, dtype=io_type, n=FRAG)

    q_subtiles = BLOCK_Q // Q_ATOM

    store_to_lds(issue_dram_load(c0), A_smem)
    b.sync()

    # ---- the H-row streaming loop ----
    # AOT: H is a kernarg. The body is unrolled lcm(2, KH) times so the LDS
    # ping-pong (period 2) and the accumulator slot rotation (period KH) both
    # line up with the body boundary. See direct_row_loop_unroll.
    UNROLL = direct_row_loop_unroll(p.KH)
    c_unroll = b.const_i32(UNROLL)
    n_iters_v = b.add(p_rows, b.const_i32(p.KH - 1))

    d_desc = direct_d_descriptor_dynamic(b, params)

    acc_args = [
        (f"acc_q{qt}_p{pi}", zero_acc) for qt in range(q_subtiles) for pi in range(p.KH)
    ]

    def _acc_index(qt: int, pi: int) -> int:
        return qt * p.KH + pi

    for_op = b.scf_for_iter(c0, n_iters_v, c_unroll, acc_args, iv_name="y_row")
    with for_op as (y_base, loop_accs):
        accs_flat = list(loop_accs)

        for j in range(UNROLL):
            cur = A_smem if (j % 2 == 0 or not spec.double_buffer) else B_smem
            nxt = B_smem if (j % 2 == 0 or not spec.double_buffer) else A_smem

            inputs_by_q = [
                [
                    [
                        [
                            lds_read_input(qt, s_const, atom_idx, cur, z)
                            for atom_idx in range(N_ATOMS)
                        ]
                        for s_const in range(p.KW)
                    ]
                    for z in range(KD)
                ]
                for qt in range(q_subtiles)
            ]

            # Rows past the image zero-fill through the descriptor bound.
            loads_next = (
                []
                if depth is not None and depth.row_is_zero(j + 1)
                else issue_dram_load(b.add(y_base, b.const_i32(j + 1)))
            )

            for qt in range(q_subtiles):
                for tap, (z, r_const, _) in enumerate(_tap_rows(p)):
                    if depth is not None and depth.tap_is_dead(j, r_const):
                        continue
                    # y_base is 0 mod KH, so the rotating slot collapses to j.
                    p_idx = (j - r_const) % p.KH
                    flat = _acc_index(qt, p_idx)
                    acc_in = accs_flat[flat]
                    if _is_f32_storage(p.dtype):
                        # The same 4-wide 32x32 logical atoms on fp32 / TF32
                        # MFMAs; gfx950 TF32 pairs channel atoms 0+1 / 2+3.
                        acc_in = _mma_f32_chain(
                            b,
                            arch,
                            p.dtype,
                            32,
                            [
                                (
                                    weights[tap][s_const][atom_idx],
                                    inputs_by_q[qt][z][s_const][atom_idx],
                                )
                                for s_const in range(p.KW)
                                for atom_idx in range(N_ATOMS)
                            ],
                            acc_in,
                        )
                        accs_flat[flat] = acc_in
                        continue
                    for s_const in range(p.KW):
                        for atom_idx in range(N_ATOMS):
                            acc_in = _mfma(
                                b,
                                p.dtype,
                                "16x16x32" if spec.narrow_q else "32x32x8",
                                weights[tap][s_const][atom_idx],
                                inputs_by_q[qt][z][s_const][atom_idx],
                                acc_in,
                            )
                    accs_flat[flat] = acc_in

            # Single-buffer read-after-write guard; see the 16c builder.
            if not spec.double_buffer:
                b.sync()
            store_to_lds(loads_next, nxt)
            b.sync()

            P_FLUSH = (j - (p.KH - 1)) % p.KH
            p_flush_v = b.add(y_base, b.const_i32(j - (p.KH - 1)))
            row_ok = b.land(b.cmp_ge(p_flush_v, c0), b.cmp_lt(p_flush_v, p_rows))
            if c_stride_32c > 1:
                c_stride_v = b.const_i32(c_stride_32c)
                row_ok = b.land(row_ok, b.cmp_eq(b.mod(p_flush_v, c_stride_v), c0))
                ho_row_v = b.div(p_flush_v, c_stride_v)
            else:
                ho_row_v = p_flush_v
            if depth is not None:
                ho_row_v = b.add(ho_row_v, depth.ho0)
            ho_row_v = b.select(row_ok, ho_row_v, c0)

            for qt in range(q_subtiles):
                flat = _acc_index(qt, P_FLUSH)
                acc_to_flush = accs_flat[flat]
                out_q = b.add(b.add(q_tile_start, b.const_i32(qt * Q_ATOM)), q_in_lane)
                store_ok = b.land(row_ok, b.cmp_lt(out_q, c_W))

                # C output layout for mfma_f32_32x32x8_f16 (wave64), 16 slots:
                #   slot i: row = (i//4)*8 + k_blk*4 + (i%4),  col = q_in_lane
                k_base = b.add(b.mul(g, c_kpg), b.mul(k_blk, b.const_i32(4)))
                if m_base is not None:
                    d_base, _ = d_desc.offset(
                        b, n=n, h=ho_row_v, w=out_q, k=b.add(k_base, m_base)
                    )
                    safe_d_off = b.select(
                        store_ok, b.mul(d_base, c_half_bytes), oob_sentinel
                    )
                    _store_from_f32(b, p.dtype, d_rsrc, safe_d_off, c0, acc_to_flush, 4)
                    accs_flat[flat] = zero_acc
                    continue
                for octant in range(4):
                    octant_row_base = octant * 8
                    for half in range(2):
                        slot0 = octant * 4 + half * 2
                        slot1 = slot0 + 1
                        row_off = octant_row_base + half * 2
                        k_val = b.add(k_base, b.const_i32(row_off))
                        d_base, _ = d_desc.offset(
                            b,
                            n=n,
                            h=ho_row_v,
                            w=out_q,
                            k=k_val,
                        )
                        d_base_bytes = b.mul(d_base, c_half_bytes)
                        safe_d_off = b.select(store_ok, d_base_bytes, oob_sentinel)
                        e0 = b.vec_extract(acc_to_flush, slot0)
                        e1 = b.vec_extract(acc_to_flush, slot1)
                        pair_acc = b.vec_pack([e0, e1], F32)
                        _store_from_f32(b, p.dtype, d_rsrc, safe_d_off, c0, pair_acc, 2)
                accs_flat[flat] = zero_acc

        b.scf_yield(*accs_flat)

    return b.kernel

    return b.kernel


# ---------------------------------------------------------------------------
# Generic parametric kernel — any cpg that is a multiple of 4
# ---------------------------------------------------------------------------


#: Register budget (VGPRs per lane) for the prologue-preloaded weight
#: fragments of ``DirectConvSpec(preload_weights / dgrad_fused_weights)``.
PRELOAD_WEIGHT_VGPR_BUDGET = 128
#: LDS budget (bytes per workgroup) for the raw weight slice staged by
#: ``dgrad_weights_lds`` (the slice is pool-overlaid with the row buffers).
DGRAD_WEIGHTS_LDS_BUDGET = 64 * 1024


def preload_weight_vgprs(spec: DirectConvSpec) -> int:
    """VGPRs per lane the waves_k == 1 preloaded / fused weight fragments of
    ``spec`` keep live (KH * KW * K-atoms * M-tiles fragments of
    ``k_atom / 4`` elements each, counted at storage width: two 16-bit
    elements or one fp32 element per VGPR)."""
    p = spec.problem
    k_atom = 32 if spec.fold_k32 else 16
    n_k_atoms = p.cpg // k_atom if spec.fold_k32 else -(-p.cpg // k_atom)
    # Each of the ``waves_m`` waves of a group keeps only its own M-tiles.
    n_m_tiles = -(-p.kpg // 16) // spec.waves_m
    frag_bytes = (k_atom // 4) * _elem_bytes(p.dtype)
    return p.KH * p.KW * n_k_atoms * n_m_tiles * frag_bytes // 4


def dgrad_weights_lds_bytes(spec: DirectConvSpec) -> int:
    """Bytes of raw weights one workgroup stages for ``dgrad_weights_lds``."""
    p = spec.problem
    return spec.block_groups * p.cpg * p.KH * p.KW * p.kpg * 2


def _direct_conv_weight_knobs_reason(spec: DirectConvSpec) -> str | None:
    """Why the weight knobs of ``spec`` do not combine (``None`` when they do).

    Every rule reads knobs or capabilities (filter, cpg, kpg), never an
    extent, so it is the same on the AOT probe and on the real problem.
    """
    p = spec.problem
    if spec.dgrad_fused_weights and _is_f32_storage(p.dtype):
        # The fused-weights fragment is gathered with 16-bit scalar loads (or,
        # LDS-staged, read back with the 16-bit transpose read): no fp32 form.
        return (
            f"dgrad_fused_weights is 16-bit only; a {p.dtype} problem uses the "
            "transposed-weights MFMA dgrad"
        )
    if spec.preload_weights or spec.dgrad_fused_weights:
        if (
            spec.waves_k != 1
            or spec.runtime_k_loop
            or spec.persistent_grid
            or spec.runtime_channels
        ):
            return (
                "preload_weights / dgrad_fused_weights require waves_k=1, "
                "runtime_k_loop=False, persistent_grid=False and baked channels"
            )
        if preload_weight_vgprs(spec) > PRELOAD_WEIGHT_VGPR_BUDGET:
            return (
                f"weight preload needs {preload_weight_vgprs(spec)} VGPRs per "
                f"lane (budget {PRELOAD_WEIGHT_VGPR_BUDGET})"
            )
    if spec.dgrad_weights_lds:
        if not spec.dgrad_fused_weights:
            return "dgrad_weights_lds requires dgrad_fused_weights"
        if p.kpg % 4 != 0:
            return f"dgrad_weights_lds requires kpg % 4 == 0 (got {p.kpg})"
        if dgrad_weights_lds_bytes(spec) > DGRAD_WEIGHTS_LDS_BUDGET:
            return (
                f"dgrad_weights_lds stages {dgrad_weights_lds_bytes(spec)} bytes "
                f"per workgroup (budget {DGRAD_WEIGHTS_LDS_BUDGET})"
            )
    if spec.waves_per_eu < 0:
        return f"waves_per_eu must be >= 0 (got {spec.waves_per_eu})"
    if spec.row_guard and not spec.preloads_weights:
        return (
            "row_guard needs preloaded weights (preload_weights, fused or waves_k > 1)"
        )
    if spec.row_guard and spec.persistent_grid:
        return "row_guard needs persistent_grid=False"
    return None


def _direct_conv_row_stream_reason(spec: DirectConvSpec) -> str | None:
    """Why the row-stream knobs of ``spec`` do not combine (``None`` when they
    do). Knob and capability rules only; the ``xcd_tiles`` row-band count is
    the one extent rule, checked in :meth:`DirectConvSpec.validate`."""
    p = spec.problem
    if spec.waves_m < 1:
        return f"waves_m must be >= 1 (got {spec.waves_m})"
    if not 0 <= spec.prefetch_rows <= 3:
        return f"prefetch_rows must be in 0..3 (got {spec.prefetch_rows})"
    if spec.lds_pad < 0 or spec.lds_pad % 8 != 0:
        return f"lds_pad must be a multiple of 8 >= 0 (got {spec.lds_pad})"
    if spec.lds_pad and spec.runtime_channels:
        return "lds_pad needs baked channels"
    if spec.stage_out and (
        p.kpg % 16 != 0
        or spec.waves_q != 1
        or spec.waves_k != 1
        or spec.persistent_grid
        or spec.runtime_channels
    ):
        return (
            "stage_out needs kpg % 16 == 0, waves_q == waves_k == 1, baked "
            "channels and no persistent grid"
        )
    if spec.waves_m > 1 and (
        p.kpg % (16 * spec.waves_m) != 0
        or spec.waves_q != 1
        or spec.waves_k != 1
        or spec.runtime_k_loop
        or spec.persistent_grid
        or spec.runtime_channels
        or not (spec.preload_weights or spec.dgrad_fused_weights)
    ):
        return (
            "waves_m > 1 needs kpg % (16*waves_m) == 0, waves_q == waves_k == "
            "1, preloaded or fused weights, baked channels and no runtime K "
            "loop / persistent grid"
        )
    if (spec.prefetch_rows > 1 or spec.lds_only_sync) and (
        not spec.double_buffer or spec.persistent_grid
    ):
        return (
            "prefetch_rows > 1 / lds_only_sync need double_buffer=True and "
            "persistent_grid=False"
        )
    if spec.xcd_tiles and spec.persistent_grid:
        return "xcd_tiles needs persistent_grid=False"
    if spec.row_exit and spec.persistent_grid:
        return "row_exit needs persistent_grid=False"
    return None


@dataclass(frozen=True)
class DirectConvSpec:
    """Direct grouped convolution kernel for any ``cpg`` that is a multiple of 4.

    Uses ``mfma_f32_16x16x16_f16`` (M=16, N=16, K=16) on gfx942 and gfx950.
    The inner K-reduction runs as a runtime ``scf.for`` loop over
    ``N_K_ATOMS = ceil(cpg / 16)`` atoms, each covering 16 input channels.
    This allows a single kernel builder to handle cpg values beyond the
    fixed {4, 8, 16, 32} set of the specialised variants.

    For ``cpg < 16`` (cpg ∈ {4, 8, 12}), ``N_K_ATOMS = 1`` and lanes whose
    channel offset exceeds ``cpg`` are zero-masked before the MFMA call so
    the arithmetic is correct at the cost of partial K utilisation.

    Block geometry:
      - One wave per convolution group (``WAVE = 64``).
      - ``block_groups`` waves share one workgroup.
      - ``block_q`` output W positions per workgroup (multiple of 16).

    Accumulator layout:
      - ``q_subtiles = block_q // 16`` output W sub-tiles.
      - ``N_M_TILES = ceil(kpg / 16)`` M-tiles per sub-tile.
      - ``KH`` circular pipeline slots per (q_subtile, M-tile).
      - Total: ``q_subtiles × N_M_TILES × KH`` accumulators, each ``<4 × f32>``.
    """

    problem: DirectConvProblem
    name: str = "direct_conv"
    block_q: int = 16
    block_groups: int = 8
    wave_size: int = 64
    double_buffer: bool = True
    # Output rows per block. This is the H-loop trip count, so it is a
    # build-time capability (like block_q): the loop over rows is unrolled
    # at build time, while the tile's starting row rides in block_id_z and
    # the image height is a kernarg. Must be > 0 -- an untiled kernel would
    # have to bake H into its trip count, which is exactly what AOT forbids.
    block_h: int = 16
    waves_q: int = 1  # waves along W: all waves process the same Q-tile cooperatively
    waves_k: int = 1  # waves along K-reduction: each wave preloads its K-atom slice
    runtime_k_loop: bool = (
        False  # True = runtime scf.for over K-atoms (low peak VGPR usage)
    )
    persistent_grid: bool = False  # True = always 256 blocks, each iterates over cells
    # Rounds each persistent block runs. The cell count follows the runtime
    # shape, but this bounds a build-time-unrolled scf.for, so it is a
    # declared capability: the kernel can dispatch over at most
    # persistent_rounds * 256 cells. is_valid_spec rejects a problem that
    # needs more rather than silently dropping the tail.
    persistent_rounds: int = 64
    fold_k32: bool = (
        False  # True = use mfma_f32_16x16x32_f16 (2× fewer MFMAs) + LOAD_VEC=8
    )
    # Read cpg / kpg from the kernargs (p_total_c / p_groups and p_total_k /
    # p_groups) instead of baking them. What stays build-time is the register
    # and LDS footprint they imply: ``k_atoms`` K-atoms (``ceil(cpg / atom)``,
    # the atom being 32 channels with fold_k32 and 16 otherwise) and
    # ``m_tiles`` 16-row M-tiles (``ceil(kpg / 16)``). One binary then serves
    # every cpg / kpg with those tile counts; the validators check that per
    # problem. The LDS row keeps the baked kernel's layout (a runtime cpg
    # stride, sized for ``k_atoms * atom`` channels), a partial last K-atom is
    # masked against the runtime cpg (fold_k32 has none: its cpg is a multiple
    # of 32) and the last M-tile's store against the runtime kpg.
    runtime_channels: bool = False
    k_atoms: int = 0  # runtime_channels only: K-atoms the binary is built for
    m_tiles: int = 0  # runtime_channels only: M-tiles the binary is built for
    # waves_k == 1 only: load every weight fragment once in the prologue and
    # keep it in registers for the whole row loop (the waves_k > 1 path always
    # preloads). B keeps the plain [total_k, KH, KW, cpg] layout.
    preload_weights: bool = False
    # Dgrad only (spec from make_dgrad_fprop_spec, the forward kernel over the
    # transposed problem): B is the ORIGINAL dgrad weight
    # W[groups*cpg, KH, KW, kpg] (in this transposed problem's terms) and the
    # prologue reads it with flipped taps and k<->c transposed addressing, so
    # there is no weight pre-pass kernel or workspace. Implies the prologue
    # preload; requires waves_k == 1. The weight strides are products of the
    # baked KH, KW and kpg, so the form is shape-generic like the plain one.
    dgrad_fused_weights: bool = False
    # With dgrad_fused_weights: stage the raw W slice of the workgroup's
    # groups in LDS with 16-byte loads and build the fragments with
    # ds_read_b64_tr_b16 (flip by tap index) instead of per-element gathers.
    # Needs a target with transpose LDS reads and kpg % 4 == 0.
    dgrad_weights_lds: bool = False
    # > 0: emit "amdgpu-waves-per-eu"="N,N" so the scheduler may spend
    # registers down to that occupancy (e.g. to keep the next-row input loads
    # in flight together) instead of serializing them to protect occupancy.
    waves_per_eu: int = 0
    # Skip the MFMA work of a row past the image. The row loop is unrolled
    # over a tile of block_h output rows (BLOCK_H + KH - 1 input rows), and
    # the tile height is baked while the image height is a kernarg, so a tile
    # taller than the image (a "whole image" tile picked from the cached
    # heights) would multiply zeros for every input row at or past p_Hi.
    # With row_guard each such row's MFMAs run under a block-uniform guard
    # (a one-trip loop carrying the accumulators it touches); the row's LDS
    # staging, barrier and flush are unchanged. Preloaded weights only.
    row_guard: bool = False
    # Row-stream knobs (all default off). Input-row prefetch distance:
    # row ``y + prefetch_rows`` is loaded into registers while row ``y`` is
    # computed and published to LDS at the end of row ``y + prefetch_rows -
    # 1``. 0 and 1 are the one-row-ahead schedule.
    prefetch_rows: int = 0
    # The row barrier drains LDS only (no vmcnt(0)): prefetched loads and the
    # row's output stores stay in flight across it. Each load is still waited
    # on before its LDS commit.
    lds_only_sync: bool = False
    # Waves per group along the output-channel M-tiles: each wave keeps only
    # its ``ceil(kpg/16) / waves_m`` M-tiles' weights and accumulators, and
    # all of them share the staged input row. Preloaded weights only.
    waves_m: int = 1
    # Remap the launch-order workgroup id (q tile fastest, then group tile,
    # then image row band) so the q_tiles * group_tiles workgroups of one
    # image row band run on one XCD and share its L2 (neighbouring group
    # tiles of one pixel, halo columns). The grid and the chunk follow the
    # runtime extents (chiplet_transform_chunked_runtime); only the XCD count
    # is baked, so the knob is limited to the targets in _XCD_TILES_ARCHES.
    xcd_tiles: bool = False
    # Extra elements per staged input column of the LDS row buffer (column
    # stride block_groups * cpg + lds_pad): a stride of an odd multiple of
    # four dwords spreads the 16 q-lanes of a fragment read over the banks.
    lds_pad: int = 0
    # Stage each finished output row through a double-buffered LDS tile and
    # store it with 8-element lanes over the workgroup's contiguous channel span
    # (instead of 4-element MFMA-layout stores). Offsets come from the output
    # stride kernargs. fp32 / tf32 storage keeps the accumulators unrounded
    # in the tile.
    stage_out: bool = False
    # Leave the workgroup once the next output row to flush is past the
    # image: a tile taller than the image (a whole-image pick mapped to a
    # cached tile height) then skips every remaining row -- loads, LDS
    # staging, barriers and masked flushes -- not just its MFMAs. One
    # block-uniform scalar check per row from the first flush on.
    row_exit: bool = False

    def __post_init__(self) -> None:
        # Every flag is refused unless it is exactly a bool: read by
        # truthiness, "false" would name and build the flag-on kernel.
        require_annotated_bool_fields(self)

    @property
    def threads_per_block(self) -> int:
        return (
            self.block_groups * self.waves_q * self.waves_k * self.waves_m
        ) * self.wave_size

    @property
    def preloads_weights(self) -> bool:
        """True when every weight fragment is loaded once in the prologue."""
        return self.waves_k > 1 or self.preload_weights or self.dgrad_fused_weights

    @property
    def k_atom_size(self) -> int:
        """Channels one K-atom reduces: 32 with ``fold_k32``, else 16."""
        return 32 if self.fold_k32 else 16

    def problem_k_atoms(self) -> int:
        """K-atoms ``problem.cpg`` needs (floor with fold_k32, whose cpg is a
        multiple of 32; ceil otherwise, the last atom being partial)."""
        cpg = self.problem.cpg
        if self.fold_k32:
            return cpg // 32
        return (cpg + 15) // 16

    def problem_m_tiles(self) -> int:
        """16-row M-tiles ``problem.kpg`` needs."""
        return (self.problem.kpg + 15) // 16

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        bh_flag = f"bh{self.block_h}" if self.block_h > 0 else ""
        wq_flag = f"wq{self.waves_q}" if self.waves_q > 1 else ""
        wk_flag = f"wk{self.waves_k}" if self.waves_k > 1 else ""
        rk_flag = "rk" if self.runtime_k_loop else ""
        k32_flag = "k32" if self.fold_k32 else ""
        bf16_flag = "bf16" if p.dtype == "bf16" else ""
        # A runtime-channel kernel emits different IR from the baked one for
        # the same problem, and its tile counts are what it is built for.
        rtc_flag = (
            f"rtc_ka{self.k_atoms}_mt{self.m_tiles}" if self.runtime_channels else ""
        )
        pw_flag = "pw" if self.preload_weights and not self.dgrad_fused_weights else ""
        fw_flag = (
            ("fwl" if self.dgrad_weights_lds else "fw")
            if self.dgrad_fused_weights
            else ""
        )
        return kernel_name_join(
            self.name,
            p.short(),
            f"bq{self.block_q}",
            f"bg{self.block_groups}",
            "db" if self.double_buffer else "sb",
            bh_flag,
            wq_flag,
            wk_flag,
            rk_flag,
            k32_flag,
            bf16_flag,
            rtc_flag,
            pw_flag,
            fw_flag,
            f"we{self.waves_per_eu}" if self.waves_per_eu > 0 else "",
            f"pf{self.prefetch_rows}" if self.prefetch_rows > 1 else "",
            "lso" if self.lds_only_sync else "",
            f"wm{self.waves_m}" if self.waves_m > 1 else "",
            "xc" if self.xcd_tiles else "",
            f"lp{self.lds_pad}" if self.lds_pad > 0 else "",
            "so" if self.stage_out else "",
            "rg" if self.row_guard else "",
            "rx" if self.row_exit else "",
            flags=_mfma_dtype_flags(p.dtype),
        )

    def validate(self) -> None:
        p = self.problem
        if p.dtype not in _DIRECT_STORAGE:
            raise ValueError(f"DirectConvSpec: unsupported dtype {p.dtype!r}")
        if p.cpg % 4 != 0 or p.cpg < 4:
            raise ValueError(
                f"DirectConvSpec requires cpg to be a positive multiple of 4 "
                f"(got cpg={p.cpg})"
            )
        if p.kpg < 1:
            raise ValueError(f"DirectConvSpec requires kpg >= 1 (got {p.kpg})")
        if p.groups % self.block_groups != 0:
            raise ValueError(
                f"groups {p.groups} not divisible by block_groups {self.block_groups}"
            )
        if self.block_q % 16 != 0:
            raise ValueError("DirectConvSpec block_q must be a multiple of 16")
        if self.persistent_grid and self.persistent_rounds < 1:
            raise ValueError("DirectConvSpec persistent_rounds must be >= 1")
        if self.block_h <= 0:
            raise ValueError(
                "DirectConvSpec block_h must be > 0: the H-row loop is unrolled "
                "at build time, so an untiled kernel would have to bake the "
                "image height into its trip count and could not serve other "
                "shapes. Pick a tile height (16 is a reasonable default)."
            )
        if self.fold_k32 and p.cpg % 32 != 0:
            raise ValueError(
                f"DirectConvSpec fold_k32 requires cpg to be a multiple of 32 (got {p.cpg})"
            )
        if self.block_groups > 1 and self.waves_k > 1:
            raise ValueError(
                f"block_groups={self.block_groups} > 1 combined with waves_k={self.waves_k} > 1 "
                f"is not supported: the LDS reduction row index does not account for "
                f"wave_group_idx, causing cross-group partial-sum corruption"
            )
        N_K_ATOMS = (p.cpg + 15) // 16
        if N_K_ATOMS % self.waves_k != 0:
            raise ValueError(
                f"N_K_ATOMS={N_K_ATOMS} (ceil(cpg/16)) must be divisible by waves_k={self.waves_k}"
            )
        if self.block_q // self.waves_q < 16:
            raise ValueError(
                f"block_q//waves_q must be >= 16 (got {self.block_q}//{self.waves_q}={self.block_q//self.waves_q})"
            )
        why = _direct_conv_weight_knobs_reason(self)
        if why is not None:
            raise ValueError(f"DirectConvSpec {why}")
        why = _direct_conv_row_stream_reason(self)
        if why is not None:
            raise ValueError(f"DirectConvSpec {why}")
        if self.xcd_tiles:
            # The one extent rule of the row-stream knobs: it does not change
            # the IR, and plan_for re-validates the spec on the real problem.
            gz = direct_conv_grid(self)[2]
            if gz < XCD_TILES_MIN_ROW_BANDS:
                raise ValueError(
                    f"DirectConvSpec xcd_tiles needs at least "
                    f"{XCD_TILES_MIN_ROW_BANDS} image row bands (got {gz}); the "
                    f"remap would be the identity"
                )
        if not self.runtime_channels:
            if self.k_atoms or self.m_tiles:
                raise ValueError(
                    "DirectConvSpec k_atoms / m_tiles only apply with "
                    "runtime_channels (a baked kernel takes them from the problem)"
                )
            return
        if self.k_atoms < 1 or self.m_tiles < 1:
            raise ValueError(
                f"DirectConvSpec runtime_channels needs k_atoms >= 1 and "
                f"m_tiles >= 1 (got {self.k_atoms}, {self.m_tiles})"
            )
        if self.k_atoms % self.waves_k != 0:
            raise ValueError(
                f"k_atoms={self.k_atoms} must be divisible by waves_k={self.waves_k}"
            )
        if self.problem_k_atoms() != self.k_atoms:
            raise ValueError(
                f"cpg={p.cpg} needs {self.problem_k_atoms()} K-atoms of "
                f"{self.k_atom_size}; this kernel is built for k_atoms={self.k_atoms}"
            )
        if self.problem_m_tiles() != self.m_tiles:
            raise ValueError(
                f"kpg={p.kpg} needs {self.problem_m_tiles()} M-tiles; this kernel "
                f"is built for m_tiles={self.m_tiles}"
            )
        if p.kpg % 4 != 0:
            # The epilogue stores 4 output channels per lane and masks the last
            # M-tile in steps of 4, so a ragged kpg would spill into the next
            # group's channels.
            raise ValueError(
                f"DirectConvSpec runtime_channels requires kpg % 4 == 0 (got {p.kpg})"
            )


def is_valid_spec(spec: "DirectConvSpec", arch: str = "gfx950") -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a :class:`DirectConvSpec` on ``arch``.

    Checks cpg divisibility, block geometry, and MFMA atom availability
    (``mfma_f32_16x16x16_f16`` must be present on the target).

    ``cpg`` and ``kpg`` need not be equal — this enables the transposed-fprop
    pass used by the dgrad pipeline (where the transposed weight tensor has
    cpg_new = kpg_orig and kpg_new = cpg_orig, which differ for non-square
    channel counts).

    fp32 storage (``"fp32"`` / ``"tf32"``) issues every 4-wide (8-wide with
    ``fold_k32``) logical atom through :func:`_mma_f32_logical`. The K-atoms
    sit in runtime loops, so nothing pairs them: on gfx950 TF32 a 4-wide
    fragment is zero-padded to the 8-wide emulated atom, and ``fold_k32``
    (cpg a multiple of 32) is the configuration that wastes nothing there; on
    gfx942 TF32 the non-fold kernel issues two native atoms per K-atom.
    """
    why = channel_totals_reason(spec.problem)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)

    p = spec.problem
    if p.dtype not in _DIRECT_STORAGE:
        return False, (
            f"unsupported dtype {p.dtype!r}; expected 'fp16', 'bf16', 'fp32' or 'tf32'"
        )
    why = forward_padding_reason(p)
    if why is not None:
        return False, why
    if 2 * p.PAD != p.KW - 1:
        # forward_padding_reason checks the row axis; the columns are mapped
        # 1:1 onto input columns the same way.
        return False, (
            f"needs same padding 2*PAD == KW-1 on the column axis too "
            f"(got KH={p.KH}, KW={p.KW}, PAD={p.PAD})"
        )
    if p.stride != 1:
        return False, f"stride > 1 is not supported (got {p.stride})"
    if p.cpg % 4 != 0 or p.cpg < 4:
        return False, f"cpg must be a positive multiple of 4 (got {p.cpg})"
    if p.kpg < 1:
        return False, f"kpg must be >= 1 (got {p.kpg})"
    if p.kpg % 4 != 0:
        # The epilogue stores 4 output channels per lane and masks a partial
        # M-tile in steps of 4, so a ragged kpg would spill into the next
        # group's channels.
        return False, f"kpg must be a multiple of 4 (got kpg={p.kpg})"
    why = _direct_conv_weight_knobs_reason(spec)
    if why is not None:
        return False, why
    if spec.dgrad_weights_lds and not target.memory.has_ds_read_tr:
        return False, f"dgrad_weights_lds needs ds_read_b64_tr_b16 (absent on {arch})"
    why = _direct_conv_row_stream_reason(spec)
    if why is not None:
        return False, why
    if spec.xcd_tiles and arch not in _XCD_TILES_ARCHES:
        return False, (
            f"xcd_tiles is built for {sorted(_XCD_TILES_ARCHES)} only (got {arch})"
        )
    if p.groups % spec.block_groups != 0:
        return (
            False,
            f"groups {p.groups} not divisible by block_groups {spec.block_groups}",
        )
    if spec.block_q % 16 != 0:
        return False, "block_q must be a multiple of 16"
    if _is_f32_storage(p.dtype):
        why = _f32_mma_reason(arch, p.dtype, 16, 8 if spec.fold_k32 else 4)
        if why is not None:
            return False, why
    else:
        ab_dtype = "bf16" if p.dtype == "bf16" else "f16"
        if not target.mma.has_shape(
            a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=16, n=16, k=16
        ):
            return False, f"missing mfma_f32_16x16x16_{ab_dtype} on {arch}"
        if spec.fold_k32 and not target.mma.has_shape(
            a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=16, n=16, k=32
        ):
            return False, f"fold_k32 requires mfma_f32_16x16x32_{ab_dtype} on {arch}"

    # LDS budget: the A/B staging ring (the chunk loader's lds_total_fp16
    # halves, ×2 when double_buffer gives B its own buffer instead of
    # aliasing A) plus the waves_k>1 cross-wave reduction scratch. Mirrors
    # build_direct_conv's own sizing exactly -- this validator must reject
    # anything that formula would overflow, or an over-budget spec reaches
    # comgr and fails codegen instead of is_valid_spec.
    _load_vec = 8 if spec.fold_k32 else 4
    _n_vecs = p.cpg // _load_vec
    _lds_w = (spec.block_q - 1) * p.stride + p.KW
    _threads = spec.threads_per_block
    _num_chunks = _lds_w * spec.block_groups * _n_vecs
    _passes = (_num_chunks + _threads - 1) // _threads
    _lds_total_fp16 = _passes * _threads * _load_vec
    _eb = _elem_bytes(p.dtype)
    _ab_bytes = _lds_total_fp16 * _eb * (2 if spec.double_buffer else 1)
    _red_bytes = (
        (spec.waves_q * spec.waves_k) * spec.wave_size * 4 * 4
        if spec.waves_k > 1
        else 0
    )
    _total_lds = _ab_bytes + _red_bytes
    if not target.fits_lds(_total_lds):
        return False, (
            f"LDS budget {_total_lds} bytes "
            f"(A/B={'x2 ' if spec.double_buffer else ''}{_lds_total_fp16 * _eb}, "
            f"red={_red_bytes}) > {target.lds_capacity_bytes} cap on {arch}"
        )
    if spec.dgrad_weights_lds or spec.lds_pad or spec.stage_out:
        # The staged weight slice shares a pool slot with the first row
        # buffer; the column pad and the output tiles add to the footprint.
        # See direct_conv_lds_bytes.
        lds = direct_conv_lds_bytes(spec)
        if not target.fits_lds(lds):
            return False, (
                f"LDS footprint {lds} B (row buffers, staged weights, output "
                f"tiles) exceeds {target.lds_capacity_bytes} cap on {arch}"
            )
    return True, "ok"


def direct_conv_lds_bytes(spec: DirectConvSpec) -> int:
    """LDS bytes :func:`build_direct_conv` allocates for ``spec``.

    Mirrors the builder's sizing and the LDS pool packer's placement: one (or
    two, double-buffered) input-row staging buffers of ``PASSES * THREADS *
    LOAD_VEC`` storage elements (plus the ``lds_pad`` column pads), the f32
    cross-wave reduction buffer when ``waves_k > 1``, the ``dgrad_weights_lds``
    weight slice rounded up to whole 16-byte-per-thread load passes, and the
    two ``stage_out`` output-row tiles. The row buffers, pads and output tiles
    hold storage elements (2 bytes for fp16 / bf16, 4 for fp32 / tf32). The
    slice dies before the row buffers are first written, so the pool packer
    places the first row buffer in its slot; the second (double-buffered) row
    buffer opens a new slot after it.
    """
    p = spec.problem
    eb = _elem_bytes(p.dtype)
    load_vec = 8 if spec.fold_k32 else 4
    threads = spec.threads_per_block
    lds_w = (spec.block_q - 1) * p.stride + p.KW
    num_chunks = lds_w * spec.block_groups * (p.cpg // load_vec)
    passes = (num_chunks + threads - 1) // threads
    stage = passes * threads * load_vec * eb
    if spec.lds_pad:
        cols = -(-(passes * threads) // (spec.block_groups * (p.cpg // load_vec))) + 1
        stage += cols * spec.lds_pad * eb
    if spec.dgrad_weights_lds:
        wl_vecs = dgrad_weights_lds_bytes(spec) // 16
        wl_passes = (wl_vecs + threads - 1) // threads
        total = max(stage, wl_passes * threads * 16)
        if spec.double_buffer:
            total += stage
    else:
        total = stage * (2 if spec.double_buffer else 1)
    if spec.waves_k > 1:
        total += spec.waves_q * spec.waves_k * spec.wave_size * 4 * 4
    if spec.stage_out:
        # Two output-row tiles (double-buffered), live across the whole row
        # loop: block_q columns of the workgroup's block_groups * kpg
        # channels plus the 8-element column pad.
        total += 2 * spec.block_q * direct_conv_stage_out_stride(spec) * eb
    return total


#: XCD count the ``xcd_tiles`` remap is built for, per target. The remap
#: groups one image row band per XCD; it is only built where the count is
#: known (gfx950).
_XCD_TILES_ARCHES = {"gfx950": NUM_XCDS_GFX950}
#: Fewest image row bands (``N * ceil(H / block_h)``) an ``xcd_tiles`` launch
#: needs: with fewer, no full block of row bands exists and the remap is the
#: identity.
XCD_TILES_MIN_ROW_BANDS = 8


def direct_conv_grid(spec: DirectConvSpec) -> tuple[int, int, int]:
    """Launch grid ``(q_tiles, group_tiles, N * h_tiles)`` of a non-persistent
    spec over ``spec.problem`` (the kernel derives the same counts from its
    kernargs)."""
    p = spec.problem
    return (
        -(-p.Wo // spec.block_q),
        p.groups // spec.block_groups,
        p.N * -(-p.H // spec.block_h),
    )


def direct_conv_stage_out_stride(spec: DirectConvSpec) -> int:
    """Elements per column of the ``stage_out`` LDS tile: the channels plus an
    8-element pad (16 bytes at 16-bit storage, 32 at fp32)."""
    return spec.block_groups * spec.problem.kpg + 8


def build_direct_conv(spec: "DirectConvSpec", arch: str = "gfx950") -> KernelDef:
    """Build the IR for a parametric direct grouped convolution kernel.

    Supports any ``cpg`` that is a positive multiple of 4.  The inner reduction
    over input channels runs as a runtime ``scf.for`` loop over
    ``N_K_ATOMS = ceil(cpg / 16)`` atoms (each covering 16 channels).
    The filter-column loop (KW) is also a runtime ``scf.for`` loop.

    Kernel structure (streaming row-by-row pipeline):
      H-loop (Python-level unroll, H + KH - 1 iterations):
        1. Load input row into LDS via chunk-based DRAM loader.
        2. For each (q_subtile, r):
             for s in [0, KW):              # runtime scf.for
               for atom in [0, N_K_ATOMS): # runtime scf.for with carried acc
                 w = B[g*kpg + m*16 + q_in_lane, r, s, atom*16 + c4*4]
                 x = LDS[q+s, group, atom*16 + c4*4]
                 acc = mfma_f32_16x16x16_f16(w, x, acc)
        3. Flush accumulator to D when p_flush = y - (KH-1) is valid.
        4. Reset flushed slot to zero.

    For ``cpg < 16``: N_K_ATOMS = 1; lanes where c4*4 >= cpg are zero-masked.
    For ``kpg % 16 != 0``: excess M-tiles are suppressed by Python-level guards.
    """
    spec.validate()
    ok, why = is_valid_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectConvSpec for {arch}: {why}")

    p = spec.problem
    io_type = _io_type(p.dtype)

    BLOCK_Q = spec.block_q
    BLOCK_GROUPS = spec.block_groups
    WAVES_Q = spec.waves_q  # waves along W (more LDS loading threads)
    WAVES_K = spec.waves_k  # waves along K-reduction (preload per wave)
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block  # = BLOCK_GROUPS * WAVES_Q * WAVES_K * WAVE
    Ho = p.Ho
    Wo = p.Wo

    # fold_k32: use mfma_f32_16x16x32_f16 — 2× fewer K-atoms, 8 halves per atom operand.
    FOLD_K32 = spec.fold_k32
    K_ATOM_SIZE = 32 if FOLD_K32 else 16  # K-channels per atom
    LOAD_VEC = 8 if FOLD_K32 else 4  # halves per LDS chunk (8 = dwordx4)
    # For fold_k32=True cpg must be divisible by K_ATOM_SIZE (validated); use floor div.
    # For fold_k32=False use ceil to support partial K-atoms (e.g. cpg=24 → 2 atoms of 16,
    # second atom covers only channels 16..23 and is OOB-masked in the inner loop).
    # Runtime channels: the tile counts are the spec's, the exact cpg / kpg
    # are kernargs. The LDS row keeps the runtime cpg as its channel stride;
    # the loader passes and the LDS allocation are sized for the capacity
    # CPG_LDS = k_atoms * K_ATOM_SIZE channels per group.
    RTC = spec.runtime_channels
    if RTC:
        N_K_ATOMS = spec.k_atoms
    elif FOLD_K32:
        N_K_ATOMS = p.cpg // K_ATOM_SIZE
    else:
        N_K_ATOMS = (
            p.cpg + K_ATOM_SIZE - 1
        ) // K_ATOM_SIZE  # ceil — restores original behaviour
    N_K_LOCAL = N_K_ATOMS // WAVES_K  # K-atoms per wave (each wave preloads this slice)
    N_M_TILES = spec.m_tiles if RTC else (p.kpg + 15) // 16  # M-tiles per q_subtile
    WAVES_M = spec.waves_m
    M_LOCAL = N_M_TILES // WAVES_M  # M-tiles owned by one wave
    CPG_LDS = N_K_ATOMS * K_ATOM_SIZE if RTC else p.cpg
    # A partial last K-atom reads past the group's channels in LDS (and in B
    # on the plain-weight path), so those lanes are zeroed. With runtime
    # channels any cpg may leave one, against the runtime bound -- except
    # under fold_k32, whose cpg is a multiple of the atom (validated).
    if RTC:
        mask_k_tail = not FOLD_K32
    else:
        mask_k_tail = p.cpg % K_ATOM_SIZE != 0
    N_CH_PER_VEC = LOAD_VEC  # channels per LDS vec load (4 or 8)
    # For LDS chunk loading: use exact chunks (cpg must be divisible by LOAD_VEC).
    # LOAD_VEC=4 always divides standard cpg values; LOAD_VEC=8 requires cpg%8==0.
    N_VECS = CPG_LDS // N_CH_PER_VEC  # vec-chunks per group (for chunk_desc)
    N_CH4 = p.cpg // 4  # kept for LDS address math (unchanged)
    # Each wave handles block_q // WAVES_Q W positions.
    BLOCK_Q_WAVE = BLOCK_Q // WAVES_Q
    q_subtiles = BLOCK_Q_WAVE // 16  # q_subtiles per wave
    LDS_W = (BLOCK_Q - 1) * p.stride + p.KW

    # LDS loading: all THREADS cooperate to load LDS_W × BLOCK_GROUPS × cpg halves.
    NUM_CHUNKS = LDS_W * BLOCK_GROUPS * N_VECS
    PASSES = (NUM_CHUNKS + THREADS - 1) // THREADS
    lds_total_fp16 = PASSES * THREADS * LOAD_VEC
    # lds_pad: LDS_PAD extra elements after every staged input column (the
    # loader's chunks are column-major, so column W_lds starts LDS_PAD *
    # W_lds elements later); room for every column the passes can touch.
    LDS_PAD = spec.lds_pad
    if LDS_PAD:
        lds_total_fp16 += (
            -(-(PASSES * THREADS) // (BLOCK_GROUPS * N_VECS)) + 1
        ) * LDS_PAD

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu > 0:
        b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu

    params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Wo = params["p_Wo"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_wave = b.const_i32(WAVE)
    c_BG = b.const_i32(BLOCK_GROUPS)
    c_BQ = b.const_i32(BLOCK_Q)
    if RTC:
        # Per-group channel counts from the kernargs, computed once. The host
        # passes total_c = groups * cpg and total_k = groups * kpg.
        c_cpg = b.div(params["p_total_c"], params["p_groups"])
        c_kpg = b.div(params["p_total_k"], params["p_groups"])
    else:
        c_cpg = b.const_i32(p.cpg)
        c_kpg = b.const_i32(p.kpg)
    c_W = p_Wo  # output-width bound for the store guard (runtime)

    def k_tail_bound() -> Value:
        """Channels of a group: the K-tail masks compare against it."""
        return c_cpg if RTC else b.const_i32(p.cpg)

    c_KW = b.const_i32(p.KW)
    # Runtime K-atom loop now runs only N_K_LOCAL iterations per wave (its slice).
    c_N_K_LOCAL = b.const_i32(N_K_LOCAL)
    if RTC:
        c_BG_cpg = b.mul(c_cpg, b.const_i32(BLOCK_GROUPS))
    else:
        c_BG_cpg = b.const_i32(BLOCK_GROUPS * p.cpg + LDS_PAD)
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))  # bytes per element
    oob_sentinel = b.const_i32((1 << 31) - 1)

    fp16x4_zero = b.zero_vec(io_type, 4)
    zero_acc = b.zero_vec_f32(4)  # mfma_f32_16x16x16_{f16,bf16}: 4 f32 per lane

    def _k_atom_mma(w_frag: Value, x_frag: Value, acc: Value) -> Value:
        """One logical 16x16 K-atom: the f16 / bf16 MFMA, or for fp32
        storage the same fragments on the fp32 / TF32 atoms."""
        if _is_f32_storage(p.dtype):
            return _mma_f32_logical(b, arch, p.dtype, 16, w_frag, x_frag, acc)
        mfma_shape = "16x16x32" if FOLD_K32 else "16x16x16"
        return _mfma(b, p.dtype, mfma_shape, w_frag, x_frag, acc)

    tid = b.thread_id_x()
    # Wave decomposition: wave_id encodes (group, waves_q, waves_k) as:
    #   wave_id = (group_idx * WAVES_Q * WAVES_K) + (wq * WAVES_K) + wk
    waves_per_group = WAVES_Q * WAVES_K
    wave_id_full = b.div(tid, c_wave)
    wave_id_in_group = b.mod(wave_id_full, b.const_i32(waves_per_group))
    wave_group_idx = b.div(
        wave_id_full, b.const_i32(waves_per_group)
    )  # group within block
    # Q-wave index and K-wave index within the group's wave block.
    wave_id_q = b.div(wave_id_in_group, b.const_i32(WAVES_K))
    wave_id_k = b.mod(wave_id_in_group, b.const_i32(WAVES_K))
    wm_base16 = None
    if WAVES_M > 1:
        # waves_q == waves_k == 1 (validated): the in-group wave index is the
        # M-wave, which owns output channels [wave_id_m * M_LOCAL * 16, +16 *
        # M_LOCAL) of its group.
        wave_group_idx = b.div(wave_id_full, b.const_i32(WAVES_M))
        wave_id_m = b.mod(wave_id_full, b.const_i32(WAVES_M))
        wave_id_q = c0
        wave_id_k = c0
        wm_base16 = b.mul(wave_id_m, b.const_i32(M_LOCAL * 16))
    # K-atom base for this wave's slice: wave_id_k * N_K_LOCAL K-atoms.
    k_atom_base = b.mul(wave_id_k, b.const_i32(N_K_LOCAL))

    lane = b.mod(tid, c_wave)
    # mfma_f32_16x16x16_f16 (wave64) lane layout:
    #   c4        = lane // 16 → K-block in A/B; 4 M-rows in C (c4*4 .. c4*4+3)
    #   q_in_lane = lane % 16  → N column in B/C (output W position within tile)
    c4 = b.div(lane, b.const_i32(16))
    q_in_lane = b.mod(lane, b.const_i32(16))

    bx = b.block_id_x()
    by = b.block_id_y()
    bz = b.block_id_z()

    BLOCK_H = spec.block_h
    PERSISTENT = spec.persistent_grid

    # ---- Persistent grid: decode XCD and workgroup positions ----
    # DIRECT_PERSISTENT_BLOCKS = 8 XCDs x 32 blocks per XCD.
    # Each block processes multiple cells in a runtime loop, keeping weights
    # in registers across all cells (weights are the SAME for groups=1).
    NUM_XCD = DIRECT_PERSISTENT_NUM_XCD
    BLOCKS_PER_XCD = DIRECT_PERSISTENT_BLOCKS_PER_XCD

    if PERSISTENT:
        # Cell counts follow the runtime shape; only the tile geometry
        # (BLOCK_H / BLOCK_Q / BLOCK_GROUPS) and the XCD topology are
        # build-time. These are a handful of scalar ops in the prologue.
        c_block_h_p = b.const_i32(BLOCK_H)
        n_h_tiles_v = b.div(b.add(p_Hi, b.const_i32(BLOCK_H - 1)), c_block_h_p)
        q_tiles_p_v = b.div(b.add(p_Wo, b.const_i32(BLOCK_Q - 1)), c_BQ)
        g_tiles_p_v = b.div(params["p_groups"], c_BG)
        nhq_v = b.mul(n_h_tiles_v, q_tiles_p_v)
        nhqg_v = b.mul(nhq_v, g_tiles_p_v)
        n_cells_v = b.mul(params["p_N"], nhqg_v)

        # XCD-aware cell assignment.
        cells_per_xcd_v = b.div(
            b.add(n_cells_v, b.const_i32(NUM_XCD - 1)), b.const_i32(NUM_XCD)
        )
        # The per-block round count bounds an scf.for, so it stays build-time:
        # it is derived from the declared maximum cell count the kernel can
        # dispatch over rather than from this problem's shape.
        rounds_per_block = spec.persistent_rounds

        xcd_id = b.mod(bx, b.const_i32(NUM_XCD))
        wg_in_xcd = b.div(bx, b.const_i32(NUM_XCD))
        xcd_start = b.mul(xcd_id, cells_per_xcd_v)

        # Placeholders — actual values set inside cell loop body
        n = b.const_i32(0)
        h_tile_start = b.const_i32(0)
        q_tile_start_cell = b.const_i32(0)
        g_tile_cell = b.const_i32(0)
    else:
        # H-tiling: bz encodes (n, h_tile) as n*n_h_tiles + h_tile. The tile
        # *height* is a build-time capability, but how many tiles the image
        # needs follows the runtime height, so the divisor is derived from the
        # p_Hi kernarg rather than folded in. It is a scalar divide once per
        # CTA, outside the row loop.
        c_block_h = b.const_i32(BLOCK_H)
        c_n_h_tiles = b.div(b.add(p_Hi, b.const_i32(BLOCK_H - 1)), c_block_h)
        if spec.xcd_tiles:
            # Launch order is q tile fastest, then group tile, then image row
            # band (n, h_tile). Remap it so each run of q_tiles * group_tiles
            # workgroups -- one row band -- lands on one XCD. Grid and chunk
            # come from the kernargs; only the XCD count is baked.
            xc_gx = b.div(b.add(p_Wo, b.const_i32(BLOCK_Q - 1)), c_BQ)
            xc_gy = b.div(params["p_groups"], c_BG)
            xc_gxy = b.mul(xc_gx, xc_gy)
            xc_lin = b.add(bx, b.add(b.mul(by, xc_gx), b.mul(bz, xc_gxy)))
            xc_lin = chiplet_transform_chunked_runtime(
                b,
                xc_lin,
                num_wgs=b.mul(xc_gxy, b.mul(params["p_N"], c_n_h_tiles)),
                num_xcds=_XCD_TILES_ARCHES[arch],
                chunk_size=xc_gxy,
            )
            bx = b.mod(xc_lin, xc_gx)
            by = b.mod(b.div(xc_lin, xc_gx), xc_gy)
            bz = b.div(xc_lin, xc_gxy)
        n = b.div(bz, c_n_h_tiles)
        h_tile_idx = b.mod(bz, c_n_h_tiles)
        h_tile_start = b.mul(h_tile_idx, c_block_h)

    if not PERSISTENT:
        g_tile = by

    # wave_group_idx: which group within block_groups this wave cluster belongs to.
    if PERSISTENT:
        g = b.const_i32(0)  # updated inside cell loop
    else:
        g = b.add(b.mul(g_tile, c_BG), wave_group_idx)
    # Q-tile: block-level base + wave_id_q sub-offset (waves_q partitions W).
    block_q_start = b.mul(bx, c_BQ)
    q_tile_start = b.add(block_q_start, b.mul(wave_id_q, b.const_i32(BLOCK_Q_WAVE)))
    # LDS loader uses the full block Q range (all waves cooperate on same LDS row).
    q_tile_start_lds = block_q_start

    def _alloc_row_buffers():
        a = b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_a")
        bb = (
            b.smem_alloc(io_type, [1, lds_total_fp16], name_hint="lds_b")
            if spec.double_buffer
            else a
        )
        return a, bb

    if spec.dgrad_weights_lds:
        # Allocated after the weight transpose reads (below) so their live
        # ranges start after lds_w dies and the pool packer overlays them.
        A_smem = B_smem = None
    else:
        A_smem, B_smem = _alloc_row_buffers()

    # LDS reduction buffer for waves_k > 1:
    # 2D shape [WAVES_Q * WAVES_K, WAVE * 4] f32:
    #   row = wave_id_q * WAVES_K + wave_id_k (unique per (wq, wk) pair)
    #   col = lane * 4 (each lane's 4 f32 are contiguous)
    # Each (wave_id_q, wave_id_k) wave writes to its own unique row so that waves
    # with different wave_id_q but the same wave_id_k don't overwrite each other.
    # The "master" wave for W-subtile wq (wave_id_q=wq, wave_id_k=0) then reads
    # rows [wq*WAVES_K .. wq*WAVES_K + WAVES_K - 1] and sums them.
    N_RED_ROWS = WAVES_Q * WAVES_K
    if WAVES_K > 1:
        red_lds = b.smem_alloc_f32([N_RED_ROWS, WAVE * 4], name_hint="red_lds")
        # Row index for this wave: unique per (wave_id_q, wave_id_k) pair.
        lds_row_idx = b.add(b.mul(wave_id_q, b.const_i32(WAVES_K)), wave_id_k)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # A[N, H, W, total_c] NHWC with h and w embeds for padding and boundary.
    a_desc = direct_a_descriptor_dynamic(b, params, pad=p.PAD, stride=p.stride)
    c_stride_gen = p.stride

    uses_plain_weights = WAVES_K == 1 and not spec.runtime_k_loop
    if RTC and uses_plain_weights:
        # B[total_k, KH, KW, cpg] with the runtime cpg: strides
        # [KH*KW*cpg, KW*cpg, cpg, 1]. Only the plain-weight loop reads B
        # through this descriptor; the other paths index the coalesced layout.
        b_desc = _krsc_descriptor_dynamic(b, "B", ("k_out", "r", "s", "c"), c_cpg, p)
    else:
        b_desc = TensorDescriptor.naive(
            "B",
            lengths=[p.total_k, p.KH, p.KW, p.cpg],
            coord_names=("k_out", "r", "s", "c"),
        )

    d_desc = direct_d_descriptor_dynamic(b, params)

    # LDS chunk loader: chunk_idx → (W_lds, group_in_wg, ch_block).
    # ch_block selects LOAD_VEC (4 or 8) channels within the group.
    chunk_desc = TensorDescriptor.naive(
        "chunk_unmerge",
        lengths=[LDS_W, BLOCK_GROUPS, N_VECS],
        coord_names=("W_lds", "group_in_wg", "ch_block"),
    ).transform(
        unmerge_magic(
            "chunk_idx",
            into=("W_lds", "group_in_wg", "ch_block"),
            dims=[LDS_W, BLOCK_GROUPS, N_VECS],
        ),
    )

    if RTC:
        # The row holds BLOCK_GROUPS * cpg channels per column at the runtime
        # cpg, so the chunk decode divides by runtime extents. It runs once
        # per loader pass, outside the row loop.
        rtc_n_vecs = b.div(c_cpg, b.const_i32(LOAD_VEC))
        rtc_col_vecs = b.mul(c_BG, rtc_n_vecs)
        rtc_num_chunks = b.mul(b.const_i32(LDS_W), rtc_col_vecs)

    chunk_meta = []
    for pass_idx in range(PASSES):
        chunk_idx = b.add(tid, b.const_i32(pass_idx * THREADS))
        if RTC:
            rem = b.mod(chunk_idx, rtc_col_vecs)
            decoded = {
                "W_lds": b.div(chunk_idx, rtc_col_vecs),
                "group_in_wg": b.div(rem, rtc_n_vecs),
                "ch_block": b.mod(rem, rtc_n_vecs),
            }
            in_bounds = b.cmp_lt(chunk_idx, rtc_num_chunks)
        else:
            decoded = chunk_desc.unmerge_lower(b, chunk_idx=chunk_idx)
            in_bounds = b.cmp_lt(chunk_idx, b.const_i32(NUM_CHUNKS))
        chunk_meta.append(
            {
                "chunk_idx": chunk_idx,
                "ch_block": decoded["ch_block"],
                "W_lds": decoded["W_lds"],
                "in_bounds": in_bounds,
                "group_in_wg": decoded["group_in_wg"],
            }
        )

    def issue_dram_load(y_iter_val: Value, g_tile_val=None):
        # g_tile_val: for persistent grid, the per-cell decoded g_tile (pg_gt_v);
        # for non-persistent, None (uses the static by value).
        _g_tile = g_tile_val if g_tile_val is not None else by
        out = []
        for cm in chunk_meta:
            abs_group = b.add(b.mul(_g_tile, c_BG), cm["group_in_wg"])
            c_val = b.add(
                b.mul(abs_group, c_cpg),
                b.mul(
                    cm["ch_block"], b.const_i32(LOAD_VEC)
                ),  # LOAD_VEC halves per chunk
            )
            # LDS loading uses the full block Q range (q_tile_start_lds) so that
            # all waves_q × waves_k waves cooperate on loading the same LDS row.
            a_off, addr_valid = a_desc.offset(
                b,
                n=n,
                y_iter=y_iter_val,
                q_pos=q_tile_start_lds,
                W_lds_pos=cm["W_lds"],
                c=c_val,
            )
            valid = b.land(addr_valid, cm["in_bounds"])
            safe_off = b.select(valid, b.mul(a_off, c_half_bytes), oob_sentinel)
            # LOAD_VEC=4 → dwordx2 (4 elements); LOAD_VEC=8 → dwordx4 (8 elements).
            # fp32 storage: dwordx4 per 4 elements.
            a_vec = _load_elems(b, p.dtype, a_rsrc, safe_off, c0, LOAD_VEC)
            _zero_vec = b.zero_vec(io_type, LOAD_VEC)
            a_vec = b.select(valid, a_vec, _zero_vec)
            lds_idx = b.mul(cm["chunk_idx"], b.const_i32(LOAD_VEC))
            if LDS_PAD:
                lds_idx = b.add(lds_idx, b.mul(cm["W_lds"], b.const_i32(LDS_PAD)))
            out.append((a_vec, lds_idx))
        return out

    def store_to_lds(loads, lds) -> None:
        for a_vec, lds_idx in loads:
            _smem_store_elems(b, p.dtype, lds, c0, lds_idx, a_vec, LOAD_VEC)

    # ---- Persistent cell loop (when persistent_grid=True) ----
    # Each of 256 blocks iterates over its assigned cells: (n, h_tile, q_tile).
    # Weights (preloaded below) are valid for ALL cells → loaded ONCE per block.
    # The H-streaming LDS loop runs once per cell (inside cell loop body).
    if PERSISTENT:
        # Carry cell_idx as meaningful state so the loop isn't optimized away.
        cell_loop = b.scf_for_iter(
            c0,
            b.const_i32(rounds_per_block),
            c1,
            [
                ("pg_cell_idx_carry", xcd_start)
            ],  # starts at xcd_start, updated per round
            iv_name="pg_round",
            elide_trailing_barrier=False,
        )
        # Enter the cell loop body (will be exited with b.scf_yield at end).
        _pg_ctx = cell_loop.__enter__()
        pg_round_iv, (pg_prev_cell,) = _pg_ctx

        # Decode cell index → (g_tile, n, h_tile, q_tile)
        cell_idx = b.add(
            xcd_start, b.add(wg_in_xcd, b.mul(pg_round_iv, b.const_i32(BLOCKS_PER_XCD)))
        )
        pg_in_bounds = b.cmp_lt(cell_idx, n_cells_v)

        # Decode: cell = n*(nht*qt*gt) + g_tile*(nht*qt) + h_tile*qt + q_tile
        pg_n_v = b.div(cell_idx, nhqg_v)
        pg_rem_n = b.mod(cell_idx, nhqg_v)
        pg_gt_v = b.div(pg_rem_n, nhq_v)
        pg_rem_gt = b.mod(pg_rem_n, nhq_v)
        pg_ht_v = b.div(pg_rem_gt, q_tiles_p_v)
        pg_qt_v = b.mod(pg_rem_gt, q_tiles_p_v)

        # For OOB rounds: use cell 0 coordinates (produces zeros, guarded by store_ok).
        n = b.select(pg_in_bounds, pg_n_v, c0)
        h_tile_start = b.select(pg_in_bounds, b.mul(pg_ht_v, b.const_i32(BLOCK_H)), c0)
        g = b.select(pg_in_bounds, b.add(b.mul(pg_gt_v, c_BG), wave_group_idx), c0)
        q_tile_start = b.select(
            pg_in_bounds,
            b.add(b.mul(pg_qt_v, c_BQ), b.mul(wave_id_q, b.const_i32(BLOCK_Q_WAVE))),
            c0,
        )
        q_tile_start_lds = b.select(pg_in_bounds, b.mul(pg_qt_v, c_BQ), c0)
        # pg_in_bounds is ANDed into every output store via the persistent flush guard below.

    # Prologue: zero-fill LDS for the first (padded) row of this cell/tile.
    # For persistent grid, pass the per-cell g_tile so abs_group is correct.
    _load_g_tile = pg_gt_v if PERSISTENT else None
    prologue_y = c0 if BLOCK_H == 0 else h_tile_start
    if spec.dgrad_weights_lds:
        # Stage the raw weight slice of this workgroup's BLOCK_GROUPS groups:
        # W[(g_tile*BG .. +BG)*cpg, KH, KW, kpg] is one contiguous run of
        # BG * cpg*KH*KW*kpg elements (baked: cpg/kpg are capabilities),
        # copied 1:1 with 16-byte loads. The barrier below publishes it for
        # the transpose reads.
        WL_GROUP = p.cpg * p.KH * p.KW * p.kpg  # elements per group
        WL_VECS = BLOCK_GROUPS * WL_GROUP // 8  # dwordx4 chunks
        WL_PASSES = (WL_VECS + THREADS - 1) // THREADS
        wl_lds = b.smem_alloc(io_type, [1, WL_PASSES * THREADS * 8], name_hint="lds_w")
        wl_base = b.mul(by, b.const_i32(BLOCK_GROUPS * WL_GROUP))
        wl_loads = []
        for pi in range(WL_PASSES):
            wl_v = b.add(tid, b.const_i32(pi * THREADS))
            wl_off = b.mul(b.add(wl_base, b.mul(wl_v, b.const_i32(8))), c_half_bytes)
            if (pi + 1) * THREADS > WL_VECS:
                wl_off = b.select(
                    b.cmp_lt(wl_v, b.const_i32(WL_VECS)), wl_off, oob_sentinel
                )
            wl_loads.append(
                (
                    _buf_load_vN(b, p.dtype, b_rsrc, wl_off, c0, 4),
                    b.mul(wl_v, b.const_i32(8)),
                )
            )
        # The first input row is fetched now but published to LDS only after
        # the transpose reads: lds_w is dead by then, so the smem pool packer
        # overlays it with the input row buffers (no extra LDS footprint).
        wl_prologue_loads = issue_dram_load(prologue_y, g_tile_val=_load_g_tile)
        for wl_vec, wl_idx in wl_loads:
            b.smem_store_vN(wl_lds, [c0, wl_idx], wl_vec, 8)
        b.sync()
    else:
        store_to_lds(issue_dram_load(prologue_y, g_tile_val=_load_g_tile), A_smem)
        b.sync()

    # acc_tiles[qt][m][slot]: <4 x f32> per (q_subtile, M-tile, pipeline slot).
    acc_tiles: List[List[List[Value]]] = [
        [[zero_acc] * p.KH for _ in range(M_LOCAL)] for _ in range(q_subtiles)
    ]

    # ---- Weight preloading (WAVES_K > 1 path) --------------------------------
    # When waves_k > 1 each wave handles only N_K_LOCAL K-atoms. Preloading all
    # weights into registers before the H-loop eliminates n_iters × KH × KW × N_K_LOCAL
    # weight DRAM loads from inside the loop — the dominant bottleneck.
    #
    # The B parameter carries W_coa (coalesced reorganized format from a second-pass
    # reorganize kernel). W_coa layout: [groups, KH, KW, N_K_ATOMS, N_M_TILES, 64, 4].
    # For block_idx = r*KW*N_K_ATOMS*N_M_TILES + s*N_K_ATOMS*N_M_TILES + atom*N_M_TILES + m
    # and lane_id = c4*16+q_in_lane:
    #   W_coa[block_idx][lane_id][e] = W_T[m*16+q_in_lane, r', s', atom*16+c4*4+e]
    # Load: elem_off = block_idx * 64 * 4 + lane_id * 4 → stride 4 between lanes = COALESCED!
    preloaded_w: dict = {}
    if WAVES_K > 1:
        lane_id_pw = b.mod(tid, b.const_i32(WAVE))  # = c4*16 + q_in_lane
        # W_coa block size: WAVE × LOAD_VEC elements per (r,s,atom,m) block.
        # fold_k32: LOAD_VEC=8 → 64×8=512 elements; normal: 64×4=256 elements.
        _pw_elems_per_block = WAVE * LOAD_VEC
        c_block_sz = b.const_i32(_pw_elems_per_block)
        # W_coa layout: [groups, KH, KW, N_K_ATOMS, N_M_TILES, WAVE, LOAD_VEC]
        # group-level block offset uses the absolute group index g (not the g_tile)
        # so that each wave-group loads its own group's filters when block_groups > 1.
        _pw_blocks_per_group = p.KH * p.KW * N_K_ATOMS * N_M_TILES
        _pw_g_abs = g if not PERSISTENT else b.const_i32(0)
        _pw_group_base = b.mul(_pw_g_abs, b.const_i32(_pw_blocks_per_group))
        for r_const in range(p.KH):
            for s_const in range(p.KW):
                for local_atom in range(N_K_LOCAL):
                    atom_global_val = b.add(k_atom_base, b.const_i32(local_atom))
                    rs_base_pw = b.add(
                        _pw_group_base,
                        b.add(
                            b.mul(atom_global_val, b.const_i32(N_M_TILES)),
                            b.const_i32(
                                (r_const * p.KW * N_K_ATOMS + s_const * N_K_ATOMS)
                                * N_M_TILES
                            ),
                        ),
                    )
                    for m in range(N_M_TILES):
                        if m * 16 >= p.kpg:
                            preloaded_w[(r_const, s_const, local_atom, m)] = None
                            continue
                        block_idx = b.add(rs_base_pw, b.const_i32(m))
                        # Coalesced: elem_off = block_idx * block_sz + lane_id * LOAD_VEC
                        elem_off = b.add(
                            b.mul(block_idx, c_block_sz),
                            b.mul(lane_id_pw, b.const_i32(LOAD_VEC)),
                        )
                        w_frag_pw = _load_elems(
                            b,
                            p.dtype,
                            b_rsrc,
                            b.mul(elem_off, c_half_bytes),
                            c0,
                            LOAD_VEC,
                        )
                        preloaded_w[(r_const, s_const, local_atom, m)] = w_frag_pw
    elif spec.preloads_weights:
        # ---- Weight preloading (WAVES_K == 1 path) ----------------------------
        # Every (r, s, atom, m) fragment is loaded once here and stays in
        # registers for the whole row loop; the loop body then takes the
        # Python-unrolled preloaded path below (same as WAVES_K > 1).
        #
        # dgrad_fused_weights: B is the original dgrad weight
        # W[groups*cpg, KH, KW, kpg] (transposed-problem terms), and the
        # fragment the plain path reads as
        #   W_T[g*kpg + m*16 + q_in_lane, r, s, ch_off + e]
        # is gathered directly as
        #   W[g*cpg + ch_off + e, KH-1-r, KW-1-s, m*16 + q_in_lane]
        # (flipped taps, k<->c transposed): LOAD_VEC scalar loads per fragment,
        # consecutive lanes reading consecutive channels. Every stride is a
        # product of the baked KH, KW and kpg.
        _c4_step_pl = K_ATOM_SIZE // 4
        if spec.dgrad_weights_lds:
            # Transpose-read lane address pieces (see the read below): the
            # ch_off term already carries c4 * KS; add the in-chunk row
            # (lane // 4) % 4 and the 4-column group (lane % 4) * 4.
            wl_lane_row = b.mod(b.div(lane, b.const_i32(4)), b.const_i32(4))
            wl_lane_col = b.mul(b.mod(lane, b.const_i32(4)), b.const_i32(4))
            wl_grp_off = b.mul(wave_group_idx, b.const_i32(WL_GROUP))
            c_wl_row = b.const_i32(p.KH * p.KW * p.kpg)
        elif spec.dgrad_fused_weights:
            fw_k_stride = p.KH * p.KW * p.kpg  # elements between W rows k, k+1
            c_fw_k_stride = b.const_i32(fw_k_stride)
        for r_const in range(p.KH):
            for s_const in range(p.KW):
                for local_atom in range(N_K_LOCAL):
                    ch_off_pl = b.add(
                        b.mul(k_atom_base, b.const_i32(K_ATOM_SIZE)),
                        b.add(
                            b.const_i32(local_atom * K_ATOM_SIZE),
                            b.mul(c4, b.const_i32(_c4_step_pl)),
                        ),
                    )
                    for m in range(M_LOCAL):
                        if m * 16 >= p.kpg:
                            preloaded_w[(r_const, s_const, local_atom, m)] = None
                            continue
                        if spec.dgrad_weights_lds:
                            # Lane (c4, q) needs W[k0 + c4*KS + j, flip, c=m*16+q]
                            # (KS = K_ATOM_SIZE // 4). ds_read_b64_tr_b16 hands
                            # lane 16h+4a+b element b of lane 16h+4j+a's 8-byte
                            # read, so lane 16h+4j'+a' reads row k0+h*KS+j',
                            # columns m*16+4a'..+3 of the staged W slice.
                            wl_row = b.add(ch_off_pl, wl_lane_row)
                            wl_idx = b.add(
                                b.add(wl_grp_off, b.mul(wl_row, c_wl_row)),
                                b.add(
                                    b.const_i32(
                                        (
                                            (p.KH - 1 - r_const) * p.KW
                                            + (p.KW - 1 - s_const)
                                        )
                                        * p.kpg
                                        + m * 16
                                    ),
                                    wl_lane_col,
                                ),
                            )
                            if wm_base16 is not None:
                                wl_idx = b.add(wl_idx, wm_base16)
                            w_frag_pl = b.ds_read_tr16_b64(
                                wl_lds, c0, wl_idx, dtype=io_type
                            )
                            for rd in range(1, LOAD_VEC // 4):
                                w_frag_pl = b.vec_concat(
                                    w_frag_pl,
                                    b.ds_read_tr16_b64(
                                        wl_lds,
                                        c0,
                                        b.add(
                                            wl_idx,
                                            b.const_i32(4 * rd * p.KH * p.KW * p.kpg),
                                        ),
                                        dtype=io_type,
                                    ),
                                )
                            if mask_k_tail:
                                w_frag_pl = b.select(
                                    b.cmp_ge(ch_off_pl, k_tail_bound()),
                                    b.zero_vec(io_type, LOAD_VEC),
                                    w_frag_pl,
                                )
                        elif spec.dgrad_fused_weights:
                            # W[(g*cpg + ch_off) row, KH-1-r, KW-1-s, m*16 + q]
                            fw_row = b.add(b.mul(g, c_cpg), ch_off_pl)
                            fw_off = b.add(
                                b.mul(fw_row, c_fw_k_stride),
                                b.add(
                                    b.const_i32(
                                        (
                                            (p.KH - 1 - r_const) * p.KW
                                            + (p.KW - 1 - s_const)
                                        )
                                        * p.kpg
                                        + m * 16
                                    ),
                                    q_in_lane,
                                ),
                            )
                            if wm_base16 is not None:
                                fw_off = b.add(fw_off, wm_base16)
                            elems = []
                            for e in range(LOAD_VEC):
                                e_off = b.mul(
                                    b.add(fw_off, b.const_i32(e * fw_k_stride)),
                                    c_half_bytes,
                                )
                                if mask_k_tail:
                                    e_ok = b.cmp_lt(
                                        b.add(ch_off_pl, b.const_i32(e)),
                                        k_tail_bound(),
                                    )
                                    e_off = b.select(e_ok, e_off, oob_sentinel)
                                if p.dtype == "bf16":
                                    elems.append(b.buffer_load_bf16(b_rsrc, e_off, c0))
                                else:
                                    elems.append(b.buffer_load_f16(b_rsrc, e_off, c0))
                            w_frag_pl = b.vec_pack(elems, io_type)
                        else:
                            k_out_pl = b.add(
                                b.mul(g, c_kpg),
                                b.add(b.const_i32(m * 16), q_in_lane),
                            )
                            if wm_base16 is not None:
                                k_out_pl = b.add(k_out_pl, wm_base16)
                            w_off_pl, _ = b_desc.offset(
                                b,
                                k_out=k_out_pl,
                                r=b.const_i32(r_const),
                                s=b.const_i32(s_const),
                                c=ch_off_pl,
                            )
                            w_frag_pl = _load_elems(
                                b,
                                p.dtype,
                                b_rsrc,
                                b.mul(w_off_pl, c_half_bytes),
                                c0,
                                LOAD_VEC,
                            )
                            if mask_k_tail:
                                w_frag_pl = b.select(
                                    b.cmp_ge(ch_off_pl, k_tail_bound()),
                                    b.zero_vec(io_type, LOAD_VEC),
                                    w_frag_pl,
                                )
                        preloaded_w[(r_const, s_const, local_atom, m)] = w_frag_pl
        if spec.dgrad_weights_lds:
            # Every wave's transpose reads complete before any wave overwrites
            # the (pool-aliased) bytes with the first input row.
            b.sync()
            A_smem, B_smem = _alloc_row_buffers()
            store_to_lds(wl_prologue_loads, A_smem)
            b.sync()

    # H-loop iteration count.
    # Without H-tiling: iterate all H+KH-1 rows.
    # With H-tiling: iterate BLOCK_H+KH-1 rows for this tile (OOB → embed zeros).
    n_iters = (BLOCK_H + p.KH - 1) if BLOCK_H > 0 else (p.H + p.KH - 1)

    PF = max(1, spec.prefetch_rows)
    if spec.stage_out:
        # Two LDS output-row tiles [BLOCK_Q, SO_CH + 8]: a finished row is
        # written in the MFMA layout before the row barrier, then read back
        # as 8-element vectors (one 16-byte access at 16-bit storage, two at
        # fp32) over the workgroup's contiguous channel span and stored after
        # it. The global offsets come from the output
        # stride kernargs (n * stride_n + q * stride_wo + channel, plus the
        # row's ho * stride_ho at the flush).
        SO_CH = BLOCK_GROUPS * p.kpg  # output channels per workgroup
        SO_STRIDE = direct_conv_stage_out_stride(spec)
        SO_VPC = SO_CH // 8
        SO_VECS = BLOCK_Q * SO_VPC
        so_bufs = [
            b.smem_alloc(io_type, [1, BLOCK_Q * SO_STRIDE], name_hint=f"lds_out{i}")
            for i in range(2)
        ]
        c_so_stride = b.const_i32(SO_STRIDE)
        so_n_base = b.mul(n, params["p_D_stride_n"])
        so_meta = []
        for _pi in range((SO_VECS + THREADS - 1) // THREADS):
            _t = b.add(tid, b.const_i32(_pi * THREADS))
            _q = b.div(_t, b.const_i32(SO_VPC))
            _v = b.mod(_t, b.const_i32(SO_VPC))
            _qg = b.add(block_q_start, _q)
            _ok = b.cmp_lt(_qg, c_W)
            if (_pi + 1) * THREADS > SO_VECS:
                _ok = b.land(_ok, b.cmp_lt(_t, b.const_i32(SO_VECS)))
            _gel = b.add(
                b.add(so_n_base, b.mul(_qg, params["p_D_stride_wo"])),
                b.add(b.mul(g_tile, b.const_i32(SO_CH)), b.mul(_v, b.const_i32(8))),
            )
            so_meta.append(
                (_ok, _gel, b.add(b.mul(_q, c_so_stride), b.mul(_v, b.const_i32(8))))
            )

    def _row_y(y_l: int) -> Value:
        return b.add(h_tile_start, b.const_i32(y_l))

    # prefetch_rows > 1: rows 1 .. PF-1 are in flight before the loop; row
    # y + PF is issued at row y and committed to LDS at the end of row
    # y + PF - 1.
    pending_rows = {
        y_l: issue_dram_load(_row_y(y_l), g_tile_val=_load_g_tile)
        for y_l in range(1, min(PF, n_iters))
    }

    for y_local in range(n_iters):
        # Global y index for this iteration.
        if BLOCK_H > 0:
            # h_tile_start is a runtime Value; y_local is a Python constant.
            y = b.add(h_tile_start, b.const_i32(y_local))
        else:
            y = b.const_i32(y_local)  # static y for no-tile path
        y = y  # alias for readability; now a runtime or static Value
        cur = A_smem if (y_local % 2 == 0 or not spec.double_buffer) else B_smem
        nxt = B_smem if (y_local % 2 == 0 or not spec.double_buffer) else A_smem

        loads_next = None
        if PF > 1:
            if y_local + PF < n_iters:
                pending_rows[y_local + PF] = issue_dram_load(
                    _row_y(y_local + PF), g_tile_val=_load_g_tile
                )
            loads_next = pending_rows.pop(y_local + 1, None)
        elif y_local + 1 < n_iters:
            if BLOCK_H > 0:
                next_y = b.add(h_tile_start, b.const_i32(y_local + 1))
            else:
                next_y = b.const_i32(y_local + 1)
            loads_next = issue_dram_load(next_y, g_tile_val=_load_g_tile)

        # row_guard: input row h_tile_start + y_local - PAD past the image
        # adds nothing, so the row's MFMAs run in a block-uniform one-trip
        # loop carrying the accumulators they touch. Rows y_local <= PAD are
        # never past the image (a tile starts inside it).
        guard_loop = None
        if spec.row_guard and y_local > p.PAD:
            guard_keys = [
                (qt, m, slot)
                for qt in range(q_subtiles)
                for m in range(M_LOCAL)
                if m * 16 < p.kpg
                for slot in range(p.KH)
            ]
            in_row = b.add(h_tile_start, b.const_i32(y_local - p.PAD))
            trip = b.select(b.cmp_lt(in_row, p_Hi), c1, c0)
            guard_loop = b.scf_for_iter(
                c0,
                trip,
                c1,
                [
                    (f"rg_y{y_local}_i{i}", acc_tiles[qt][m][slot])
                    for i, (qt, m, slot) in enumerate(guard_keys)
                ],
                iv_name=f"rg_y{y_local}",
            )
            _, guard_accs = guard_loop.__enter__()
            for (qt, m, slot), v in zip(guard_keys, guard_accs):
                acc_tiles[qt][m][slot] = v

        for qt in range(q_subtiles):
            qt_w_base = qt * 16

            for r_const in range(p.KH):
                p_idx = (y_local - r_const) % p.KH
                r_i = b.const_i32(r_const)

                if spec.preloads_weights:
                    # ---- Preloaded-weight path (Python-unrolled s & atom loops) ----
                    # Weights already in registers; inner loops are fully unrolled here
                    # so there are no runtime loops and no weight DRAM loads.
                    for s_const in range(p.KW):
                        s_val = b.const_i32(s_const)
                        for local_atom in range(N_K_LOCAL):
                            # ch_off for LDS read: atom_global × K_ATOM_SIZE + c4 × (K_ATOM_SIZE//4)
                            # K_ATOM_SIZE=32 for fold_k32 (c4 selects 8-channel blocks)
                            # K_ATOM_SIZE=16 for normal (c4 selects 4-channel blocks)
                            _c4_step = K_ATOM_SIZE // 4  # = 8 (fold_k32) or 4 (normal)
                            ch_off = b.add(
                                b.add(
                                    b.mul(k_atom_base, b.const_i32(K_ATOM_SIZE)),
                                    b.const_i32(local_atom * K_ATOM_SIZE),
                                ),
                                b.mul(c4, b.const_i32(_c4_step)),
                            )
                            # LDS read for this wave's Q-subtile
                            W_lds_idx_pw = b.add(
                                b.mul(
                                    b.add(q_in_lane, b.const_i32(qt_w_base)),
                                    b.const_i32(c_stride_gen),
                                ),
                                s_val,
                            )
                            if WAVES_Q > 1:
                                W_lds_idx_pw = b.add(
                                    b.mul(wave_id_q, b.const_i32(BLOCK_Q_WAVE)),
                                    W_lds_idx_pw,
                                )
                            lds_idx_pw = b.add(
                                b.add(
                                    b.mul(W_lds_idx_pw, c_BG_cpg),
                                    b.mul(wave_group_idx, c_cpg),
                                ),
                                ch_off,
                            )
                            # For fold_k32: load 8 halves from LDS (K=32 atom).
                            x_frag_pw = _smem_load_elems(
                                b, p.dtype, cur, c0, lds_idx_pw, LOAD_VEC
                            )
                            if mask_k_tail:
                                c4_oob_pw = b.cmp_ge(ch_off, k_tail_bound())
                                _zero_pw = b.zero_vec(io_type, LOAD_VEC)
                                x_frag_pw = b.select(c4_oob_pw, _zero_pw, x_frag_pw)

                            for m in range(M_LOCAL):
                                if m * 16 >= p.kpg:
                                    continue
                                w_frag_pw = preloaded_w[
                                    (r_const, s_const, local_atom, m)
                                ]
                                acc_tiles[qt][m][p_idx] = _k_atom_mma(
                                    w_frag_pw,
                                    x_frag_pw,
                                    acc_tiles[qt][m][p_idx],
                                )
                    continue  # skip the runtime s_loop/atom_loop below

                # ---- Runtime K-atom loop path (runtime_k_loop=True) ----
                # Load 1 K-atom at a time from W_coa (coalesced).  Only the
                # current K-atom's weights are live in registers simultaneously,
                # giving ~55 total VGPRs vs ~200 for the preloaded path.  With
                # 256 threads, this allows 4 blocks/CU instead of 1, giving 4×
                # better occupancy and ~4× more throughput.
                if spec.runtime_k_loop:
                    loop_tag_rk = f"y{y_local}_qt{qt}_r{r_const}"
                    # Carry M-tile accumulators through the K-atom loop.
                    k_iter_args_rk = [
                        (f"rk_acc_m{m}_{loop_tag_rk}", acc_tiles[qt][m][p_idx])
                        for m in range(N_M_TILES)
                    ]
                    k_loop_rk = b.scf_for_iter(
                        c0,
                        c_N_K_LOCAL,
                        c1,
                        k_iter_args_rk,
                        iv_name=f"rk_iv_{loop_tag_rk}",
                        elide_trailing_barrier=False,
                    )
                    with k_loop_rk as (k_iv_rk, k_accs_rk):
                        # Effective global K-atom index: k_atom_base + k_iv_rk.
                        k_atom_global = b.add(k_atom_base, k_iv_rk)
                        _rk_c4_step = K_ATOM_SIZE // 4  # 8 for fold_k32, 4 for normal
                        ch_off_rk = b.add(
                            b.mul(k_atom_global, b.const_i32(K_ATOM_SIZE)),
                            b.mul(c4, b.const_i32(_rk_c4_step)),
                        )
                        new_k_accs_rk = list(k_accs_rk)
                        # Python-unrolled s-loop: 1 LDS read + N_M_TILES MFMAs per s.
                        for s_const in range(p.KW):
                            s_val_rk = b.const_i32(s_const)
                            # LDS read for this (s, K-atom).
                            W_lds_idx_rk = b.add(
                                b.mul(
                                    b.add(q_in_lane, b.const_i32(qt_w_base)),
                                    b.const_i32(c_stride_gen),
                                ),
                                s_val_rk,
                            )
                            if WAVES_Q > 1:
                                W_lds_idx_rk = b.add(
                                    b.mul(wave_id_q, b.const_i32(BLOCK_Q_WAVE)),
                                    W_lds_idx_rk,
                                )
                            lds_idx_rk = b.add(
                                b.add(
                                    b.mul(W_lds_idx_rk, c_BG_cpg),
                                    b.mul(wave_group_idx, c_cpg),
                                ),
                                ch_off_rk,
                            )
                            x_frag_rk = _smem_load_elems(
                                b, p.dtype, cur, c0, lds_idx_rk, LOAD_VEC
                            )
                            if mask_k_tail:
                                c4_oob_rk = b.cmp_ge(ch_off_rk, k_tail_bound())
                                _zero_rk = b.zero_vec(io_type, LOAD_VEC)
                                x_frag_rk = b.select(c4_oob_rk, _zero_rk, x_frag_rk)
                            for m in range(N_M_TILES):
                                if m * 16 >= p.kpg:
                                    continue
                                rs_const_base = (
                                    r_const * p.KW * N_K_ATOMS + s_const * N_K_ATOMS
                                ) * N_M_TILES
                                # W_coa layout: [groups, KH, KW, N_K_ATOMS, N_M_TILES, ...].
                                # Use absolute group g so each wave-group loads its own
                                # group's filters when block_groups > 1.
                                _rk_blocks_per_group = (
                                    p.KH * p.KW * N_K_ATOMS * N_M_TILES
                                )
                                _rk_g_abs = g if not PERSISTENT else b.const_i32(0)
                                _rk_group_base = b.mul(
                                    _rk_g_abs, b.const_i32(_rk_blocks_per_group)
                                )
                                block_idx_rk = b.add(
                                    _rk_group_base,
                                    b.add(
                                        b.const_i32(rs_const_base + m),
                                        b.mul(k_atom_global, b.const_i32(N_M_TILES)),
                                    ),
                                )
                                elem_off_rk = b.add(
                                    b.mul(block_idx_rk, b.const_i32(WAVE * LOAD_VEC)),
                                    b.mul(
                                        b.mod(tid, b.const_i32(WAVE)),
                                        b.const_i32(LOAD_VEC),
                                    ),
                                )
                                w_frag_rk = _load_elems(
                                    b,
                                    p.dtype,
                                    b_rsrc,
                                    b.mul(elem_off_rk, c_half_bytes),
                                    c0,
                                    LOAD_VEC,
                                )
                                new_k_accs_rk[m] = _k_atom_mma(
                                    w_frag_rk,
                                    x_frag_rk,
                                    new_k_accs_rk[m],
                                )
                        b.scf_yield(*new_k_accs_rk)
                    for m in range(N_M_TILES):
                        acc_tiles[qt][m][p_idx] = k_loop_rk.results[m]
                    continue  # skip the existing runtime s_loop/atom_loop

                # ---- Runtime loop path (WAVES_K == 1, existing code) ----
                # Each (y_local, qt, r) combination emits a new scf.for loop.
                loop_tag = f"y{y_local}_qt{qt}_r{r_const}"

                # Thread all M-tile accumulators through the S and K-atom loops.
                s_iter_args = [
                    (f"siv_acc_m{m}_{loop_tag}", acc_tiles[qt][m][p_idx])
                    for m in range(N_M_TILES)
                ]
                s_loop = b.scf_for_iter(
                    c0,
                    c_KW,
                    c1,
                    s_iter_args,
                    iv_name=f"s_iv_{loop_tag}",
                    elide_trailing_barrier=False,
                )
                with s_loop as (s_iv, s_accs):
                    atom_iter_args = [
                        (f"katom_acc_m{m}_{loop_tag}", s_accs[m])
                        for m in range(N_M_TILES)
                    ]
                    # K-atom loop: runs over this wave's slice [k_atom_base, k_atom_base+N_K_LOCAL).
                    # k_atom_base offsets the loop into the correct K-slice.
                    atom_loop = b.scf_for_iter(
                        c0,
                        c_N_K_LOCAL,
                        c1,
                        atom_iter_args,
                        iv_name=f"atom_iv_{loop_tag}",
                        elide_trailing_barrier=False,
                    )
                    with atom_loop as (atom_iv_local, atom_accs):
                        # Global K-atom index: k_atom_base + atom_iv_local.
                        atom_iv_global = b.add(k_atom_base, atom_iv_local)
                        # Channel offset: atom_global × K_ATOM_SIZE + c4 × (K_ATOM_SIZE//4)
                        _std_c4_step = K_ATOM_SIZE // 4
                        ch_off = b.add(
                            b.mul(atom_iv_global, b.const_i32(K_ATOM_SIZE)),
                            b.mul(c4, b.const_i32(_std_c4_step)),
                        )

                        # LDS read: the LDS stores the full block Q × BG × cpg.
                        # q_tile_start_lds was used for loading; the wave reads
                        # at its own W-slice offset (qt_w_base within wave's tile).
                        W_lds_idx = b.add(
                            b.mul(
                                b.add(q_in_lane, b.const_i32(qt_w_base)),
                                b.const_i32(c_stride_gen),
                            ),
                            s_iv,
                        )
                        # When waves_q > 1, each wave's W-slice starts at
                        # wave_id_q * BLOCK_Q_WAVE within the block's LDS.
                        if WAVES_Q > 1:
                            wave_q_lds_base = b.mul(
                                wave_id_q, b.const_i32(BLOCK_Q_WAVE)
                            )
                            W_lds_idx_full = b.add(wave_q_lds_base, W_lds_idx)
                        else:
                            W_lds_idx_full = W_lds_idx
                        lds_idx = b.add(
                            b.add(
                                b.mul(W_lds_idx_full, c_BG_cpg),
                                b.mul(wave_group_idx, c_cpg),
                            ),
                            ch_off,
                        )
                        x_frag = _smem_load_elems(
                            b, p.dtype, cur, c0, lds_idx, LOAD_VEC
                        )

                        if mask_k_tail:
                            c4_oob = b.cmp_ge(ch_off, k_tail_bound())
                            _zero_std = b.zero_vec(io_type, LOAD_VEC)
                            x_frag = b.select(c4_oob, _zero_std, x_frag)

                        new_atom_accs = []
                        for m in range(N_M_TILES):
                            k_out_m = b.add(
                                b.mul(g, c_kpg),
                                b.add(b.const_i32(m * 16), q_in_lane),
                            )
                            w_off, _ = b_desc.offset(
                                b,
                                k_out=k_out_m,
                                r=r_i,
                                s=s_iv,
                                c=ch_off,
                            )
                            w_frag = _load_elems(
                                b,
                                p.dtype,
                                b_rsrc,
                                b.mul(w_off, c_half_bytes),
                                c0,
                                LOAD_VEC,
                            )
                            if mask_k_tail:
                                w_frag = b.select(c4_oob, _zero_std, w_frag)

                            new_acc = _k_atom_mma(w_frag, x_frag, atom_accs[m])
                            new_atom_accs.append(new_acc)

                        b.scf_yield(*new_atom_accs)

                    b.scf_yield(*atom_loop.results)

                for m in range(N_M_TILES):
                    acc_tiles[qt][m][p_idx] = s_loop.results[m]

        if guard_loop is not None:
            b.scf_yield(*[acc_tiles[qt][m][slot] for qt, m, slot in guard_keys])
            guard_loop.__exit__(None, None, None)
            for (qt, m, slot), v in zip(guard_keys, guard_loop.results):
                acc_tiles[qt][m][slot] = v

        if loads_next is not None:
            if not spec.double_buffer:
                # Single-buffer: barrier to prevent overwriting the LDS row
                # that slower waves are still reading.
                b.sync()
            store_to_lds(loads_next, nxt)
        # Tile-local index of the output row that completes at this y_local.
        _so_row = y_local - (p.KH - 1)
        if spec.stage_out and 0 <= _so_row < BLOCK_H:
            # Publish the finished row to LDS before the row barrier (rows of
            # a tile past the image are published too; the flush guard masks
            # their global stores).
            _so_buf = so_bufs[y_local % 2]
            _so_slot = _so_row % p.KH
            for qt in range(q_subtiles):
                _col = b.add(q_in_lane, b.const_i32(qt * 16))
                for m in range(M_LOCAL):
                    _ch = b.add(
                        b.mul(wave_group_idx, c_kpg),
                        b.add(b.const_i32(m * 16), b.mul(c4, b.const_i32(4))),
                    )
                    if wm_base16 is not None:
                        _ch = b.add(_ch, wm_base16)
                    _so_idx = b.add(b.mul(_col, c_so_stride), _ch)
                    _smem_store_elems(
                        b,
                        p.dtype,
                        _so_buf,
                        c0,
                        _so_idx,
                        _acc_to_storage(b, p.dtype, acc_tiles[qt][m][_so_slot]),
                        4,
                    )
        if spec.lds_only_sync:
            b.sync_lds_only()
        else:
            b.sync()

        # Flush accumulator for the output row that completes at this y_local.
        # p_flush_local is a Python int (tile-local offset from h_tile_start).
        p_flush_local = y_local - (p.KH - 1)
        P_FLUSH = p_flush_local % p.KH

        if BLOCK_H > 0:
            # With H-tiling: p_flush_global = h_tile_start + p_flush_local (runtime).
            # Flush guard is a runtime comparison.
            do_flush_python = p_flush_local >= 0  # tile-local lower bound
            if do_flush_python:
                p_flush_global = b.add(h_tile_start, b.const_i32(p_flush_local))
                # Guard: 0 <= p_flush_global < H (runtime).
                in_h_range = b.land(
                    b.cmp_ge(p_flush_global, c0),
                    b.cmp_lt(p_flush_global, p_Hi),
                )
                # For persistent grid: also gate on this round being in-bounds.
                if PERSISTENT:
                    in_h_range = b.land(in_h_range, pg_in_bounds)
                if c_stride_gen > 1:
                    stride_ok = b.cmp_eq(
                        b.mod(p_flush_global, b.const_i32(c_stride_gen)), c0
                    )
                    in_h_range = b.land(in_h_range, stride_ok)
                ho_row_val = b.div(p_flush_global, b.const_i32(c_stride_gen))
                should_flush = True  # yes, emit the store (guarded by in_h_range)
            else:
                should_flush = False  # negative local flush index, skip
        else:
            # No H-tiling: original Python-time bounds check.
            p_flush_val = p_flush_local
            should_flush = 0 <= p_flush_val < p.H and p_flush_val % c_stride_gen == 0
            if should_flush:
                ho_row_val = b.const_i32(p_flush_val // c_stride_gen)
                in_h_range = None  # no runtime guard needed

        if should_flush and spec.stage_out:
            _so_buf = so_bufs[y_local % 2]
            _row_off = b.mul(ho_row_val, params["p_D_stride_ho"])
            for _ok, _gel, _lidx in so_meta:
                _ok = b.land(_ok, in_h_range)
                _vec = _smem_load_elems(b, p.dtype, _so_buf, c0, _lidx, 8)
                _off = b.select(
                    _ok, b.mul(b.add(_gel, _row_off), c_half_bytes), oob_sentinel
                )
                _store_elems(b, p.dtype, d_rsrc, _off, c0, _vec, 8)
        elif should_flush:
            for qt in range(q_subtiles):
                qt_w_base = qt * 16
                out_q = b.add(b.add(q_tile_start, b.const_i32(qt_w_base)), q_in_lane)
                out_q_ok = b.cmp_lt(out_q, c_W)

                for m in range(M_LOCAL):
                    if m * 16 >= p.kpg:
                        continue

                    acc_to_flush = acc_tiles[qt][m][P_FLUSH]
                    k_val = b.add(
                        b.mul(g, c_kpg),
                        b.add(b.const_i32(m * 16), b.mul(c4, b.const_i32(4))),
                    )
                    if wm_base16 is not None:
                        k_val = b.add(k_val, wm_base16)
                    if RTC:
                        # Only the last M-tile can be partial; its row count
                        # follows the runtime kpg.
                        if m == N_M_TILES - 1:
                            c4_ok = b.cmp_lt(
                                b.mul(c4, b.const_i32(4)),
                                b.sub(c_kpg, b.const_i32(m * 16)),
                            )
                            store_ok = b.land(out_q_ok, c4_ok)
                        else:
                            store_ok = out_q_ok
                    else:
                        rows_in_tile = p.kpg - m * 16
                        if rows_in_tile < 16:
                            c4_ok = b.cmp_lt(
                                b.mul(c4, b.const_i32(4)), b.const_i32(rows_in_tile)
                            )
                            store_ok = b.land(out_q_ok, c4_ok)
                        else:
                            store_ok = out_q_ok

                    if BLOCK_H > 0 and in_h_range is not None:
                        store_ok = b.land(store_ok, in_h_range)

                    d_base, _ = d_desc.offset(b, n=n, h=ho_row_val, w=out_q, k=k_val)

                    if WAVES_K > 1:
                        # LDS reduction: each (wave_id_q, wave_id_k) wave writes its
                        # partial <4 x f32> to red_lds[wave_id_q*WAVES_K+wave_id_k, lane*4].
                        # After a barrier, wave_id_k==0 of each wave_id_q reads the
                        # WAVES_K rows belonging to its wq-group and sums them.
                        lane_col = b.mul(lane, b.const_i32(4))
                        b.smem_store_vN_f32(
                            red_lds, [lds_row_idx, lane_col], acc_to_flush, 4
                        )
                        b.sync()

                        # Master wave per W-subtile: wave_id_k == 0.
                        is_k0 = b.cmp_eq(wave_id_k, c0)
                        with b.scf_if(is_k0):
                            # Base row for this wave's Q-group: wave_id_q * WAVES_K.
                            row_base = b.mul(wave_id_q, b.const_i32(WAVES_K))
                            rows_f32 = [
                                b.smem_load_vN_f32(
                                    red_lds,
                                    b.add(row_base, b.const_i32(wk)),
                                    lane_col,
                                    n=4,
                                )
                                for wk in range(WAVES_K)
                            ]
                            sum_slots = []
                            for slot in range(4):
                                s = b.vec_extract(rows_f32[0], slot)
                                for wk in range(1, WAVES_K):
                                    s = b.fadd(s, b.vec_extract(rows_f32[wk], slot))
                                sum_slots.append(s)
                            partial = b.vec_pack(sum_slots, F32)
                            safe_d = b.select(
                                store_ok, b.mul(d_base, c_half_bytes), oob_sentinel
                            )
                            _store_from_f32(b, p.dtype, d_rsrc, safe_d, c0, partial, 4)
                        b.sync()  # allow red_lds reuse by next flush
                    else:
                        safe_d = b.select(
                            store_ok, b.mul(d_base, c_half_bytes), oob_sentinel
                        )
                        _store_from_f32(b, p.dtype, d_rsrc, safe_d, c0, acc_to_flush, 4)

        for qt in range(q_subtiles):
            for m in range(M_LOCAL):
                acc_tiles[qt][m][P_FLUSH] = zero_acc

        if spec.row_exit and p.KH - 1 <= y_local < n_iters - 1:
            # The next flush is past the image: every remaining row of the
            # tile is dead (its MFMAs only feed output rows >= p_Hi and its
            # flush is masked), so the workgroup leaves. The condition is
            # block-uniform, so no wave is left waiting at a barrier.
            _next_flush = b.add(h_tile_start, b.const_i32(y_local + 2 - p.KH))
            with b.scf_if(b.cmp_ge(_next_flush, p_Hi)):
                b.ret()

    # Close the persistent cell loop if open.
    if PERSISTENT:
        # Yield cell_idx (changes each round) to prevent loop elimination.
        b.scf_yield(cell_idx)
        cell_loop.__exit__(None, None, None)

    return b.kernel


# ---------------------------------------------------------------------------
# Direct grouped convolution — backward weights (wgrad)
#
# Algorithm for direct wgrad convolution:
#   - All KH*KW filter taps computed IN ONE BLOCK → dY loaded once, reused 9×
#   - Grid encodes (group, k_tile, ho_block) in bx; c_tile in by; batch n in bz
#   - Inner loops iterate (ho_in_block, wo_chunk) directly — zero div/mod in hot loop
#   - 9 separate MFMA accumulators (one per filter tap) per wave
#   - LDS staging: one dy_lds + KH*KW x_lds buffers; single sync per (ho, wo_chunk)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectConvWgradSpec:
    """Direct grouped wgrad kernel: computes the weight gradient dW.

    Computes::

        dW[k, r, s, c] = sum_{n, ho, wo} dY[n, ho, wo, k] * X[n, hi, wi, c]

    where hi = ho * stride + r - PAD  and  wi = wo * stride + s - PAD.

    Algorithm:
      One block owns ALL KH*KW filter taps, and the row loop walks INPUT rows
      ``hi`` (at stride 1 input row ``hi`` feeds output row ``hi + PAD - r``).
      Two reuse structures carry it:

        - dY register ring: KH slots, one dY row each. A row is loaded once and
          serves KH consecutive iterations, so dY costs one load per hi instead
          of KH.
        - S-row strip: one LDS tile of ``WO_BLOCK + KW - 1`` columns per hi. All
          KW s-taps read it at a one-column shift, so X costs one strip per hi
          instead of KW tiles.

      The block owns a single ``wo`` tile, so there is no inner wo loop -- the
      MFMA's K-inner dimension (``mfma_k``, 32 by default) covers the whole
      tile.

      Grid (see the launch-grid section of README_conv_direct_grouped.md):
        bx = (group * n_k_tiles + k_tile) * n_c_tiles + c_tile
        by = hi_block          (input-row block; spec.n_ho_blocks() of them)
        bz = n * n_q_blocks + q_block

      Per hi iteration:
        1. Commit the dY row + S strip issued last iteration into LDS.
        2. Issue the next row's DRAM reads (software-pipelined by one row).
        3. ``sync_lds_only``.
        4. Transpose-read the ring slot and the KW S fragments out of LDS.
        5. KH*KW ``mfma_f32_16x16x{mfma_k}_{f16,bf16}``, one per (r, s) tap.
        6. Barrier before the next iteration overwrites the LDS tiles.

      Epilogue: atomic_add the KH*KW accumulator tiles into dW[k, r, s, c],
      with the k/c tails and the over-provisioned wo tiles masked off.

    Benefits vs the per-tap grid this replaced:
      - dY loaded once per (hi, wo tile) and reused KH× from registers.
      - One X strip per hi instead of KW separate LDS tiles.
      - No div/mod in the hot loop (hi and wo are iterated directly).
      - KH*KW = 9 parallel MFMA accumulators per wave → high compute density.

    dW output is fp32. The caller must zero-initialise dW before launch.
    """

    problem: DirectConvProblem
    name: str = "direct_conv_wgrad"
    wave_tile_k: int = 16  # K output channels per wave (MFMA M-dim)
    wave_tile_c: int = 16  # C input channels per wave (MFMA N-dim)
    waves_k: int = 1  # waves along K
    waves_c: int = 1  # waves along C
    waves_q: int = 1  # waves along Q (spatial/wo); each handles one wo_tile
    wave_size: int = 64
    ho_per_block: int = 4  # output rows per block; tunes grid occupancy
    mfma_k: int = 32  # MFMA K-inner: 32 (gfx950, default) or 16
    # Read cpg / kpg from the kernargs (p_total_c / p_groups and p_total_k /
    # p_groups) instead of baking them. The channel counts only reach the grid
    # decode, the dW strides, the group base and the epilogue masks, so one
    # binary then serves every cpg / kpg its knobs fit. The validators still
    # check the problem's channel counts, so that becomes a per-problem check.
    runtime_channels: bool = False
    # Image-per-block variant (wave32): one workgroup owns one image for its
    # k x c tile -- grid z is the batch, and the workgroup walks every wo tile
    # and every input row itself with runtime loops, carrying the accumulators,
    # so dW takes N partial sums per element instead of N * row blocks * wo
    # tiles. ``ho_per_block`` and ``waves_q`` play no part there.
    image_per_block: bool = False
    # Register blocking: each wave owns wave_tiles_k x wave_tiles_c 16x16 tiles
    # per filter tap, so one LDS fragment feeds that many more MMAs. Only the
    # image-per-block builder implements it.
    wave_tiles_k: int = 1
    wave_tiles_c: int = 1
    # Image-per-block rows per LDS synchronisation: 1, or KH to stage KH input
    # rows (KH dY tiles and KH X strips) behind one barrier pair and run all
    # their KH * KH * KW * TK * TC MMAs before the next.
    rows_per_sync: int = 1
    # Image-per-block row split: grid y is this many blocks of whole KH-row
    # steps, each starting its dY ring at its own first row. It multiplies the
    # workgroups of a shape whose k x c tiling leaves few, at the price of
    # row_blocks partial sums per dW element.
    row_blocks: int = 1
    # Image-per-block staging. 0 stages each row through registers (buffer
    # loads committed to LDS one step later); n >= 2 has gfx1250 TDM
    # (tensor_load_to_lds) fill an n-deep LDS ring n - 1 steps ahead, so no
    # VGPRs hold in-flight rows.
    tdm_stages: int = 0
    # Image-per-block two-stage reduction (the gfx950 implicit-GEMM wgrad's
    # ``ws_replicas`` scheme). 1: every block atomically adds into the fp32 dW.
    # R > 1: D is an fp32 scratch of R replica slabs per group,
    # ``[groups * R][kpg][KH * KW * cpg]``; block (n, row block) adds into
    # replica ``(n * row_blocks + row_block) % R``, and
    # ``conv_wgrad_workspace_reduce`` with the same R folds the slabs into dW.
    # Spreading the blocks over R slabs takes the same-line contention off the
    # atomics, which costs far more than their count.
    ws_replicas: int = 1
    # Image-per-block coalesced epilogue: stage the block's [block_k][KH*KW]
    # [block_c] fp32 dW tile in LDS, then walk it channel-fastest so one atomic
    # instruction covers a contiguous run of dW channels instead of two
    # 16-channel half rows of the WMMA C layout.
    lds_epilogue: bool = False
    # Small-channel variant (wave32), for stems whose cpg is too small for the
    # 16-channel tiles above (C=3 RGB inputs). dW is a GEMM with M = kpg and
    # N = KH*KW*cpg -- the flattened (r, s, c) KRSC row -- reduced over every
    # output pixel. The c tile (waves_c, wave_tiles_c, block_c) spans that
    # flattened row, and row_blocks splits the N*Ho*Wo pixel range along grid
    # y. Each step stages 32 * sub_steps pixels: dY rows as 16 B vectors, the X
    # im2col rows gathered from NHWC X, both into LDS [32][16] parts read back
    # transposed into the WMMA. Accumulation is fp32 atomics into replica
    # (block_y % ws_replicas) of the scratch conv_wgrad_workspace_reduce folds.
    # Any stride and padding; groups must be 1.
    small_c: bool = False
    # Small-C: 32-pixel WMMA K-chunks staged per LDS synchronisation.
    sub_steps: int = 1
    # Small-C X loads. 0 gathers every im2col element with a 16-bit load. 4 or
    # 8 pads each filter row's KW*cpg run to a multiple of that many columns,
    # so a group of them is one contiguous run of NHWC X and loads as one
    # 8 B / 16 B vector (edge columns masked). Steps whose run could cross the
    # start or the end of X gather instead. Assumes X's W stride is cpg.
    vec_x: int = 0
    # Small-C: readfirstlane the wave index, which moves the per-wave column
    # decode to SGPRs. A win when those tables fit in SGPRs, a loss when they
    # spill back to VGPR lanes.
    uniform_wave: bool = False
    # Small-K variant of small_c (wave32, stride 1): for layers whose kpg is
    # the small side (the 3- or 4-channel output convolutions of the VAEs and
    # UNets). By dW[k, r, s, c] = sum_p X[p, c] * dY[p - (r, s) + PAD, k], it
    # is the small_c GEMM with X and dY swapped: X (cpg channels) takes dY's
    # place as the 8-channel-vector operand, dY (kpg channels) is gathered
    # as the im2col operand at padding KH - 1 - PAD, and the epilogue writes
    # the GEMM's [c][(r', s', k)] element to dW[k][KH-1-r'][KW-1-s'][c]. X is
    # read once instead of KH * KW times. The problem stays the real one: the
    # kernargs, the scratch and its fold are small_c's.
    small_k: bool = False

    @property
    def sc_cpg(self) -> int:
        """Small-C GEMM: channels of the im2col operand (kpg with small_k)."""
        return self.problem.kpg if self.small_k else self.problem.cpg

    @property
    def sc_kpg(self) -> int:
        """Small-C GEMM M: channels of the vector operand (cpg with small_k)."""
        return self.problem.cpg if self.small_k else self.problem.kpg

    @property
    def sc_pad(self) -> int:
        """Small-C GEMM padding of the im2col operand (KH - 1 - PAD with small_k)."""
        p = self.problem
        return p.KH - 1 - p.PAD if self.small_k else p.PAD

    @property
    def block_k(self) -> int:
        return self.waves_k * self.wave_tile_k * self.wave_tiles_k

    @property
    def small_c_run(self) -> int:
        """Small-C: one filter row's (s, c) run, padded to the vec_x unit."""
        run = self.problem.KW * self.sc_cpg
        if self.vec_x:
            return (run + self.vec_x - 1) // self.vec_x * self.vec_x
        return run

    @property
    def small_c_n(self) -> int:
        """Small-C GEMM N: KH padded (s, c) runs."""
        return self.problem.KH * self.small_c_run

    @property
    def block_c(self) -> int:
        return self.waves_c * self.wave_tile_c * self.wave_tiles_c

    @property
    def threads_per_block(self) -> int:
        return self.waves_k * self.waves_c * self.waves_q * self.wave_size

    @property
    def wo_block(self) -> int:
        """Output columns per MFMA chunk (= MFMA K-inner dimension)."""
        return self.mfma_k

    def n_ho_blocks(self) -> int:
        """Grid ``y`` extent: ``ceil(H / ho_per_block)``.

        The kernel decodes ``by`` as an INPUT-row block (``hi_block_start =
        by * ho_per_block``) and the row loop walks ``hi``, so the extent is
        driven by ``H``, not ``Ho``. The two coincide only when
        ``2 * PAD == KH - 1``; at e.g. ``PAD=0, KH=3`` we have ``Ho == H - 2``,
        and sizing on ``Ho`` would leave the last input rows unvisited.
        """
        if self.image_per_block or self.small_c:
            return self.row_blocks
        return (self.problem.H + self.ho_per_block - 1) // self.ho_per_block

    def n_wo_tiles(self) -> int:
        p = self.problem
        Wo = (p.W + 2 * p.PAD - p.KW) // p.stride + 1
        return (Wo + self.wo_block - 1) // self.wo_block

    def n_q_blocks(self) -> int:
        """Grid blocks in the wo dimension (ceil(n_wo_tiles / waves_q))."""
        if self.image_per_block or self.small_c:
            return 1
        return (self.n_wo_tiles() + self.waves_q - 1) // self.waves_q

    def lds_bytes(self) -> int:
        """LDS of the row-strip build (``build_direct_conv_wgrad``'s default
        path): the ``dy_lds`` partitions (``waves_k * waves_q`` of
        ``WO_BLOCK`` rows) and the ``s_strip_lds`` ones (``waves_c * waves_q``
        of the strip padded to whole load passes), each row ``wave_tile_k``
        16-bit channels, or the padded fp32 row for fp32 storage. Raises
        ``ValueError`` for the image-per-block and small-C builds, which size
        their tiles elsewhere."""
        if self.image_per_block or self.small_c:
            raise ValueError(
                "lds_bytes covers the row-strip build only, not image_per_block "
                "or small_c"
            )
        p = self.problem
        wo_block = self.mfma_k
        vec_ch = self.mfma_k // 4
        ld_vec = 8 if self.wave_size == 32 else vec_ch
        rows_per_pass = self.wave_size * ld_vec // self.wave_tile_k
        strip_cols = wo_block + p.KW - 1
        strip_passes = (strip_cols + rows_per_pass - 1) // rows_per_pass
        strip_groups = min(self.waves_k, strip_passes)
        passes_per_wave = (strip_passes + strip_groups - 1) // strip_groups
        strip_cols_pad = passes_per_wave * strip_groups * rows_per_pass
        if _storage_dtype(p.dtype) == "fp32":
            row_stride = self.wave_tile_k + (2 if vec_ch == 8 else 4)
            elem_bytes = 4
        else:
            row_stride = self.wave_tile_k
            elem_bytes = 2
        dy = self.waves_k * self.waves_q * wo_block * row_stride
        strip = self.waves_c * self.waves_q * strip_cols_pad * row_stride
        return (dy + strip) * elem_bytes

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        # ``p.short()`` does not carry the dtype, so the bf16 flag is what keeps
        # an fp16 and a bf16 kernel of the same shape from colliding on name --
        # which the artifact maps, the parity golden and the module loader all
        # key on.
        flags = {"wq": self.waves_q} if self.waves_q > 1 else {}
        # A wave32 binary is a different kernel (WMMA, other lane maps); tag it
        # so it never shares a symbol with the wave64 build of the same spec.
        if self.wave_size == 32:
            flags["w32"] = True
        if self.image_per_block:
            flags["img"] = True
        if self.wave_tiles_k > 1:
            flags[f"tk{self.wave_tiles_k}"] = True
        if self.wave_tiles_c > 1:
            flags[f"tc{self.wave_tiles_c}"] = True
        if self.rows_per_sync > 1:
            flags[f"rps{self.rows_per_sync}"] = True
        if self.row_blocks > 1:
            flags[f"rb{self.row_blocks}"] = True
        if self.tdm_stages:
            flags[f"tdm{self.tdm_stages}"] = True
        if self.ws_replicas > 1:
            flags[f"wsr{self.ws_replicas}"] = True
        if self.lds_epilogue:
            flags["ldsepi"] = True
        if self.small_c:
            flags["sc"] = True
        if self.small_k:
            flags["sk"] = True
        if self.sub_steps > 1:
            flags[f"ss{self.sub_steps}"] = True
        if self.vec_x:
            flags[f"vx{self.vec_x}"] = True
        if self.uniform_wave:
            flags["uw"] = True
        if p.dtype == "bf16":
            flags["bf16"] = True
        # fp32 storage: exact fp32 MFMAs ("f32") or TF32 operands ("tf32")
        # emit different code, so each gets its own flag.
        elif p.dtype == "fp32":
            flags["f32"] = True
        elif p.dtype == "tf32":
            flags["tf32"] = True
        # A runtime-channel kernel emits different IR from the baked one for
        # the same problem, so the two must not share a name.
        if self.runtime_channels:
            flags["rtc"] = True
        return kernel_name_join(
            self.name,
            p.short(),
            f"bk{self.block_k}",
            f"bc{self.block_c}",
            f"hpb{self.ho_per_block}",
            f"mk{self.mfma_k}",
            flags=flags,
        )

    def validate(self) -> None:
        p = self.problem
        if p.dtype not in _DIRECT_STORAGE:
            raise ValueError(f"DirectConvWgradSpec: unsupported dtype {p.dtype!r}")
        if self.small_c:
            why = _wgrad_small_c_reason(self)
            if why:
                raise ValueError(why)
            return
        if p.kpg < self.wave_tile_k:
            raise ValueError(f"kpg {p.kpg} must be >= wave_tile_k {self.wave_tile_k}")
        if p.cpg < self.wave_tile_c:
            raise ValueError(f"cpg {p.cpg} must be >= wave_tile_c {self.wave_tile_c}")
        if self.wave_tile_k != 16:
            raise ValueError("wave_tile_k must be 16")
        if self.wave_tile_c != 16:
            raise ValueError("wave_tile_c must be 16")
        if p.KH < 1 or p.KH > _WGRAD_MAX_KH:
            raise ValueError(f"KH must be in 1..{_WGRAD_MAX_KH} (got {p.KH})")
        if p.KW < 1 or p.KW > _WGRAD_MAX_KW:
            raise ValueError(f"KW must be in 1..{_WGRAD_MAX_KW} (got {p.KW})")
        # Checked before the product: waves_k=0 would sail through
        # ``waves_k * waves_c <= 16`` and then divide by a zero block_k.
        if self.waves_k < 1:
            raise ValueError("waves_k must be >= 1")
        if self.waves_c < 1:
            raise ValueError("waves_c must be >= 1")
        if self.waves_k * self.waves_c > 16:
            raise ValueError("waves_k * waves_c must be <= 16")
        if self.waves_q < 1:
            raise ValueError("waves_q must be >= 1")
        if self.wave_size not in (64, 32):
            raise ValueError(_WGRAD_WAVE_WHY.format(wave_size=self.wave_size))
        if self.wave_size == 32 and self.mfma_k != 32:
            raise ValueError(_WGRAD_WAVE32_MK_WHY.format(mfma_k=self.mfma_k))
        if self.ho_per_block <= 0:
            raise ValueError("ho_per_block must be > 0")
        if self.mfma_k not in (16, 32):
            raise ValueError(f"mfma_k must be 16 or 32 (got {self.mfma_k})")
        if self.problem.stride != 1:
            raise ValueError(_WGRAD_STRIDE_WHY.format(stride=self.problem.stride))
        _img_why = _wgrad_image_reason(self)
        if _img_why:
            raise ValueError(_img_why)


# The row loop walks INPUT rows and pairs row hi with output row hi + PAD - r,
# and one LDS strip row serves all KW s-taps by being read at a one-column
# shift. Both identities hold only at stride 1; at stride 2 the taps would have
# to step the strip by `stride` columns and the row pairing would skip rows.
_WGRAD_STRIDE_WHY = (
    "direct wgrad is a stride-1 algorithm (input-row iteration + shifted S-row "
    "strip); got stride={stride}"
)

# Two lane->fragment regimes: wave64 MFMA with ds_read_tr16_b64 (gfx950), and
# wave32 WMMA 16x16x32 with ds_load_tr16_b128 (gfx1250). The arch picks one.
_WGRAD_WAVE_WHY = (
    "direct wgrad needs wave_size 64 (MFMA + ds_read_tr16_b64) or 32 (WMMA "
    "16x16x32 + ds_load_tr16_b128); got wave_size={wave_size}"
)
# The wave32 regime has one atom, WMMA 16x16x32: its K is the 32-wide spatial
# tile, so there is no 16-wide (mfma_k=16) variant.
_WGRAD_WAVE32_MK_WHY = (
    "direct wgrad on wave32 needs mfma_k=32 (WMMA 16x16x32); got mfma_k={mfma_k}"
)
# The wave32 regime's transpose read, ds_load_tr16_b128, has no capability bit
# of its own (has_ds_read_tr names the gfx950 ds_read_tr16_b64). It ships with
# the GFX12.5 memory path, so a wave32 target with TDM stands in for it, as in
# direct_dgrad_wmma; the WMMA 16x16x32 atom is checked separately.
_WGRAD_WAVE32_TARGET_WHY = (
    "{what} needs a wave32 target with TDM and ds_load_tr16_b128 (got {arch})"
)


# fp32 / tf32 storage reads its operands with ds_read_b32 gathers, which only
# the wave64 MFMA path implements; every wave32 variant (plain, image-per-block,
# small-C) stages 16-bit tiles for ds_load_tr16_b128.
_WGRAD_F32_WAVE32_WHY = (
    "fp32-storage direct wgrad is wave64 only: the wave32 WMMA variants read "
    "16-bit tiles through ds_load_tr16_b128 (got dtype={dtype})"
)


def _wgrad_wave32_target_ok(target) -> bool:
    """Whether ``target`` has the wave32 regime's ds_load_tr16_b128."""
    return target.wave_size == 32 and target.memory.has_tdm


# Register budget for the image-per-block body, in VGPRs: the f32 accumulators
# (KH*KW*TK*TC tiles of 8) plus the dY ring (KH*TK fragments) and the X
# fragments (KW*TC), 8 VGPRs per 16-element 16-bit fragment. Kept under 256 so
# no build switches VGPR banks.
_WGRAD_IMG_VGPR_BUDGET = 224
# Deepest TDM ring the image-per-block wgrad builds (lookahead stages - 1 rows
# of LDS per operand); past 3 the measured gain is gone.
_WGRAD_TDM_MAX_STAGES = 4
# LDS epilogue: fp32 channel padding per staged dW row (keeps the two
# 16-lane halves of a WMMA C fragment on different banks when they write), and
# the most LDS the staged tile may take next to the row-staging buffers.
_WGRAD_LDS_EPI_PAD = 4
_WGRAD_LDS_EPI_MAX_BYTES = 192 * 1024


def _wgrad_image_reason(spec: "DirectConvWgradSpec") -> str:
    """Why the image-per-block / register-blocking knobs cannot be honoured."""
    p = spec.problem
    if spec.wave_tiles_k < 1 or spec.wave_tiles_c < 1:
        return (
            f"wave_tiles_k and wave_tiles_c must be >= 1 "
            f"(got {spec.wave_tiles_k}, {spec.wave_tiles_c})"
        )
    if spec.sub_steps != 1 or spec.vec_x or spec.uniform_wave:
        return (
            f"sub_steps / vec_x / uniform_wave need small_c=True "
            f"(got sub_steps={spec.sub_steps}, vec_x={spec.vec_x}, "
            f"uniform_wave={bool(spec.uniform_wave)})"
        )
    if spec.small_k:
        return "small_k needs small_c=True"
    blocked = spec.wave_tiles_k > 1 or spec.wave_tiles_c > 1
    if not spec.image_per_block:
        if blocked:
            return (
                f"wave_tiles_k / wave_tiles_c > 1 need image_per_block=True "
                f"(got {spec.wave_tiles_k}, {spec.wave_tiles_c})"
            )
        if spec.rows_per_sync != 1:
            return (
                f"rows_per_sync > 1 needs image_per_block=True "
                f"(got {spec.rows_per_sync})"
            )
        if spec.row_blocks != 1:
            return f"row_blocks > 1 needs image_per_block=True (got {spec.row_blocks})"
        if spec.tdm_stages:
            return f"tdm_stages needs image_per_block=True (got {spec.tdm_stages})"
        if spec.ws_replicas != 1:
            return (
                f"ws_replicas > 1 needs image_per_block=True (got {spec.ws_replicas})"
            )
        if spec.lds_epilogue:
            return "lds_epilogue needs image_per_block=True"
        return ""
    if spec.ws_replicas < 1:
        return f"ws_replicas must be >= 1 (got {spec.ws_replicas})"
    if spec.lds_epilogue:
        epi_bytes = 4 * spec.block_k * p.KH * p.KW * (spec.block_c + _WGRAD_LDS_EPI_PAD)
        if epi_bytes > _WGRAD_LDS_EPI_MAX_BYTES:
            return (
                f"lds_epilogue stages {epi_bytes} B of dW in LDS "
                f"(> {_WGRAD_LDS_EPI_MAX_BYTES})"
            )
    if spec.row_blocks < 1:
        return f"row_blocks must be >= 1 (got {spec.row_blocks})"
    if spec.tdm_stages and not 2 <= spec.tdm_stages <= _WGRAD_TDM_MAX_STAGES:
        return (
            f"tdm_stages must be 0 or 2..{_WGRAD_TDM_MAX_STAGES} "
            f"(got {spec.tdm_stages})"
        )
    n_waves = spec.waves_k * spec.waves_c
    if spec.tdm_stages > 2 and n_waves < 2 * spec.rows_per_sync:
        return (
            f"tdm_stages > 2 needs a wave per TDM transfer of a step "
            f"({2 * spec.rows_per_sync}), got {n_waves} waves"
        )
    if spec.rows_per_sync not in (1, p.KH):
        return f"rows_per_sync must be 1 or KH={p.KH} (got {spec.rows_per_sync})"
    if spec.wave_size != 32:
        return (
            f"image_per_block is implemented for wave32 (gfx1250) only "
            f"(got wave_size={spec.wave_size})"
        )
    if spec.waves_q != 1:
        return (
            f"image_per_block walks every wo tile itself; waves_q must be 1 "
            f"(got {spec.waves_q})"
        )
    regs = 8 * (
        p.KH * p.KW * spec.wave_tiles_k * spec.wave_tiles_c
        + p.KH * spec.wave_tiles_k
        + spec.rows_per_sync * p.KW * spec.wave_tiles_c
    )
    if regs > _WGRAD_IMG_VGPR_BUDGET:
        return (
            f"image_per_block body needs ~{regs} VGPRs for accumulators and "
            f"fragments (> {_WGRAD_IMG_VGPR_BUDGET})"
        )
    return ""


# Small-C register budget: the f32 accumulators (8 VGPRs per 16x16 tile).
_WGRAD_SMALL_C_ACC_BUDGET = 128
# Small-C staging depth cap (32-pixel chunks per LDS synchronisation).
_WGRAD_SMALL_C_MAX_SUB_STEPS = 8
# Small-C uniform_wave: past this many waves a wave gets 128 VGPRs, and with
# vec_x=4, sub_steps >= 4 and a 2x2 tile the SGPR column tables spill back to
# VGPR lanes; the binary then returns an all-zero dW.
_WGRAD_SMALL_C_UNIFORM_MAX_WAVES = 8


def _wgrad_small_c_reason(spec: "DirectConvWgradSpec") -> str:
    """Why a small_c spec cannot be built ("" when it can)."""
    p = spec.problem
    if spec.image_per_block:
        return "small_c and image_per_block are separate variants"
    if spec.wave_size != 32:
        return (
            f"small_c is implemented for wave32 (gfx1250) only "
            f"(got wave_size={spec.wave_size})"
        )
    if spec.mfma_k != 32:
        return _WGRAD_WAVE32_MK_WHY.format(mfma_k=spec.mfma_k)
    if p.groups != 1:
        return f"small_c needs groups=1 (got {p.groups})"
    if p.cpg < 1 or p.kpg < 1:
        return f"small_c needs cpg >= 1 and kpg >= 1 (got cpg {p.cpg}, kpg {p.kpg})"
    if spec.small_k:
        if p.stride != 1:
            return f"small_k swaps X and dY, which needs stride 1 (got {p.stride})"
        if p.KH != p.KW or p.PAD_W != p.PAD:
            return (
                f"small_k needs a square filter and one padding "
                f"(got {p.KH}x{p.KW}, PAD {p.PAD}, pad_w {p.PAD_W})"
            )
        if not 0 <= p.PAD <= p.KH - 1:
            return f"small_k needs 0 <= PAD <= KH - 1 (got PAD {p.PAD}, KH {p.KH})"
        if p.cpg % 8:
            return f"small_k loads X as 8-channel vectors; cpg must be a multiple of 8 (got {p.cpg})"
    elif p.kpg % 8:
        return f"small_c loads dY as 8-channel vectors; kpg must be a multiple of 8 (got {p.kpg})"
    if p.KH < 1 or p.KW < 1:
        return f"KH and KW must be >= 1 (got {p.KH}, {p.KW})"
    if spec.wave_tile_k != 16 or spec.wave_tile_c != 16:
        return (
            f"wave_tile_k and wave_tile_c must be 16 "
            f"(got {spec.wave_tile_k}, {spec.wave_tile_c})"
        )
    if spec.waves_k < 1 or spec.waves_c < 1:
        return f"waves_k and waves_c must be >= 1 (got {spec.waves_k}, {spec.waves_c})"
    if spec.waves_k * spec.waves_c > 16:
        return (
            f"waves_k * waves_c must be <= 16 (got {spec.waves_k} * "
            f"{spec.waves_c} = {spec.waves_k * spec.waves_c})"
        )
    if spec.waves_q != 1:
        return (
            f"small_c walks its pixel range itself; waves_q must be 1 "
            f"(got {spec.waves_q})"
        )
    if spec.wave_tiles_k < 1 or spec.wave_tiles_c < 1:
        return (
            f"wave_tiles_k and wave_tiles_c must be >= 1 "
            f"(got {spec.wave_tiles_k}, {spec.wave_tiles_c})"
        )
    if spec.rows_per_sync != 1 or spec.tdm_stages or spec.lds_epilogue:
        return (
            f"rows_per_sync / tdm_stages / lds_epilogue are image_per_block knobs "
            f"(got rows_per_sync={spec.rows_per_sync}, "
            f"tdm_stages={spec.tdm_stages}, "
            f"lds_epilogue={bool(spec.lds_epilogue)})"
        )
    if spec.runtime_channels:
        return "small_c bakes its channel counts; runtime_channels is not supported"
    if spec.row_blocks < 1:
        return f"row_blocks must be >= 1 (got {spec.row_blocks})"
    if spec.ws_replicas < 1:
        return f"ws_replicas must be >= 1 (got {spec.ws_replicas})"
    if not 1 <= spec.sub_steps <= _WGRAD_SMALL_C_MAX_SUB_STEPS:
        return f"sub_steps must be in 1..{_WGRAD_SMALL_C_MAX_SUB_STEPS} (got {spec.sub_steps})"
    if spec.vec_x not in (0, 4, 8):
        return f"vec_x must be 0, 4 or 8 (got {spec.vec_x})"
    acc = 8 * spec.wave_tiles_k * spec.wave_tiles_c
    if acc > _WGRAD_SMALL_C_ACC_BUDGET:
        return f"small_c accumulators need {acc} VGPRs (> {_WGRAD_SMALL_C_ACC_BUDGET})"
    waves = spec.waves_k * spec.waves_c
    tiles = spec.wave_tiles_k * spec.wave_tiles_c
    if (
        spec.uniform_wave
        and waves > _WGRAD_SMALL_C_UNIFORM_MAX_WAVES
        and spec.vec_x == 4
        and spec.sub_steps >= 4
        and tiles >= 4
    ):
        return (
            f"uniform_wave with more than {_WGRAD_SMALL_C_UNIFORM_MAX_WAVES} waves, "
            f"vec_x=4, sub_steps >= 4 and >= 4 wave tiles spills SGPRs into VGPR "
            f"lanes and returns an all-zero dW (got {waves} waves, "
            f"sub_steps={spec.sub_steps}, {tiles} wave tiles)"
        )
    return ""


# The C++ engine stores the per-tap accumulators and the delta ring in
# fixed-size arrays sized by ``ROCKE_DCONV_WGRAD_MAX_K{H,W}``
# (``library/cpp/include/rocke/instance_conv_direct_grouped.h``), so the cap is
# part of the spec contract rather than a C-side implementation detail: both
# engines reject above it, or a KH=9 spec would build here and fail there.
_WGRAD_MAX_KH = 8
_WGRAD_MAX_KW = 8


def is_valid_wgrad_spec(
    spec: DirectConvWgradSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a wgrad spec on ``arch``."""
    why = channel_totals_reason(spec.problem)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    why = dilation_reason(p)
    if why is not None:
        return False, why
    if p.dtype not in _DIRECT_STORAGE:
        return False, (
            f"unsupported dtype {p.dtype!r}; expected 'fp16', 'bf16', 'fp32' or "
            "'tf32'"
        )
    if _storage_dtype(p.dtype) == "fp32" and (
        spec.wave_size == 32 or spec.small_c or spec.image_per_block
    ):
        return False, _WGRAD_F32_WAVE32_WHY.format(dtype=p.dtype)
    ab_dtype = "bf16" if p.dtype == "bf16" else "f16"
    if spec.small_c:
        why = _wgrad_small_c_reason(spec)
        if why:
            return False, why
        if not _wgrad_wave32_target_ok(target) or spec.wave_size != target.wave_size:
            return False, _WGRAD_WAVE32_TARGET_WHY.format(
                what="small_c direct wgrad", arch=arch
            )
        if spec.threads_per_block > target.max_threads_per_block:
            return False, (
                f"threads_per_block {spec.threads_per_block} > "
                f"{target.max_threads_per_block} (hardware cap) on {arch}"
            )
        if not target.mma.has_shape(
            family="wmma",
            a_dtype=ab_dtype,
            b_dtype=ab_dtype,
            c_dtype="fp32",
            m=16,
            n=16,
            k=32,
        ):
            return False, f"missing wmma 16x16x32 {ab_dtype} on {arch}"
        return True, "ok"
    if p.kpg < spec.wave_tile_k:
        return False, f"kpg {p.kpg} must be >= wave_tile_k {spec.wave_tile_k}"
    if p.cpg < spec.wave_tile_c:
        return False, f"cpg {p.cpg} must be >= wave_tile_c {spec.wave_tile_c}"
    if spec.wave_tile_k != 16 or spec.wave_tile_c != 16:
        return False, "wave_tile_k and wave_tile_c must be 16"
    if p.KH < 1 or p.KH > _WGRAD_MAX_KH:
        return False, f"KH must be in 1..{_WGRAD_MAX_KH} (got {p.KH})"
    if p.KW < 1 or p.KW > _WGRAD_MAX_KW:
        return False, f"KW must be in 1..{_WGRAD_MAX_KW} (got {p.KW})"
    if spec.waves_k < 1:
        return False, "waves_k must be >= 1"
    if spec.waves_c < 1:
        return False, "waves_c must be >= 1"
    if spec.waves_k * spec.waves_c > 16:
        return False, "waves_k * waves_c must be <= 16"
    if spec.waves_q < 1:
        return False, "waves_q must be >= 1"
    if spec.wave_size != target.wave_size:
        return False, (
            f"wave_size {spec.wave_size} does not match the {arch} wave size "
            f"{target.wave_size}"
        )
    if spec.wave_size not in (64, 32):
        return False, _WGRAD_WAVE_WHY.format(wave_size=spec.wave_size)
    if spec.wave_size == 32 and spec.mfma_k != 32:
        return False, _WGRAD_WAVE32_MK_WHY.format(mfma_k=spec.mfma_k)
    if spec.threads_per_block > target.max_threads_per_block:
        return False, (
            f"threads_per_block {spec.threads_per_block} > "
            f"{target.max_threads_per_block} (hardware cap) on {arch}"
        )
    if spec.ho_per_block <= 0:
        return False, "ho_per_block must be > 0"
    if spec.mfma_k not in (16, 32):
        return False, f"mfma_k must be 16 or 32 (got {spec.mfma_k})"
    if p.stride != 1:
        return False, _WGRAD_STRIDE_WHY.format(stride=p.stride)
    _img_why = _wgrad_image_reason(spec)
    if _img_why:
        return False, _img_why
    if spec.wave_size == 32:
        # WMMA 16x16x32 and the ds_load_tr16_b128 transpose read.
        if not _wgrad_wave32_target_ok(target):
            return False, _WGRAD_WAVE32_TARGET_WHY.format(
                what="wave32 direct wgrad", arch=arch
            )
        if not target.mma.has_shape(
            family="wmma",
            a_dtype=ab_dtype,
            b_dtype=ab_dtype,
            c_dtype="fp32",
            m=16,
            n=16,
            k=32,
        ):
            return False, f"missing wmma 16x16x32 {ab_dtype} on {arch}"
        return True, "ok"
    if _storage_dtype(p.dtype) == "fp32":
        # fp32 / tf32: the operands are gathered with ds_read_b32 (there is no
        # 32-bit transpose read), so neither ds_read_tr nor a 16-bit atom is
        # needed -- only a 16x16 atom the K-contiguous fragment maps onto.
        if _f32_mma_plan(arch, p.dtype, 16, spec.mfma_k // 4) is None:
            return False, f"no 16x16 {p.dtype} MMA atom on {arch}"
        return True, "ok"
    if not target.mma.has_shape(
        a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=16, n=16, k=16
    ):
        return False, f"missing mfma_f32_16x16x16_{ab_dtype} on {arch}"
    if spec.mfma_k == 32 and not target.mma.has_shape(
        a_dtype=ab_dtype, b_dtype=ab_dtype, c_dtype="fp32", m=16, n=16, k=32
    ):
        return False, (
            f"mfma_k=32 needs mfma_f32_16x16x32_{ab_dtype}, absent on {arch}"
        )
    if not target.memory.has_ds_read_tr:
        return False, (
            f"wgrad LDS staging requires ds_read_tr16_b64 (gfx950+), absent on {arch}"
        )
    return True, "ok"


def _wgrad_image_lds_epilogue(
    b: IRBuilder,
    spec: DirectConvWgradSpec,
    final_accs: Sequence["Value"],
    acc_keys: Sequence[Tuple[int, int, int, int]],
    *,
    wave_k_id: "Value",
    wave_c_id: "Value",
    c4: "Value",
    q_in_lane: "Value",
    tid: "Value",
    k_tile_origin: "Value",
    c_tile_origin: "Value",
    k_group_base: "Value",
    c_kpg: "Value",
    c_cpg: "Value",
    ws_shift: Optional["Value"],
    d_rsrc: "Value",
) -> None:
    """Coalesced epilogue of the image-per-block wgrad (``lds_epilogue``).

    Every wave writes its accumulators into the block's
    ``[block_k][KH*KW][block_c + pad]`` fp32 tile in LDS; after one barrier the
    block walks the tile channel-fastest, so each atomic instruction's lanes
    hit consecutive dW channels of one (k, r, s) row.
    """
    p = spec.problem
    KH, KW = p.KH, p.KW
    TK, TC = spec.wave_tiles_k, spec.wave_tiles_c
    C_FRAG = 8
    BK, BC = spec.block_k, spec.block_c
    RS = KH * KW
    BCP = BC + _WGRAD_LDS_EPI_PAD
    THREADS = spec.threads_per_block
    c0 = b.const_i32(0)
    tile = b.smem_alloc(F32, [1, BK * RS * BCP], name_hint="dw_tile")
    k_wave_local = b.add(
        b.mul(wave_k_id, b.const_i32(16 * TK)), b.mul(c4, b.const_i32(C_FRAG))
    )
    c_wave_local = b.add(b.mul(wave_c_id, b.const_i32(16 * TC)), q_in_lane)
    for i, (r, s, tk, tc) in enumerate(acc_keys):
        c_l = b.add(c_wave_local, b.const_i32(16 * tc))
        for slot in range(C_FRAG):
            k_l = b.add(k_wave_local, b.const_i32(16 * tk + slot))
            idx = b.add(
                b.add(
                    b.mul(k_l, b.const_i32(RS * BCP)), b.const_i32((r * KW + s) * BCP)
                ),
                c_l,
            )
            b.smem_store_vN(tile, [c0, idx], b.vec_extract(final_accs[i], slot), 1)
    b.sync_lds_only()
    n_items = BK * RS * BC
    c_rs_cpg = b.mul(b.const_i32(RS), c_cpg)
    for j0 in range(0, n_items, THREADS):
        j = b.add(tid, b.const_i32(j0))
        c_l = b.mod(j, b.const_i32(BC))
        row = b.div(j, b.const_i32(BC))
        k_l = b.div(row, b.const_i32(RS))
        rs = b.mod(row, b.const_i32(RS))
        k_g = b.add(k_tile_origin, k_l)
        c_g = b.add(c_tile_origin, c_l)
        ok = b.land(b.cmp_lt(k_g, c_kpg), b.cmp_lt(c_g, c_cpg))
        if n_items % THREADS:
            ok = b.land(ok, b.cmp_lt(j, b.const_i32(n_items)))
        lds_idx = b.add(
            b.add(b.mul(k_l, b.const_i32(RS * BCP)), b.mul(rs, b.const_i32(BCP))), c_l
        )
        val = b.vec_extract(b.smem_load_vN(tile, c0, lds_idx, n=1, dtype=F32), 0)
        dw_off = b.add(
            b.add(b.mul(b.add(k_group_base, k_g), c_rs_cpg), b.mul(rs, c_cpg)), c_g
        )
        if ws_shift is not None:
            dw_off = b.add(dw_off, ws_shift)
        with b.scf_if(ok):
            b.buffer_atomic_fadd_f32(
                d_rsrc,
                b.mul(dw_off, b.const_i32(4)),
                c0,
                val,
                cachepolicy=CPOL_ATOMIC_CASCADE_DEV,
            )


def _build_direct_conv_wgrad_image(spec: DirectConvWgradSpec, arch: str) -> KernelDef:
    """Image-per-block direct wgrad (wave32 WMMA, gfx1250).

    Same arithmetic as :func:`build_direct_conv_wgrad` -- all KH*KW taps held
    as accumulators, a KH-slot dY register ring, one X strip per input row read
    at KW column shifts -- with three structural changes:

    * Grid ``(groups * n_k_tiles * n_c_tiles, 1, N)``: one workgroup per image
      and k x c tile. It walks every wo tile (outer runtime loop) and every
      input row (inner runtime loop) itself and keeps the accumulators across
      both, so each dW element receives N partial sums instead of
      N * row blocks * wo tiles.
    * Register blocking: a wave owns ``wave_tiles_k x wave_tiles_c`` 16x16
      tiles per tap, so each dY fragment feeds KW * TC WMMAs per row and each
      X fragment KH * TK.
    * The row loop is a runtime ``scf.for`` stepping KH rows with the body
      unrolled KH times, which keeps the ring slots compile-time without a
      fully unrolled image. Rows past H (up to the next multiple of KH) load
      zeros through the bounds checks and contribute nothing.

    Loads are issued one row ahead of the LDS commit that consumes them; the
    in-flight fragments ride the row loop as iteration arguments.
    """
    p = spec.problem
    KH, KW = p.KH, p.KW
    io_dtype = p.dtype
    io_type = _io_type(io_dtype)
    from rocke.core.arch import ArchTarget

    _ab = "bf16" if p.dtype == "bf16" else "f16"
    wmma_op = ArchTarget.from_gfx(arch).mma.op_for_shape(
        family="wmma", a_dtype=_ab, b_dtype=_ab, c_dtype="fp32", m=16, n=16, k=32
    )

    WAVE = spec.wave_size  # 32
    WK, WC = spec.waves_k, spec.waves_c
    TK, TC = spec.wave_tiles_k, spec.wave_tiles_c
    THREADS = spec.threads_per_block
    TR_N = 16  # channels per LDS tile row (one 16x16 tile edge)
    WO_BLOCK = spec.mfma_k  # 32: the WMMA K is the spatial wo tile
    LD_VEC = 8  # channels per lane per load (16 B)
    FRAG = 16  # WMMA operand elements per lane
    C_FRAG = 8  # WMMA 16x16 f32 accumulator per lane
    ROWS_PER_PASS = WAVE * LD_VEC // TR_N  # 16 spatial rows per load pass
    DY_PASSES = WO_BLOCK // ROWS_PER_PASS  # 2
    STRIP_COLS = WO_BLOCK + KW - 1
    STRIP_PASSES = (STRIP_COLS + ROWS_PER_PASS - 1) // ROWS_PER_PASS
    STRIP_GROUPS = min(WK, STRIP_PASSES)
    STRIP_PASSES_PER_WAVE = (STRIP_PASSES + STRIP_GROUPS - 1) // STRIP_GROUPS
    STRIP_COLS_PAD = STRIP_PASSES_PER_WAVE * STRIP_GROUPS * ROWS_PER_PASS
    LDS_SIZE_DY = WO_BLOCK * TR_N
    STRIP_PER_PART = STRIP_COLS_PAD * TR_N
    G = spec.rows_per_sync  # input rows staged per LDS synchronisation
    DY_SLOT = WK * TK * LDS_SIZE_DY
    STRIP_SLOT = WC * TC * STRIP_PER_PART

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, direction="wgrad", io_type=io_type)
    A, Bp, D = params["A"], params["B"], params["D"]

    RTC = spec.runtime_channels
    c0 = b.const_i32(0)
    if RTC:
        c_cpg = b.div(params["p_total_c"], params["p_groups"])
        c_kpg = b.div(params["p_total_k"], params["p_groups"])
    else:
        c_cpg = b.const_i32(p.cpg)
        c_kpg = b.const_i32(p.kpg)
    c_half_bytes = b.const_i32(2)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    c_H = params["p_Hi"]
    c_Ho = params["p_Ho"]
    c_Wo = params["p_Wo"]
    c_TR_N = b.const_i32(TR_N)

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    c16 = b.const_i32(16)
    c4 = b.div(lane, c16)  # 0..1: accumulator row group
    q_in_lane = b.mod(lane, c16)

    # ---- grid decode: bx = (group * n_k_tiles + k_tile) * n_c_tiles + c_tile,
    # bz = n.
    if RTC:
        c_n_k_tiles = b.div(
            b.add(c_kpg, b.const_i32(spec.block_k - 1)), b.const_i32(spec.block_k)
        )
        c_n_c_tiles = b.div(
            b.add(c_cpg, b.const_i32(spec.block_c - 1)), b.const_i32(spec.block_c)
        )
    else:
        c_n_k_tiles = b.const_i32((p.kpg + spec.block_k - 1) // spec.block_k)
        c_n_c_tiles = b.const_i32((p.cpg + spec.block_c - 1) // spec.block_c)
    bx = b.block_id_x()
    n_i = b.block_id_z()
    c_tile_idx = b.mod(bx, c_n_c_tiles)
    gk_flat = b.div(bx, c_n_c_tiles)
    k_tile_in_group = b.mod(gk_flat, c_n_k_tiles)
    group = b.div(gk_flat, c_n_k_tiles)

    # waves: k fastest
    wave_k_id = b.mod(wave_id, b.const_i32(WK))
    wave_c_id = b.div(wave_id, b.const_i32(WK))
    k_tile_origin = b.mul(k_tile_in_group, b.const_i32(spec.block_k))
    c_tile_origin = b.mul(c_tile_idx, b.const_i32(spec.block_c))
    # in-group origins of this wave's first k / c sub-tile
    k_wave_in_group = b.add(k_tile_origin, b.mul(wave_k_id, b.const_i32(16 * TK)))
    c_wave_in_group = b.add(c_tile_origin, b.mul(wave_c_id, b.const_i32(16 * TC)))
    k_group_base = b.mul(group, c_kpg)
    c_group_base = b.mul(group, c_cpg)

    a_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    b_rsrc = b.buffer_rsrc(Bp, params["B_bytes"])
    d_rsrc = b.buffer_rsrc(D, params["D_bytes"])

    dy_desc = DynamicTensorDescriptor.create(
        "A",
        coord_names=["n", "h", "w", "k"],
        strides=[
            params["p_dY_stride_n"],
            params["p_dY_stride_ho"],
            params["p_dY_stride_wo"],
            b.const_i32(1),
        ],
    )
    x_strip_desc = DynamicTensorDescriptor.create(
        "B",
        coord_names=["n", "h", "w", "c"],
        strides=[
            params["p_X_stride_n"],
            params["p_X_stride_hi"],
            params["p_X_stride_wi"],
            b.const_i32(1),
        ],
    ).transform(
        embed_dynamic(
            upper=("wo", "s_off"),
            lower="w",
            strides=(p.stride, 1),
            offset=-p.PAD,
            lo=0,
            hi=params["p_Wi"],
        ),
    )
    if RTC:
        dw_desc = DynamicTensorDescriptor.create(
            "D",
            coord_names=["k", "r", "s", "c"],
            strides=[
                b.mul(c_cpg, b.const_i32(KH * KW)),
                b.mul(c_cpg, b.const_i32(KW)),
                c_cpg,
                b.const_i32(1),
            ],
        )
    else:
        dw_desc = TensorDescriptor.naive(
            "D",
            lengths=[p.total_k, p.KH, p.KW, p.cpg],
            coord_names=("k", "r", "s", "c"),
        )

    # ---- LDS: dY tiles keyed on (wave_k, tk), X strips on (wave_c, tc). The
    # WC waves sharing a dY tile (and the WK sharing a strip) load it
    # redundantly, so each wave reads only what it wrote or what a barrier
    # published -- one barrier per row.
    TDM = spec.tdm_stages
    dy_elems, strip_elems = G * DY_SLOT, G * STRIP_SLOT
    if TDM:
        # A TDM row lands as [row][block + TDM_PAD]. The TDM_PAD channels past
        # the tile edge lie outside the clipped tensor extent, so the transfer
        # zero-fills them: a row skew that keeps the transpose reads off each
        # other's banks without TDM's padding mode, which is slower.
        TDM_PAD = 16
        P_DY = spec.block_k + TDM_PAD
        P_X = spec.block_c + TDM_PAD
        # wo tile 0 starts PAD columns left of the image and TDM cannot read
        # below its base, so that tile lands PAD rows down a slot.
        DY_T = WO_BLOCK * P_DY
        X_T = (STRIP_COLS + p.PAD) * P_X
        # The dY ring prologue still stages through registers into slot 0.
        dy_elems = max(DY_SLOT, TDM * G * DY_T)
        strip_elems = TDM * G * X_T
    dy_lds = b.smem_alloc(io_type, [1, dy_elems], name_hint="dy_lds")
    s_strip_lds = b.smem_alloc(io_type, [1, strip_elems], name_hint="s_strip")

    c_lanes_per_sp = b.const_i32(TR_N // LD_VEC)
    c_ld_sp = b.div(lane, c_lanes_per_sp)
    c_ld_ch = b.mul(b.mod(lane, c_lanes_per_sp), b.const_i32(LD_VEC))
    c_rows_per_pass = b.const_i32(ROWS_PER_PASS)
    c_STRIP_COLS = b.const_i32(STRIP_COLS)

    # wave32 transpose-read address: the shared lane map, flattened over the
    # TR_N-wide LDS rows.
    tr_col, tr_row = ConvKOuterFragmentReader.wave32_lane_offsets(b, lane, n=FRAG)
    tr_flat = b.add(b.mul(tr_row, c_TR_N), tr_col)

    def _dy_part(tk: int) -> "Value":
        idx = b.add(b.mul(wave_k_id, b.const_i32(TK)), b.const_i32(tk))
        return b.mul(idx, b.const_i32(LDS_SIZE_DY))

    def _strip_part(tc: int) -> "Value":
        idx = b.add(b.mul(wave_c_id, b.const_i32(TC)), b.const_i32(tc))
        return b.mul(idx, b.const_i32(STRIP_PER_PART))

    dy_parts0 = [_dy_part(t) for t in range(TK)]
    strip_parts0 = [_strip_part(t) for t in range(TC)]

    def _slot_parts(parts0, slot_elems, g):
        if g == 0:
            return parts0
        c_off = b.const_i32(g * slot_elems)
        return [b.add(x, c_off) for x in parts0]

    dy_parts_g = [_slot_parts(dy_parts0, DY_SLOT, g) for g in range(G)]
    strip_parts_g = [_slot_parts(strip_parts0, STRIP_SLOT, g) for g in range(G)]

    def _tr_read(smem: "Value", part_off: "Value", row_shift: int) -> "Value":
        base = b.add(part_off, b.add(tr_flat, b.const_i32(row_shift * TR_N)))
        lo = b.ds_read_tr16_b128(smem, c0, base, dtype=io_type)
        hi = b.ds_read_tr16_b128(
            smem, c0, b.add(base, b.const_i32(8 * TR_N)), dtype=io_type
        )
        return b.vec_concat(lo, hi)

    def _lds_run(part_off: "Value", row: "Value") -> "Value":
        return b.add(part_off, b.add(b.mul(row, c_TR_N), c_ld_ch))

    def _dy_sp(pass_idx: int) -> "Value":
        if pass_idx == 0:
            return c_ld_sp
        return b.add(c_ld_sp, b.const_i32(pass_idx * ROWS_PER_PASS))

    _strip_pass_base = b.mod(wave_k_id, b.const_i32(STRIP_GROUPS))
    _strip_cols = [
        b.add(
            c_ld_sp,
            b.mul(
                b.add(_strip_pass_base, b.const_i32(j * STRIP_GROUPS)), c_rows_per_pass
            ),
        )
        for j in range(STRIP_PASSES_PER_WAVE)
    ]
    _strip_col_ok = [b.cmp_lt(col, c_STRIP_COLS) for col in _strip_cols]

    def _issue_row(hi_val: "Value", wo_start: "Value") -> List["Value"]:
        """DRAM reads of one input row: TK*DY_PASSES dY then TC*passes X."""
        hi_ok = b.cmp_lt(hi_val, c_H)
        ho_val = b.add(hi_val, b.const_i32(p.PAD))
        ho_ok = b.land(hi_ok, b.cmp_lt(ho_val, c_Ho))
        out: List["Value"] = []
        for tk in range(TK):
            k_ld = b.add(
                b.add(k_group_base, k_wave_in_group),
                b.add(b.const_i32(16 * tk), c_ld_ch),
            )
            for pass_idx in range(DY_PASSES):
                wo_sp = b.add(wo_start, _dy_sp(pass_idx))
                ok = b.land(ho_ok, b.cmp_lt(wo_sp, c_Wo))
                off, _ = dy_desc.offset(b, n=n_i, h=ho_val, w=wo_sp, k=k_ld)
                safe = b.select(ok, b.mul(off, c_half_bytes), oob_sentinel)
                out.append(_buf_load_vN(b, io_dtype, a_rsrc, safe, c0, LD_VEC // 2))
        for tc in range(TC):
            c_ld = b.add(
                b.add(c_group_base, c_wave_in_group),
                b.add(b.const_i32(16 * tc), c_ld_ch),
            )
            for j, col in enumerate(_strip_cols):
                off, x_ok = x_strip_desc.offset(
                    b, n=n_i, h=hi_val, wo=wo_start, s_off=col, c=c_ld
                )
                ok = b.land(b.land(hi_ok, _strip_col_ok[j]), x_ok)
                safe = b.select(ok, b.mul(off, c_half_bytes), oob_sentinel)
                out.append(_buf_load_vN(b, io_dtype, b_rsrc, safe, c0, LD_VEC // 2))
        return out

    N_DY_LOADS = TK * DY_PASSES

    def _commit_row(vecs: Sequence["Value"], g: int) -> None:
        i = 0
        for tk in range(TK):
            for pass_idx in range(DY_PASSES):
                b.smem_store_vN(
                    dy_lds,
                    [c0, _lds_run(dy_parts_g[g][tk], _dy_sp(pass_idx))],
                    vecs[i],
                    n=LD_VEC,
                )
                i += 1
        for tc in range(TC):
            for col in _strip_cols:
                b.smem_store_vN(
                    s_strip_lds,
                    [c0, _lds_run(strip_parts_g[g][tc], col)],
                    vecs[i],
                    n=LD_VEC,
                )
                i += 1

    def _issue_dy_only(ho_val: "Value", wo_start: "Value") -> List["Value"]:
        """dY reads of one virtual row for the ring prologue."""
        ho_ok = b.land(b.cmp_ge(ho_val, c0), b.cmp_lt(ho_val, c_Ho))
        out: List["Value"] = []
        for tk in range(TK):
            k_ld = b.add(
                b.add(k_group_base, k_wave_in_group),
                b.add(b.const_i32(16 * tk), c_ld_ch),
            )
            for pass_idx in range(DY_PASSES):
                wo_sp = b.add(wo_start, _dy_sp(pass_idx))
                ok = b.land(ho_ok, b.cmp_lt(wo_sp, c_Wo))
                off, _ = dy_desc.offset(b, n=n_i, h=ho_val, w=wo_sp, k=k_ld)
                safe = b.select(ok, b.mul(off, c_half_bytes), oob_sentinel)
                out.append(_buf_load_vN(b, io_dtype, a_rsrc, safe, c0, LD_VEC // 2))
        return out

    def _read_dy(g: int = 0) -> List["Value"]:
        return [_tr_read(dy_lds, dy_parts_g[g][tk], 0) for tk in range(TK)]

    # ---- accumulator bookkeeping: acc[(r, s, tk, tc)] flattened ----
    acc_keys = [
        (r, s, tk, tc)
        for r in range(KH)
        for s in range(KW)
        for tk in range(TK)
        for tc in range(TC)
    ]
    n_acc = len(acc_keys)
    zero_acc = b.zero_vec_f32(C_FRAG)
    zero_frag = b.zero_vec(io_type, FRAG)

    c_KH = b.const_i32(KH)
    c_WO_BLOCK = b.const_i32(WO_BLOCK)
    # Rows the loop walks: H rounded up to whole KH-row steps.
    c_H_round = b.mul(b.div(b.add(c_H, b.const_i32(KH - 1)), c_KH), c_KH)
    c_n_wo_tiles = b.div(b.add(c_Wo, b.const_i32(WO_BLOCK - 1)), c_WO_BLOCK)
    # Row split: block y walks input rows [h_start, h_end) in whole KH steps.
    if spec.row_blocks > 1:
        c_steps = b.div(c_H_round, c_KH)
        c_rows_blk = b.mul(
            b.div(
                b.add(c_steps, b.const_i32(spec.row_blocks - 1)),
                b.const_i32(spec.row_blocks),
            ),
            c_KH,
        )
        h_start = b.mul(b.block_id_y(), c_rows_blk)
        h_next = b.add(h_start, c_rows_blk)
        h_end = b.select(b.cmp_lt(h_next, c_H_round), h_next, c_H_round)
    else:
        h_start, h_end = c0, c_H_round

    if TDM:
        n_waves = THREADS // WAVE
        dy_lds_addr = b.trunc(b.smem_addr_of(dy_lds), I32)
        strip_lds_addr = b.trunc(b.smem_addr_of(s_strip_lds), I32)
        k_tile_abs = b.add(k_group_base, k_tile_origin)
        c_tile_abs = b.add(c_group_base, c_tile_origin)
        c_BK = b.const_i32(spec.block_k)
        c_BC = b.const_i32(spec.block_c)
        k_left = b.sub(c_kpg, k_tile_origin)
        c_left = b.sub(c_cpg, c_tile_origin)
        # Channel extents clipped to the tile, so the pad columns zero-fill.
        tdm_k_ext = b.select(b.cmp_lt(k_left, c_BK), k_left, c_BK)
        tdm_c_ext = b.select(b.cmp_lt(c_left, c_BC), c_left, c_BC)
        c_DY_T = b.const_i32(G * DY_T)
        c_X_T = b.const_i32(G * X_T)
        c_TDM = b.const_i32(TDM)

        def _tdm_row(
            hi_val: "Value", wo_start: "Value", g: int, stage: "Value", w_shift: "Value"
        ) -> None:
            """TDM both operands of input row ``hi_val`` into slot g of a stage.

            Wave 2g moves the dY tile and wave 2g+1 the X strip (mod the wave
            count), so each wave issues at most one transfer per row. Rows past
            the image get a zero extent: the transfer only writes zeros.
            """
            hi_ok = b.cmp_lt(hi_val, c_H)
            ho_val = b.add(hi_val, b.const_i32(p.PAD))
            ho_ok = b.land(hi_ok, b.cmp_lt(ho_val, c_Ho))
            with b.scf_if(b.cmp_eq(wave_id, b.const_i32((2 * g) % n_waves))):
                off, _ = dy_desc.offset(
                    b, n=n_i, h=b.select(ho_ok, ho_val, c0), w=wo_start, k=k_tile_abs
                )
                slot = b.add(b.mul(stage, c_DY_T), b.const_i32(g * DY_T))
                b.tensor_load_to_lds(
                    *b.tdm_descriptor_2d(
                        b.global_ptr_add(A, b.mul(off, c_half_bytes)),
                        b.add(dy_lds_addr, b.mul(slot, c_half_bytes)),
                        elem_bytes=2,
                        tensor_dim0=tdm_k_ext,
                        tensor_dim1=b.select(ho_ok, b.sub(c_Wo, wo_start), c0),
                        row_stride=params["p_dY_stride_wo"],
                        tile_dim0=P_DY,
                        tile_dim1=WO_BLOCK,
                    )
                )
            with b.scf_if(b.cmp_eq(wave_id, b.const_i32((2 * g + 1) % n_waves))):
                w0 = b.add(b.sub(wo_start, b.const_i32(p.PAD)), w_shift)
                off = b.add(
                    b.add(
                        b.mul(n_i, params["p_X_stride_n"]),
                        b.mul(b.select(hi_ok, hi_val, c0), params["p_X_stride_hi"]),
                    ),
                    b.add(b.mul(w0, params["p_X_stride_wi"]), c_tile_abs),
                )
                slot = b.add(
                    b.add(b.mul(stage, c_X_T), b.const_i32(g * X_T)),
                    b.mul(w_shift, b.const_i32(P_X)),
                )
                # A wo tile starting past the image (PAD > KW) must get a zero
                # extent, not a negative one the TDM reads as huge unsigned.
                x_left = b.sub(params["p_Wi"], w0)
                x_ext = b.select(b.land(hi_ok, b.cmp_lt(c0, x_left)), x_left, c0)
                b.tensor_load_to_lds(
                    *b.tdm_descriptor_2d(
                        b.global_ptr_add(Bp, b.mul(off, c_half_bytes)),
                        b.add(strip_lds_addr, b.mul(slot, c_half_bytes)),
                        elem_bytes=2,
                        tensor_dim0=tdm_c_ext,
                        tensor_dim1=x_ext,
                        row_stride=params["p_X_stride_wi"],
                        tile_dim0=P_X,
                        tile_dim1=STRIP_COLS,
                    )
                )

        def _tdm_tr_read(
            smem: "Value", base: "Value", pitch: int, row_shift: int
        ) -> "Value":
            addr = b.add(
                base,
                b.add(
                    b.mul(b.add(tr_row, b.const_i32(row_shift)), b.const_i32(pitch)),
                    tr_col,
                ),
            )
            lo = b.ds_read_tr16_b128(smem, c0, addr, dtype=io_type)
            hi = b.ds_read_tr16_b128(
                smem, c0, b.add(addr, b.const_i32(8 * pitch)), dtype=io_type
            )
            return b.vec_concat(lo, hi)

        dy_ch = [
            b.mul(b.add(b.mul(wave_k_id, b.const_i32(TK)), b.const_i32(tk)), c16)
            for tk in range(TK)
        ]
        x_ch = [
            b.mul(b.add(b.mul(wave_c_id, b.const_i32(TC)), b.const_i32(tc)), c16)
            for tc in range(TC)
        ]

    # ---- outer loop: wo tiles ----
    wo_loop = b.scf_for_iter(
        c0,
        c_n_wo_tiles,
        b.const_i32(1),
        [(f"acc{i}", zero_acc) for i in range(n_acc)],
        iv_name="wo_t",
    )
    with wo_loop as (wo_t, wo_accs):
        wo_start = b.mul(wo_t, c_WO_BLOCK)

        # Ring prologue: dY rows of the KH-1 virtual input rows before row 0.
        ring = [[zero_frag] * TK for _ in range(KH)]
        for k in range(KH - 1, 0, -1):
            slot = (KH - k) % KH
            if spec.row_blocks > 1:
                ho_past = b.add(h_start, b.const_i32(p.PAD - k))
            else:
                ho_past = b.const_i32(p.PAD - k)
            vecs = _issue_dy_only(ho_past, wo_start)
            for tk in range(TK):
                for pass_idx in range(DY_PASSES):
                    b.smem_store_vN(
                        dy_lds,
                        [c0, _lds_run(dy_parts_g[0][tk], _dy_sp(pass_idx))],
                        vecs[tk * DY_PASSES + pass_idx],
                        n=LD_VEC,
                    )
            b.sync_lds_only()
            ring[slot] = _read_dy()
            b.sync_lds_only()

        if TDM:
            # TDM staging: stage (step % TDM) holds the G rows of a step; each
            # step publishes its stage behind one barrier, then refills the stage
            # the previous step read, TDM - 1 steps ahead.
            w_shift = b.select(b.cmp_eq(wo_t, c0), b.const_i32(p.PAD), c0)
            with b.scf_if(b.cmp_eq(wo_t, c0)):
                # Zero the PAD leading strip rows tile 0 leaves unwritten.
                zero_v = b.zero_vec(io_type, LD_VEC)
                row_chunks = p.PAD * spec.block_c // LD_VEC
                for j in range(0, row_chunks, THREADS):
                    chunk = b.add(tid, b.const_i32(j))
                    with b.scf_if(b.cmp_lt(chunk, b.const_i32(row_chunks))):
                        col = b.mul(chunk, b.const_i32(LD_VEC))
                        row = b.div(col, b.const_i32(spec.block_c))
                        flat = b.add(
                            b.mul(row, b.const_i32(P_X)),
                            b.mod(col, b.const_i32(spec.block_c)),
                        )
                        for slot in range(TDM * G):
                            b.smem_store_vN(
                                s_strip_lds,
                                [c0, b.add(flat, b.const_i32(slot * X_T))],
                                zero_v,
                                n=LD_VEC,
                            )
            for st in range(TDM - 1):
                for g in range(G):
                    _tdm_row(
                        b.add(h_start, b.const_i32(st * G + g)),
                        wo_start,
                        g,
                        b.const_i32(st),
                        w_shift,
                    )
            ring_flat0 = [ring[sl][tk] for sl in range(KH) for tk in range(TK)]
            row_iter = [(f"r_acc{i}", v) for i, v in enumerate(wo_accs)] + [
                (f"ring{i}", v) for i, v in enumerate(ring_flat0)
            ]
            row_loop = b.scf_for_iter(h_start, h_end, c_KH, row_iter, iv_name="hi0")
            with row_loop as (hi0, carried):
                accs = list(carried[:n_acc])
                ring_flat = list(carried[n_acc:])
                ring = [ring_flat[sl * TK : (sl + 1) * TK] for sl in range(KH)]
                step0 = b.div(b.sub(hi0, h_start), b.const_i32(G))
                for u0 in range(0, KH, G):
                    step = b.add(step0, b.const_i32(u0 // G))
                    stage = b.mod(step, c_TDM)
                    # Each issuing wave has one transfer per step in flight.
                    b.s_wait_tensorcnt(TDM - 2)
                    b.sync_lds_only()
                    nxt = b.add(hi0, b.const_i32(u0 + (TDM - 1) * G))
                    refill = b.mod(b.add(step, b.const_i32(TDM - 1)), c_TDM)
                    for g in range(G):
                        _tdm_row(
                            b.add(nxt, b.const_i32(g)), wo_start, g, refill, w_shift
                        )
                    dy_stage = b.mul(stage, c_DY_T)
                    x_stage = b.mul(stage, c_X_T)
                    dy_rows = []
                    x_rows = []
                    for g in range(G):
                        dy_slot = b.add(dy_stage, b.const_i32(g * DY_T))
                        x_slot = b.add(x_stage, b.const_i32(g * X_T))
                        dy_rows.append(
                            [
                                _tdm_tr_read(dy_lds, b.add(dy_slot, dy_ch[tk]), P_DY, 0)
                                for tk in range(TK)
                            ]
                        )
                        x_rows.append(
                            [
                                [
                                    _tdm_tr_read(
                                        s_strip_lds, b.add(x_slot, x_ch[tc]), P_X, s
                                    )
                                    for tc in range(TC)
                                ]
                                for s in range(KW)
                            ]
                        )
                    b.s_setprio(1)
                    for g in range(G):
                        u = u0 + g
                        for i, (r, s, tk, tc) in enumerate(acc_keys):
                            dy_frag = (
                                dy_rows[u - r - u0][tk]
                                if u - r >= u0
                                else ring[(u + KH - r) % KH][tk]
                            )
                            accs[i] = b.mma(wmma_op, dy_frag, x_rows[g][s][tc], accs[i])
                    for g in range(G):
                        ring[u0 + g] = dy_rows[g]
                    b.s_setprio(0)
                b.scf_yield(
                    *accs, *[ring[sl][tk] for sl in range(KH) for tk in range(TK)]
                )
            # The last steps prefetched rows past h_end; drain them before the
            # next wo tile's ring prologue writes LDS again.
            b.s_wait_tensorcnt(0)
            b.sync_lds_only()
        else:
            pending0 = []
            for g in range(G):
                if spec.row_blocks > 1:
                    hi_g = h_start if g == 0 else b.add(h_start, b.const_i32(g))
                else:
                    hi_g = c0 if g == 0 else b.const_i32(g)
                pending0 += _issue_row(hi_g, wo_start)
            n_row_loads = len(pending0) // G
            ring_flat0 = [ring[sl][tk] for sl in range(KH) for tk in range(TK)]
            row_iter = (
                [(f"r_acc{i}", v) for i, v in enumerate(wo_accs)]
                + [(f"ring{i}", v) for i, v in enumerate(ring_flat0)]
                + [(f"pend{i}", v) for i, v in enumerate(pending0)]
            )
            row_loop = b.scf_for_iter(h_start, h_end, c_KH, row_iter, iv_name="hi0")
            with row_loop as (hi0, carried):
                accs = list(carried[:n_acc])
                ring_flat = list(carried[n_acc : n_acc + KH * TK])
                pending = list(carried[n_acc + KH * TK :])
                ring = [ring_flat[sl * TK : (sl + 1) * TK] for sl in range(KH)]
                # Each step stages G rows behind one barrier pair: commit the G
                # rows issued last step into the G LDS slots, issue the next G,
                # synchronise, then read and multiply all G.
                for u0 in range(0, KH, G):
                    b.s_setprio(0)
                    for g in range(G):
                        _commit_row(pending[g * n_row_loads : (g + 1) * n_row_loads], g)
                    nxt = b.add(hi0, b.const_i32(u0 + G))
                    pending = []
                    for g in range(G):
                        pending += _issue_row(
                            nxt if g == 0 else b.add(nxt, b.const_i32(g)), wo_start
                        )
                    b.sync_lds_only()
                    dy_rows = []
                    x_rows = []
                    for g in range(G):
                        dy_rows.append(_read_dy(g))
                        x_rows.append(
                            [
                                [
                                    _tr_read(s_strip_lds, strip_parts_g[g][tc], s)
                                    for tc in range(TC)
                                ]
                                for s in range(KW)
                            ]
                        )
                    b.s_setprio(1)
                    for g in range(G):
                        u = u0 + g
                        for i, (r, s, tk, tc) in enumerate(acc_keys):
                            # Input row u - r: staged in this step, or held in the
                            # ring from an earlier one (slot (u - r) % KH, not yet
                            # overwritten -- the ring is updated after the MMAs).
                            dy_frag = (
                                dy_rows[u - r - u0][tk]
                                if u - r >= u0
                                else ring[(u + KH - r) % KH][tk]
                            )
                            accs[i] = b.mma(wmma_op, dy_frag, x_rows[g][s][tc], accs[i])
                    for g in range(G):
                        ring[u0 + g] = dy_rows[g]  # slot u == hi % KH
                    b.s_setprio(0)
                    # Drain this step's LDS reads before the next step's commits
                    # overwrite the slots: a bare s_barrier lets a wave pass with
                    # transpose reads still in flight (measured wrong results).
                    b.sync_lds_only()
                b.scf_yield(
                    *accs,
                    *[ring[sl][tk] for sl in range(KH) for tk in range(TK)],
                    *pending,
                )
        b.scf_yield(*list(row_loop.results)[:n_acc])
    final_accs = list(wo_loop.results)

    # ---- epilogue: cascade buffer atomics into the fp32 dW (or its replica) ----
    ws_shift = None
    if spec.ws_replicas > 1:
        # Replica slab (group * R + rep) sits (group * (R - 1) + rep) slabs past
        # the group's own dW slab, which dw_off already addresses.
        R = spec.ws_replicas
        slab = b.mul(c_kpg, b.mul(b.const_i32(KH * KW), c_cpg))
        rep = b.mod(
            b.add(b.mul(n_i, b.const_i32(spec.row_blocks)), b.block_id_y()),
            b.const_i32(R),
        )
        ws_shift = b.mul(b.add(b.mul(group, b.const_i32(R - 1)), rep), slab)
    if spec.lds_epilogue:
        _wgrad_image_lds_epilogue(
            b,
            spec,
            final_accs,
            acc_keys,
            wave_k_id=wave_k_id,
            wave_c_id=wave_c_id,
            c4=c4,
            q_in_lane=q_in_lane,
            tid=tid,
            k_tile_origin=k_tile_origin,
            c_tile_origin=c_tile_origin,
            k_group_base=k_group_base,
            c_kpg=c_kpg,
            c_cpg=c_cpg,
            ws_shift=ws_shift,
            d_rsrc=d_rsrc,
        )
        return b.kernel
    k_in_group_base = b.add(k_wave_in_group, b.mul(c4, b.const_i32(C_FRAG)))
    c_in_group_base = b.add(c_wave_in_group, q_in_lane)
    for i, (r, s, tk, tc) in enumerate(acc_keys):
        c_in_group = b.add(c_in_group_base, b.const_i32(16 * tc))
        c_ok = b.cmp_lt(c_in_group, c_cpg)
        for slot in range(C_FRAG):
            k_in_group = b.add(k_in_group_base, b.const_i32(16 * tk + slot))
            ok = b.land(b.cmp_lt(k_in_group, c_kpg), c_ok)
            dw_off, _ = dw_desc.offset(
                b,
                k=b.add(k_group_base, k_in_group),
                r=b.const_i32(r),
                s=b.const_i32(s),
                c=c_in_group,
            )
            if ws_shift is not None:
                dw_off = b.add(dw_off, ws_shift)
            val = b.vec_extract(final_accs[i], slot)
            with b.scf_if(ok):
                b.buffer_atomic_fadd_f32(
                    d_rsrc,
                    b.mul(dw_off, b.const_i32(4)),
                    c0,
                    val,
                    cachepolicy=CPOL_ATOMIC_CASCADE_DEV,
                )
    return b.kernel


def _build_direct_conv_wgrad_small_c(spec: DirectConvWgradSpec, arch: str) -> KernelDef:
    """Small-channel direct wgrad (wave32 WMMA, gfx1250); see ``small_c``.

    dW is a GEMM with M = kpg and N = KH * KW * cpg (the flattened KRSC row,
    each filter row's (s, c) run padded to the ``vec_x`` unit), reduced over the
    N * Ho * Wo output pixels:

    * Grid ``(n_k_tiles * n_n_tiles, row_blocks, 1)``: block x owns one
      ``block_k x block_c`` dW tile, block y one contiguous range of
      ``32 * sub_steps``-pixel steps.
    * Per step and per 32 pixels, every thread owns the pixel ``lane`` and
      stages 8-wide groups of it: dY channels as one 16 B load each, X im2col
      columns gathered from NHWC X (16-bit loads, or ``vec_x``-wide vectors of
      a filter row's contiguous (s, c) run). Both land as ``[32][16]`` LDS parts
      that ``ds_load_tr16_b128`` reads back as the WMMA operands.
    * The next step's loads are issued before this step's MMAs and ride the
      pixel loop as iteration arguments.
    * With ``vec_x``, the steps whose vector runs could cross the start of X
      (image 0, rows reaching hi == 0 at a left pad) or its end (the last
      image's rows reaching hi == H - 1) run a gathering copy of the loop.

    Epilogue: fp32 atomics into replica ``block_y % ws_replicas`` of the
    ``[R][kpg][KH * KW * cpg]`` scratch that ``conv_wgrad_workspace_reduce``
    folds into dW. The caller zeroes the scratch.
    """
    p = spec.problem
    # With small_k the GEMM runs on the swapped problem: C and K trade places
    # and the im2col operand (dY) takes padding KH - 1 - PAD (see small_k).
    SK = spec.small_k
    KH, KW, C, K = p.KH, p.KW, spec.sc_cpg, spec.sc_kpg
    U, PAD = p.stride, spec.sc_pad
    RSC = KH * KW * C
    RUN = KW * C
    RUNP = spec.small_c_run
    NG = spec.small_c_n
    io_dtype = p.dtype
    io_type = _io_type(io_dtype)
    from rocke.core.arch import ArchTarget

    _ab = "bf16" if p.dtype == "bf16" else "f16"
    wmma_op = ArchTarget.from_gfx(arch).mma.op_for_shape(
        family="wmma", a_dtype=_ab, b_dtype=_ab, c_dtype="fp32", m=16, n=16, k=32
    )

    WAVE = spec.wave_size  # 32
    WK, WN = spec.waves_k, spec.waves_c
    TK, TN = spec.wave_tiles_k, spec.wave_tiles_c
    NW = WK * WN
    THREADS = spec.threads_per_block
    BK, BN = spec.block_k, spec.block_c
    PIX = spec.mfma_k  # 32: the WMMA K is a run of pixels
    M = spec.sub_steps
    PIX_STEP = PIX * M
    PART = PIX * 16  # one [32 pixels][16 channels] LDS part
    C_FRAG = 8
    VX = spec.vec_x
    N_N_TILES = (NG + BN - 1) // BN
    DY_SUB = WK * TK * PART
    X_SUB = WN * TN * PART
    DY_GROUPS = BK // 8
    X_GROUPS = BN // 8
    DY_PASSES = (DY_GROUPS + NW - 1) // NW
    X_PASSES = (X_GROUPS + NW - 1) // NW

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, direction="wgrad", io_type=io_type)
    A, Bp, D = params["A"], params["B"], params["D"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c2 = b.const_i32(2)
    c8 = b.const_i32(8)
    c16 = b.const_i32(16)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    c_U = b.const_i32(U)
    c_PAD = b.const_i32(PAD)
    c_K = b.const_i32(K)
    c_C = b.const_i32(C)
    c_RUN = b.const_i32(RUN)
    c_RUNP = b.const_i32(RUNP)
    c_NG = b.const_i32(NG)
    c_PART = b.const_i32(PART)
    c_PIX_STEP = b.const_i32(PIX_STEP)
    c_N = params["p_N"]
    if SK:
        # Swapped: the GEMM's im2col image is dY, its pixel range X's.
        c_H, c_W = params["p_Ho"], params["p_Wo"]
        c_Ho, c_Wo = params["p_Hi"], params["p_Wi"]
        s_H, s_W = params["p_dY_stride_ho"], params["p_dY_stride_wo"]
        s_N = params["p_dY_stride_n"]
        v_N, v_H, v_W = (
            params["p_X_stride_n"],
            params["p_X_stride_hi"],
            params["p_X_stride_wi"],
        )
    else:
        c_H, c_W = params["p_Hi"], params["p_Wi"]
        c_Ho, c_Wo = params["p_Ho"], params["p_Wo"]
        s_H, s_W = params["p_X_stride_hi"], params["p_X_stride_wi"]
        s_N = params["p_X_stride_n"]
        v_N, v_H, v_W = (
            params["p_dY_stride_n"],
            params["p_dY_stride_ho"],
            params["p_dY_stride_wo"],
        )

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_id = b.div(tid, c_wave)
    if spec.uniform_wave:
        wave_id = b.readfirstlane(wave_id)
    lane = b.mod(tid, c_wave)
    c4 = b.div(lane, c16)  # 0..1: accumulator row group
    q_in_lane = b.mod(lane, c16)
    c_WK = b.const_i32(WK)
    wave_k_id = b.mod(wave_id, c_WK)
    wave_n_id = b.div(wave_id, c_WK)

    # ---- grid decode: bx = k_tile * n_n_tiles + n_tile, by = pixel block.
    bx = b.block_id_x()
    by = b.block_id_y()
    c_n_n_tiles = b.const_i32(N_N_TILES)
    n_tile = b.mod(bx, c_n_n_tiles)
    k_tile = b.div(bx, c_n_n_tiles)
    c_BK = b.const_i32(BK)
    k_origin = b.mul(k_tile, c_BK)
    c_BN = b.const_i32(BN)
    n_origin = b.mul(n_tile, c_BN)

    a_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    b_rsrc = b.buffer_rsrc(Bp, params["B_bytes"])
    d_rsrc = b.buffer_rsrc(D, params["D_bytes"])
    if SK:
        a_rsrc, b_rsrc = b_rsrc, a_rsrc

    # ---- this block's steps: whole PIX_STEP runs of the flattened pixels.
    n_img_pix = b.mul(c_N, c_Ho)
    n_pix = b.mul(n_img_pix, c_Wo)
    c_step_round = b.const_i32(PIX_STEP - 1)
    n_pix_round = b.add(n_pix, c_step_round)
    total_steps = b.div(n_pix_round, c_PIX_STEP)
    c_pb_round = b.const_i32(spec.row_blocks - 1)
    steps_round = b.add(total_steps, c_pb_round)
    c_pb = b.const_i32(spec.row_blocks)
    steps_per_blk = b.div(steps_round, c_pb)
    s_begin = b.mul(by, steps_per_blk)
    s_next = b.add(s_begin, steps_per_blk)
    s_next_lt = b.cmp_lt(s_next, total_steps)
    s_end = b.select(s_next_lt, s_next, total_steps)

    dy_lds = b.smem_alloc(io_type, [1, M * DY_SUB], name_hint="dy_lds")
    x_lds = b.smem_alloc(io_type, [1, M * X_SUB], name_hint="x_lds")

    # ---- load groups: pass j covers group wave_id + j * NW; the pixel is lane.
    def _groups(n_passes: int, n_groups: int):
        grp, grp_ok = [], []
        for j in range(n_passes):
            if j == 0:
                g = wave_id
            else:
                c_j = b.const_i32(j * NW)
                g = b.add(wave_id, c_j)
            grp.append(g)
            if (j + 1) * NW > n_groups:
                c_ng = b.const_i32(n_groups)
                grp_ok.append(b.cmp_lt(g, c_ng))
            else:
                grp_ok.append(None)
        return grp, grp_ok

    dy_grp, dy_grp_ok = _groups(DY_PASSES, DY_GROUPS)
    x_grp, x_grp_ok = _groups(X_PASSES, X_GROUPS)

    def _lds_run(g: "Value") -> "Value":
        """LDS element of group g, pixel lane: part g // 2, column (g % 2) * 8."""
        half = b.div(g, c2)
        part = b.mul(half, c_PART)
        row = b.mul(lane, c16)
        base = b.add(part, row)
        col_half = b.mod(g, c2)
        col = b.mul(col_half, c8)
        return b.add(base, col)

    dy_runs = [_lds_run(g) for g in dy_grp]
    x_runs = [_lds_run(g) for g in x_grp]
    dy_k = []
    dy_k_ok = []
    for g in dy_grp:
        g8 = b.mul(g, c8)
        k = b.add(k_origin, g8)
        dy_k.append(k)
        dy_k_ok.append(b.cmp_lt(k, c_K))

    # ---- X columns. Vector runs: (r, offset, [s_e], [ok_e]) per vec_x-wide
    # sub-run of each pass's group. Gathered: (r, s, offset, ok) per column.
    x_vec = []
    if VX:
        for g in x_grp:
            g8 = b.mul(g, c8)
            subs = []
            for q in range(8 // VX):
                if q == 0:
                    g8q = g8
                else:
                    c_q = b.const_i32(q * VX)
                    g8q = b.add(g8, c_q)
                n0 = b.add(n_origin, g8q)
                r = b.div(n0, c_RUNP)
                j0 = b.mod(n0, c_RUNP)
                n0_ok = b.cmp_lt(n0, c_NG)
                s_e, ok_e = [], []
                for e in range(VX):
                    if e == 0:
                        je = j0
                    else:
                        c_e = b.const_i32(e)
                        je = b.add(j0, c_e)
                    s_e.append(b.div(je, c_C))
                    j_ok = b.cmp_lt(je, c_RUN)
                    ok_e.append(b.land(j_ok, n0_ok))
                r_off = b.mul(r, s_H)
                subs.append((r, b.add(r_off, j0), s_e, ok_e))
            x_vec.append(subs)
    x_cols = []
    for g in x_grp:
        g8 = b.mul(g, c8)
        cols = []
        for e in range(8):
            c_e = b.const_i32(e)
            ge = b.add(g8, c_e)
            n = b.add(n_origin, ge)
            r = b.div(n, c_RUNP)
            jn = b.mod(n, c_RUNP)
            cc = b.mod(jn, c_C)
            s = b.div(jn, c_C)
            r_off = b.mul(r, s_H)
            s_off = b.mul(s, s_W)
            rs_off = b.add(r_off, s_off)
            off = b.add(rs_off, cc)
            n_ok = b.cmp_lt(n, c_NG)
            if RUNP != RUN:
                j_ok = b.cmp_lt(jn, c_RUN)
                n_ok = b.land(n_ok, j_ok)
            cols.append((r, s, off, n_ok))
        x_cols.append(cols)

    zero_elem = b.vec_extract(b.zero_vec(io_type, 1), 0)

    def _in_range(v: "Value", hi: "Value") -> "Value":
        ge = b.cmp_ge(v, c0)
        lt = b.cmp_lt(v, hi)
        return b.land(ge, lt)

    def _issue_px(gp: "Value", vec: bool) -> List["Value"]:
        """Loads of one 32-pixel chunk for this thread's pixel ``gp``."""
        p_ok = b.cmp_lt(gp, n_pix)
        wo = b.mod(gp, c_Wo)
        t = b.div(gp, c_Wo)
        ho = b.mod(t, c_Ho)
        n_i = b.div(t, c_Ho)
        out: List["Value"] = []
        dy_n = b.mul(n_i, v_N)
        dy_h = b.mul(ho, v_H)
        dy_nh = b.add(dy_n, dy_h)
        dy_w = b.mul(wo, v_W)
        dy_base = b.add(dy_nh, dy_w)
        for j in range(DY_PASSES):
            ok = b.land(p_ok, dy_k_ok[j])
            if dy_grp_ok[j] is not None:
                ok = b.land(ok, dy_grp_ok[j])
            elem = b.add(dy_base, dy_k[j])
            byte = b.mul(elem, c2)
            off = b.select(ok, byte, oob_sentinel)
            out.append(_buf_load_vN(b, io_dtype, a_rsrc, off, c0, 4))
        ho_u = b.mul(ho, c_U)
        hb = b.sub(ho_u, c_PAD)
        wo_u = b.mul(wo, c_U)
        wb = b.sub(wo_u, c_PAD)
        x_n = b.mul(n_i, s_N)
        x_h = b.mul(hb, s_H)
        x_nh = b.add(x_n, x_h)
        x_w = b.mul(wb, s_W)
        x_base = b.add(x_nh, x_w)
        for j in range(X_PASSES):
            elems = []
            if vec:
                for r, r_off, s_e, ok_e in x_vec[j]:
                    hi = b.add(hb, r)
                    row_ok = _in_range(hi, c_H)
                    row_ok = b.land(row_ok, p_ok)
                    if x_grp_ok[j] is not None:
                        row_ok = b.land(row_ok, x_grp_ok[j])
                    elem = b.add(x_base, r_off)
                    byte = b.mul(elem, c2)
                    off = b.select(row_ok, byte, oob_sentinel)
                    xv = _buf_load_vN(b, io_dtype, b_rsrc, off, c0, VX // 2)
                    for e in range(VX):
                        wi = b.add(wb, s_e[e])
                        ok = _in_range(wi, c_W)
                        ok = b.land(ok, ok_e[e])
                        el = b.vec_extract(xv, e)
                        elems.append(b.select(ok, el, zero_elem))
            else:
                for r, s, col_off, n_ok in x_cols[j]:
                    hi = b.add(hb, r)
                    wi = b.add(wb, s)
                    h_ok = _in_range(hi, c_H)
                    w_ok = _in_range(wi, c_W)
                    ok = b.land(h_ok, w_ok)
                    ok = b.land(ok, n_ok)
                    ok = b.land(ok, p_ok)
                    if x_grp_ok[j] is not None:
                        ok = b.land(ok, x_grp_ok[j])
                    elem = b.add(x_base, col_off)
                    byte = b.mul(elem, c2)
                    off = b.select(ok, byte, oob_sentinel)
                    if io_dtype == "bf16":
                        elems.append(b.buffer_load_bf16(b_rsrc, off, c0))
                    else:
                        elems.append(b.buffer_load_f16(b_rsrc, off, c0))
            out.append(b.vec_pack(elems, io_type))
        return out

    def _issue(step: "Value", vec: bool) -> List["Value"]:
        """Loads of one step: sub_steps 32-pixel chunks."""
        first = b.mul(step, c_PIX_STEP)
        base = b.add(first, lane)
        out: List["Value"] = []
        for q in range(M):
            if q == 0:
                gp = base
            else:
                c_q = b.const_i32(q * PIX)
                gp = b.add(base, c_q)
            out += _issue_px(gp, vec)
        return out

    def _store(smem, run: "Value", sub_off: int, val: "Value", ok) -> None:
        if sub_off:
            c_off = b.const_i32(sub_off)
            idx = b.add(run, c_off)
        else:
            idx = run
        if ok is None:
            b.smem_store_vN(smem, [c0, idx], val, n=8)
        else:
            with b.scf_if(ok):
                b.smem_store_vN(smem, [c0, idx], val, n=8)

    def _commit(vecs: Sequence["Value"]) -> None:
        i = 0
        for q in range(M):
            for j in range(DY_PASSES):
                _store(dy_lds, dy_runs[j], q * DY_SUB, vecs[i], dy_grp_ok[j])
                i += 1
            for j in range(X_PASSES):
                _store(x_lds, x_runs[j], q * X_SUB, vecs[i], x_grp_ok[j])
                i += 1

    # wave32 transpose-read address: the shared lane map, flattened over the
    # 16-wide LDS rows.
    tr_col, tr_row = ConvKOuterFragmentReader.wave32_lane_offsets(b, lane, n=16)
    tr_rowf = b.mul(tr_row, c16)
    tr_flat = b.add(tr_rowf, tr_col)
    c_tr_hi = b.const_i32(8 * 16)

    def _tr_read(smem, part: "Value", sub_off: int) -> "Value":
        part_off = b.mul(part, c_PART)
        if sub_off:
            c_off = b.const_i32(sub_off)
            flat = b.add(tr_flat, c_off)
        else:
            flat = tr_flat
        base = b.add(part_off, flat)
        lo = b.ds_read_tr16_b128(smem, c0, base, dtype=io_type)
        base_hi = b.add(base, c_tr_hi)
        hi = b.ds_read_tr16_b128(smem, c0, base_hi, dtype=io_type)
        return b.vec_concat(lo, hi)

    c_TK = b.const_i32(TK)
    wk_parts = b.mul(wave_k_id, c_TK)
    dy_parts = []
    for t in range(TK):
        c_t = b.const_i32(t)
        dy_parts.append(b.add(wk_parts, c_t))
    c_TN = b.const_i32(TN)
    wn_parts = b.mul(wave_n_id, c_TN)
    x_parts = []
    for t in range(TN):
        c_t = b.const_i32(t)
        x_parts.append(b.add(wn_parts, c_t))

    n_acc = TK * TN
    zero_acc = b.zero_vec_f32(C_FRAG)

    def _pixel_loop(lo: "Value", hi: "Value", accs0, vec: bool, tag: str):
        pending0 = _issue(lo, vec)
        it = [(f"sc_acc{tag}{i}", v) for i, v in enumerate(accs0)] + [
            (f"sc_pend{tag}{i}", v) for i, v in enumerate(pending0)
        ]
        loop = b.scf_for_iter(lo, hi, c1, it, iv_name=f"sc_step{tag}")
        with loop as (step, carried):
            accs = list(carried[:n_acc])
            pending = list(carried[n_acc:])
            _commit(pending)
            nxt_step = b.add(step, c1)
            nxt = _issue(nxt_step, vec)
            b.sync_lds_only()
            for q in range(M):
                dy_frags = [_tr_read(dy_lds, pt, q * DY_SUB) for pt in dy_parts]
                x_frags = [_tr_read(x_lds, pt, q * X_SUB) for pt in x_parts]
                b.s_setprio(1)
                for tk in range(TK):
                    for tn in range(TN):
                        i = tk * TN + tn
                        accs[i] = b.mma(wmma_op, dy_frags[tk], x_frags[tn], accs[i])
                b.s_setprio(0)
            # Drain this step's LDS reads before the next step's commits.
            b.sync_lds_only()
            b.scf_yield(*accs, *nxt)
        return list(loop.results)[:n_acc]

    accs = [zero_acc] * n_acc
    if not VX:
        accs = _pixel_loop(s_begin, s_end, accs, False, "")
    else:
        # Gathering steps: image 0's rows that reach hi == 0 (a vector run
        # left of the image would start before X), and the last image's rows
        # that reach hi == H - 1 (a run past the right edge would end after X).
        def _clamp(v: "Value") -> "Value":
            below = b.cmp_lt(v, s_begin)
            above = b.cmp_lt(s_end, v)
            capped = b.select(above, s_end, v)
            return b.select(below, s_begin, capped)

        lo_rows = PAD // U + 1 if PAD else 0
        c_lo_rows = b.const_i32(lo_rows)
        lo_pix = b.mul(c_lo_rows, c_Wo)
        lo_pix_round = b.add(lo_pix, c_step_round)
        s_lo = b.div(lo_pix_round, c_PIX_STEP)
        h_pad = b.add(c_H, c_PAD)
        c_KH = b.const_i32(KH)
        h_reach = b.sub(h_pad, c_KH)
        hi_ho = b.div(h_reach, c_U)
        n_last = b.sub(c_N, c1)
        last_rows = b.mul(n_last, c_Ho)
        hi_rows = b.add(last_rows, hi_ho)
        hi_pix = b.mul(hi_rows, c_Wo)
        s_hi = b.div(hi_pix, c_PIX_STEP)
        mid_begin = _clamp(s_lo)
        mid_end = _clamp(s_hi)
        mid_empty = b.cmp_lt(mid_end, mid_begin)
        mid_end = b.select(mid_empty, mid_begin, mid_end)
        accs = _pixel_loop(s_begin, mid_begin, accs, False, "a")
        accs = _pixel_loop(mid_begin, mid_end, accs, True, "b")
        accs = _pixel_loop(mid_end, s_end, accs, False, "c")

    # ---- epilogue: cascade atomics into replica slab (by % R) of [R][K][RSC].
    c_R = b.const_i32(spec.ws_replicas)
    rep = b.mod(by, c_R)
    c_slab = b.const_i32(K * RSC)
    ws_shift = b.mul(rep, c_slab)
    c_wk_tile = b.const_i32(16 * TK)
    k_wave = b.mul(wave_k_id, c_wk_tile)
    k_wave_origin = b.add(k_origin, k_wave)
    k_row = b.mul(c4, c8)
    k_base = b.add(k_wave_origin, k_row)
    c_wn_tile = b.const_i32(16 * TN)
    n_wave = b.mul(wave_n_id, c_wn_tile)
    n_wave_origin = b.add(n_origin, n_wave)
    n_base = b.add(n_wave_origin, q_in_lane)
    c_RSC = b.const_i32(RSC)
    c4_bytes = b.const_i32(4)
    for tk in range(TK):
        for tn in range(TN):
            if tn == 0:
                n = n_base
            else:
                c_tn = b.const_i32(16 * tn)
                n = b.add(n_base, c_tn)
            n_ok = b.cmp_lt(n, c_NG)
            if RUNP != RUN:
                # Padded column -> dW column: row n // RUNP, run offset n % RUNP.
                jj = b.mod(n, c_RUNP)
                j_ok = b.cmp_lt(jj, c_RUN)
                n_ok = b.land(n_ok, j_ok)
                rr = b.div(n, c_RUNP)
                rr_off = b.mul(rr, c_RUN)
                n = b.add(rr_off, jj)
            if SK:
                # GEMM column (r', s', k) -> dW[k][KH-1-r'][KW-1-s'][c]: the
                # k_off below then steps by one channel (c) instead of RSC.
                rr = b.div(n, c_RUN)
                jj = b.mod(n, c_RUN)
                ss = b.div(jj, c_C)
                kk = b.mod(jj, c_C)
                c_tap_last = b.const_i32(KH * KW - 1)
                rr_kw = b.mul(rr, b.const_i32(KW))
                tap = b.add(rr_kw, ss)
                tap = b.sub(c_tap_last, tap)
                tap_off = b.mul(tap, c_K)
                kk_off = b.mul(kk, b.const_i32(KH * KW * K))
                n = b.add(kk_off, tap_off)
            acc = accs[tk * TN + tn]
            for slot in range(C_FRAG):
                c_slot = b.const_i32(16 * tk + slot)
                k = b.add(k_base, c_slot)
                k_ok = b.cmp_lt(k, c_K)
                ok = b.land(n_ok, k_ok)
                k_off = k if SK else b.mul(k, c_RSC)
                dw_off = b.add(k_off, n)
                dw_off = b.add(dw_off, ws_shift)
                byte = b.mul(dw_off, c4_bytes)
                val = b.vec_extract(acc, slot)
                with b.scf_if(ok):
                    b.buffer_atomic_fadd_f32(
                        d_rsrc, byte, c0, val, cachepolicy=CPOL_ATOMIC_CASCADE_DEV
                    )
    return b.kernel


def build_direct_conv_wgrad(
    spec: DirectConvWgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for the direct grouped convolution wgrad kernel.

    Computes dW[k, r, s, c] = sum_{n,ho,wo} dY[n,ho,wo,k] * X[n,hi,wi,c]
    where hi = ho*stride + r - PAD and wi = wo*stride + s - PAD.

    All KH*KW filter taps are handled in ONE block. The row loop walks INPUT
    rows: each dY row is loaded once into a KH-slot register ring and reused KH
    times, and one S-row strip per input row serves all KW s-taps at a
    one-column shift.

    LDS (2 tiles, spatial-major so the NHWC load lands contiguously):
      dy_lds[sp = WO_BLOCK][k_ch = 16]       — partitioned per (wave_k, wave_q)
      s_strip_lds[col = STRIP_COLS][c_ch = 16] — partitioned per (wave_c, wave_q)
    Both are read back through ``ds_read_tr16_b64``, which delivers the
    transposed per-lane MFMA fragment directly.

    Grid:
      bx = (group * n_k_tiles + k_tile) * n_c_tiles + c_tile
      by = hi_block          (input-row block; spec.n_ho_blocks() of them)
      bz = n * n_q_blocks + q_block

    AOT: the image extents and the activation strides are kernargs (see
    ``conv_direct_arg_names(direction="wgrad")``), so one binary serves any
    ``N``/``H``/``W``/``groups``. The wo-tile count -- and from it the
    ``n_q_blocks`` the ``bz`` decode divides by -- is derived in-kernel from
    ``p_Wo``. The filter extents, ``PAD``, ``stride`` and the per-group channel
    counts stay build-time: they shape the tap ring, the strip width and the
    k/c tiling. With ``spec.runtime_channels`` the per-group channel counts
    are derived from ``p_total_c`` / ``p_total_k`` / ``p_groups`` instead
    (only the k/c tile counts, the dW strides, the group base and the
    epilogue masks read them), so the binary serves any ``cpg`` / ``kpg``.

    The caller must zero-initialise dW before launch.
    """
    spec.validate()
    ok, why = is_valid_wgrad_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectConvWgradSpec for {arch}: {why}")
    if spec.image_per_block:
        return _build_direct_conv_wgrad_image(spec, arch)
    if spec.small_c:
        return _build_direct_conv_wgrad_small_c(spec, arch)

    p = spec.problem
    KH, KW = p.KH, p.KW
    _wmma_op = None
    if spec.wave_size == 32:
        from rocke.core.arch import ArchTarget

        _ab = "bf16" if p.dtype == "bf16" else "f16"
        _wmma_op = ArchTarget.from_gfx(arch).mma.op_for_shape(
            family="wmma", a_dtype=_ab, b_dtype=_ab, c_dtype="fp32", m=16, n=16, k=32
        )

    # dY and X are p.dtype (fp16 / bf16, or fp32 storage for fp32 / tf32 --
    # see the fp32 gather note below); dW is always fp32, because the
    # split-K reduction lands through fp32 global atomics and a 16-bit
    # accumulator would lose the small per-block contributions outright.
    io_dtype = p.dtype
    io_type = _io_type(io_dtype)

    WAVE_K = spec.wave_tile_k  # 16
    WAVE_C = spec.wave_tile_c  # 16
    WAVES_K = spec.waves_k
    WAVES_C = spec.waves_c
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    HPB = spec.ho_per_block  # output rows per block

    # MFMA variants controlled by spec.mfma_k (atom dtype follows p.dtype):
    #   mfma_k=16: mfma_f32_16x16x16_*, WO_BLOCK=16, vec4 loads (4 elems/thread)
    #   mfma_k=32: mfma_f32_16x16x32_*, WO_BLOCK=32, vec8 loads (8 elems/thread)
    #     → 2× spatial positions per MFMA atom → 2× fewer loop iterations
    #     → vec8 DRAM loads → 2× better cache-line utilisation
    # ---- Algorithm: delta register ring + S-row strip ----
    #
    # direct_wgrad main_loop:
    #   - Iterate over output rows ho (= input rows hi for stride=1)
    #   - Keep KH delta (dY) rows in REGISTER RING: each loaded once, reused KH×
    #   - Load one S-row strip per (hi, r) → covers KW=3 s-taps with one load
    #   - Zero inner wo_chunk loop: block owns one wo_tile, MFMA K=32 covers all
    #
    # Memory ops per ho_in_blk iteration (vs old approach):
    #   delta loads: 1 async DRAM→LDS → 1 ds_read_tr16_b64 (+ reuse KH× in ring)
    #   S-strip loads: KH=3 × 1 async load (covers KW=3 taps)
    #   MFMAs: KH×KW = 9 (same)
    # vs old: 1 dY + 9 X = 10 per (ho, wo_chunk) × n_wo_chunks = 50 loads per ho
    # new:    1 dY + 3 S-strips = 4 per ho (1× wo tile per block, no wo loop!)
    # → ~12× fewer loads per block

    # ---- INPUT-row iteration + delta register ring ----
    #
    # Outer loop: INPUT rows hi = 0..H-1 (not output rows ho).
    # For each hi:
    #   dY: load one row dY(ho=hi+PAD) into ring[hi%KH] via async DRAM→LDS → ds_read_tr16_b64
    #       Each dY row is reused KH=3 times across consecutive hi iterations → 3× saving.
    #   S-strip: one strip X[n, hi, wo_tile_start..+STRIP_COLS-1, c] in LDS,
    #            covers all KW s-offsets (s=0,1,2) at this input row. ONE load per hi.
    #   MFMAs: for (r,s): acc[r][s] += ring[(hi+KH-r)%KH] × S_strip[s]
    #
    # Loads per hi: 1 dY async + 2 S-strip async passes = ~3 total (vs old 4-10 per ho).
    # KH=3 dY reuse → effective 1 load per 3 hi for dY component.

    WAVES_Q = spec.waves_q
    WO_BLOCK = spec.mfma_k  # 32 for mk=32, 16 for mk=16
    VEC_CH = spec.mfma_k // 4  # 8 for mk=32, 4 for mk=16
    STRIP_COLS = WO_BLOCK + KW - 1  # 34 for mk=32; 18 for mk=16
    # wave64 uses VEC_CH three ways: load width, MMA operand length and the
    # per-lane run of a transpose read, and 64 lanes x VEC_CH cover exactly
    # WO_BLOCK x 16 per load pass. wave32 (WMMA 16x16x32) splits them: a lane
    # loads 8 channels (16 B), so a pass covers 16 spatial rows and a dY tile
    # takes two; the operand is 16 elements, two ds_load_tr16_b128.
    W32 = WAVE == 32
    LD_VEC = 8 if W32 else VEC_CH
    FRAG = 16 if W32 else VEC_CH
    ROWS_PER_PASS = WAVE * LD_VEC // WAVE_K  # == WO_BLOCK on wave64
    DY_PASSES = WO_BLOCK // ROWS_PER_PASS

    # ---- LDS staging: spatial-major tiles + transpose reads ----
    #
    # Both LDS tiles are stored EXACTLY as NHWC delivers them — channel is the
    # fast axis, spatial the slow one:
    #
    #   dy_lds[sp = WO_BLOCK rows][k_ch = 16 cols]
    #   s_strip_lds[col = STRIP_COLS rows][c_ch = 16 cols]
    #
    # so the VEC_CH channels a lane pulls out of DRAM land in ONE contiguous
    # LDS run and go back with a single ds_write_b{64,128}. The transposed
    # per-lane operand the MFMA wants is recovered on the read side by
    # ``ds_read_b64_tr_b16``, which is free: it is the same LDS traffic the
    # untransposed read would do.
    #
    # The alternative — storing channel-major so a plain ds_read serves the
    # MFMA — costs VEC_CH scalar ds_write_b16 per lane per tile, and that
    # scatter is what makes this kernel LDS-instruction bound: at 16x16 wave
    # tiles the write side alone is 24 LDS instructions per row against 9
    # MFMAs, and LDS is one unit per CU while MFMA is one per SIMD.
    #
    # Transpose-read lane formulas for a [K][N=16] tile (CK's
    # TransposeLDSLayout; see rocke.helpers.layouts.TransposeLdsReader):
    #   row(lane, read) = (lane / 16) * K_L + read * 4 + (lane / 4) % 4
    #   col(lane)       = (lane % 4) * 4        with K_L = K / 4
    # After N_READS of these, lane ``l`` holds tile[(l / 16) * VEC_CH + 0 ..
    # VEC_CH - 1][l % 16] — the mfma_f32_16x16x{16,32}_f16 operand fragment.
    TR_N = WAVE_K  # LDS row width, = WAVE_C = 16 (both validated)
    TR_K_L = WO_BLOCK // 4  # tile rows one lane's k-chunk spans
    # ds_read_b64_tr_b16 (4/lane) or ds_load_tr16_b128 (8/lane) per fragment.
    N_TR_READS = FRAG // 8 if W32 else VEC_CH // 4

    # ---- fp32 / tf32 storage: padded rows + ds_read_b32 gathers ----
    #
    # There is no 32-bit transpose read, so with fp32 storage the tiles keep
    # the same spatial-major layout and each lane gathers its fragment
    # tile[(lane / 16) * VEC_CH + j][lane % 16], j < VEC_CH, with VEC_CH
    # ds_read_b32. The row stride F32_ROW is padded so those gathers are
    # bank-conflict free: one read's 64 lanes hit 16 consecutive dwords per
    # lane group, and the 4 groups start VEC_CH * F32_ROW dwords apart, which
    # must be 16 or 48 mod 64 (64 banks) and 16 mod 32 (32 banks). That is
    # F32_ROW = 18 for VEC_CH = 8 and 20 for VEC_CH = 4. An 18-float row is
    # only 8-byte aligned, so the commit writes it as ds_write_b64 pieces.
    # The fragment is K-contiguous over the spatial axis exactly like the
    # 16-bit one, so _mma_f32_logical splits / pads it onto the catalog atom.
    F32_IO = _storage_dtype(io_dtype) == "fp32"
    if F32_IO:
        F32_ROW = TR_N + (2 if VEC_CH == 8 else 4)
        F32_ST_VEC = 2 if (F32_ROW * 4) % 16 else min(VEC_CH, 4)
    ROW_STRIDE = F32_ROW if F32_IO else TR_N

    # dy_lds: WAVES_K × WAVES_Q partitions, each WO_BLOCK × 16 f16.
    # Partition index = wave_k_id * WAVES_Q + wave_q_id.
    LDS_SIZE_DY = WO_BLOCK * ROW_STRIDE  # 512 f16/wave for mk=32, 256 for mk=16

    # s_strip_lds: STRIP_COLS × 16 f16 per partition — the KW s-taps are row
    # shifts into the same strip. One wave-pass covers WO_BLOCK rows, so the
    # strip takes STRIP_PASSES of them and the WAVES_K waves sharing a partition
    # split those: wave_k ``w`` runs the passes congruent to ``w`` mod
    # STRIP_GROUPS, which is branch-free and covers every pass for any WAVES_K.
    #
    # The partition is then padded to the full grid of (pass-per-wave × group)
    # slots each wave can address, so no pass needs an ``scf_if``: a dead lane
    # loads zero through the OOB sentinel and writes it into the pad, and no
    # wave can step past its own partition. Gating instead is what lets LLVM
    # sink the tail load into the conditional region, which strands it in the
    # same iteration as its ``s_waitcnt`` and costs a full exposed DRAM latency
    # per row.
    STRIP_PASSES = (STRIP_COLS + ROWS_PER_PASS - 1) // ROWS_PER_PASS
    STRIP_GROUPS = min(WAVES_K, STRIP_PASSES)
    STRIP_PASSES_PER_WAVE = (STRIP_PASSES + STRIP_GROUPS - 1) // STRIP_GROUPS
    STRIP_COLS_PAD = STRIP_PASSES_PER_WAVE * STRIP_GROUPS * ROWS_PER_PASS

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    # dW is reached by plain global_atomic_add, not a buffer resource, so
    # D_bytes is unused here -- but the parameter still has to be declared to
    # match the launch signature every conv kernel shares.
    params = emit_direct_params(b, direction="wgrad", io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]

    RTC = spec.runtime_channels
    c0 = b.const_i32(0)
    c_wave = b.const_i32(WAVE)
    if RTC:
        # Per-group channel counts from the kernargs, computed once. The host
        # passes total_c = groups * cpg and total_k = groups * kpg.
        c_cpg = b.div(params["p_total_c"], params["p_groups"])
        c_kpg = b.div(params["p_total_k"], params["p_groups"])
    else:
        c_cpg = b.const_i32(p.cpg)
        c_kpg = b.const_i32(p.kpg)
    # Element bytes (the name predates fp32 storage).
    c_half_bytes = b.const_i32(_elem_bytes(io_dtype))
    oob_sentinel = b.const_i32((1 << 31) - 1)
    c_H = params["p_Hi"]  # INPUT height
    c_Ho = params["p_Ho"]  # output height (for dY bounds)
    c_Wo = params["p_Wo"]

    # MFMA 16x16: 4 f32 per lane; WMMA 16x16: 8.
    C_FRAG = 8 if W32 else 4
    zero_acc = b.zero_vec_f32(C_FRAG)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    c4 = b.div(lane, b.const_i32(16))
    q_in_lane = b.mod(lane, b.const_i32(16))

    # ---- Grid decode ----
    # bx = (group * n_k_tiles + k_tile) * n_c_tiles + c_tile
    # by = hi_block  (input row block, 0..n_hi_blocks-1 where n_hi_blocks=ceil(H/HPB))
    # bz = n * n_q_blocks + q_block
    #
    # waves_q spatial decomposition:
    #   wave_kc_id = wave_id // WAVES_Q  (K/C wave group index)
    #   wave_q_id  = wave_id  % WAVES_Q  (which wo_tile within block: 0..WAVES_Q-1)
    #   wave_k_id  = wave_kc_id % WAVES_K
    #   wave_c_id  = wave_kc_id // WAVES_K
    #   wo_tile    = q_block * WAVES_Q + wave_q_id
    # If wo_tile >= n_wo_tiles: wave is out-of-range, suppress epilogue atomic.
    n_k_tiles = (p.kpg + spec.block_k - 1) // spec.block_k
    n_c_tiles = (p.cpg + spec.block_c - 1) // spec.block_c

    bx = b.block_id_x()
    by = b.block_id_y()  # hi_block
    bz = b.block_id_z()  # n * n_q_blocks + q_block

    if RTC:
        # n_k_tiles = ceil(kpg / block_k), n_c_tiles = ceil(cpg / block_c),
        # from the runtime channel counts; the host sizes grid x the same way.
        c_n_k_tiles = b.div(
            b.add(c_kpg, b.const_i32(spec.block_k - 1)), b.const_i32(spec.block_k)
        )
        c_n_c_tiles = b.div(
            b.add(c_cpg, b.const_i32(spec.block_c - 1)), b.const_i32(spec.block_c)
        )
    else:
        c_n_k_tiles = b.const_i32(n_k_tiles)
        c_n_c_tiles = b.const_i32(n_c_tiles)
    # AOT: the wo-tile count follows the runtime output width.
    #   n_wo_tiles = ceil(Wo / WO_BLOCK);  n_q_blocks = ceil(n_wo_tiles / WAVES_Q)
    # The host sizes grid z from the same two ceilings (spec.n_q_blocks()).
    c_n_wo_tiles = b.div(b.add(c_Wo, b.const_i32(WO_BLOCK - 1)), b.const_i32(WO_BLOCK))
    if WAVES_Q == 1:
        c_n_q_blocks = c_n_wo_tiles
    else:
        c_n_q_blocks = b.div(
            b.add(c_n_wo_tiles, b.const_i32(WAVES_Q - 1)), b.const_i32(WAVES_Q)
        )

    c_tile_idx = b.mod(bx, c_n_c_tiles)
    gk_flat = b.div(bx, c_n_c_tiles)
    k_tile_in_group = b.mod(gk_flat, c_n_k_tiles)
    group = b.div(gk_flat, c_n_k_tiles)

    n_i = b.div(bz, c_n_q_blocks)
    q_block = b.mod(bz, c_n_q_blocks)

    hi_block = by
    hi_block_start = b.mul(hi_block, b.const_i32(HPB))

    # Wave decomposition: KCQ layout (q is fastest-varying)
    # wave_id = wave_kc_id * WAVES_Q + wave_q_id
    wave_q_id = b.mod(wave_id, b.const_i32(WAVES_Q))
    wave_kc_id = b.div(wave_id, b.const_i32(WAVES_Q))
    wave_k_id = b.mod(wave_kc_id, b.const_i32(WAVES_K))
    wave_c_id = b.div(wave_kc_id, b.const_i32(WAVES_K))

    wave_k_origin = b.mul(wave_k_id, b.const_i32(WAVE_K))
    wave_c_origin = b.mul(wave_c_id, b.const_i32(WAVE_C))

    # wo_tile and wo_tile_start for THIS wave's spatial item
    wo_tile = b.add(b.mul(q_block, b.const_i32(WAVES_Q)), wave_q_id)
    wo_tile_start = b.mul(wo_tile, b.const_i32(WO_BLOCK))
    # Guard: last block may have fewer than WAVES_Q valid tiles
    wo_tile_valid = b.cmp_lt(wo_tile, c_n_wo_tiles)

    k_tile_origin = b.mul(k_tile_in_group, b.const_i32(spec.block_k))
    c_tile_origin = b.mul(c_tile_idx, b.const_i32(spec.block_c))

    k_wave_base = b.add(b.add(b.mul(group, c_kpg), k_tile_origin), wave_k_origin)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    # wave32 reduces through buffer atomics carrying the gfx1250 cascade cache
    # policy (the WGP and L2 caches accumulate locally and write back once),
    # so dW needs a resource there; wave64 keeps plain global atomics.
    d_rsrc = b.buffer_rsrc(D, params["D_bytes"]) if W32 else None

    # ---- Descriptors ----
    # dY: A[N, Ho, Wo, total_k] — loaded at output row ho = hi + PAD - r.
    # AOT: runtime base strides; the row/column bounds are checked explicitly
    # against p_Ho / p_Wo by the loader.
    dy_desc = DynamicTensorDescriptor.create(
        "A",
        coord_names=["n", "h", "w", "k"],
        strides=[
            params["p_dY_stride_n"],
            params["p_dY_stride_ho"],
            params["p_dY_stride_wo"],
            b.const_i32(1),
        ],
    )
    # X for S-strip: B[N, H, W, total_c] — loaded at INPUT row hi directly
    # w embed: wo_tile_start + col - PAD (col is runtime strip column index),
    # bounded by the runtime input width.
    x_strip_desc = DynamicTensorDescriptor.create(
        "B",
        coord_names=["n", "h", "w", "c"],
        strides=[
            params["p_X_stride_n"],
            params["p_X_stride_hi"],
            params["p_X_stride_wi"],
            b.const_i32(1),
        ],
    ).transform(
        embed_dynamic(
            upper=("wo", "s_off"),
            lower="w",
            strides=(p.stride, 1),
            offset=-p.PAD,
            lo=0,
            hi=params["p_Wi"],
        ),
    )
    # dW[total_k, KH, KW, cpg]: every stride is a product of build-time
    # extents, so it stays a static descriptor. total_k is only a length,
    # which offset() never reads -- the emitted IR does not depend on groups.
    # With runtime channels the strides scale with the runtime cpg instead:
    # [KH*KW*cpg, KW*cpg, cpg, 1].
    if RTC:
        dw_desc = DynamicTensorDescriptor.create(
            "D",
            coord_names=["k", "r", "s", "c"],
            strides=[
                b.mul(c_cpg, b.const_i32(KH * KW)),
                b.mul(c_cpg, b.const_i32(KW)),
                c_cpg,
                b.const_i32(1),
            ],
        )
    else:
        dw_desc = TensorDescriptor.naive(
            "D",
            lengths=[p.total_k, p.KH, p.KW, p.cpg],
            coord_names=("k", "r", "s", "c"),
        )

    # ---- LDS allocation ----
    #
    # Partitioning rule: a tile is keyed on exactly the wave axes its contents
    # depend on, and every wave writes precisely the bytes it later reads. That
    # is what lets the row loop run on ONE barrier per iteration — a wave never
    # consumes another wave's write, so the only ordering it needs is "nobody is
    # still reading last row's tile before I overwrite it".
    #
    #   dy_lds[sp][k_ch]        depends on (wave_k, wave_q)  -> keyed on both
    #   s_strip_lds[col][c_ch]  depends on (wave_c, wave_q)  -> keyed on both
    #
    # The waves that share a tile write it redundantly; that costs a duplicate
    # DRAM read (L1/L2 resident) and a duplicate ds_write, and buys away the
    # second barrier plus the cross-wave dependency it would impose.
    dy_lds = b.smem_alloc(
        io_type, [1, WAVES_K * WAVES_Q * LDS_SIZE_DY], name_hint="dy_lds"
    )

    # Column-major [col=STRIP_COLS rows, c_ch=TR_N cols]; s-tap = row shift.
    STRIP_PER_Q = STRIP_COLS_PAD * ROW_STRIDE
    s_strip_lds = b.smem_alloc(
        io_type, [1, WAVES_C * WAVES_Q * STRIP_PER_Q], name_hint="s_strip"
    )

    # ---- Per-thread loader decomposition ----
    # VEC_CH f16 (one contiguous channel run) per lane via buffer_load_vN.
    #   c_ld_sp = lane // (TR_N // VEC_CH), c_ld_ch = (lane % ...) * VEC_CH.
    #   For mk=32: VEC_CH=8, c_lanes_per_sp=2, c_ld_sp∈0..31, c_ld_ch∈{0,8}.
    #   For mk=16: VEC_CH=4, c_lanes_per_sp=4, c_ld_sp∈0..15, c_ld_ch∈{0,4,8,12}.
    # Either way the 64 lanes tile WO_BLOCK spatial positions × TR_N channels
    # exactly, and lane l's LDS run starts at byte 2 * VEC_CH * l — a perfectly
    # linear, conflict-free ds_write_b{64,128}.
    c_lanes_per_sp = b.const_i32(TR_N // LD_VEC)
    c_ld_sp = b.div(lane, c_lanes_per_sp)
    c_ld_ch = b.mul(b.mod(lane, c_lanes_per_sp), b.const_i32(LD_VEC))

    # dy partition index = wave_k_id * WAVES_Q + wave_q_id
    dy_part_idx = b.add(b.mul(wave_k_id, b.const_i32(WAVES_Q)), wave_q_id)
    dy_wave_off_f16 = b.mul(dy_part_idx, b.const_i32(LDS_SIZE_DY))
    # s_strip partition index = wave_c_id * WAVES_Q + wave_q_id
    s_strip_part_idx = b.add(b.mul(wave_c_id, b.const_i32(WAVES_Q)), wave_q_id)
    s_strip_off_f16 = b.mul(s_strip_part_idx, b.const_i32(STRIP_PER_Q))
    c_TR_N = b.const_i32(TR_N)
    c_WO_BLOCK = b.const_i32(WO_BLOCK)
    c_STRIP_COLS = b.const_i32(STRIP_COLS)
    # Rows one load pass covers: WO_BLOCK on wave64, 16 on wave32.
    c_rows_per_pass = b.const_i32(ROWS_PER_PASS) if W32 else c_WO_BLOCK
    # LDS row stride of both tiles, in elements (padded for fp32; see above).
    c_ROW = b.const_i32(F32_ROW) if F32_IO else c_TR_N

    # Transpose-read lane address, shared by both operands (same tile width).
    # fp32 storage is wave64 only (the validator refuses it on wave32).
    if W32:
        # ds_load_tr16_b128 transposes an 8x8 block within each group of 8
        # lanes: the group addresses the 8-channel block holding column
        # lane % 16, and lane l supplies spatial row (l // 16) * 16 + l % 8
        # (ConvKOuterFragmentReader's wave32 lane map, verified on silicon).
        # Two reads 8 rows apart give lane l spatial rows
        # (l // 16) * 16 + 0..15 of channel l % 16 -- the WMMA A/B fragment.
        tr_col, tr_row = ConvKOuterFragmentReader.wave32_lane_offsets(b, lane, n=FRAG)
        tr_flat = b.add(b.mul(tr_row, c_TR_N), tr_col)
    elif F32_IO:
        # Gather lane address: row (lane / 16) * VEC_CH, column lane % 16.
        gather_flat = b.add(b.mul(c4, b.const_i32(VEC_CH * F32_ROW)), q_in_lane)
    else:
        tr_row = b.add(
            b.mul(c4, b.const_i32(TR_K_L)),
            b.mod(b.div(lane, b.const_i32(4)), b.const_i32(4)),
        )
        tr_flat = b.add(
            b.mul(tr_row, c_TR_N), b.mul(b.mod(lane, b.const_i32(4)), b.const_i32(4))
        )

    # ---- Readers ----
    # Both operands live in LDS spatial-major and come back transposed, so one
    # address formula serves them: ``mfma(dy_vec, x_vec, acc)`` puts dY in the
    # A position (M = k channels) and X in the B position (N = c channels), and
    # for a 16x16 atom the A and B per-lane fragments have the same shape —
    # element (lane % 16, (lane / 16) * VEC_CH + j) of the [channel][spatial]
    # operand. That is exactly what ds_read_b64_tr_b16 delivers out of a
    # [spatial][channel] tile.
    _tr_op = b.ds_read_tr16_b128 if W32 else b.ds_read_tr16_b64
    # Spatial rows between consecutive reads of one fragment.
    _tr_step = 8 if W32 else 4

    def _tr_read(smem: "Value", part_off: "Value", row_shift: int) -> "Value":
        if F32_IO:
            # fp32: VEC_CH ds_read_b32 down the lane's column (no tr read).
            base = b.add(part_off, b.add(gather_flat, b.const_i32(row_shift * F32_ROW)))
            elems = [
                b.vec_extract(
                    b.smem_load_vN(
                        smem,
                        c0,
                        base if j == 0 else b.add(base, b.const_i32(j * F32_ROW)),
                        dtype=F32,
                        n=1,
                    ),
                    0,
                )
                for j in range(VEC_CH)
            ]
            return b.vec_pack(elems, F32)
        base = b.add(part_off, b.add(tr_flat, b.const_i32(row_shift * TR_N)))
        frag = _tr_op(smem, c0, base, dtype=io_type)
        for rd in range(1, N_TR_READS):
            frag = b.vec_concat(
                frag,
                _tr_op(
                    smem,
                    c0,
                    b.add(base, b.const_i32(_tr_step * rd * TR_N)),
                    dtype=io_type,
                ),
            )
        return frag

    def _read_dy() -> "Value":
        """dY fragment: transpose-read of dy_lds[sp][k_ch]."""
        return _tr_read(dy_lds, dy_wave_off_f16, 0)

    def _read_strip(s_const: int) -> "Value":
        """X fragment for filter column ``s``: the strip shifted ``s`` rows."""
        return _tr_read(s_strip_lds, s_strip_off_f16, s_const)

    # ---- Loaders ----
    #
    # Split into ISSUE (DRAM -> VGPR) and COMMIT (VGPR -> LDS) so the row loop
    # can run the issue a whole iteration ahead of the commit that consumes it.
    # Fused, the ``s_waitcnt vmcnt(0)`` in front of the LDS write exposes the
    # full DRAM latency on every row; split, that wait sits one compute phase
    # downstream of its load and the latency lands under the MFMAs.
    #
    # No OOB masking of the loaded value is needed: an out-of-range lane gets
    # ``oob_sentinel`` as its buffer offset, and a buffer load past num_records
    # returns zero. The extra ``select`` per vector cost VEC_CH/2 v_cndmask per
    # load for nothing.
    #
    # The CHANNEL tail needs no masking either, and that is a property of wgrad
    # specifically. Each lane pulls a contiguous VEC_CH run starting at
    # ``c_ld_ch``, so at a ragged ``kpg``/``cpg`` (17, say) the last tile does
    # read the next group's channels -- or past the tensor, where the buffer
    # returns zero. Neither contaminates a live result: k and c are the MFMA's
    # M and N axes here (the reduction runs over the SPATIAL axis n/ho/wo), so
    # channel j of a staged tile feeds accumulator row/column j and nothing
    # else. The epilogue drops exactly those rows/columns -- ``k_valid`` and
    # ``c_valid_guard`` below -- so the garbage dies with them. Contrast the
    # forward variants, where c is the reduction axis and a tail lane WOULD
    # need masking because its junk lands in a live sum.
    def _lds_run(part_off: "Value", row: "Value") -> "Value":
        """Flat f16 index of this lane's VEC_CH-wide run in ``row`` of a tile."""
        return b.add(part_off, b.add(b.mul(row, c_ROW), c_ld_ch))

    def _store_run(smem: "Value", idx: "Value", vec: "Value") -> None:
        """One lane's VEC_CH-wide run: a single ds_write, or for fp32 the
        widest pieces its row alignment allows (see the fp32 note above)."""
        if not F32_IO or F32_ST_VEC == VEC_CH:
            b.smem_store_vN(smem, [c0, idx], vec, n=LD_VEC)
            return
        for i in range(0, VEC_CH, F32_ST_VEC):
            piece = b.vec_pack(
                [b.vec_extract(vec, i + j) for j in range(F32_ST_VEC)], F32
            )
            at = idx if i == 0 else b.add(idx, b.const_i32(i))
            b.smem_store_vN(smem, [c0, at], piece, n=F32_ST_VEC)

    def _issue_load(rsrc: "Value", safe_off: "Value") -> "Value":
        """VEC_CH contiguous elements from DRAM (two dwordx4 for fp32 x 8)."""
        if F32_IO:
            return _load_elems(b, io_dtype, rsrc, safe_off, c0, VEC_CH)
        return _buf_load_vN(b, io_dtype, rsrc, safe_off, c0, LD_VEC // 2)

    def _dy_pass_sp(pass_idx: int) -> "Value":
        """This lane's spatial row in load pass ``pass_idx`` of a dY tile."""
        if pass_idx == 0:
            return c_ld_sp
        return b.add(c_ld_sp, b.const_i32(pass_idx * ROWS_PER_PASS))

    def _issue_delta(ho_val: "Value", ho_ok: "Value") -> List["Value"]:
        """Start the DRAM reads of one dY row; returns the in-flight fragments
        (one per load pass: 1 on wave64, 2 on wave32)."""
        out: List["Value"] = []
        for pass_idx in range(DY_PASSES):
            wo_sp = b.add(wo_tile_start, _dy_pass_sp(pass_idx))
            both_ok = b.land(ho_ok, b.cmp_lt(wo_sp, c_Wo))
            k_ld = b.add(k_wave_base, c_ld_ch)
            off, _ = dy_desc.offset(b, n=n_i, h=ho_val, w=wo_sp, k=k_ld)
            safe_off = b.select(both_ok, b.mul(off, c_half_bytes), oob_sentinel)
            out.append(_issue_load(a_rsrc, safe_off))
        return out

    def _commit_delta(vecs: List["Value"]) -> None:
        """Land a dY tile in dy_lds[sp][k_ch] — one ds_write per lane per pass."""
        for pass_idx, vec in enumerate(vecs):
            _store_run(dy_lds, _lds_run(dy_wave_off_f16, _dy_pass_sp(pass_idx)), vec)

    # The strip columns this wave loads: pass ``base + j * STRIP_GROUPS`` of the
    # partition it shares with the other k-waves (see the LDS staging note).
    #
    # This is the one place a wave reads LDS another wave wrote. It is safe
    # because ``sync_lds_only`` below is a real barrier, not just a waitcnt.
    _strip_pass_base = b.mod(wave_k_id, b.const_i32(STRIP_GROUPS))
    _strip_cols = [
        b.add(
            c_ld_sp,
            b.mul(
                b.add(_strip_pass_base, b.const_i32(j * STRIP_GROUPS)),
                c_rows_per_pass,
            ),
        )
        for j in range(STRIP_PASSES_PER_WAVE)
    ]
    _strip_col_ok = [b.cmp_lt(col, c_STRIP_COLS) for col in _strip_cols]

    def _issue_s_strip(hi_val: "Value", hi_ok: "Value") -> List["Value"]:
        """Start the DRAM reads of one X strip; returns the in-flight fragments."""
        c_ld_base = b.add(
            b.add(b.mul(group, c_cpg), c_tile_origin),
            b.add(wave_c_origin, c_ld_ch),
        )
        out: List["Value"] = []
        for pass_idx, col in enumerate(_strip_cols):
            off, x_ok = x_strip_desc.offset(
                b,
                n=n_i,
                h=hi_val,
                wo=wo_tile_start,
                s_off=col,
                c=c_ld_base,
            )
            both_ok = b.land(b.land(hi_ok, _strip_col_ok[pass_idx]), x_ok)
            safe = b.select(both_ok, b.mul(off, c_half_bytes), oob_sentinel)
            out.append(_issue_load(b_rsrc, safe))
        return out

    def _commit_s_strip(vecs: List["Value"]) -> None:
        """Land the X strip fragments in s_strip_lds[col][c_ch].

        Unconditional in both passes: the tail pass's dead lanes carry zeros
        and land them in the partition's pad rows, which nothing reads.
        """
        for pass_idx, col in enumerate(_strip_cols):
            _store_run(s_strip_lds, _lds_run(s_strip_off_f16, col), vecs[pass_idx])

    # ---- Accumulators and delta register ring ----
    acc: List[List["Value"]] = [[zero_acc] * KW for _ in range(KH)]
    # KH-slot register ring: ring[i] = <VEC_CH x io_type> for dY row i
    delta_ring: List["Value"] = [b.zero_vec(io_type, FRAG)] * KH

    # ---- Prologue: pre-load KH-1 past delta rows into the ring ----
    # For hi_block B (hi_block_start = B*HPB), the ring needs delta rows from
    # "virtual" input rows hi = hi_block_start - 1 and hi_block_start - 2.
    # The corresponding output rows are: ho = hi_virtual + PAD - r_0 = hi_virtual + PAD.
    # (We prefetch for r=0, i.e., ho = hi + PAD.)
    #
    # k=1: virtual_hi = hi_block_start - 1,  ho_past = (hi_block_start - 1) + PAD
    #      slot = (KH-1)%KH = KH-1 = 2
    # k=2: virtual_hi = hi_block_start - 2,  ho_past = (hi_block_start - 2) + PAD
    #      slot = (KH-2)%KH = 1
    #
    # For hi_block=0: ho_past = PAD-1=0 (valid) and PAD-2=-1 (OOB→zero). ✓
    # For hi_block=B>0: ho_past = B*HPB-k+PAD (valid for small PAD and reasonable B). ✓
    for k in range(KH - 1, 0, -1):
        slot_pre = (KH - k) % KH  # ring slot for virtual hi = hi_block_start - k
        # ho to load: virtual_hi + PAD = (hi_block_start - k) + PAD (runtime value)
        ho_past = b.add(hi_block_start, b.const_i32(p.PAD - k))  # runtime!
        ho_past_ok = b.land(b.cmp_ge(ho_past, c0), b.cmp_lt(ho_past, c_Ho))
        _commit_delta(_issue_delta(ho_past, ho_past_ok))
        b.sync_lds_only()
        delta_ring[slot_pre] = _read_dy()
        # Full sync_lds_only, NOT the bare barrier the row loop ends on. The
        # difference is consumption: there, ``delta_ring[slot_fill]`` feeds the
        # MFMAs before the barrier, so the register dependence already forces
        # lgkmcnt(0) and the bare form costs nothing. Here the fragment is not
        # read until row-loop iteration 0, so nothing makes the ds_read drain --
        # and ``dy_wave_off_f16`` keys only on (wave_k, wave_q), so a waves_c
        # sibling's next ``_commit_delta`` writes a different dY row over these
        # very bytes. gfx950's back-off barrier means SIInsertWaitcnts will not
        # insert the wait for us (see the transpose2d note in lower_llvm.py), so
        # the read has to be drained here. One instruction, KH-1 times per
        # workgroup, outside the row loop.
        b.sync_lds_only()

    # ---- Python-unrolled loop over hi_in_block (HPB input rows) ----
    #
    # Software-pipelined by one row: iteration i commits the fragments issued at
    # i - 1 and issues row i + 1's, so every ``s_waitcnt vmcnt`` for a DRAM read
    # is separated from its load by a whole compute phase.
    def _row_coords(hi_in_blk: int):
        """(hi, hi_ok, ho, ho_ok) for one input row of this block."""
        hi_val = b.add(hi_block_start, b.const_i32(hi_in_blk))
        hi_ok = b.cmp_lt(hi_val, c_H)
        # dY row this input row feeds through r = 0.
        ho_val = b.add(hi_val, b.const_i32(p.PAD))
        return hi_val, hi_ok, ho_val, b.land(hi_ok, b.cmp_lt(ho_val, c_Ho))

    _hi0, _hi0_ok, _ho0, _ho0_ok = _row_coords(0)
    pending_dy = _issue_delta(_ho0, _ho0_ok)
    pending_x = _issue_s_strip(_hi0, _hi0_ok)

    for hi_in_blk in range(HPB):
        slot_fill = hi_in_blk % KH  # compile-time ring slot

        # 1. Land the fragments issued last iteration.
        b.s_setprio(0)
        _commit_delta(pending_dy)
        _commit_s_strip(pending_x)

        # 2. Issue the next row's DRAM reads before waiting on this one's LDS
        #    writes, so their latency runs under the compute phase below.
        if hi_in_blk + 1 < HPB:
            nxt_hi, nxt_hi_ok, nxt_ho, nxt_ho_ok = _row_coords(hi_in_blk + 1)
            pending_dy = _issue_delta(nxt_ho, nxt_ho_ok)
            pending_x = _issue_s_strip(nxt_hi, nxt_hi_ok)

        # 3. Wait for LDS loads to complete.
        b.sync_lds_only()  # wait for smem_store (lgkmcnt=0) for both dY and X

        # 4. Update delta ring → VGPR, and read the KW S fragments once each.
        #    Hoisted out of the r loop: the same KW fragments feed all KH rows,
        #    so re-reading them per r would triple the LDS read traffic.
        delta_ring[slot_fill] = _read_dy()
        x_vecs = [_read_strip(s) for s in range(KW)]

        # 5. Compute phase: s_setprio(1) + KH*KW MFMAs.
        b.s_setprio(1)
        for r in range(KH):
            ring_slot = (hi_in_blk + KH - r) % KH  # compile-time!
            dy_vec = delta_ring[ring_slot]
            shape = "16x16x32" if spec.mfma_k == 32 else "16x16x16"
            for s in range(KW):
                if W32:
                    acc[r][s] = b.mma(_wmma_op, dy_vec, x_vecs[s], acc[r][s])
                    continue
                if F32_IO:
                    acc[r][s] = _mma_f32_logical(
                        b, arch, io_dtype, 16, dy_vec, x_vecs[s], acc[r][s]
                    )
                    continue
                acc[r][s] = _mfma(b, io_dtype, shape, dy_vec, x_vecs[s], acc[r][s])

        b.s_setprio(0)
        b.s_barrier_bare()

    # ---- Epilogue: atomic-add to dW ----
    # Guard with wo_tile_valid: last q_block may have fewer than WAVES_Q valid tiles.
    #
    # dW is [total_k, KH, KW, cpg]: the k axis is global but the c axis is
    # per-group, so the channel index here is the IN-GROUP one. Feeding the
    # global channel (which is what X is addressed by) walks off the end of the
    # filter's c extent and lands in the next (r, s) slot for every group > 0.
    c_in_group_lane = b.add(b.add(c_tile_origin, wave_c_origin), q_in_lane)
    c_valid_guard = b.cmp_lt(c_in_group_lane, c_cpg)
    k_in_group_base = b.sub(k_wave_base, b.mul(group, c_kpg))

    # Accumulator slot ``slot`` of lane l is k row (l // 16) * C_FRAG + slot,
    # c column l % 16, for both the MFMA (4) and WMMA (8) 16x16 C layouts.
    for r in range(KH):
        for s in range(KW):
            for slot in range(C_FRAG):
                k_abs = b.add(
                    k_wave_base,
                    b.add(b.mul(c4, b.const_i32(C_FRAG)), b.const_i32(slot)),
                )
                k_in_group = b.add(
                    k_in_group_base,
                    b.add(b.mul(c4, b.const_i32(C_FRAG)), b.const_i32(slot)),
                )
                k_valid = b.cmp_lt(k_in_group, c_kpg)
                both_valid = b.land(b.land(k_valid, c_valid_guard), wo_tile_valid)
                acc_val = b.vec_extract(acc[r][s], slot)
                dw_off, _ = dw_desc.offset(
                    b, k=k_abs, r=b.const_i32(r), s=b.const_i32(s), c=c_in_group_lane
                )
                with b.scf_if(both_valid):
                    if W32:
                        # Guarded rather than sent to the out-of-range sentinel:
                        # a buffer atomic at the sentinel faults with an
                        # aperture violation on gfx1250, where a load reads 0.
                        b.buffer_atomic_fadd_f32(
                            d_rsrc,
                            b.mul(dw_off, b.const_i32(4)),
                            c0,
                            acc_val,
                            cachepolicy=CPOL_ATOMIC_CASCADE_DEV,
                        )
                    else:
                        b.global_atomic_add(D, dw_off, acc_val)

    return b.kernel


# ---------------------------------------------------------------------------
# Weight transpose kernel for dgrad  (W[K,r,s,C] → W_T[C,r',s',K] flipped)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectDepthwiseWgradSpec:
    """Direct depthwise wgrad kernel for ``cpg = kpg = 1`` (groups == C == K).

    Computes::

        dW[c, r, s] = sum_{n, ho, wo} dY[n, ho, wo, c] * X[n, hi, wi, c]

    where ``hi = ho * stride + r - PAD`` and ``wi = wo * stride + s - PAD``.

    Algorithm: fp32 FMAs in registers, no MMA -- a depthwise filter has one
    input channel per output channel, so there is no reduction for a matrix
    unit to share and the kernel is bound by streaming dY and X.

      * Lanes own ``chan_per_lane`` contiguous channels, so every load is one
        contiguous run of NHWC across the wave.
      * Grid ``(ceil(C / (wave_size * chan_per_lane)), ceil(N * Ho /
        (row_waves * rows_per_wave)), 1)``: block x a channel chunk, block y a
        run of flattened output rows ``(n, ho)``. The block's waves split into
        ``r_split`` groups over the filter rows (``ceil(KH / r_split)`` each)
        times ``row_waves`` waves over the output rows, ``rows_per_wave`` each.
      * A wave walks each of its rows in ``wo_chunk``-wide chunks: dY of the
        chunk, then the X span of each of its filter rows, then
        ``wo_chunk * KW`` FMAs per filter row and channel. ``carry`` keeps the
        ``KW - stride`` X columns a chunk shares with the next one in registers;
        ``prefetch`` issues the next chunk's loads before this chunk's FMAs.
      * Addressing is a per-lane channel offset plus a wave-uniform part. An
        out-of-image row or column jumps its uniform part past every buffer,
        so the buffer load returns zeros; lanes past C read memory they never
        use.

    Epilogue: the block's waves reduce through LDS, then fp32 atomics into
    replica ``block_y % ws_replicas`` of a ``[ws_replicas][C][KH * KW]``
    scratch, which ``conv_wgrad_workspace_reduce`` (wg_M = C, wg_N = KH * KW)
    folds into dW. The caller zeroes the scratch.
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise_wgrad"
    wave_size: int = 64
    chan_per_lane: int = 2
    waves: int = 8
    rows_per_wave: int = 4
    wo_chunk: int = 8
    r_split: int = 1
    ws_replicas: int = 16
    prefetch: bool = True
    carry: bool = True

    @property
    def threads_per_block(self) -> int:
        return self.waves * self.wave_size

    @property
    def block_ch(self) -> int:
        """Channels one block covers."""
        return self.wave_size * self.chan_per_lane

    @property
    def row_waves(self) -> int:
        return self.waves // self.r_split

    @property
    def rows_per_group(self) -> int:
        """Filter rows one wave group owns: ceil(KH / r_split)."""
        return (self.problem.KH + self.r_split - 1) // self.r_split

    @property
    def lds_bytes(self) -> int:
        """The epilogue's per-wave fp32 [KH*KW][block_ch] reduction tiles."""
        p = self.problem
        return 4 * self.waves * p.KH * p.KW * self.block_ch

    def grid(self) -> Tuple[int, int, int]:
        p = self.problem
        return (
            ceil_div(p.groups, self.block_ch),
            ceil_div(p.N * p.Ho, self.row_waves * self.rows_per_wave),
            1,
        )

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        flags = {
            f"w{self.wave_size}": True,
            f"rs{self.r_split}": self.r_split > 1,
            f"wsr{self.ws_replicas}": self.ws_replicas > 1,
            "pf": self.prefetch,
            "cy": self.carry,
            "bf16": p.dtype == "bf16",
        }
        return kernel_name_join(
            self.name,
            p.short(),
            f"f{p.KH}x{p.KW}s{p.stride}p{p.PAD}",
            f"cpl{self.chan_per_lane}",
            f"wv{self.waves}",
            f"rpw{self.rows_per_wave}",
            f"woc{self.wo_chunk}",
            flags=flags,
        )

    def validate(self) -> None:
        why = _depthwise_wgrad_reason(self)
        if why:
            raise ValueError(f"DirectDepthwiseWgradSpec: {why}")


# Depthwise wgrad register budget: the fp32 accumulators of a wave's filter
# rows (ceil(KH / r_split) * KW * chan_per_lane VGPRs).
_DW_WGRAD_ACC_BUDGET = 128


def _depthwise_wgrad_reason(spec: "DirectDepthwiseWgradSpec") -> str:
    """Why a depthwise wgrad spec cannot be built ("" when it can)."""
    p = spec.problem
    if p.dtype not in ("fp16", "bf16"):
        return f"unsupported dtype {p.dtype!r}; expected fp16 or bf16"
    if p.cpg != 1 or p.kpg != 1:
        return f"requires cpg=kpg=1 (got {p.cpg}, {p.kpg})"
    if p.KH < 1 or p.KW < 1:
        return f"KH and KW must be >= 1 (got {p.KH}, {p.KW})"
    if spec.wave_size not in (32, 64):
        return f"wave_size must be 32 or 64 (got {spec.wave_size})"
    if spec.chan_per_lane not in (2, 4, 8):
        return f"chan_per_lane must be 2, 4 or 8 (got {spec.chan_per_lane})"
    if p.groups % spec.chan_per_lane:
        return (
            f"channels {p.groups} must be a multiple of chan_per_lane "
            f"{spec.chan_per_lane} (one vector load per lane)"
        )
    if spec.waves < 1 or spec.rows_per_wave < 1 or spec.wo_chunk < 1:
        return (
            f"waves, rows_per_wave and wo_chunk must be >= 1 "
            f"(got {spec.waves}, {spec.rows_per_wave}, {spec.wo_chunk})"
        )
    if spec.r_split < 1 or spec.r_split > p.KH or spec.waves % spec.r_split:
        return (
            f"r_split must be in 1..KH={p.KH} and divide waves={spec.waves} "
            f"(got {spec.r_split})"
        )
    if spec.ws_replicas < 1:
        return f"ws_replicas must be >= 1 (got {spec.ws_replicas})"
    acc = spec.rows_per_group * p.KW * spec.chan_per_lane
    if acc > _DW_WGRAD_ACC_BUDGET:
        return f"accumulators need {acc} VGPRs (> {_DW_WGRAD_ACC_BUDGET})"
    return ""


def is_valid_depthwise_wgrad_spec(
    spec: DirectDepthwiseWgradSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a depthwise wgrad spec on ``arch``."""
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    why = dilation_reason(spec.problem)
    if why is not None:
        return False, why
    why = _depthwise_wgrad_reason(spec)
    if why:
        return False, why
    if spec.wave_size != target.wave_size:
        return False, (
            f"wave_size {spec.wave_size} does not match the {arch} wave size "
            f"{target.wave_size}"
        )
    if spec.threads_per_block > target.max_threads_per_block:
        return False, (
            f"threads_per_block {spec.threads_per_block} > "
            f"{target.max_threads_per_block} (hardware cap) on {arch}"
        )
    if spec.lds_bytes > target.lds_capacity_bytes:
        return False, (
            f"epilogue LDS {spec.lds_bytes} B > {target.lds_capacity_bytes} on {arch}"
        )
    return True, "ok"


def build_direct_depthwise_wgrad(
    spec: DirectDepthwiseWgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for the direct depthwise wgrad kernel (see the spec)."""
    spec.validate()
    ok, why = is_valid_depthwise_wgrad_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseWgradSpec for {arch}: {why}")
    from rocke.core.arch import ArchTarget

    # CPOL_ATOMIC_CASCADE_DEV is the gfx12 th/scope encoding; gfx11 and gfx9
    # read the same bits as glc/slc/dlc, so they take the default policy.
    cpol = (
        CPOL_ATOMIC_CASCADE_DEV
        if ArchTarget.from_gfx(arch).target_family.startswith("gfx12")
        else 0
    )
    p = spec.problem
    KH, KW, U, PAD = p.KH, p.KW, p.stride, p.PAD
    WAVE = spec.wave_size
    CPL = spec.chan_per_lane
    WAVES = spec.waves
    RPW = spec.rows_per_wave
    V = spec.wo_chunk
    RS = spec.r_split
    RC = spec.rows_per_group
    ROWW = spec.row_waves
    THREADS = spec.threads_per_block
    KK = KH * KW
    BLOCK_CH = spec.block_ch
    XSPAN = (V - 1) * U + KW
    HC = KW - U if (spec.carry and KW > U) else 0  # carried head columns
    NEW = XSPAN - HC  # X columns a chunk loads itself, per filter row
    NA = RC * KW * CPL
    io_dtype = p.dtype
    io_type = _io_type(io_dtype)

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, direction="wgrad", io_type=io_type)
    A, Bp, D = params["A"], params["B"], params["D"]
    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c2 = b.const_i32(2)
    c_H = params["p_Hi"]
    c_W = params["p_Wi"]
    c_Ho = params["p_Ho"]
    c_Wo = params["p_Wo"]
    c_N = params["p_N"]

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_raw = b.div(tid, c_wave)
    wave_id = b.readfirstlane(wave_raw)
    lane = b.mod(tid, c_wave)
    bx = b.block_id_x()
    by = b.block_id_y()
    c_block_ch = b.const_i32(BLOCK_CH)
    ch_chunk = b.mul(bx, c_block_ch)
    c_cpl = b.const_i32(CPL)
    lane_ch = b.mul(lane, c_cpl)
    c_base = b.add(ch_chunk, lane_ch)
    a_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    b_rsrc = b.buffer_rsrc(Bp, params["B_bytes"])
    d_rsrc = b.buffer_rsrc(D, params["D_bytes"])
    rows_total = b.mul(c_N, c_Ho)
    c_rs = b.const_i32(RS)
    group = b.mod(wave_id, c_rs)
    row_wave = b.div(wave_id, c_rs)
    c_rc = b.const_i32(RC)
    r_first = b.mul(group, c_rc)
    c_roww = b.const_i32(ROWW)
    blk_rows = b.mul(by, c_roww)
    wave_rows = b.add(blk_rows, row_wave)
    c_rpw = b.const_i32(RPW)
    row0 = b.mul(wave_rows, c_rpw)
    c_v_round = b.const_i32(V - 1)
    wo_round = b.add(c_Wo, c_v_round)
    c_v = b.const_i32(V)
    n_chunks = b.div(wo_round, c_v)
    zero_f = b.const_f32(0.0)

    # Addresses: lane_byte + a wave-uniform byte offset. `far` lies past every
    # buffer (and leaves room for the lane and column offsets below 2^31).
    lane_byte = b.mul(c_base, c2)
    far = b.const_i32((1 << 31) - (1 << 25))
    s_w_bytes = b.mul(params["p_X_stride_wi"], c2)
    s_wo_bytes = b.mul(params["p_dY_stride_wo"], c2)
    col_x = []
    for t in range(XSPAN):
        c_t = b.const_i32(t)
        col_x.append(b.mul(c_t, s_w_bytes))
    col_dy = []
    for v in range(V):
        c_t = b.const_i32(v)
        col_dy.append(b.mul(c_t, s_wo_bytes))
    c_vu = b.const_i32(V * U)
    c_pad = b.const_i32(PAD)
    c_u = b.const_i32(U)

    def _load(rsrc: "Value", u: "Value") -> "Value":
        off = b.add(lane_byte, u)
        return _buf_load_vN(b, io_dtype, rsrc, off, c0, CPL // 2)

    def _issue_dy(dy_base: "Value", j: "Value") -> List["Value"]:
        wo0 = b.mul(j, c_v)
        v_max = b.sub(c_Wo, wo0)
        wo_off = b.mul(wo0, s_wo_bytes)
        base = b.add(dy_base, wo_off)
        out: List["Value"] = []
        for v in range(V):
            c_t = b.const_i32(v)
            ok = b.cmp_lt(c_t, v_max)
            u = b.add(base, col_dy[v])
            u = b.select(ok, u, far)
            out.append(_load(a_rsrc, u))
        return out

    def _issue_x(x_bases, j: "Value", t_lo: int, t_hi: int) -> List["Value"]:
        wo_u = b.mul(j, c_vu)
        wi0 = b.sub(wo_u, c_pad)
        t_min = b.sub(c0, wi0)  # columns t < -wi0 lie left of the image
        t_max = b.sub(c_W, wi0)  # columns t >= W - wi0 lie right of it
        x_chunk = b.mul(wi0, s_w_bytes)
        oks = []
        for t in range(t_lo, t_hi):
            c_t = b.const_i32(t)
            ge = b.cmp_ge(c_t, t_min)
            lt = b.cmp_lt(c_t, t_max)
            oks.append(b.land(ge, lt))
        out: List["Value"] = []
        for rr in range(RC):
            base = b.add(x_bases[rr], x_chunk)
            for k, t in enumerate(range(t_lo, t_hi)):
                u = b.add(base, col_x[t])
                u = b.select(oks[k], u, far)
                out.append(_load(b_rsrc, u))
        return out

    def _fma(accs, dy_vecs, spans):
        dy = []
        for v in range(V):
            dy.append([b.cast_to_f32(b.vec_extract(dy_vecs[v], e)) for e in range(CPL)])
        for r in range(RC):
            xs = []
            for t in range(XSPAN):
                xs.append(
                    [b.cast_to_f32(b.vec_extract(spans[r][t], e)) for e in range(CPL)]
                )
            for s in range(KW):
                for e in range(CPL):
                    a = accs[(r * KW + s) * CPL + e]
                    for v in range(V):
                        a = b.fma(dy[v][e], xs[v * U + s][e], a)
                    accs[(r * KW + s) * CPL + e] = a
        return accs

    def _spans(head, new):
        return [
            list(head[r * HC : (r + 1) * HC]) + list(new[r * NEW : (r + 1) * NEW])
            for r in range(RC)
        ]

    def _next_head(spans):
        return [x for r in range(RC) for x in spans[r][V * U : V * U + HC]]

    accs = [zero_f] * NA
    for i in range(RPW):
        if i:
            c_i = b.const_i32(i)
            row = b.add(row0, c_i)
        else:
            row = row0
        row_ok = b.cmp_lt(row, rows_total)
        n_i = b.div(row, c_Ho)
        ho = b.mod(row, c_Ho)
        dy_n = b.mul(n_i, params["p_dY_stride_n"])
        dy_h = b.mul(ho, params["p_dY_stride_ho"])
        dy_row = b.add(dy_n, dy_h)
        dy_row_b = b.mul(dy_row, c2)
        dy_base = b.select(row_ok, dy_row_b, far)
        ho_u = b.mul(ho, c_u)
        h0 = b.sub(ho_u, c_pad)
        x_n = b.mul(n_i, params["p_X_stride_n"])
        x_bases = []
        for rr in range(RC):
            if rr:
                c_rr = b.const_i32(rr)
                r_rt = b.add(r_first, c_rr)
            else:
                r_rt = r_first
            hi = b.add(h0, r_rt)
            ge = b.cmp_ge(hi, c0)
            lt = b.cmp_lt(hi, c_H)
            h_ok = b.land(ge, lt)
            h_ok = b.land(h_ok, row_ok)
            if RC * RS != KH:
                c_kh = b.const_i32(KH)
                r_ok = b.cmp_lt(r_rt, c_kh)
                h_ok = b.land(h_ok, r_ok)
            x_h = b.mul(hi, params["p_X_stride_hi"])
            x_row = b.add(x_n, x_h)
            x_row_b = b.mul(x_row, c2)
            x_bases.append(b.select(h_ok, x_row_b, far))
        head0 = _issue_x(x_bases, c0, 0, HC) if HC else []
        NH = len(head0)
        if spec.prefetch:
            pend0 = _issue_dy(dy_base, c0)
            pend0 += _issue_x(x_bases, c0, HC, XSPAN)
            it = (
                [(f"dwa{i}_k{k}", a) for k, a in enumerate(accs)]
                + [(f"dwh{i}_k{k}", v) for k, v in enumerate(head0)]
                + [(f"dwp{i}_k{k}", v) for k, v in enumerate(pend0)]
            )
            loop = b.scf_for_iter(c0, n_chunks, c1, it, iv_name=f"dwj{i}")
            with loop as (j, carried):
                cur = list(carried[:NA])
                head = list(carried[NA : NA + NH])
                pend = list(carried[NA + NH :])
                j1 = b.add(j, c1)
                nxt = _issue_dy(dy_base, j1)
                nxt += _issue_x(x_bases, j1, HC, XSPAN)
                spans = _spans(head, pend[V:])
                cur = _fma(cur, pend[:V], spans)
                b.scf_yield(*cur, *(_next_head(spans) if HC else []), *nxt)
        else:
            it = [(f"dwa{i}_k{k}", a) for k, a in enumerate(accs)] + [
                (f"dwh{i}_k{k}", v) for k, v in enumerate(head0)
            ]
            loop = b.scf_for_iter(c0, n_chunks, c1, it, iv_name=f"dwj{i}")
            with loop as (j, carried):
                cur = list(carried[:NA])
                head = list(carried[NA:])
                dy_vecs = _issue_dy(dy_base, j)
                spans = _spans(head, _issue_x(x_bases, j, HC, XSPAN))
                cur = _fma(cur, dy_vecs, spans)
                b.scf_yield(*cur, *(_next_head(spans) if HC else []))
        accs = list(loop.results)[:NA]

    # ---- epilogue: LDS reduce over the waves, then coalesced replica atomics.
    # Wave w stores its taps at [w][r * KW + s][lane * CPL + e]; tap row r is
    # owned by wave group r // RC, so a tap sums that group's ROWW row waves.
    TILE = KK * BLOCK_CH
    lds = b.smem_alloc(F32, [1, WAVES * TILE], name_hint="dw_red")
    c_tile = b.const_i32(TILE)
    w_base = b.mul(wave_id, c_tile)
    lane_off = b.mul(lane, c_cpl)
    c_row_stride = b.const_i32(KW * BLOCK_CH)
    for rr in range(RC):
        if rr:
            c_rr = b.const_i32(rr)
            r_rt = b.add(r_first, c_rr)
        else:
            r_rt = r_first
        r_off = b.mul(r_rt, c_row_stride)
        r_base = b.add(w_base, r_off)
        row_base = b.add(r_base, lane_off)
        r_ok = None
        if RC * RS != KH:
            c_kh = b.const_i32(KH)
            r_ok = b.cmp_lt(r_rt, c_kh)
        for s in range(KW):
            for e in range(CPL):
                c_se = b.const_i32(s * BLOCK_CH + e)
                idx = b.add(row_base, c_se)
                val = b.vec_pack([accs[(rr * KW + s) * CPL + e]], F32)
                if r_ok is None:
                    b.smem_store_vN(lds, [c0, idx], val, 1)
                else:
                    with b.scf_if(r_ok):
                        b.smem_store_vN(lds, [c0, idx], val, 1)
    b.sync_lds_only()
    c_r = b.const_i32(spec.ws_replicas)
    rep = b.mod(by, c_r)
    c_c = params["p_groups"]
    rep_c = b.mul(rep, c_c)
    c_kk = b.const_i32(KK)
    c_kw = b.const_i32(KW)
    c_block_ch2 = b.const_i32(BLOCK_CH)
    c4 = b.const_i32(4)
    for k0 in range(0, TILE, THREADS):
        if k0:
            c_k0 = b.const_i32(k0)
            el = b.add(tid, c_k0)
        else:
            el = tid
        cl = b.div(el, c_kk)
        rs = b.mod(el, c_kk)
        own = None
        if RS > 1:
            r_tap = b.div(rs, c_kw)
            own = b.div(r_tap, c_rc)
        tap = b.mul(rs, c_block_ch2)
        tap_cl = b.add(tap, cl)
        tot = None
        for w in range(ROWW):
            if own is not None:
                c_w = b.const_i32(w * RS)
                slot = b.add(c_w, own)
            else:
                slot = b.const_i32(w)
            slot_off = b.mul(slot, c_tile)
            idx = b.add(slot_off, tap_cl)
            ld = b.smem_load_vN(lds, c0, idx, n=1, dtype=F32)
            val = b.vec_extract(ld, 0)
            tot = val if tot is None else b.fadd(tot, val)
        c_g = b.add(ch_chunk, cl)
        ok = b.cmp_lt(c_g, c_c)
        if TILE % THREADS:
            c_tile_n = b.const_i32(TILE)
            in_tile = b.cmp_lt(el, c_tile_n)
            ok = b.land(ok, in_tile)
        slab_c = b.add(rep_c, c_g)
        slab_off = b.mul(slab_c, c_kk)
        off = b.add(slab_off, rs)
        byte = b.mul(off, c4)
        with b.scf_if(ok):
            b.buffer_atomic_fadd_f32(d_rsrc, byte, c0, tot, cachepolicy=cpol)
    return b.kernel


@dataclass(frozen=True)
class DirectTransposeWeightsDgradSpec:
    """Spec for :func:`build_direct_transpose_weights_dgrad`.

    ``runtime_channels``: read the per-group channel counts from two extra
    kernargs (:data:`DIRECT_WEIGHT_TRANSFORM_RTC_ARGS`) instead of baking
    them, so one binary per filter serves every channel count.
    """

    problem: "DirectConvProblem"
    runtime_channels: bool = False
    # WIP: 64 x 64 (k, c) tiles through LDS, 16-byte loads and stores
    # (runtime channels; cpg and kpg multiples of 8)
    tiled: bool = False

    def __post_init__(self) -> None:
        # Every flag is refused unless it is exactly a bool: read by
        # truthiness, "false" would name and build the flag-on kernel.
        require_annotated_bool_fields(self)


@dataclass(frozen=True)
class DirectReorganizeWeightsSpec:
    """Spec for :func:`build_direct_reorganize_weights`.

    ``runtime_channels`` as for :class:`DirectTransposeWeightsDgradSpec`; the
    K-atom and M-tile counts of the output layout are then derived in-kernel
    from the runtime channel counts.
    """

    problem: "DirectConvProblem"
    fold_k32: bool = False
    runtime_channels: bool = False


# Extra i32 kernargs of the runtime-channel weight transforms, after A, D,
# A_bytes and D_bytes: the per-group channel counts of the *original* dgrad
# problem (cpg = dX channels, kpg = dY channels per group).
DIRECT_WEIGHT_TRANSFORM_RTC_ARGS = ("p_cpg", "p_kpg")


@dataclass(frozen=True)
class DirectCoalescedWeightsDgradSpec:
    """Spec for :func:`build_direct_coalesced_weights_dgrad`."""

    problem: "DirectConvProblem"


@dataclass(frozen=True)
class DirectMfmaDgradSpec:
    """Spec for :func:`build_direct_mfma_dgrad`; wraps a fprop spec."""

    problem: "DirectConvSpec"


def _xform_dtype_tag(dtype: str) -> str:
    """Kernel-name tag of a dgrad weight-transform copy kernel's dtype.

    The transforms only move elements, so ``"fp32"`` and ``"tf32"`` share one
    binary (``_f32``); fp16 / bf16 keep their untagged names.
    """
    return "_f32" if _is_f32_storage(dtype) else ""


def _check_tiled_transpose(spec: "DirectTransposeWeightsDgradSpec") -> None:
    """The tiled transpose's contract: runtime channels, 16-bit elements, and
    cpg / kpg multiples of 8 (16-byte granules; an off count would store across
    the next row and race with the neighbouring thread's writes)."""
    p = spec.problem
    if not spec.runtime_channels or p.dtype not in ("fp16", "bf16"):
        raise ValueError(
            "tiled dgrad filter transpose needs runtime channels and fp16/bf16"
        )
    if p.cpg % 8 or p.kpg % 8:
        raise ValueError(
            "tiled dgrad filter transpose needs cpg and kpg to be multiples "
            f"of 8 (got cpg={p.cpg}, kpg={p.kpg})"
        )


def build_direct_transpose_weights_dgrad(
    spec: "DirectTransposeWeightsDgradSpec", arch: str = "gfx950"
) -> "KernelDef":
    """Transpose W from [total_K, KH, KW, cpg] to [total_C, KH, KW, kpg] with
    spatial flip: ``W_T[c, r', s', k] = W[k, KH-1-r', KW-1-s', c]`` per group.

    After transposition the fprop streaming MFMA kernel can be called unchanged
    with dY as the "input" and W_T as the "weight".

    Tensor roles:
      A param — W:   source weights,     shape [total_K, KH, KW, cpg]
      D param — W_T: transposed weights, shape [total_C, KH, KW, kpg]

    Grid: (KH * KW * groups, ceil(kpg / 64), ceil(cpg / 64))
    Block: (64, 1, 1)
    """
    if spec.tiled:
        _check_tiled_transpose(spec)
        return _build_transpose_weights_dgrad_tiled(spec)
    p = spec.problem
    io_type = _io_type(p.dtype)
    BLOCK = 64
    RTC = spec.runtime_channels

    rtc_tag = "_rtc" if RTC else ""
    b = IRBuilder(
        f"direct_transpose_weights_dgrad_{p.short()}{rtc_tag}{_xform_dtype_tag(p.dtype)}"
    )
    b.kernel.attrs["max_workgroup_size"] = BLOCK

    A = b.param("A", PtrType(io_type, "global"), noalias=True, readonly=True, align=16)
    D = b.param("D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16)
    A_bytes = b.param("A_bytes", I32)
    D_bytes = b.param("D_bytes", I32)
    if RTC:
        rtc_cpg = b.param(DIRECT_WEIGHT_TRANSFORM_RTC_ARGS[0], I32)
        rtc_kpg = b.param(DIRECT_WEIGHT_TRANSFORM_RTC_ARGS[1], I32)

    c0 = b.const_i32(0)
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))  # bytes per element
    oob_sentinel = b.const_i32((1 << 31) - 1)

    tid = b.thread_id_x()

    # Grid:
    #   bx = flat (group * KH * KW) index:  g = bx // (KH*KW),  rs = bx % (KH*KW)
    #   by = k tile: k_in_g = by*64 + lane
    #   bz = c tile: c_in_g = bz*64 + some offset (here bz not used; tid covers c)
    # Simpler: bx = (group, r', s') flattened, by = k_in_g tile, bz = c_in_g tile.
    bx = b.block_id_x()
    by = b.block_id_y()
    bz = b.block_id_z()

    n_rs = p.KH * p.KW
    c_KH = b.const_i32(p.KH)
    c_KW = b.const_i32(p.KW)
    c_n_rs = b.const_i32(n_rs)

    grp = b.div(bx, c_n_rs)
    rs = b.mod(bx, c_n_rs)
    r_prime = b.div(rs, c_KW)
    s_prime = b.mod(rs, c_KW)
    # Flipped filter positions.
    r_flip = b.sub(b.const_i32(p.KH - 1), r_prime)
    s_flip = b.sub(b.const_i32(p.KW - 1), s_prime)

    k_in_g = b.add(b.mul(by, b.const_i32(BLOCK)), tid)
    c_in_g = bz  # one c per block in z-dim (scalar dispatch)

    if RTC:
        c_kpg, c_cpg = rtc_kpg, rtc_cpg
        k_abs = b.add(b.mul(grp, c_kpg), k_in_g)
        c_abs = b.add(b.mul(grp, c_cpg), c_in_g)
        k_ok = b.cmp_lt(k_in_g, c_kpg)
        c_ok = b.cmp_lt(c_in_g, c_cpg)
    else:
        k_abs = b.add(b.mul(grp, b.const_i32(p.kpg)), k_in_g)
        c_abs = b.add(b.mul(grp, b.const_i32(p.cpg)), c_in_g)

        k_ok = b.cmp_lt(k_in_g, b.const_i32(p.kpg))
        c_ok = b.cmp_lt(c_in_g, b.const_i32(p.cpg))
    valid = b.land(k_ok, c_ok)

    # Source: W[k_abs, r_flip, s_flip, c_in_g]
    if RTC:
        src_desc = _krsc_descriptor_dynamic(b, "A", ("k", "r", "s", "c"), c_cpg, p)
    else:
        src_desc = TensorDescriptor.naive(
            "A",
            lengths=[p.total_k, p.KH, p.KW, p.cpg],
            coord_names=("k", "r", "s", "c"),
        )
    src_off, _ = src_desc.offset(b, k=k_abs, r=r_flip, s=s_flip, c=c_in_g)
    src_safe = b.select(valid, b.mul(src_off, c_half_bytes), oob_sentinel)
    a_rsrc = b.buffer_rsrc(A, A_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)
    if _is_f32_storage(p.dtype):
        val = b.buffer_load_vN(a_rsrc, src_safe, c0, F32, 1)
    elif p.dtype == "bf16":
        val = b.buffer_load_bf16(a_rsrc, src_safe, c0)
    else:
        val = b.buffer_load_f16(a_rsrc, src_safe, c0)

    # Destination: W_T[c_abs, r', s', k_in_g]
    if RTC:
        dst_desc = _krsc_descriptor_dynamic(b, "D", ("c", "r", "s", "k"), c_kpg, p)
    else:
        dst_desc = TensorDescriptor.naive(
            "D",
            lengths=[p.total_c, p.KH, p.KW, p.kpg],
            coord_names=("c", "r", "s", "k"),
        )
    dst_off, _ = dst_desc.offset(b, c=c_abs, r=r_prime, s=s_prime, k=k_in_g)
    dst_safe = b.select(valid, b.mul(dst_off, c_half_bytes), oob_sentinel)
    if _is_f32_storage(p.dtype):
        b.buffer_store_vN_f32(d_rsrc, dst_safe, c0, val, 1)
    elif p.dtype == "bf16":
        b.buffer_store_bf16(d_rsrc, dst_safe, c0, val)
    else:
        b.buffer_store_f16(d_rsrc, dst_safe, c0, val)

    return b.kernel


def _build_transpose_weights_dgrad_tiled(
    spec: "DirectTransposeWeightsDgradSpec",
) -> "KernelDef":
    """WIP: :func:`build_direct_transpose_weights_dgrad` (runtime channels)
    by 64 x 64 (k, c) tiles of one (group, r', s'): 16-byte loads of W rows
    into LDS, then each thread gathers 8 k of one c and stores them as one
    16-byte W_T granule. cpg and kpg must be multiples of 8.

    Grid: (groups * KH * KW, ceil(kpg / 64), ceil(cpg / 64)); block 256.
    """
    p = spec.problem
    io_type = _io_type(p.dtype)
    eb = _elem_bytes(p.dtype)
    RS = p.KH * p.KW
    ROW = 72  # LDS row: 64 c + 8 pad
    # Named from what the body bakes (the filter extent and dtype): N, H, W,
    # groups and the channel counts are runtime, so one kernel serves them all.
    b = IRBuilder(
        f"direct_transpose_weights_dgrad_r{p.KH}s{p.KW}_rtc_t64"
        f"{_xform_dtype_tag(p.dtype)}"
    )
    b.kernel.attrs["max_workgroup_size"] = 256
    A = b.param("A", PtrType(io_type, "global"), noalias=True, readonly=True, align=16)
    D = b.param("D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16)
    A_bytes = b.param("A_bytes", I32)
    D_bytes = b.param("D_bytes", I32)
    cpg = b.param(DIRECT_WEIGHT_TRANSFORM_RTC_ARGS[0], I32)
    kpg = b.param(DIRECT_WEIGHT_TRANSFORM_RTC_ARGS[1], I32)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0 = ci(0)
    oob = ci((1 << 31) - 1)
    tid = b.thread_id_x()
    bx, k0, cc0 = (
        b.block_id_x(),
        b.mul(b.block_id_y(), ci(64)),
        b.mul(b.block_id_z(), ci(64)),
    )
    grp, rs = b.div(bx, ci(RS)), b.mod(bx, ci(RS))
    rf = b.sub(ci(RS - 1), rs)  # flipped (r, s) = (KH-1-r', KW-1-s'), flattened
    a_rsrc = b.buffer_rsrc(A, A_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)
    lds = b.smem_alloc(io_type, [1, 64 * ROW], name_hint="wtr_tile")
    n = 16 // eb
    for h in range(2):
        g = b.add(tid, ci(256 * h))
        row, gc = b.div(g, ci(8)), b.mod(g, ci(8))
        k, c = b.add(k0, row), b.add(cc0, b.mul(gc, ci(8)))
        ok = b.land(b.cmp_lt(k, kpg), b.cmp_lt(c, cpg))
        src = b.add(b.mul(b.add(b.mul(b.add(b.mul(grp, kpg), k), ci(RS)), rf), cpg), c)
        v = b.buffer_load_vN(
            a_rsrc, b.select(ok, b.mul(src, ci(eb)), oob), c0, io_type, n
        )
        b.smem_store_vN(lds, [c0, b.add(b.mul(row, ci(ROW)), b.mul(gc, ci(8)))], v, n)
    b.s_waitcnt(lgkmcnt=0)
    b.s_barrier_bare()
    for h in range(2):
        g = b.add(tid, ci(256 * h))
        crow, kg = b.div(g, ci(8)), b.mod(g, ci(8))
        vals = []
        for j in range(8):
            e = b.smem_load_vN(
                lds,
                c0,
                b.add(b.mul(b.add(b.mul(kg, ci(8)), ci(j)), ci(ROW)), crow),
                dtype=io_type,
                n=1,
            )
            vals.append(b.vec_extract(e, 0))
        v = b.vec_pack(vals, io_type)
        c, k = b.add(cc0, crow), b.add(k0, b.mul(kg, ci(8)))
        ok = b.land(b.cmp_lt(c, cpg), b.cmp_lt(k, kpg))
        dst = b.add(b.mul(b.add(b.mul(b.add(b.mul(grp, cpg), c), ci(RS)), rs), kpg), k)
        _buf_store_vN(
            b, p.dtype, d_rsrc, b.select(ok, b.mul(dst, ci(eb)), oob), c0, v, 4
        )
    return b.kernel


def _krsc_descriptor_dynamic(b: IRBuilder, name: str, coords, inner: Value, p):
    """``[rows, KH, KW, inner]`` with a runtime innermost extent: strides
    ``[KH*KW*inner, KW*inner, inner, 1]``."""
    return DynamicTensorDescriptor.create(
        name,
        coord_names=list(coords),
        strides=[
            b.mul(inner, b.const_i32(p.KH * p.KW)),
            b.mul(inner, b.const_i32(p.KW)),
            inner,
            b.const_i32(1),
        ],
    )


def direct_dgrad_workspace_bytes(problem: "DirectConvProblem") -> int:
    """Bytes for the old (non-coalesced) transposed-weight workspace."""
    return (
        problem.total_c
        * problem.KH
        * problem.KW
        * problem.kpg
        * _elem_bytes(problem.dtype)
    )


def direct_dgrad_coalesced_workspace_bytes(
    problem: "DirectConvProblem", waves_k: int = 1, fold_k32: bool = False
) -> int:
    """Bytes for the coalesced weight workspace used by the MFMA dgrad with preloading.

    Layout: [groups, KH, KW, N_K_ATOMS, N_M_TILES, 64, 4] fp16 where:
      N_K_ATOMS = ceil(kpg / 16)  (kpg of original problem = cpg of transposed)
      N_M_TILES = ceil(cpg / 16)  (cpg of original problem = kpg of transposed)
      64  = one wave (lane dimension, coalesced)
      4   = one MFMA A-operand slot (4 consecutive halves per lane per atom)

    Each (r,s,atom,m) block of 64×4=256 halves is loaded coalesced by one wave.
    """
    p = problem
    K_ATOM_SZ = 32 if fold_k32 else 16
    ELEMS_PER_LANE = 8 if fold_k32 else 4
    if fold_k32 and p.kpg % 32 != 0:
        raise ValueError(
            f"DirectConvSpec fold_k32 requires cpg to be a multiple of 32 (got {p.kpg})"
        )
    N_K_ATOMS = (
        p.kpg + K_ATOM_SZ - 1
    ) // K_ATOM_SZ  # ceil; kpg_orig = cpg of transposed fprop
    N_M_TILES = (p.cpg + 15) // 16  # cpg_orig = kpg of transposed fprop
    return (
        p.groups
        * p.KH
        * p.KW
        * N_K_ATOMS
        * N_M_TILES
        * 64
        * ELEMS_PER_LANE
        * _elem_bytes(p.dtype)
    )


def build_direct_reorganize_weights(
    spec: "DirectReorganizeWeightsSpec", arch: str = "gfx950"
) -> "KernelDef":
    """Reorganize W_T[total_C, KH, KW, kpg] → W_coa[blocks, 64, 4] for coalesced preload.

    This is the SECOND pass (after ``build_direct_transpose_weights_dgrad``).
    It reads from the simple W_T format where kpg is the last (contiguous)
    dimension, giving perfectly contiguous vec4 reads per lane.  The output
    W_coa is organised so that consecutive lanes write to consecutive positions
    (stride = 4 halves = 8 bytes between lanes) → fully coalesced stores.

    After this kernel the compute-kernel preload reads W_coa at
    ``block_idx * 256 + lane_id * 4``.  All 64 lanes issue a single coalesced
    256-half (512-byte) read per (r, s, atom, m) triplet.

    Source access pattern (reading W_T):
      lane l = c4*16 + q_in_lane reads W_T[m*16+q_in_lane, r', s', atom*16+c4*4 .. +3]
      → 4 CONTIGUOUS halves along kpg (last dim of W_T) ✓
    Destination pattern (writing W_coa):
      lane l writes to W_coa[bx*256 + l*4 .. l*4+3]
      → stride 4 halves between consecutive l → coalesced ✓

    Grid: (groups * KH * KW * N_K_ATOMS * N_M_TILES, 1, 1)
    Block: (64, 1, 1)
    """
    p = spec.problem
    fold_k32 = spec.fold_k32
    K_ATOM_SZ = 32 if fold_k32 else 16
    ELEMS_PER_LANE = 8 if fold_k32 else 4
    if fold_k32 and p.kpg % 32 != 0:
        raise ValueError(
            f"DirectConvSpec fold_k32 requires cpg to be a multiple of 32 (got {p.kpg})"
        )
    N_K_ATOMS = (p.kpg + K_ATOM_SZ - 1) // K_ATOM_SZ  # ceil; matches workspace sizing
    N_M_TILES = (p.cpg + 15) // 16  # cpg = kpg of transposed fprop
    WAVE = 64
    RTC = spec.runtime_channels

    rtc_tag = "_rtc" if RTC else ""
    b = IRBuilder(
        f"direct_reorg_wt{'32' if fold_k32 else ''}_{p.short()}{rtc_tag}"
        f"{_xform_dtype_tag(p.dtype)}"
    )
    b.kernel.attrs["max_workgroup_size"] = WAVE

    io_type = _io_type(p.dtype)
    A = b.param("A", PtrType(io_type, "global"), noalias=True, readonly=True, align=16)
    D = b.param("D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16)
    A_bytes = b.param("A_bytes", I32)
    D_bytes = b.param("D_bytes", I32)
    if RTC:
        rtc_cpg = b.param(DIRECT_WEIGHT_TRANSFORM_RTC_ARGS[0], I32)
        rtc_kpg = b.param(DIRECT_WEIGHT_TRANSFORM_RTC_ARGS[1], I32)

    c0 = b.const_i32(0)
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))  # bytes per element
    oob_sentinel = b.const_i32((1 << 31) - 1)

    tid = b.thread_id_x()
    bx = b.block_id_x()

    if RTC:
        return _reorganize_weights_rtc_body(
            b,
            p,
            K_ATOM_SZ=K_ATOM_SZ,
            ELEMS_PER_LANE=ELEMS_PER_LANE,
            A=A,
            D=D,
            A_bytes=A_bytes,
            D_bytes=D_bytes,
            c_cpg=rtc_cpg,
            c_kpg=rtc_kpg,
            c0=c0,
            c_half_bytes=c_half_bytes,
            oob_sentinel=oob_sentinel,
            tid=tid,
            bx=bx,
        )

    n_per_group = p.KH * p.KW * N_K_ATOMS * N_M_TILES
    grp = b.div(bx, b.const_i32(n_per_group))
    rem = b.mod(bx, b.const_i32(n_per_group))
    r_prime = b.div(rem, b.const_i32(p.KW * N_K_ATOMS * N_M_TILES))
    rem2 = b.mod(rem, b.const_i32(p.KW * N_K_ATOMS * N_M_TILES))
    s_prime = b.div(rem2, b.const_i32(N_K_ATOMS * N_M_TILES))
    rem3 = b.mod(rem2, b.const_i32(N_K_ATOMS * N_M_TILES))
    atom_idx = b.div(rem3, b.const_i32(N_M_TILES))
    m_idx = b.mod(rem3, b.const_i32(N_M_TILES))

    q_in_lane = b.mod(tid, b.const_i32(16))
    c4 = b.div(tid, b.const_i32(16))

    # W_T layout: [total_C = p.cpg, KH, KW, kpg = p.kpg]
    # kpg is the last dim → the 4 elements per lane ARE contiguous.
    a_rsrc = b.buffer_rsrc(A, A_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    wt_desc = TensorDescriptor.naive(
        "A",
        lengths=[p.cpg, p.KH, p.KW, p.kpg],
        coord_names=("k_new", "r", "s", "c_new"),
    )
    k_new_val = b.add(
        b.mul(grp, b.const_i32(p.cpg)),
        b.add(b.mul(m_idx, b.const_i32(16)), q_in_lane),
    )
    src_ok = b.land(
        b.cmp_lt(b.add(b.mul(m_idx, b.const_i32(16)), q_in_lane), b.const_i32(p.cpg)),
        b.cmp_lt(
            b.add(
                b.mul(atom_idx, b.const_i32(K_ATOM_SZ)),
                b.mul(c4, b.const_i32(ELEMS_PER_LANE)),
            ),
            b.const_i32(p.kpg),
        ),
    )
    # c_new_base: start of this lane's K-slice within the current atom.
    # fold_k32: c4 selects groups of ELEMS_PER_LANE=8; fold_k16: groups of 4.
    # W_T's last dim is the *per-group* kpg (the transpose kernel writes
    # W_T[c_abs, r', s', k_in_g]), so the group is already folded into k_new
    # and must not be added here again.
    c_new_base = b.add(
        b.mul(atom_idx, b.const_i32(K_ATOM_SZ)),
        b.mul(c4, b.const_i32(ELEMS_PER_LANE)),
    )
    src_off, _ = wt_desc.offset(
        b, k_new=k_new_val, r=r_prime, s=s_prime, c_new=c_new_base
    )
    safe_src = b.select(src_ok, b.mul(src_off, c_half_bytes), oob_sentinel)
    # Load ELEMS_PER_LANE consecutive elements (ELEMS_PER_LANE // 2 dwords for
    # 16-bit storage, ELEMS_PER_LANE for fp32).
    val = _load_elems(b, p.dtype, a_rsrc, safe_src, c0, ELEMS_PER_LANE)

    # Destination: stride ELEMS_PER_LANE between consecutive lanes → coalesced.
    # Every lane stores -- zeros where the source is out of range (partial
    # K-atom or M-tile). The main kernel zero-masks only the dY operand of a
    # partial K-atom, so a lane left unwritten here would feed whatever the
    # workspace held (NaN included) into the MFMA as 0 * garbage.
    dst_off = b.add(
        b.mul(bx, b.const_i32(WAVE * ELEMS_PER_LANE)),
        b.mul(tid, b.const_i32(ELEMS_PER_LANE)),
    )
    val = b.select(src_ok, val, b.zero_vec(io_type, ELEMS_PER_LANE))
    _store_elems(
        b, p.dtype, d_rsrc, b.mul(dst_off, c_half_bytes), c0, val, ELEMS_PER_LANE
    )

    return b.kernel


def _reorganize_weights_rtc_body(
    b: IRBuilder,
    p,
    *,
    K_ATOM_SZ: int,
    ELEMS_PER_LANE: int,
    A: Value,
    D: Value,
    A_bytes: Value,
    D_bytes: Value,
    c_cpg: Value,
    c_kpg: Value,
    c0: Value,
    c_half_bytes: Value,
    oob_sentinel: Value,
    tid: Value,
    bx: Value,
) -> "KernelDef":
    """The runtime-channel body of :func:`build_direct_reorganize_weights`.

    Same W_T -> W_coa mapping (the W_T column is the K slice within the
    group's row), with the K-atom and M-tile counts of the W_coa layout
    derived from the runtime channel counts (``ceil(kpg / K_ATOM_SZ)``
    and ``ceil(cpg / 16)``, the counts the compute pass is built for). Lanes
    past the channel tails still store: their load is redirected out of
    bounds and returns zero, so the workspace tail is zero-filled and the
    compute pass can multiply a partial last K-atom without masking it.
    """
    WAVE = 64
    n_k_atoms = b.div(b.add(c_kpg, b.const_i32(K_ATOM_SZ - 1)), b.const_i32(K_ATOM_SZ))
    n_m_tiles = b.div(b.add(c_cpg, b.const_i32(15)), b.const_i32(16))
    n_am = b.mul(n_k_atoms, n_m_tiles)
    n_s_am = b.mul(b.const_i32(p.KW), n_am)
    n_per_group = b.mul(b.const_i32(p.KH), n_s_am)
    grp = b.div(bx, n_per_group)
    rem = b.mod(bx, n_per_group)
    r_prime = b.div(rem, n_s_am)
    rem2 = b.mod(rem, n_s_am)
    s_prime = b.div(rem2, n_am)
    rem3 = b.mod(rem2, n_am)
    atom_idx = b.div(rem3, n_m_tiles)
    m_idx = b.mod(rem3, n_m_tiles)

    q_in_lane = b.mod(tid, b.const_i32(16))
    c4 = b.div(tid, b.const_i32(16))

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # W_T[total_C, KH, KW, kpg]: (k_new, r, s, c_new) with c_new innermost.
    wt_desc = _krsc_descriptor_dynamic(b, "A", ("k_new", "r", "s", "c_new"), c_kpg, p)
    m_row = b.add(b.mul(m_idx, b.const_i32(16)), q_in_lane)
    k_slice = b.add(
        b.mul(atom_idx, b.const_i32(K_ATOM_SZ)),
        b.mul(c4, b.const_i32(ELEMS_PER_LANE)),
    )
    src_ok = b.land(b.cmp_lt(m_row, c_cpg), b.cmp_lt(k_slice, c_kpg))
    # The group selects the W_T row; within a row the kpg channels of that
    # group start at 0, so the column is the K slice alone.
    k_new_val = b.add(b.mul(grp, c_cpg), m_row)
    src_off, _ = wt_desc.offset(b, k_new=k_new_val, r=r_prime, s=s_prime, c_new=k_slice)
    safe_src = b.select(src_ok, b.mul(src_off, c_half_bytes), oob_sentinel)
    val = _load_elems(b, p.dtype, a_rsrc, safe_src, c0, ELEMS_PER_LANE)

    dst_off = b.add(
        b.mul(bx, b.const_i32(WAVE * ELEMS_PER_LANE)),
        b.mul(tid, b.const_i32(ELEMS_PER_LANE)),
    )
    _store_elems(
        b, p.dtype, d_rsrc, b.mul(dst_off, c_half_bytes), c0, val, ELEMS_PER_LANE
    )
    return b.kernel


def build_direct_coalesced_weights_dgrad(
    spec: "DirectCoalescedWeightsDgradSpec", arch: str = "gfx950"
) -> "KernelDef":
    """Build a weight-transpose kernel that writes W in the coalesced MFMA preload format.

    Layout W_coalesced[groups, KH, KW, N_K_ATOMS, N_M_TILES, 64, 4] fp16:
      W_coa[g, r', s', atom, m, lane_id, elem] =
          W[g*kpg + m*16 + (lane_id%16), KH-1-r', KW-1-s', g*cpg + atom*16 + (lane_id//16)*4 + elem]

    The lane-index encodes both the M-tile row (q_in_lane = lane_id % 16) and the
    K-chunk within the atom (c4 = lane_id // 16, selecting 4 elements).  With this
    layout, weight preloading in the compute kernel is perfectly coalesced: all 64
    lanes of one wave issue a contiguous 512-byte read per (r', s', atom, m) triplet
    (stride = 4 halves = 8 bytes between consecutive lanes).

    Grid: (groups * KH * KW * N_K_ATOMS * N_M_TILES, 1, 1)
    Block: (64, 1, 1)
    """
    p = spec.problem
    N_K_ATOMS = (p.kpg + 15) // 16  # kpg_orig → cpg of transposed fprop
    N_M_TILES = (p.cpg + 15) // 16  # cpg_orig → kpg of transposed fprop
    WAVE = 64

    b = IRBuilder(f"direct_coa_wt_dgrad_{p.short()}{_xform_dtype_tag(p.dtype)}")
    b.kernel.attrs["max_workgroup_size"] = WAVE

    io_type = _io_type(p.dtype)
    # A = W source, D = W_coalesced destination
    A = b.param("A", PtrType(io_type, "global"), noalias=True, readonly=True, align=16)
    D = b.param("D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16)
    A_bytes = b.param("A_bytes", I32)
    D_bytes = b.param("D_bytes", I32)

    c0 = b.const_i32(0)
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))  # bytes per element
    oob_sentinel = b.const_i32((1 << 31) - 1)

    tid = b.thread_id_x()  # 0..63 = lane_id

    # Decode bx → (group, r', s', atom, m).
    bx = b.block_id_x()
    n_per_group = p.KH * p.KW * N_K_ATOMS * N_M_TILES
    c_npg = b.const_i32(n_per_group)
    grp = b.div(bx, c_npg)
    rem = b.mod(bx, c_npg)
    c_KW = b.const_i32(p.KW)
    c_natoms = b.const_i32(N_K_ATOMS)
    c_nmtiles = b.const_i32(N_M_TILES)
    r_prime = b.div(rem, b.const_i32(p.KW * N_K_ATOMS * N_M_TILES))
    rem2 = b.mod(rem, b.const_i32(p.KW * N_K_ATOMS * N_M_TILES))
    s_prime = b.div(rem2, b.const_i32(N_K_ATOMS * N_M_TILES))
    rem3 = b.mod(rem2, b.const_i32(N_K_ATOMS * N_M_TILES))
    atom_idx = b.div(rem3, c_nmtiles)
    m_idx = b.mod(rem3, c_nmtiles)

    # Flipped filter positions.
    r_flip = b.sub(b.const_i32(p.KH - 1), r_prime)
    s_flip = b.sub(b.const_i32(p.KW - 1), s_prime)

    # Lane decomposition: lane_id = c4*16 + q_in_lane
    q_in_lane = b.mod(tid, b.const_i32(16))
    c4 = b.div(tid, b.const_i32(16))

    # Source W[g*kpg + m*16 + q_in_lane, r_flip, s_flip, g*cpg + atom*16 + c4*4 + e]
    # Source descriptor in KRSC: [total_k, KH, KW, cpg]
    src_desc = TensorDescriptor.naive(
        "A",
        lengths=[p.total_k, p.KH, p.KW, p.cpg],
        coord_names=("k", "r", "s", "c"),
    )
    # For dgrad: W_T[k_new=c_orig, r', s', c_new=k_orig]
    #   = W_orig[k_orig=c_new, KH-1-r', KW-1-s', c_orig=k_new]
    # k_orig (first dim of W_orig, size kpg_orig=p.kpg) = atom*16 + c4*4 (K-reduction)
    # c_orig (last  dim of W_orig, size cpg_orig=p.cpg) = m*16 + q_in_lane (M-tile)
    k_src = b.add(
        b.mul(grp, b.const_i32(p.kpg)),
        b.add(b.mul(atom_idx, b.const_i32(16)), b.mul(c4, b.const_i32(4))),
    )
    c_src = b.add(
        b.mul(grp, b.const_i32(p.cpg)),
        b.add(b.mul(m_idx, b.const_i32(16)), q_in_lane),
    )
    a_rsrc = b.buffer_rsrc(A, A_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # Validity: k_orig must be < total_k, c_orig must be < cpg.
    k_ok = b.land(
        b.cmp_lt(
            b.add(b.mul(atom_idx, b.const_i32(16)), b.mul(c4, b.const_i32(4))),
            b.const_i32(p.kpg),
        ),
        b.cmp_lt(b.add(b.mul(m_idx, b.const_i32(16)), q_in_lane), b.const_i32(p.cpg)),
    )
    src_off, _ = src_desc.offset(b, k=k_src, r=r_flip, s=s_flip, c=c_src)
    safe_src = b.select(k_ok, b.mul(src_off, c_half_bytes), oob_sentinel)
    val = _load_elems(b, p.dtype, a_rsrc, safe_src, c0, 4)

    # Destination: W_coa[bx * WAVE * 4 + tid * 4]  (coalesced: tid*4 stride)
    dst_off = b.add(
        b.mul(bx, b.const_i32(WAVE * 4)),
        b.mul(tid, b.const_i32(4)),
    )
    safe_dst = b.select(k_ok, b.mul(dst_off, c_half_bytes), oob_sentinel)
    _store_elems(b, p.dtype, d_rsrc, safe_dst, c0, val, 4)

    return b.kernel


def build_direct_mfma_dgrad(
    spec: "DirectMfmaDgradSpec", arch: str = "gfx950"
) -> "Tuple[KernelDef, KernelDef]":
    """Build the two kernels for the MFMA dgrad pipeline.

    Returns ``(transpose_kernel, fprop_kernel)`` where:
      - ``transpose_kernel`` converts W → W_T (workspace) via
        :func:`build_direct_transpose_weights_dgrad`.
      - ``fprop_kernel`` runs the unmodified MFMA streaming fprop on
        ``(dY, W_T) → dX``.  The caller passes the workspace as the
        "B" (weight) argument.

    The ``fprop_spec`` must describe the *transposed* problem:
      N = N,  H = Ho,  W = Wo  (dY spatial dimensions)
      cpg = kpg_orig,  kpg = cpg_orig  (swapped channel counts)
      KH, KW, PAD, stride = 1  (same filter, same PAD for symmetric case)

    Use :func:`make_dgrad_fprop_spec` to build the spec from the original
    conv problem automatically.
    """
    fprop_spec = spec.problem
    orig_p = fprop_spec.problem
    # Reconstruct original problem from the transposed fprop spec.
    # orig.cpg = fprop.kpg, orig.kpg = fprop.cpg,
    # orig.H = fprop.Ho (fprop streams dY rows),
    # orig.KH = fprop.KH (same filter), etc.
    # For the transpose kernel we need the ORIGINAL problem dimensions.
    # We recover them: original cpg = fprop.kpg, kpg = fprop.cpg.
    orig_problem = DirectConvProblem(
        N=orig_p.N,
        H=orig_p.Ho,  # original H was fprop's Ho (dY height)
        W=orig_p.Wo,  # original W was fprop's Wo
        groups=orig_p.groups,
        cpg=orig_p.kpg,  # original cpg = fprop.kpg
        kpg=orig_p.cpg,  # original kpg = fprop.cpg
        KH=orig_p.KH,
        KW=orig_p.KW,
        PAD=orig_p.KH - 1 - orig_p.PAD,  # undo the PAD swap
        stride=1,
        dtype=orig_p.dtype,
    )
    transpose_kernel = build_direct_transpose_weights_dgrad(
        DirectTransposeWeightsDgradSpec(problem=orig_problem), arch=arch
    )
    fprop_kernel = build_direct_conv(fprop_spec, arch=arch)
    return transpose_kernel, fprop_kernel


def make_dgrad_fprop_spec(
    problem: "DirectConvProblem",
    block_q: int = 16,
    block_groups: int = 1,
    block_h: int = 16,
    double_buffer: bool = True,
    waves_q: int = 1,
    waves_k: int = 1,
    runtime_k_loop: bool = False,
    persistent_grid: bool = False,
    runtime_channels: bool = False,
    k_atoms: int = 0,
    m_tiles: int = 0,
    fold_k32: bool = False,
    preload_weights: bool = False,
    dgrad_fused_weights: bool = False,
    dgrad_weights_lds: bool = False,
    waves_per_eu: int = 0,
    row_guard: bool = False,
    prefetch_rows: int = 0,
    lds_only_sync: bool = False,
    waves_m: int = 1,
    lds_pad: int = 0,
    stage_out: bool = False,
    xcd_tiles: bool = False,
    row_exit: bool = False,
) -> "DirectConvSpec":
    """Build the ``DirectConvSpec`` for the transposed-fprop pass of dgrad.

    For the original conv (N, H, W, groups, cpg, kpg, KH, KW, PAD, stride=1)
    the transposed-fprop problem is:
      N = N,  H = Ho,  W = Wo,  groups = groups
      cpg_new = kpg  (MFMA K-reduction = original output channels)
      kpg_new = cpg  (MFMA output = original input channels = dX channels)
      PAD_new = KH - 1 - PAD  (for symmetric PAD=(KH-1)/2 this equals PAD)
      stride  = 1

    The weight W_T (in workspace) has shape [total_C, KH, KW, kpg] which
    matches [total_K_new, KH, KW, cpg_new] expected by the fprop kernel.

    ``block_h > 0`` enables H-tiling: each block processes ``block_h`` output
    rows, giving ``ceil(Ho/block_h)`` more blocks in the Z-grid dimension.
    H-tiling increases block count for large H: ``block_h = 16`` gives
    ``ceil(Ho/16)`` extra blocks in the Z-grid dimension.

    ``runtime_channels`` / ``k_atoms`` / ``m_tiles`` pass through to the
    spec; in the transposed problem ``k_atoms`` counts atoms of the original
    ``kpg`` and ``m_tiles`` the 16-row tiles of the original ``cpg``.

    ``dgrad_fused_weights=True`` makes the result a single-kernel dgrad: the
    kernel's ``B`` argument is the original weight ``W[K, KH, KW, cpg]`` and
    the flip / k<->c transpose happens in the kernel's prologue, so neither
    :func:`build_direct_transpose_weights_dgrad` nor a workspace is needed
    (``dgrad_weights_lds`` stages it through LDS transpose reads).
    ``preload_weights=True`` keeps the pre-pass but loads ``W_T`` once per
    wave instead of once per row (``waves_k == 1`` only). ``fold_k32``,
    ``waves_per_eu`` and ``row_guard`` pass through to the spec, as do the
    row-stream knobs ``prefetch_rows`` / ``lds_only_sync`` / ``waves_m`` /
    ``lds_pad`` / ``stage_out`` / ``xcd_tiles``.
    """
    p = problem
    assert p.stride == 1, "make_dgrad_fprop_spec requires stride=1"
    pad_new = p.KH - 1 - p.PAD

    transposed_problem = DirectConvProblem(
        N=p.N,
        H=p.Ho,
        W=p.Wo,
        groups=p.groups,
        cpg=p.kpg,  # K-reduction axis = original output channels
        kpg=p.cpg,  # output axis       = original input channels (dX)
        KH=p.KH,
        KW=p.KW,
        PAD=pad_new,
        stride=1,
        dtype=p.dtype,
    )
    return DirectConvSpec(
        problem=transposed_problem,
        name="direct_mfma_dgrad",
        block_q=block_q,
        block_groups=block_groups,
        double_buffer=double_buffer,
        block_h=block_h,
        waves_q=waves_q,
        waves_k=waves_k,
        runtime_k_loop=runtime_k_loop,
        persistent_grid=persistent_grid,
        runtime_channels=runtime_channels,
        k_atoms=k_atoms,
        m_tiles=m_tiles,
        fold_k32=fold_k32,
        preload_weights=preload_weights,
        dgrad_fused_weights=dgrad_fused_weights,
        dgrad_weights_lds=dgrad_weights_lds,
        waves_per_eu=waves_per_eu,
        row_guard=row_guard,
        prefetch_rows=prefetch_rows,
        lds_only_sync=lds_only_sync,
        waves_m=waves_m,
        lds_pad=lds_pad,
        stage_out=stage_out,
        xcd_tiles=xcd_tiles,
        row_exit=row_exit,
    )


# ---------------------------------------------------------------------------
# Scalar-FMA kernels (scalar dgrad, the depthwise family): element I/O.
#
# These kernels widen every element to f32 on load, reduce with scalar FMA and
# narrow once on store, so fp32 storage only changes the load / store form and
# the byte stride. "tf32" is served by the same exact fp32 math (TF32 permits
# reduced precision, it does not require it; there is no channel reduction for
# an MMA to take here), so one binary and one name -- the "f32" flag -- serve
# both fp32-storage dtypes. fp16 / bf16 emit exactly the ops they always did.
# ---------------------------------------------------------------------------

_SCALAR_DTYPES = ("fp16", "bf16", "fp32", "tf32")


def _scalar_dtype_reason(kernel: str, dtype) -> Optional[str]:
    """Rejection reason for a scalar-FMA kernel's ``dtype``, or None."""
    if dtype in _SCALAR_DTYPES:
        return None
    return (
        f"{kernel}: unsupported dtype {dtype!r}; expected fp16, bf16, fp32 or "
        "tf32 (fp32 and tf32 both run exact fp32 math)"
    )


def _scalar_name_flags(dtype: str) -> Dict[str, bool]:
    """Kernel-name dtype flags: ``bf16``, or ``f32`` for fp32 / tf32 storage."""
    return {"bf16": dtype == "bf16", "f32": dtype in ("fp32", "tf32")}


def _scalar_load(b: IRBuilder, dtype: str, rsrc: Value, voff: Value, soff: Value):
    """One stored element, unwidened (``cast_to_f32`` is a no-op on fp32).

    fp32 goes through the one-dword ``buffer_load_vN`` (an op both engines
    lower) rather than the scalar ``buffer_load``.
    """
    if dtype == "bf16":
        return b.buffer_load_bf16(rsrc, voff, soff)
    if dtype in ("fp32", "tf32"):
        return b.vec_extract(b.buffer_load_vN(rsrc, voff, soff, F32, 1), 0)
    return b.buffer_load_f16(rsrc, voff, soff)


def _scalar_store(
    b: IRBuilder, dtype: str, rsrc: Value, voff: Value, soff: Value, acc: Value
) -> None:
    """Store one f32 accumulator as the output element type."""
    if dtype == "bf16":
        b.buffer_store_bf16(rsrc, voff, soff, b.trunc_f32_to_bf16(acc))
    elif dtype in ("fp32", "tf32"):
        b.buffer_store_f32(rsrc, voff, soff, acc)
    else:
        b.buffer_store_f16(rsrc, voff, soff, b.trunc_f32_to_f16(acc))


# ---------------------------------------------------------------------------
# Direct grouped convolution — backward data (dgrad, scalar FMA fallback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectConvDgradSpec:
    """Direct grouped dgrad kernel: computes the input gradient dX.

    Computes::

        dX[n, hi, wi, c] = sum_{r, s, k} dY[n, ho, wo, k] * W[k, r, s, c]

    where ho = (hi + PAD - r) / stride, wo = (wi + PAD - s) / stride.

    Algorithm — per-(n, wi_tile, c_in_tile) workgroup:
      The workgroup loops over all H rows (hi_iv) and for each (r, s) tap
      reduces over all K output channels via scalar FMA.  No weight transpose
      prepass is needed: W is accessed as W[k, r, s, c_in] with a strided
      pointer step per k.

    Block geometry:
      - ``block_groups`` waves per workgroup, one group per wave.
      - ``block_q = 16`` input W positions per block.
      - Scalar FMA over K (no MFMA); supports any cpg/kpg alignment and stride >= 1.
      - Grid: (ceil(Wi / block_q), ceil(total_c / block_ch), N)
        where block_ch = block_groups * wave_size; each workgroup loops over all H.

    Supported: cpg >= 1, kpg >= 1, stride >= 1, PAD >= 0, groups divisible by block_groups.
    """

    problem: DirectConvProblem
    name: str = "direct_conv_dgrad"
    block_q: int = 16
    block_groups: int = 8
    wave_size: int = 64

    @property
    def threads_per_block(self) -> int:
        return self.block_groups * self.wave_size

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"bq{self.block_q}",
            f"bg{self.block_groups}",
            flags=_scalar_name_flags(p.dtype),
        )

    def validate(self) -> None:
        p = self.problem
        why = _scalar_dtype_reason("DirectConvDgradSpec", p.dtype)
        if why is not None:
            raise ValueError(why)
        if p.cpg < 1:
            raise ValueError(f"DirectConvDgradSpec requires cpg >= 1 (got {p.cpg})")
        if p.kpg < 1:
            raise ValueError(f"DirectConvDgradSpec requires kpg >= 1 (got {p.kpg})")
        if p.groups % self.block_groups != 0:
            raise ValueError(
                f"groups {p.groups} not divisible by block_groups {self.block_groups}"
            )


def is_valid_dgrad_spec(
    spec: DirectConvDgradSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a dgrad spec on ``arch``.

    The dgrad kernel uses scalar FMA (no MFMA), so there are no MFMA-atom
    constraints on cpg or kpg alignment.  stride > 1 is supported.  fp32 and
    tf32 storage both run exact fp32 math (one binary serves both).
    """
    why = channel_totals_reason(spec.problem)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    why = dilation_reason(p)
    if why is not None:
        return False, why
    why = _scalar_dtype_reason("DirectConvDgradSpec", p.dtype)
    if why is not None:
        return False, why
    if p.cpg < 1:
        return False, f"cpg must be >= 1 (got {p.cpg})"
    if p.kpg < 1:
        return False, f"kpg must be >= 1 (got {p.kpg})"
    if p.groups % spec.block_groups != 0:
        return (
            False,
            f"groups {p.groups} not divisible by block_groups {spec.block_groups}",
        )
    return True, "ok"


def build_direct_conv_dgrad(
    spec: DirectConvDgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for the direct grouped convolution dgrad kernel.

    Computes dX[n, hi, wi, c] = sum_{r, s, k} dY[n, ho, wo, k] * W[k, r, s, c]
    where ho = (hi + PAD - r) / stride, wo = (wi + PAD - s) / stride.

    Algorithm — scalar FMA over (r, s, k_out):
      Each thread owns one (c_in, wi) output element and reduces over all
      (r, s) filter taps and k_out output channels via scalar FMA.  This
      avoids the need for a weight-transpose prepass: W is accessed as
      W[k_out, r, s, c_in] using a strided offset per k_out step.

      dY is loaded as vec4 (4 consecutive k values) per outer k_out block
      to amortise the DRAM-load cost over the c_in reduction.  W is loaded
      as 4 individual scalar loads at stride KH*KW*cpg between k_out values.

    Tensor roles:
      A param — dY: output gradient, shape [N, Ho, Wo, total_k], NHWK
      B param — W:  weights,          shape [total_k, KH, KW, cpg], KRSC
      D param — dX: input gradient,   shape [N, H, W, total_c], NHWC

    Grid: (ceil(Wi / block_w), ceil(total_c / block_ch), N * Hi)
    Block: (block_waves * 64, 1, 1)
    """
    spec.validate()
    ok, why = is_valid_dgrad_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectConvDgradSpec for {arch}: {why}")

    p = spec.problem
    io_type = _io_type(p.dtype)
    BLOCK_W = spec.block_q  # reuse block_q field as input-W tile
    BLOCK_WAVES = spec.block_groups  # reuse block_groups as wave count per block
    WAVE = spec.wave_size
    THREADS = BLOCK_WAVES * WAVE
    BLOCK_CH = BLOCK_WAVES * WAVE  # channels per workgroup tile

    Ho = p.Ho
    Wo = p.Wo
    c_stride = p.stride

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    params = emit_direct_params(b, direction="dgrad", io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Wi = params["p_Wi"]
    # The dY extents bound the gather: an input position only receives a
    # gradient from output positions that exist, so these are runtime too.
    p_Ho = params["p_Ho"]
    p_Wo = params["p_Wo"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_total_c = params["p_total_c"]
    c_total_k = params["p_total_k"]
    # Element bytes (the name predates fp32 storage).
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))
    c_wave = b.const_i32(WAVE)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)

    # Grid: bx=Wi-tile, by=c_in-tile, bz=n.
    # Each workgroup iterates over all H rows in the scf_for below, so grid.z = N.
    bx = b.block_id_x()
    by = b.block_id_y()
    bz = b.block_id_z()
    n = bz

    wi_tile_start = b.mul(bx, b.const_i32(BLOCK_W))
    # Absolute c_in index for this thread.
    c_in = b.add(
        b.mul(by, b.const_i32(BLOCK_CH)),
        b.add(b.mul(wave_id, c_wave), lane),
    )
    c_in_ok = b.cmp_lt(c_in, c_total_c)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # dY descriptor: A[N, Ho, Wo, total_k] NHWK (k is contiguous).
    dy_desc = DynamicTensorDescriptor.create(
        "dY_nhwk_direct",
        coord_names=["n", "ho", "wo", "k"],
        strides=[
            params["p_dY_stride_n"],
            params["p_dY_stride_ho"],
            params["p_dY_stride_wo"],
            b.const_i32(1),
        ],
    )
    # W descriptor: B[total_k, KH, KW, cpg] KRSC (c is contiguous).
    b_desc = TensorDescriptor.naive(
        "B", lengths=[p.total_k, p.KH, p.KW, p.cpg], coord_names=("k", "r", "s", "c")
    )
    # dX descriptor: D[N, H, W, total_c] NHWC.
    d_desc = DynamicTensorDescriptor.create(
        "dX_nhwc_direct",
        coord_names=["n", "h", "w", "c"],
        strides=[
            params["p_dX_stride_n"],
            params["p_dX_stride_hi"],
            params["p_dX_stride_wi"],
            b.const_i32(1),
        ],
    )

    # Stride between consecutive k_out values in W (in bytes):
    #   W[k+1, r, s, c] - W[k, r, s, c] = KH*KW*cpg * elem_bytes
    k_stride_bytes = b.const_i32(p.KH * p.KW * p.cpg * _elem_bytes(p.dtype))
    c_Wi = p_Wi
    c_kpg = b.const_i32(p.kpg)
    c_st = b.const_i32(c_stride) if c_stride > 1 else None

    # Runtime H-loop: each hi iteration is self-contained.
    # A dummy i32 iter_arg threads through the loop.
    hi_loop = b.scf_for_iter(
        c0,
        p_Hi,
        c1,
        [("dg_hi_dummy", b.const_i32(0))],
        iv_name="dg_hi",
        elide_trailing_barrier=False,
    )
    with hi_loop as (hi_iv, (dummy_in,)):
        for j in range(BLOCK_W):
            wi = b.add(wi_tile_start, b.const_i32(j))
            wi_ok = b.cmp_lt(wi, c_Wi)

            acc = zero_f32

            for r_const in range(p.KH):
                hi_p_r = b.add(hi_iv, b.const_i32(p.PAD - r_const))
                if c_stride > 1:
                    ho = b.div(hi_p_r, c_st)
                    r_valid = b.land(
                        b.cmp_ge(hi_p_r, c0),
                        b.land(
                            b.cmp_eq(b.mod(hi_p_r, c_st), c0),
                            b.cmp_lt(ho, p_Ho),
                        ),
                    )
                else:
                    ho = hi_p_r
                    r_valid = b.land(b.cmp_ge(hi_p_r, c0), b.cmp_lt(ho, p_Ho))

                for s_const in range(p.KW):
                    wi_p_s = b.add(wi, b.const_i32(p.PAD - s_const))
                    if c_stride > 1:
                        wo = b.div(wi_p_s, c_st)
                        s_valid = b.land(
                            b.cmp_ge(wi_p_s, c0),
                            b.land(
                                b.cmp_eq(b.mod(wi_p_s, c_st), c0),
                                b.cmp_lt(wo, p_Wo),
                            ),
                        )
                    else:
                        wo = wi_p_s
                        s_valid = b.land(b.cmp_ge(wi_p_s, c0), b.cmp_lt(wo, p_Wo))

                    tap_valid = b.land(b.land(r_valid, s_valid), b.land(c_in_ok, wi_ok))

                    # Precompute W base offset at k_out=0 for this (r, s, c_in).
                    # W offset step per k_out: KH*KW*cpg*2 bytes (stride along k dim).
                    # c_in_in_group = c_in % cpg (c index within the filter's last dim).
                    c_in_in_grp = b.mod(c_in, b.const_i32(p.cpg))
                    # Determine group: group = c_in // cpg → k_out base = group * kpg.
                    grp = b.div(c_in, b.const_i32(p.cpg))
                    k_base = b.mul(grp, c_kpg)

                    # W base offset at (k=k_base, r, s, c_in_in_grp) in bytes.
                    w_off0, _ = b_desc.offset(
                        b,
                        k=k_base,
                        r=b.const_i32(r_const),
                        s=b.const_i32(s_const),
                        c=c_in_in_grp,
                    )
                    w_off0_bytes = b.mul(w_off0, c_half_bytes)

                    # dY base offset at (n, ho, wo, k=k_base) in bytes.
                    # dy_desc is a naive descriptor (no embed), so dy_valid = None;
                    # the ho/wo boundary is already encoded in tap_valid above.
                    dy_off0, _ = dy_desc.offset(b, n=n, ho=ho, wo=wo, k=k_base)
                    dy_off0_bytes = b.mul(dy_off0, c_half_bytes)

                    # Inner loop over k_out within the group (runtime scf.for).
                    loop_tag = f"dg_rs_r{r_const}_s{s_const}_j{j}"
                    k_loop = b.scf_for_iter(
                        c0,
                        c_kpg,
                        c1,
                        [(f"k_acc_{loop_tag}", acc)],
                        iv_name=f"dg_k_{loop_tag}",
                        elide_trailing_barrier=False,
                    )
                    with k_loop as (k_iv, (acc_k,)):
                        # W[k_base + k_iv, r, s, c_in_in_grp]: strided k_out access.
                        k_byte_off = b.mul(k_iv, k_stride_bytes)
                        w_byte = b.add(w_off0_bytes, k_byte_off)
                        safe_w = b.select(tap_valid, w_byte, oob_sentinel)
                        w_h = _scalar_load(b, p.dtype, b_rsrc, safe_w, c0)
                        w_f32 = b.select(tap_valid, b.cast_to_f32(w_h), zero_f32)

                        # dY[n, ho, wo, k_base + k_iv]: k is contiguous in NHWK.
                        dy_byte = b.add(dy_off0_bytes, b.mul(k_iv, c_half_bytes))
                        safe_dy = b.select(tap_valid, dy_byte, oob_sentinel)
                        dy_h = _scalar_load(b, p.dtype, a_rsrc, safe_dy, c0)
                        dy_f32 = b.select(tap_valid, b.cast_to_f32(dy_h), zero_f32)

                        new_acc = b.fma(w_f32, dy_f32, acc_k)
                        b.scf_yield(new_acc)

                    acc = k_loop.results[0]

            # Store dX[n, hi, wi, c_in].
            d_off, _ = d_desc.offset(b, n=n, h=hi_iv, w=wi, c=c_in)
            safe_d = b.select(
                b.land(c_in_ok, wi_ok), b.mul(d_off, c_half_bytes), oob_sentinel
            )
            _scalar_store(b, p.dtype, d_rsrc, safe_d, c0, acc)

        b.scf_yield(dummy_in)

    return b.kernel


# ---------------------------------------------------------------------------
# Depthwise dgrad kernel — cpg = kpg = 1, groups = C = K, any stride
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectDepthwiseDgradSpec:
    """Direct depthwise dgrad kernel for ``cpg = kpg = 1`` (groups == C == K).

    Computes::

        dX[n, hi, wi, ch] = sum_{r, s} dY[n, ho, wo, ch] * W[ch, r, s, 0]

    where ``ho = (hi + PAD - r) / stride`` and ``wo = (wi + PAD - s) / stride``
    (the quotients must be exact integers lying in ``[0, Ho)``/``[0, Wo)``).

    For stride > 1 most (r, s) positions are invalid for a given (hi, wi) —
    the embed boundary check handles this automatically.

    Algorithm: scalar FMA over (r, s) filter taps, identical in structure to
    the fprop depthwise kernel but iterating over input rows hi (not output
    rows ho). Weights are preloaded into f32 registers.

    Block geometry:
      ``threads_per_block = block_waves * 64``
      Grid: ``(ceil(Wi / block_w), ceil(C / block_ch), N)``
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise_dgrad"
    block_w: int = 8
    block_waves: int = 1
    wave_size: int = 64

    @property
    def threads_per_block(self) -> int:
        return self.block_waves * self.wave_size

    @property
    def block_ch(self) -> int:
        return self.block_waves * self.wave_size

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"bw{self.block_w}",
            f"bw{self.block_waves}wv",
            flags=_scalar_name_flags(p.dtype),
        )

    def validate(self) -> None:
        p = self.problem
        why = _scalar_dtype_reason("DirectDepthwiseDgradSpec", p.dtype)
        if why is not None:
            raise ValueError(why)
        if p.cpg != 1 or p.kpg != 1:
            raise ValueError(
                f"DirectDepthwiseDgradSpec requires cpg=kpg=1 (got {p.cpg}, {p.kpg})"
            )


def is_valid_depthwise_dgrad_spec(
    spec: DirectDepthwiseDgradSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a depthwise dgrad spec on ``arch``."""
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    why = dilation_reason(p)
    if why is not None:
        return False, why
    why = _scalar_dtype_reason("DirectDepthwiseDgradSpec", p.dtype)
    if why is not None:
        return False, why
    if p.cpg != 1 or p.kpg != 1:
        return False, f"requires cpg=kpg=1 (got {p.cpg}, {p.kpg})"
    # Grid Z = N (direct_launch_geometry).
    why = _grid_z_reason(p.N)
    if why is not None:
        return False, why
    return True, "ok"


def build_direct_depthwise_dgrad(
    spec: DirectDepthwiseDgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for the scalar depthwise dgrad kernel.

    Computes dX from dY and W using a scalar FMA loop over (r, s) filter taps.
    Supports any stride and padding.

    Tensor roles:
      A param — dY: output gradient, shape [N, Ho, Wo, groups], NHWK
      B param — W:  weights,          shape [groups, KH, KW, 1], KRSC
      D param — dX: input gradient,   shape [N, H, W, groups],   NHWC

    Grid: (ceil(Wi / block_w), ceil(groups / block_ch), N)
    Block: (block_waves * 64, 1, 1)

    The kernel uses a runtime H-loop (scf.for over hi = 0..H-1). Each hi
    iteration is self-contained: accumulate over valid (r, s) taps, then store
    dX[hi]. A dummy iteration argument threads through the loop so no actual
    state crosses iteration boundaries.
    """
    spec.validate()
    ok, why = is_valid_depthwise_dgrad_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseDgradSpec for {arch}: {why}")

    p = spec.problem
    BLOCK_W = spec.block_w
    BLOCK_WAVES = spec.block_waves
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    BLOCK_CH = spec.block_ch
    Ho = p.Ho
    Wo = p.Wo
    c_stride = p.stride  # Python int — used in build-time divisibility tests

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    io_type = _io_type(p.dtype)

    params = emit_direct_params(b, direction="dgrad", io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Wi = params["p_Wi"]
    # The dY extents bound the gather: an input position only receives a
    # gradient from output positions that exist, so these are runtime too.
    p_Ho = params["p_Ho"]
    p_Wo = params["p_Wo"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_groups = params["p_groups"]
    # Element bytes (the name predates fp32 storage).
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))
    c_wave = b.const_i32(WAVE)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)

    bx = b.block_id_x()
    by = b.block_id_y()
    n = b.block_id_z()
    wi_tile_start = b.mul(bx, b.const_i32(BLOCK_W))
    ch = b.add(
        b.mul(by, b.const_i32(BLOCK_CH)),
        b.add(b.mul(wave_id, c_wave), lane),
    )
    ch_in_range = b.cmp_lt(ch, c_groups)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    dy_desc = DynamicTensorDescriptor.create(
        "dY_nhwc_dw",
        coord_names=["n", "ho", "wo", "ch"],
        strides=[
            params["p_dY_stride_n"],
            params["p_dY_stride_ho"],
            params["p_dY_stride_wo"],
            b.const_i32(1),
        ],
    )
    b_desc = TensorDescriptor.naive(
        "B", lengths=[p.groups, p.KH, p.KW, 1], coord_names=("k", "r", "s", "c")
    )
    d_desc = DynamicTensorDescriptor.create(
        "dX_nhwc_dw",
        coord_names=["n", "h", "w", "ch"],
        strides=[
            params["p_dX_stride_n"],
            params["p_dX_stride_hi"],
            params["p_dX_stride_wi"],
            b.const_i32(1),
        ],
    )

    # Preload W[ch, r, s, 0] into registers (KH * KW f32 per lane).
    weights_f32: List[List[Value]] = []
    for r_const in range(p.KH):
        row: List[Value] = []
        for s_const in range(p.KW):
            w_off, _ = b_desc.offset(
                b, k=ch, r=b.const_i32(r_const), s=b.const_i32(s_const), c=c0
            )
            safe_w = b.select(ch_in_range, b.mul(w_off, c_half_bytes), oob_sentinel)
            w_h = _scalar_load(b, p.dtype, b_rsrc, safe_w, c0)
            row.append(b.select(ch_in_range, b.cast_to_f32(w_h), zero_f32))
        weights_f32.append(row)

    c_Wi = p_Wi
    c_st = b.const_i32(c_stride) if c_stride > 1 else None

    # Runtime H-loop: each iteration independently accumulates and stores dX[hi].
    # A dummy i32 iter_arg threads through to satisfy scf_for_iter requirements
    # (no actual state crosses iterations — each hi is self-contained).
    hi_loop = b.scf_for_iter(
        c0,
        p_Hi,
        c1,
        [("dg_dw_dummy", b.const_i32(0))],
        iv_name="dg_dw_hi",
        elide_trailing_barrier=False,
    )
    with hi_loop as (hi_iv, (dummy_in,)):
        for j in range(BLOCK_W):
            wi = b.add(wi_tile_start, b.const_i32(j))
            wi_ok = b.cmp_lt(wi, c_Wi)

            acc = zero_f32
            for r_const in range(p.KH):
                # ho = (hi + PAD - r) / stride — check non-negative, in-range, divisible.
                hi_p_r = b.add(hi_iv, b.const_i32(p.PAD - r_const))
                if c_stride > 1:
                    ho = b.div(hi_p_r, c_st)
                    r_valid = b.land(
                        b.cmp_ge(hi_p_r, c0),
                        b.land(
                            b.cmp_eq(b.mod(hi_p_r, c_st), c0),
                            b.cmp_lt(ho, p_Ho),
                        ),
                    )
                else:
                    ho = hi_p_r
                    r_valid = b.land(b.cmp_ge(hi_p_r, c0), b.cmp_lt(ho, p_Ho))

                for s_const in range(p.KW):
                    wi_p_s = b.add(wi, b.const_i32(p.PAD - s_const))
                    if c_stride > 1:
                        wo = b.div(wi_p_s, c_st)
                        s_valid = b.land(
                            b.cmp_ge(wi_p_s, c0),
                            b.land(
                                b.cmp_eq(b.mod(wi_p_s, c_st), c0),
                                b.cmp_lt(wo, p_Wo),
                            ),
                        )
                    else:
                        wo = wi_p_s
                        s_valid = b.land(b.cmp_ge(wi_p_s, c0), b.cmp_lt(wo, p_Wo))

                    valid = b.land(b.land(r_valid, s_valid), b.land(ch_in_range, wi_ok))

                    dy_off, _ = dy_desc.offset(b, n=n, ho=ho, wo=wo, ch=ch)
                    safe_dy = b.select(valid, b.mul(dy_off, c_half_bytes), oob_sentinel)
                    dy_h = _scalar_load(b, p.dtype, a_rsrc, safe_dy, c0)
                    dy_f32 = b.select(valid, b.cast_to_f32(dy_h), zero_f32)
                    acc = b.fma(weights_f32[r_const][s_const], dy_f32, acc)

            # Store dX[n, hi, wi, ch].
            d_off, _ = d_desc.offset(b, n=n, h=hi_iv, w=wi, ch=ch)
            safe_d = b.select(
                b.land(ch_in_range, wi_ok), b.mul(d_off, c_half_bytes), oob_sentinel
            )
            _scalar_store(b, p.dtype, d_rsrc, safe_d, c0, acc)

        b.scf_yield(dummy_in)

    return b.kernel


# ---------------------------------------------------------------------------
# Depthwise dgrad — ho-streaming with circular accumulator slots
#
# Algorithm: stream dY rows (ho=0..Ho-1) like the fprop kernel streams hi rows.
# For each ho, every r-tap contributes to hi = ho*stride + r - PAD.  A circular
# buffer of n_slots = stride*KH accumulator slots carries each hi value until all
# its (ho, r) contributions are received, then flushes it to dX.
#
#   - dY is streamed forward one row at a time (cache-friendly, no scatter reads)
#   - W[r, s, ch] is preloaded into registers once before the ho-loop
#   - Each lane holds one (ch, wi) pair and accumulates in f32 registers
#
# Supports any stride.  For stride=1 the flush logic degenerates to the fprop
# mirror (flush one hi per ho).  For stride=2, up to stride hi values are flushed
# per ho (the last ho flushes the remaining odd hi values).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectDepthwiseDgradStreamSpec:
    """Ho-streaming depthwise dgrad kernel for any stride.

    Streams dY rows (ho), accumulates into circular dX slots (hi), and flushes
    each hi value when all its contributing (ho, r) pairs have been processed.
    W[ch, r, s] is preloaded into registers before the ho-loop.

    Block geometry:
      ``threads_per_block = block_waves * 64``
      Grid: ``(ceil(Wo / block_w), ceil(C / block_ch), N)``
      (Note: grid uses Wo/Wo — the dY spatial dims — but block_w tiles dX Wi too.)
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise_dgrad_stream"
    block_w: int = 8  # dX Wi positions per block (also controls LDS width)
    block_waves: int = 1
    wave_size: int = 64
    # Channels per lane. Above 1 every lane owns a run of ``cpl`` adjacent
    # channels: dY and dX move as one ``cpl``-wide vector per lane and the
    # FMAs pair adjacent channels into packed f32 FMAs.
    cpl: int = 1
    # Default-off register-reduction knobs:
    #   prune_zero_slots: carry only accumulator slot rows that are statically
    #     non-zero at the KH-group back edge (cpl == 1 only).
    #   waves_per_eu: optional AMDGPU occupancy target in 1..8; lowers to
    #     "amdgpu-waves-per-eu"="N,N", which caps maximum occupancy as well as
    #     setting the floor (not just a hint).
    prune_zero_slots: bool = False
    waves_per_eu: Optional[int] = None

    @property
    def threads_per_block(self) -> int:
        return self.block_waves * self.wave_size

    @property
    def block_ch(self) -> int:
        return self.block_waves * self.wave_size * self.cpl

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        parts = [self.name, p.short(), f"bw{self.block_w}", f"bw{self.block_waves}wv"]
        if self.cpl > 1:
            parts.append(f"cpl{self.cpl}")
        flags = dict(_scalar_name_flags(p.dtype))
        if self.prune_zero_slots:
            flags["pzs"] = True
        if self.waves_per_eu is not None:
            flags[f"we{self.waves_per_eu}"] = True
        return kernel_name_join(*parts, flags=flags)

    def validate(self) -> None:
        p = self.problem
        why = _scalar_dtype_reason("DirectDepthwiseDgradStreamSpec", p.dtype)
        if why is not None:
            raise ValueError(why)
        if p.cpg != 1 or p.kpg != 1:
            raise ValueError(
                f"DirectDepthwiseDgradStreamSpec requires cpg=kpg=1 (got {p.cpg}, {p.kpg})"
            )
        why = _dw_dgrad_stream_padding_reason(p)
        if why is not None:
            raise ValueError(f"DirectDepthwiseDgradStreamSpec: {why}")
        why = _dw_dgrad_stream_reg_knobs_reason(self)
        if why is not None:
            raise ValueError(why)


def _dw_dgrad_stream_padding_reason(p: "DirectConvProblem") -> Optional[str]:
    """The row-streaming dgrad kernel offsets columns by ``PAD``: it computes
    no per-axis padding."""
    return one_padding_reason(p)


def _dw_dgrad_stream_reg_knobs_reason(
    spec: DirectDepthwiseDgradStreamSpec,
) -> Optional[str]:
    """Shared validation for ``prune_zero_slots`` and ``waves_per_eu``."""
    why = bool_flag_reason("prune_zero_slots", spec.prune_zero_slots)
    if why is not None:
        return why
    if spec.waves_per_eu is not None and (
        type(spec.waves_per_eu) is not int
        or spec.waves_per_eu < 1
        or spec.waves_per_eu > _DW_DGRAD_STREAM_MAX_WAVES_PER_EU
    ):
        return (
            f"waves_per_eu must be an int in 1..{_DW_DGRAD_STREAM_MAX_WAVES_PER_EU} "
            f"(got {spec.waves_per_eu!r})"
        )
    if spec.prune_zero_slots and spec.cpl > 1:
        return (
            f"NOT_YET_IMPLEMENTED: prune_zero_slots is only supported for cpl=1 "
            f"(got cpl={spec.cpl})"
        )
    return None


def is_valid_depthwise_dgrad_stream_spec(
    spec: DirectDepthwiseDgradStreamSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a ho-streaming depthwise dgrad spec."""
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    p = spec.problem
    why = dilation_reason(p) or _dw_dgrad_stream_padding_reason(p)
    if why is not None:
        return False, why
    why = _scalar_dtype_reason("DirectDepthwiseDgradStreamSpec", p.dtype)
    if why is not None:
        return False, why
    if p.cpg != 1 or p.kpg != 1:
        return False, f"requires cpg=kpg=1 (got {p.cpg}, {p.kpg})"
    if spec.cpl not in (1, 2, 4, 8):
        return False, f"cpl must be 1, 2, 4 or 8 (got {spec.cpl})"
    if spec.cpl > 1 and _is_f32_storage(p.dtype):
        return False, _CPL_16BIT_ONLY
    if p.groups % spec.cpl:
        return False, f"{p.groups} channels are not a multiple of cpl={spec.cpl}"
    if spec.cpl > 1 and (
        spec.cpl * p.KH * p.KW > _DW_MAX_PRELOAD_TAPS
        or spec.cpl * spec.block_w * p.KH > _DW_DGRAD_CPL_MAX_ACC
    ):
        # Hard ceilings on the packed weights and accumulator slots. They do
        # not keep every valid spec spill-free: the AOT grid applies an
        # arch-aware spill gate on top (direct_aot_jobs._dw_dgrad_packed_spills).
        return False, (
            f"cpl={spec.cpl} holds {spec.cpl * p.KH * p.KW} weights and "
            f"{spec.cpl * spec.block_w * p.KH} accumulator-rows per lane "
            f"(max {_DW_MAX_PRELOAD_TAPS} / {_DW_DGRAD_CPL_MAX_ACC})"
        )
    # Grid Z = N (direct_launch_geometry).
    why = _grid_z_reason(p.N)
    if why is not None:
        return False, why
    why = _dw_dgrad_stream_reg_knobs_reason(spec)
    if why is not None:
        return False, why
    return True, "ok"


#: Ceiling on ``cpl * block_w * KH`` for the channel-packed depthwise dgrad
#: kernel's accumulator slots (``stride * KH * block_w`` of ``cpl`` f32 each).
#: A validity bound, not a spill model: which valid specs spill depends on the
#: arch, and the AOT grid gates that (direct_aot_jobs._dw_dgrad_packed_spills).
_DW_DGRAD_CPL_MAX_ACC = 192
#: Maximum ``waves_per_eu`` accepted by ``DirectDepthwiseDgradStreamSpec``
#: (mirrors the AMDGPU hardware ceiling of 8 waves per SIMD/EU).
_DW_DGRAD_STREAM_MAX_WAVES_PER_EU = 8


def _dw_dgrad_stream_carried_slots(kh: int, stride: int, pad: int) -> List[int]:
    """Slots in ``[0, stride * kh)`` that remain non-zero at the KH-group back edge."""
    n_slots = stride * kh
    live = [False] * n_slots
    for jj in range(kh):
        for r in range(kh):
            live[(jj * stride + r - pad) % n_slots] = True
        for d in range(stride):
            live[(jj * stride - pad + d) % n_slots] = False
    return [s for s in range(n_slots) if live[s]]


def build_direct_depthwise_dgrad_streaming(
    spec: DirectDepthwiseDgradStreamSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the ho-streaming depthwise dgrad kernel.

    Streams dY rows (ho) in a runtime loop, KH rows per iteration, with the
    next iteration's rows prefetched.  For each ho, all r-taps are evaluated
    (KH iterations, fully unrolled), contributing to hi values via circular
    accumulator slots.  W is preloaded into registers once before the loop.

    Tensor roles:
      A param — dY: output gradient, shape [N, Ho, Wo, groups], NHWK
      B param — W:  weights,          shape [groups, KH, KW, 1], KRSC
      D param — dX: input gradient,   shape [N, H, W, groups],   NHWC

    Grid: (ceil(Wi / block_w), ceil(C / block_ch), N)
    """
    spec.validate()
    ok, why = is_valid_depthwise_dgrad_stream_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseDgradStreamSpec for {arch}: {why}")
    if spec.cpl > 1:
        return _build_direct_depthwise_dgrad_streaming_packed(spec, arch)

    p = spec.problem
    BLOCK_W = spec.block_w
    WAVE = spec.wave_size
    BLOCK_WAVES = spec.block_waves
    THREADS = BLOCK_WAVES * WAVE
    BLOCK_CH = BLOCK_WAVES * WAVE
    Ho = p.Ho
    Wo = p.Wo
    stride = p.stride

    # Circular accumulator depth: stride * KH slots covers all in-flight hi values.
    n_slots = stride * p.KH

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu

    io_type = _io_type(p.dtype)

    params = emit_direct_params(b, direction="dgrad", io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Wi = params["p_Wi"]

    c0 = b.const_i32(0)
    c_groups = params["p_groups"]
    # Element bytes (the name predates fp32 storage).
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))
    c_wave = b.const_i32(WAVE)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)

    bx = b.block_id_x()
    by = b.block_id_y()
    n = b.block_id_z()
    wi_tile_start = b.mul(bx, b.const_i32(BLOCK_W))
    ch = b.add(
        b.mul(by, b.const_i32(BLOCK_CH)),
        b.add(b.mul(wave_id, c_wave), lane),
    )
    ch_ok = b.cmp_lt(ch, c_groups)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # W descriptor: B[groups, KH, KW, 1] KRSC. dY (NHWK) and dX (NHWC) are
    # addressed through their kernarg strides below.
    b_desc = TensorDescriptor.naive(
        "B", lengths=[p.groups, p.KH, p.KW, 1], coord_names=("k", "r", "s", "c")
    )

    # Preload W[ch, r, s, 0] into f32 registers (KH*KW values per thread).
    weights_f32: List[List[Value]] = []
    for r_const in range(p.KH):
        row: List[Value] = []
        for s_const in range(p.KW):
            w_off, _ = b_desc.offset(
                b, k=ch, r=b.const_i32(r_const), s=b.const_i32(s_const), c=c0
            )
            safe_w = b.select(ch_ok, b.mul(w_off, c_half_bytes), oob_sentinel)
            w_h = _scalar_load(b, p.dtype, b_rsrc, safe_w, c0)
            row.append(b.select(ch_ok, b.cast_to_f32(w_h), zero_f32))
        weights_f32.append(row)

    # Circular accumulator slots, one per (hi % n_slots, wi) pair: each holds a
    # partial dX sum while later output rows are still contributing to it.
    c_Wi = p_Wi
    c_Wo = params["p_Wo"]
    c_Ho = params["p_Ho"]

    # ---- ho-streaming loop ----
    # Row ``y`` accumulates every dY tap that lands in dX rows
    # ``[y*stride - PAD, (y+1)*stride - PAD)`` and then flushes that window.
    # A dX row hi receives its last contribution at ``y = (hi + PAD) // stride``,
    # which is exactly the row whose window contains it, so accumulate-then-flush
    # per row needs no lookahead.
    #
    # AOT: H (and therefore Ho) is a kernarg. The slot index
    # ``hi % (stride*KH)`` is periodic in y with period KH, so unrolling the
    # body KH times and stepping by KH keeps every slot a Python constant --
    # the loop variable is then always 0 mod KH, and
    # ``y_base*stride ≡ 0 (mod stride*KH)`` drops out of the slot arithmetic.
    #
    # Two loops cover the ceil((H + PAD) / stride) windows it takes to reach
    # every dX row. The first runs the groups of KH rows that hold dY rows
    # (ceil(Ho / KH) of them); rows of its last group past Ho load nothing
    # (the ho bound below rejects them). The second only flushes: the windows
    # past the last dY row complete dX rows but have no tap left to add.
    # Windows past the rounded-up trip count lie entirely outside [0, H),
    # which the store guard drops.
    c_stride_v = b.const_i32(stride)
    c_KH_v = b.const_i32(p.KH)
    c1 = b.const_i32(1)
    y_end_v = b.div(
        b.add(b.add(p_Hi, b.const_i32(p.PAD)), b.const_i32(stride - 1)),
        c_stride_v,
    )
    n_groups_v = b.div(b.add(y_end_v, b.const_i32(p.KH - 1)), c_KH_v)
    n_fma_groups_v = b.div(b.add(c_Ho, b.const_i32(p.KH - 1)), c_KH_v)

    if spec.prune_zero_slots:
        # Every slot in [0, n_slots) is flushed once per KH-group, so the set of
        # slots that remain non-zero at the back edge is completely static.
        carried_slots = _dw_dgrad_stream_carried_slots(p.KH, stride, p.PAD)
        slot_args = [
            (f"dgs_acc_s{slot}_w{j}", zero_f32)
            for slot in carried_slots
            for j in range(BLOCK_W)
        ]
    else:
        carried_slots = list(range(n_slots))
        slot_args = [
            (f"dgs_acc_s{slot}_w{j}", zero_f32)
            for slot in range(n_slots)
            for j in range(BLOCK_W)
        ]

    def _slot_index(slot: int, j: int) -> int:
        return slot * BLOCK_W + j

    # Bounds travel as byte offsets -- the OOB sentinel where the access is
    # out of range, which the buffer descriptor turns into a zero load and a
    # dropped store as long as the tensor is under 2 GiB, the limit of the
    # i32 offsets anyway -- rather than as booleans: a boolean per column
    # held across the loop is a 64-bit lane mask, and a dozen of them spill
    # the SGPRs.
    ch_off = b.mul(ch, c_half_bytes)

    # Store terms: wi and the channel guard are loop-invariant, so each dX
    # column folds its bound and its lane's channel offset into one term.
    st_terms = []
    for j in range(BLOCK_W):
        wi = b.add(wi_tile_start, b.const_i32(j))
        wi_ok = b.land(b.cmp_lt(wi, c_Wi), ch_ok)
        wi_off = b.add(b.mul(b.mul(wi, params["p_dX_stride_wi"]), c_half_bytes), ch_off)
        st_terms.append(b.select(wi_ok, wi_off, oob_sentinel))

    # Tap (s, j) reads dY column wo = (wi + PAD - s) / stride, which depends on
    # j - s only: one load per distinct d = j - s serves every tap (and every
    # r) that reads it. The column bound and the stride divisibility do not
    # depend on the row, so they are hoisted into one uniform term per
    # column. Lanes past the channel count need no load guard: they read
    # whatever lies there and their sums are never stored.
    col_terms = []
    for d in range(1 - p.KW, BLOCK_W):
        wi_p_s = b.add(wi_tile_start, b.const_i32(p.PAD + d))
        if stride > 1:
            div_ok = b.cmp_eq(b.mod(wi_p_s, c_stride_v), c0)
            wo = b.div(wi_p_s, c_stride_v)
        else:
            div_ok = None
            wo = wi_p_s
        col_ok = b.land(b.cmp_ge(wi_p_s, c0), b.cmp_lt(wo, c_Wo))
        if stride > 1:
            col_ok = b.land(col_ok, div_ok)
        col_off = b.mul(b.mul(wo, params["p_dY_stride_wo"]), c_half_bytes)
        col_terms.append(b.select(col_ok, col_off, oob_sentinel))
    n_cols = len(col_terms)
    dy_n_off = b.mul(n, params["p_dY_stride_n"])
    dx_n_off = b.mul(n, params["p_dX_stride_n"])

    def load_row(y_v: Value) -> List[Value]:
        """Raw dY values of row ``y_v``, one per distinct column.

        Rows past Ho and columns outside [0, Wo) or off the stride load from
        the OOB sentinel, which the buffer descriptor returns as zero.
        """
        ho_ok = b.cmp_lt(y_v, c_Ho)
        row_off = b.mul(
            b.add(dy_n_off, b.mul(y_v, params["p_dY_stride_ho"])), c_half_bytes
        )
        vals: List[Value] = []
        for col_term in col_terms:
            s_term = b.select(ho_ok, b.add(row_off, col_term), oob_sentinel)
            v_off = b.add(ch_off, s_term)
            vals.append(_scalar_load(b, p.dtype, a_rsrc, v_off, c0))
        return vals

    def flush(y_v: Value, jj: int, slots_flat: List[Value]) -> None:
        """Store the window of row ``y_v`` (step ``jj``); reset its slots."""
        for d in range(stride):
            slot = (jj * stride - p.PAD + d) % n_slots
            hi_flush_v = b.add(b.mul(y_v, c_stride_v), b.const_i32(d - p.PAD))
            hi_flush_ok = b.land(b.cmp_ge(hi_flush_v, c0), b.cmp_lt(hi_flush_v, p_Hi))
            row_off = b.mul(
                b.add(dx_n_off, b.mul(hi_flush_v, params["p_dX_stride_hi"])),
                c_half_bytes,
            )
            for j in range(BLOCK_W):
                flat = _slot_index(slot, j)
                safe_d = b.select(
                    hi_flush_ok, b.add(row_off, st_terms[j]), oob_sentinel
                )
                _scalar_store(b, p.dtype, d_rsrc, safe_d, c0, slots_flat[flat])
                # Reset the slot for the next wrap.
                slots_flat[flat] = zero_f32

    # The dY rows are software-pipelined PF rows ahead: step y issues the
    # loads of row y + PF before computing row y, and the PF rows in flight at
    # the end of an iteration are carried into the next one. Loaded and used
    # in the same step, every load would wait out the full memory latency
    # before the next one issues. Carrying a whole KH-row group instead holds
    # KH x n_cols loads in registers on top of the n_slots x BLOCK_W
    # accumulators and the KH x KW weights, which halves the occupancy (or
    # spills); a few rows hide the latency as well.
    PF = min(p.KH, -(-16 // n_cols))
    row_args = []
    for k in range(PF):
        for d, v in zip(range(n_cols), load_row(b.const_i32(k))):
            row_args.append((f"dgs_dy_r{k}_d{d}", v))
    n_acc = len(slot_args)

    fma_loop = b.scf_for_iter(
        c0, n_fma_groups_v, c1, slot_args + row_args, iv_name="dgs_grp"
    )
    with fma_loop as (grp_iv, loop_vals):
        if spec.prune_zero_slots:
            slots_flat = [zero_f32] * (n_slots * BLOCK_W)
            for idx_c, slot in enumerate(carried_slots):
                for j in range(BLOCK_W):
                    slots_flat[_slot_index(slot, j)] = loop_vals[idx_c * BLOCK_W + j]
        else:
            slots_flat = list(loop_vals[:n_acc])
        window = [
            list(loop_vals[n_acc + k * n_cols : n_acc + (k + 1) * n_cols])
            for k in range(PF)
        ]
        y_base = b.mul(grp_iv, c_KH_v)

        for jj in range(p.KH):
            y_v = b.add(y_base, b.const_i32(jj))
            # Issue row y + PF, then compute row y (the oldest in flight).
            window.append(load_row(b.add(y_v, b.const_i32(PF))))
            dy_row = [b.cast_to_f32(dy_h) for dy_h in window.pop(0)]

            # Every tap accumulates, also into the slots of dX rows outside
            # [0, H): the flush below never stores those, and resets each slot
            # before a later row reuses it.
            for r_const in range(p.KH):
                # hi = y*stride + r - PAD. Its slot is static because
                # y_base*stride is a multiple of n_slots = stride*KH.
                slot = (jj * stride + r_const - p.PAD) % n_slots
                for s_const in range(p.KW):
                    for j in range(BLOCK_W):
                        dy_f32 = dy_row[j - s_const + p.KW - 1]
                        flat = _slot_index(slot, j)
                        slots_flat[flat] = b.fma(
                            weights_f32[r_const][s_const], dy_f32, slots_flat[flat]
                        )

            # Flush this row's window: hi in [y*stride - PAD, +stride).
            flush(y_v, jj, slots_flat)

        # Pass the accumulators through an empty asm on their way into the
        # next iteration. Without it LLVM's SLP vectorizer pairs the loop-
        # carried FMA chains into v_pk_fma_f32, which requires their operands
        # in adjacent registers; the register copies needed to arrange that
        # cost VGPRs. The asm emits no instruction.
        if spec.prune_zero_slots:
            _carried_set = set(carried_slots)
            for _s in range(n_slots):
                if _s not in _carried_set:
                    for _j in range(BLOCK_W):
                        if slots_flat[_slot_index(_s, _j)] is not zero_f32:
                            raise AssertionError(
                                f"prune_zero_slots dropped non-zero slot {_s} at back "
                                f"edge (KH={p.KH}, stride={stride}, PAD={p.PAD})"
                            )
            carried_out = [
                b.inline_asm(
                    "",
                    "=v,0",
                    [slots_flat[_slot_index(slot, j)]],
                    result_type=F32,
                    sideeffect=False,
                )
                for slot in carried_slots
                for j in range(BLOCK_W)
            ]
            b.scf_yield(*carried_out, *(v for row in window for v in row))
        else:
            slots_flat = [
                b.inline_asm("", "=v,0", [a], result_type=F32, sideeffect=False)
                for a in slots_flat
            ]
            b.scf_yield(*slots_flat, *(v for row in window for v in row))

    # The windows past the last dY row: no tap, only dX rows to complete.
    flush_loop = b.scf_for_iter(
        n_fma_groups_v,
        n_groups_v,
        c1,
        [(f"dgs_tail_acc_i{i}", fma_loop.results[i]) for i in range(n_acc)],
        iv_name="dgs_tail",
    )
    with flush_loop as flush_ctx:
        if spec.prune_zero_slots:
            if n_acc == 0:
                grp_iv, loop_vals = flush_ctx, []
            else:
                grp_iv, loop_vals = flush_ctx
            slots_flat = [zero_f32] * (n_slots * BLOCK_W)
            for idx_c, slot in enumerate(carried_slots):
                for j in range(BLOCK_W):
                    slots_flat[_slot_index(slot, j)] = loop_vals[idx_c * BLOCK_W + j]
            y_base = b.mul(grp_iv, c_KH_v)
            for jj in range(p.KH):
                flush(b.add(y_base, b.const_i32(jj)), jj, slots_flat)
            if n_acc > 0:
                b.scf_yield(
                    *(
                        slots_flat[_slot_index(slot, j)]
                        for slot in carried_slots
                        for j in range(BLOCK_W)
                    )
                )
        else:
            grp_iv, loop_vals = flush_ctx
            slots_flat = list(loop_vals)
            y_base = b.mul(grp_iv, c_KH_v)
            for jj in range(p.KH):
                flush(b.add(y_base, b.const_i32(jj)), jj, slots_flat)
            b.scf_yield(*slots_flat)

    return b.kernel


def _build_direct_depthwise_dgrad_streaming_packed(
    spec: DirectDepthwiseDgradStreamSpec, arch: str
) -> KernelDef:
    """:func:`build_direct_depthwise_dgrad_streaming` with ``cpl > 1``.

    Same ho-streaming schedule; each lane owns ``cpl`` adjacent channels. dY
    rows load and dX windows store as one ``cpl``-wide vector per lane, and
    every tap is ``cpl / 2`` packed ``<2 x f32>`` FMAs over channel pairs.
    """
    from rocke.core.ir import BF16, F16, VectorType

    p = spec.problem
    BLOCK_W = spec.block_w
    WAVE = spec.wave_size
    CPL = spec.cpl
    NP = CPL // 2  # channel pairs per lane
    THREADS = spec.block_waves * WAVE
    stride = p.stride
    n_slots = stride * p.KH
    elem = BF16 if p.dtype == "bf16" else F16

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu
    params = emit_direct_params(b, direction="dgrad", io_type=_io_type(p.dtype))
    p_Hi = params["p_Hi"]
    c_Wi, c_Wo, c_Ho = params["p_Wi"], params["p_Wo"], params["p_Ho"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_groups = params["p_groups"]
    c_half_bytes = b.const_i32(2)
    c_wave = b.const_i32(WAVE)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)
    zero2 = b.vec_pack([zero_f32, zero_f32], F32)

    tid = b.thread_id_x()
    bx = b.block_id_x()
    by = b.block_id_y()
    n = b.block_id_z()
    wi_tile_start = b.mul(bx, b.const_i32(BLOCK_W))
    ch = b.mul(b.add(b.mul(by, b.const_i32(THREADS)), tid), b.const_i32(CPL))
    ch_ok = b.cmp_lt(ch, c_groups)

    a_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    b_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    d_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    def load1(rsrc: Value, off: Value) -> Value:
        if p.dtype == "bf16":
            return b.buffer_load_bf16(rsrc, off, c0)
        return b.buffer_load_f16(rsrc, off, c0)

    # Weights W[ch + i, r, s]: per pair, a <2 x f32> per tap.
    w_ch_off = b.mul(b.mul(ch, b.const_i32(p.KH * p.KW)), c_half_bytes)
    weights: List[List[List[Value]]] = []
    for r_const in range(p.KH):
        row = []
        for s_const in range(p.KW):
            vals = []
            for i in range(CPL):
                off = b.add(
                    w_ch_off,
                    b.const_i32(2 * (i * p.KH * p.KW + r_const * p.KW + s_const)),
                )
                safe = b.select(ch_ok, off, oob_sentinel)
                vals.append(b.cast_to_f32(load1(b_rsrc, safe)))
            row.append([b.vec_pack(vals[2 * k : 2 * k + 2], F32) for k in range(NP)])
        weights.append(row)

    y_end_v = b.div(
        b.add(b.add(p_Hi, b.const_i32(p.PAD)), b.const_i32(stride - 1)),
        b.const_i32(stride),
    )
    c_KH_v = b.const_i32(p.KH)
    c_stride_v = b.const_i32(stride)
    n_groups_v = b.div(b.add(y_end_v, b.const_i32(p.KH - 1)), c_KH_v)
    n_fma_groups_v = b.div(b.add(c_Ho, b.const_i32(p.KH - 1)), c_KH_v)

    ch_off = b.mul(ch, c_half_bytes)
    st_terms = []
    for j in range(BLOCK_W):
        wi = b.add(wi_tile_start, b.const_i32(j))
        wi_ok = b.land(b.cmp_lt(wi, c_Wi), ch_ok)
        wi_off = b.add(b.mul(b.mul(wi, params["p_dX_stride_wi"]), c_half_bytes), ch_off)
        st_terms.append(b.select(wi_ok, wi_off, oob_sentinel))

    col_terms = []
    for d in range(1 - p.KW, BLOCK_W):
        wi_p_s = b.add(wi_tile_start, b.const_i32(p.PAD + d))
        if stride > 1:
            div_ok = b.cmp_eq(b.mod(wi_p_s, c_stride_v), c0)
            wo = b.div(wi_p_s, c_stride_v)
        else:
            div_ok = None
            wo = wi_p_s
        col_ok = b.land(b.cmp_ge(wi_p_s, c0), b.cmp_lt(wo, c_Wo))
        if stride > 1:
            col_ok = b.land(col_ok, div_ok)
        col_off = b.mul(b.mul(wo, params["p_dY_stride_wo"]), c_half_bytes)
        col_terms.append(b.select(col_ok, col_off, oob_sentinel))
    n_cols = len(col_terms)
    dy_n_off = b.mul(n, params["p_dY_stride_n"])
    dx_n_off = b.mul(n, params["p_dX_stride_n"])

    def load_row(y_v: Value) -> List[Value]:
        """Raw <CPL x elem> dY vectors of row ``y_v``, one per column."""
        ho_ok = b.cmp_lt(y_v, c_Ho)
        row_off = b.mul(
            b.add(dy_n_off, b.mul(y_v, params["p_dY_stride_ho"])), c_half_bytes
        )
        out = []
        for col_term in col_terms:
            s_term = b.select(ho_ok, b.add(row_off, col_term), oob_sentinel)
            out.append(b.buffer_load_vN(a_rsrc, b.add(ch_off, s_term), c0, elem, CPL))
        return out

    def to_pairs(v: Value) -> List[Value]:
        xs = [b.cast_to_f32(b.vec_extract(v, i)) for i in range(CPL)]
        return [b.vec_pack(xs[2 * k : 2 * k + 2], F32) for k in range(NP)]

    def store(off: Value, pairs: List[Value]) -> None:
        halves = [b.vec_cast_f32_to(v, elem) for v in pairs]
        v = halves[0]
        while len(halves) > 1:
            halves = [
                b.vec_concat(halves[i], halves[i + 1]) for i in range(0, len(halves), 2)
            ]
        v = halves[0]
        if p.dtype == "bf16":
            b.buffer_store_vN_bf16(d_rsrc, off, c0, v, CPL // 2)
        else:
            b.buffer_store_vN_f16(d_rsrc, off, c0, v, CPL // 2)

    def flush(y_v: Value, jj: int, slots: List[List[Value]]) -> None:
        for d in range(stride):
            slot = (jj * stride - p.PAD + d) % n_slots
            hi_v = b.add(b.mul(y_v, c_stride_v), b.const_i32(d - p.PAD))
            hi_ok = b.land(b.cmp_ge(hi_v, c0), b.cmp_lt(hi_v, p_Hi))
            row_off = b.mul(
                b.add(dx_n_off, b.mul(hi_v, params["p_dX_stride_hi"])), c_half_bytes
            )
            for j in range(BLOCK_W):
                flat = slot * BLOCK_W + j
                safe_d = b.select(hi_ok, b.add(row_off, st_terms[j]), oob_sentinel)
                store(safe_d, slots[flat])
                slots[flat] = [zero2] * NP

    PF = min(p.KH, -(-16 // n_cols))
    n_flat = n_slots * BLOCK_W
    slot_args = [(f"dgp_acc_{f}_k{k}", zero2) for f in range(n_flat) for k in range(NP)]
    row_args = []
    for k in range(PF):
        for d, v in zip(range(n_cols), load_row(b.const_i32(k))):
            row_args.append((f"dgp_dy_r{k}_d{d}", v))
    n_acc = len(slot_args)

    def unflat(vals) -> List[List[Value]]:
        return [list(vals[f * NP : (f + 1) * NP]) for f in range(n_flat)]

    fma_loop = b.scf_for_iter(
        c0, n_fma_groups_v, c1, slot_args + row_args, iv_name="dgp_grp"
    )
    with fma_loop as (grp_iv, loop_vals):
        slots = unflat(loop_vals[:n_acc])
        window = [
            list(loop_vals[n_acc + k * n_cols : n_acc + (k + 1) * n_cols])
            for k in range(PF)
        ]
        y_base = b.mul(grp_iv, c_KH_v)
        for jj in range(p.KH):
            y_v = b.add(y_base, b.const_i32(jj))
            window.append(load_row(b.add(y_v, b.const_i32(PF))))
            dy_row = [to_pairs(v) for v in window.pop(0)]
            for r_const in range(p.KH):
                slot = (jj * stride + r_const - p.PAD) % n_slots
                for s_const in range(p.KW):
                    for j in range(BLOCK_W):
                        dy = dy_row[j - s_const + p.KW - 1]
                        acc = slots[slot * BLOCK_W + j]
                        w = weights[r_const][s_const]
                        slots[slot * BLOCK_W + j] = [
                            b.vector_fma(w[k], dy[k], acc[k]) for k in range(NP)
                        ]
            flush(y_v, jj, slots)
        b.scf_yield(
            *(v for sl in slots for v in sl), *(v for row in window for v in row)
        )

    flush_loop = b.scf_for_iter(
        n_fma_groups_v,
        n_groups_v,
        c1,
        [(f"dgp_tail_i{i}", fma_loop.results[i]) for i in range(n_acc)],
        iv_name="dgp_tail",
    )
    with flush_loop as (grp_iv, loop_vals):
        slots = unflat(loop_vals)
        y_base = b.mul(grp_iv, c_KH_v)
        for jj in range(p.KH):
            flush(b.add(y_base, b.const_i32(jj)), jj, slots)
        b.scf_yield(*(v for sl in slots for v in sl))

    return b.kernel


# ---------------------------------------------------------------------------
# Depthwise dgrad, windowed (stride 1, cpg = kpg = 1)
#
# Each block owns ``block_h`` dX rows of ``tile_w`` columns and ``block_ch``
# channels. dY rows stream through it once each: row ``y`` of the block's dY
# window is loaded as ``block_w + KW - 1`` columns, the next row is issued
# before the current row's taps (pinned by a sched_barrier), and KH circular
# accumulator slots carry the dX rows still receiving taps. Every buffer
# offset is a row-invariant lane part plus a block-uniform row part; rows and
# columns outside the tensors read zero / drop their store through sentinel
# offsets instead of per-tap selects.
#
# AOT: N, H, W, Ho, Wo, groups and the dY/dX strides are kernargs. KH, KW and
# PAD are capabilities; the tile (block_w, block_h, block_waves, ch_per_lane)
# and the forms (dot2, mfma with w_fold / prefetch_rows) are knobs. The row
# loop of one tile is unrolled at build time (block_h + KH - 1 rows), and the
# tile's image and first row are decoded from block z against the runtime
# tile count ceil(p_Hi / block_h).
#
# Forms:
#   * VALU: one channel (or ``ch_per_lane`` packed channels) per lane, f32 FMA.
#   * ``dot2`` (gfx950): filter taps paired on llvm.amdgcn.fdot2.
#   * ``mfma`` (Toeplitz): one-hot weights times 8 channels per 16x16x32
#     MFMA (gfx950) or, at ``wave_size=32``, WMMA (gfx1250); dY window rows
#     and finished dX rows are staged through LDS double buffers (one barrier
#     per row). ``w_fold`` puts 1, 2 or 4 images in one tile and
#     ``prefetch_rows`` sets the dY rows in flight. Its
#     non-finite semantics differ: an Inf / NaN in dY reaches its whole
#     8-channel group (see _build_dw_dgrad_win_toeplitz).
# ---------------------------------------------------------------------------

# Hard cap on the statically unrolled FMA count per lane: the row loop, the
# taps and the block width are all unrolled, and compile time grows with it.
DW_DGRAD_WIN_MAX_UNROLL = 1 << 15
# Sentinel byte offsets: a lane part past every in-range offset, and a
# block-uniform row part that pushes any lane part past the tensor end.
DW_DGRAD_WIN_OOB_LANE = 1 << 30
DW_DGRAD_WIN_OOB_UNIFORM = (1 << 30) - 1
DW_DGRAD_WIN_MAX_TENSOR_BYTES = (1 << 30) - 1
# Arches whose backend selects llvm.amdgcn.fdot2 for both f16 and bf16.
DW_DGRAD_WIN_DOT2_ARCHES = ("gfx950",)
# Toeplitz MFMA form: channels per wave (the 8-wide K group of the 16x16x32
# atom), the arches with that 16-bit atom, and the form's limits.
DW_DGRAD_MFMA_CH = 8
DW_DGRAD_MFMA_ARCHES = ("gfx950",)
# The same Toeplitz form on the wave32 16x16x32 WMMA (_build_dw_dgrad_win_toeplitz
# picks the atom from the spec's wave size).
DW_DGRAD_WMMA_ARCHES = ("gfx1250",)
DW_DGRAD_MFMA_W_FOLDS = (1, 2, 4)
# Statically unrolled MFMAs per wave (rows x KH x passes).
DW_DGRAD_MFMA_MAX_UNROLL = 512
# Up to 8 waves (2 per SIMD) so a wave keeps 256 VGPRs, of which the
# register-resident fragments (mfma_frag_vgprs) may take at most this many.
DW_DGRAD_MFMA_MAX_WAVES = 16
DW_DGRAD_MFMA_MAX_FRAG_VGPRS = 224
DW_DGRAD_MFMA_MAX_PREFETCH_ROWS = 4
# LDS per workgroup for the staged dY windows and dX rows.
DW_DGRAD_MFMA_LDS_BUDGET = 64 * 1024
# Widest group (cpg = kpg) the grouped forward form contracts per wave.
DW_WIN_MAX_GROUP_CH = 64
# Groups smaller than one 8-channel chunk the grouped forward form packs
# block-diagonally (cpg 2 / 4: 4 / 2 groups per chunk).
DW_WIN_FWD_SUB_GROUP_CH = (2, 4)
# The dense channel form (``dense``): 16 channels per wave, 32-channel K.
DW_WIN_DENSE_CH = 16
DW_WIN_DENSE_K = 32


def _dw_mfma_passes(KW: int) -> int:
    """16x16x32 passes per filter row: each pass covers 4 window columns of
    both column parities, so a row of KW taps needs ``ceil((KW + 1) / 4)``."""
    return (KW + 4) // 4


def _dw_mfma_tile_w(w_fold: int) -> int:
    """Output columns per image of a Toeplitz tile: its 32 columns split over
    ``w_fold`` images."""
    return 32 // w_fold


def _dw_mfma_in_passes(
    tile_w: int, KW: int, w_fold: int, block_ch: int, threads: int
) -> int:
    """16-byte loads per thread and window row of the Toeplitz form: a window
    of ``tile_w + 4 * passes - 2`` columns per image, ``block_ch / 8`` loads
    per column, ``w_fold`` images."""
    win = tile_w + 4 * _dw_mfma_passes(KW) - 2
    per_px = block_ch // DW_DGRAD_MFMA_CH
    return ceil_div(w_fold * win * per_px, threads)


def _dw_mfma_lds_bytes(
    in_passes: int, threads: int, block_ch: int, w_fold: int, tile_w: int
) -> int:
    """LDS bytes of the Toeplitz form: double-buffered input window rows and
    output rows, ``block_ch + 8`` channels per pixel (16-byte bank skew)."""
    per_px = block_ch // DW_DGRAD_MFMA_CH
    in_px = ceil_div(in_passes * threads, per_px)
    out_px = w_fold * tile_w
    return 2 * (in_px + out_px) * (block_ch + DW_DGRAD_MFMA_CH) * 2


def _dma_lds_at(
    b: IRBuilder, rsrc: Value, base: Value, imm: int, voff: Value, soff: Value
) -> None:
    """16-byte ``buffer_load ... lds`` of every lane into LDS at the
    wave-uniform ``base`` (an SGPR) plus the constant ``imm`` (lane-contiguous).
    As inline asm the waitcnt pass does not track it: the kernel's explicit
    ``s_waitcnt vmcnt`` before the barrier is the only wait. Nor does the
    hazard recognizer: on GFX9 an LDS DMA that reads M0 right after an SALU
    write of M0 needs one wait state, so the ``s_nop 0`` is explicit."""
    b.inline_asm(
        f"s_add_u32 m0, $3, {imm}\n\ts_nop 0\n\t"
        "buffer_load_dwordx4 $0, $1, $2 offen lds",
        "v,s,s,s,~{m0},~{scc},~{memory}",
        [voff, rsrc, soff, base],
    )


# Swizzled LDS staging of the Toeplitz form (``lds_swz``, wave64 MFMA): both
# staging buffers hold 16-byte channel chunks without the per-pixel pad,
# chunk ``c`` of local pixel ``lo`` of image ``f`` at
# ``f * IMG + lo * Q + (c + lo // ROT) % Q`` (``Q = block_ch / 8``). ROT and
# the image pitch IMG are picked per kernel against the gfx950 LDS rules
# (rocke.analysis.lds profile: ds_read_b128 16 lanes per phase on a 256-byte
# window, phase bits (5, 4^3^2); writes 8 / 16 lanes per phase on 128 bytes)
# over the four access shapes: the B-fragment reads, the dY staging stores,
# the D-fragment stores and the dX drain reads.
def _dw_lds_phase(read: bool, width: int, lane: int) -> Tuple[int, ...]:
    b5, b4, b3, b2 = (lane >> 5) & 1, (lane >> 4) & 1, (lane >> 3) & 1, (lane >> 2) & 1
    if read:
        return (b5,) if width == 8 else (b5, b4 ^ b3 ^ b2)
    return (b5, b4) if width == 8 else (b5, b4, b3)


def _dw_lds_cycles(read: bool, width: int, addrs: Sequence[Tuple[int, int]]) -> int:
    """Predicted bank cycles of one wave instruction (lane, byte address)."""
    banks_n = 64 if read else 32
    phases: Dict[Tuple[int, ...], set] = {}
    for lane, a in addrs:
        phases.setdefault(_dw_lds_phase(read, width, lane), set()).add(a)
    tot = 0
    for v in phases.values():
        banks: Dict[int, set] = {}
        for a in v:
            for d in range(width // 4):
                dw = a // 4 + d
                banks.setdefault(dw % banks_n, set()).add(dw)
        tot += max(len(x) for x in banks.values())
    return tot


def _dw_swz_chunk(px: int, c: int, w: int, img: int, q: int, rot: int) -> int:
    f, lo = divmod(px, w)
    return f * img + lo * q + ((c + lo // rot) % q if rot else c)


@lru_cache(maxsize=None)
def _dw_win_swz_layout(
    KW: int, F: int, waves: int, cpg: int, dense: bool, S: int
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """((W, IMG, ROT) of the dY staging, (W, IMG, ROT) of the dX staging)."""
    SUB = 16 // F
    TW = 16 // F if dense else 32 // F
    KWP = (KW + 4) // 4
    U = TW + KW - 1 if dense else TW + 4 * KWP - 2
    Q = waves * (DW_WIN_DENSE_CH if dense else DW_DGRAD_MFMA_CH) // DW_DGRAD_MFMA_CH
    T = waves * 64

    def side(w: int, shapes) -> Tuple[int, int, int]:
        span = w * Q
        best = None
        for rot in (0, 1, 2, 4) if Q > 1 else (0,):
            for img in range(span, span + 17) if F > 1 else (span,):
                cy = 0
                for read, width, lanes in shapes:
                    cy += _dw_lds_cycles(
                        read,
                        width,
                        [
                            (
                                l,
                                _dw_swz_chunk(px, c // 8, w, img, Q, rot) * 16
                                + (c % 8) * 2,
                            )
                            for l, px, c in lanes
                        ],
                    )
                key = (cy, img, rot)
                if best is None or key < best:
                    best = key
        return (w, best[1], best[2])

    ins, outs = [], []
    for wv in range(waves):
        wch = wv * (DW_WIN_DENSE_CH if dense else DW_DGRAD_MFMA_CH)
        L = range(64)
        if dense:
            grp = wch // cpg * cpg
            for s_ in range(KW):
                for h in range(cpg // DW_WIN_DENSE_K):
                    ins.append(
                        (
                            True,
                            16,
                            [
                                (
                                    l,
                                    (l % 16) // SUB * U + (l % 16) % SUB + s_,
                                    grp + 8 * (l // 16) + DW_WIN_DENSE_K * h,
                                )
                                for l in L
                            ],
                        )
                    )
            outs.append(
                (
                    False,
                    8,
                    [
                        (l, (l % 16) // SUB * TW + (l % 16) % SUB, wch + 4 * (l // 16))
                        for l in L
                    ],
                )
            )
        else:
            grp = wch // max(cpg, 8) * max(cpg, 8) if cpg > 1 else wch
            for ph in range(KWP):
                for h in range(max(1, cpg // DW_DGRAD_MFMA_CH)):
                    ins.append(
                        (
                            True,
                            16,
                            [
                                (
                                    l,
                                    (l % 16) // SUB * U
                                    + 2 * ((l % 16) % SUB)
                                    + l // 16
                                    + 4 * ph,
                                    grp + 8 * h,
                                )
                                for l in L
                            ],
                        )
                    )
            outs.append(
                (
                    False,
                    8,
                    [
                        (
                            l,
                            (l % 16) // SUB * TW
                            + 2 * ((l % 16) % SUB)
                            + (l // 16) // 2,
                            wch + 4 * ((l // 16) % 2),
                        )
                        for l in L
                    ],
                )
            )
        for n, shapes, read in (
            (F * U * Q, ins, False),
            (F * (TW // S) * Q, outs, True),
        ):
            for i in range(-(-n // T)):
                lanes = []
                for l in L:
                    idx = wv * 64 + l + i * T
                    if idx < n:
                        px = idx // Q
                        if read and S > 1:
                            px = px // (TW // S) * TW + px % (TW // S) * S
                        lanes.append((l, px, (idx % Q) * 8))
                if lanes:
                    shapes.append((read, 16, lanes))
    return side(U, ins), side(TW, outs)


@dataclass(frozen=True)
class DirectDepthwiseDgradWindowedSpec:
    """Windowed depthwise dgrad kernel (stride 1, cpg = kpg = 1).

    Block geometry (VALU form):
      ``threads_per_block = block_waves * 64``
      ``block_ch = threads_per_block * ch_per_lane``
      Grid: ``(ceil(W / block_w), ceil(C / block_ch), N * ceil(H / block_h))``

    Toeplitz MFMA form (``mfma=True``, gfx950; on gfx1250 the same form on
    the wave32 WMMA, with ``wave_size=32``): every wave owns 8 channels,
    so ``block_ch = 8 * block_waves``; a block covers ``tile_w = 32 / w_fold``
    columns of ``w_fold`` images. Grid:
    ``(ceil(W / tile_w), ceil(C / block_ch), ceil(N / w_fold) * ceil(H / block_h))``.
    ``block_w`` and ``ch_per_lane`` do not apply (``ch_per_lane`` must stay 1;
    ``block_w`` is left out of the kernel name).

    ``block_h`` (dX rows per block) is a build-time tile height; the image
    height is a kernarg, and rows past it are guarded at run time. A block
    whose tile covers the whole image computes the zero padding rows of dY
    too (they read as zero), which a shorter tile spends less of.

    The MFMA form multiplies one-hot weights against 8 channels at once, so a
    non-finite dY value reaches every dX element of its 8-channel group, in
    its rows of the receptive field and over ``4 * ceil((KW + 1) / 4)``
    columns: the field plus the zero-weight taps of the passes
    (``0 * Inf = NaN``). Finite inputs give the same results as the VALU
    form up to fp32 summation order.
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise_dgrad_win"
    block_w: int = 8
    block_waves: int = 1
    ch_per_lane: int = 1
    block_h: int = 8  # dX rows per block (a tile height; must be > 0)
    dot2: bool = False
    # Toeplitz matrix form (default off): the MFMA at wave64 (gfx950), the
    # wave32 WMMA at wave_size 32 (gfx1250); w_fold and prefetch_rows apply
    # to it only and must stay 1 otherwise.
    mfma: bool = False
    # Images per block sharing one 16x16 tile (tile_w = 32 / w_fold columns).
    w_fold: int = 1
    # dY window rows in flight ahead of the row being multiplied.
    prefetch_rows: int = 1
    wave_size: int = 64
    # Read the filter rotated by 180 degrees (MFMA form only): the kernel then
    # runs the forward depthwise convolution whose dgrad ``problem`` is the
    # transpose -- dY is the forward input, dX the forward output, and PAD is
    # ``KH - 1 - pad`` (see :func:`dw_win_fwd_problem`). It takes the forward
    # kernarg block. A forward problem may
    # also be grouped with ``cpg = kpg`` a multiple of 8 (at most
    # DW_WIN_MAX_GROUP_CH): a wave's 8 output channels then contract the
    # ``cpg / 8`` 8-channel chunks of their group, with the group's dense
    # weights as A fragments instead of the one-hot diagonal; with cpg 2 or 4
    # (DW_WIN_FWD_SUB_GROUP_CH) one 8-channel chunk holds 4 or 2 groups and
    # the A fragment is block-diagonal.
    fwd: bool = False
    # Forward output stride (``fwd`` only): 2 keeps every second row and
    # column of the stride-1 grid the kernel walks (the problem is then that
    # grid's: see :func:`dw_win_fwd_problem`), skipping the odd rows' MFMAs.
    out_stride: int = 1
    # (grouped MFMA form, cpg a multiple of 32, wave64): the dense
    # channel form. A wave owns 16 channels (a pair of waves one 32-channel
    # group) and one 16x16 tile per in-flight row: tile row m = channel m,
    # tile column n = column n % SUB of image n // SUB (SUB = 16 / w_fold).
    # One atom contracts 32 input channels of one tap, so a row takes
    # KH * KW * cpg / 32 MFMAs per wave and no Toeplitz pass is padded
    # (tile_w = 16 / w_fold).
    dense: bool = False
    # Swizzled LDS staging (wave64 MFMA form): unpadded 16-byte channel
    # chunks, rotated per pixel, at a per-kernel image pitch (see
    # :func:`_dw_win_swz_layout`) instead of the 16-byte pixel pad.
    lds_swz: bool = False
    # XCD-contiguous tile order (gfx950): the launch is remapped so each XCD
    # runs one contiguous run of (column tile, channel block, row band)
    # tiles; neighbouring column tiles then share their window halo in one
    # L2 instead of refetching it on another XCD.
    xcd_tiles: bool = False
    # (dense ``lds_swz`` form): the dY window rows reach LDS by 16-byte
    # LDS-DMA copies straight from memory (no VGPR round trip, one barrier per
    # row) into ``prefetch_rows + 1`` ring buffers; the swizzled chunk order
    # is applied on the source side.
    dma: bool = False
    # (``dma`` form): the dense A fragments (weights) reach LDS by the
    # same 16-byte LDS-DMA copies, one filter row per window row ahead of
    # that row's dY copies (prologue overlap), into min(prefetch_rows, KH)
    # per-wave slots, and are read once into registers (forward: 16-byte
    # reads; dgrad: ds_read_b64_tr_b16 pairs instead of 8 scalar gathers).
    wdma: bool = False

    def __post_init__(self) -> None:
        # Every flag is refused unless it is exactly a bool: read by
        # truthiness, "false" would name and build the flag-on kernel.
        require_annotated_bool_fields(self)

    @property
    def threads_per_block(self) -> int:
        return self.block_waves * self.wave_size

    @property
    def block_ch(self) -> int:
        if self.mfma:
            return self.block_waves * (
                DW_WIN_DENSE_CH if self.dense else DW_DGRAD_MFMA_CH
            )
        return self.threads_per_block * self.ch_per_lane

    @property
    def tile_w(self) -> int:
        """dX columns per block along W (per image)."""
        if self.mfma and self.dense:
            return 16 // self.w_fold
        return _dw_mfma_tile_w(self.w_fold) if self.mfma else self.block_w

    @property
    def n_tiles(self) -> int:
        """Blocks along N (``w_fold`` images per block in the MFMA form)."""
        return -(-self.problem.N // self.w_fold) if self.mfma else self.problem.N

    @property
    def h_tiles(self) -> int:
        return -(-self.problem.H // self.block_h)

    @property
    def grouped(self) -> bool:
        """The grouped forward form: ``cpg = kpg``, a multiple of 8."""
        return self.problem.cpg > 1

    @property
    def cin_chunks(self) -> int:
        """8-channel input chunks a wave contracts (1 for depthwise)."""
        return max(1, self.problem.cpg // DW_DGRAD_MFMA_CH)

    def grid(self) -> Tuple[int, int, int]:
        p = self.problem
        return (
            -(-p.W // self.tile_w),
            -(-p.total_c // self.block_ch),
            self.n_tiles * self.h_tiles,
        )

    def unrolled_fmas(self) -> int:
        """Statically unrolled FMAs per lane (VALU form)."""
        p = self.problem
        return self.block_h * p.KH * p.KW * self.block_w * self.ch_per_lane

    def unrolled_mfmas(self) -> int:
        """Statically unrolled MFMAs per wave (MFMA form)."""
        p = self.problem
        if self.dense:
            return self.block_h * p.KH * p.KW * (p.cpg // DW_WIN_DENSE_K)
        return self.block_h * p.KH * _dw_mfma_passes(p.KW) * self.cin_chunks

    def _mfma_in_passes(self) -> int:
        """16-byte dY loads per thread and window row (MFMA form)."""
        if self.dense:
            win = self.tile_w + self.problem.KW - 1
            per_px = self.block_ch // DW_DGRAD_MFMA_CH
            return ceil_div(self.w_fold * win * per_px, self.threads_per_block)
        return _dw_mfma_in_passes(
            self.tile_w,
            self.problem.KW,
            self.w_fold,
            self.block_ch,
            self.threads_per_block,
        )

    def mfma_frag_vgprs(self) -> int:
        """VGPRs of the register-resident fragments (MFMA form): the one-hot
        weights (KH x passes), the KH accumulator tiles, one row of B
        fragments and the prefetched dY rows, 4 VGPRs each (the fragments 8
        each on the wave32 WMMA)."""
        p = self.problem
        kwp = _dw_mfma_passes(p.KW) * self.cin_chunks
        if self.dense:
            kwp = p.KW * (p.cpg // DW_WIN_DENSE_K)
        rows = self.prefetch_rows * self._mfma_in_passes()
        frag = _dw_toeplitz_lanes(self.wave_size).frag_vgprs
        return frag * (p.KH * kwp + p.KH + kwp) + 4 * rows

    def swz_layout(self):
        """``_dw_win_swz_layout`` of this spec (``lds_swz``)."""
        p = self.problem
        return _dw_win_swz_layout(
            p.KW, self.w_fold, self.block_waves, p.cpg, self.dense, self.out_stride
        )

    def swz_chunks(self) -> Tuple[int, int]:
        """16-byte chunks per buffer of the swizzled dY and dX staging."""
        (wi, ii, ri), (wo, io, ro) = self.swz_layout()
        q = self.block_ch // DW_DGRAD_MFMA_CH
        in_px = ceil_div(self._mfma_in_passes() * self.threads_per_block, q)
        n_in = max(
            _dw_swz_chunk(px, c, wi, ii, q, ri) for px in range(in_px) for c in range(q)
        )
        n_out = max(
            _dw_swz_chunk(px, c, wo, io, q, ro)
            for px in range(self.w_fold * self.tile_w)
            for c in range(q)
        )
        return n_in + 1, n_out + 1

    def dma_in_chunks(self) -> int:
        """16-byte slots of one dY ring buffer of the ``dma`` form: the
        swizzled chunk span rounded up to whole block-wide copies."""
        n_in, _ = self.swz_chunks()
        return ceil_div(n_in, self.threads_per_block) * self.threads_per_block

    def wdma_slot_chunks(self) -> int:
        """16-byte chunks of one wave's ``wdma`` slot: one filter row of the
        wave's 16 channels (KW taps x cpg channels)."""
        return DW_WIN_DENSE_CH * self.problem.KW * self.problem.cpg * 2 // 16

    def wdma_slots(self) -> int:
        return min(self.prefetch_rows, self.problem.KH)

    def mfma_lds_bytes(self) -> int:
        """LDS bytes of the MFMA form: double-buffered dY window rows and dX
        rows, ``block_ch + 8`` channels per pixel (16-byte bank skew)."""
        if self.lds_swz:
            n_in, n_out = self.swz_chunks()
            if self.dma:
                w = 0
                if self.wdma:
                    w = self.wdma_slots() * self.block_waves * self.wdma_slot_chunks()
                return (
                    (self.prefetch_rows + 1) * self.dma_in_chunks() + 2 * n_out + w
                ) * 16
            return 2 * (n_in + n_out) * 16
        return _dw_mfma_lds_bytes(
            self._mfma_in_passes(),
            self.threads_per_block,
            self.block_ch,
            self.w_fold,
            self.tile_w,
        )

    def kernel_name(self) -> str:
        """Every baked fact: the filter and padding, the dtype and each knob.
        The extents are kernargs and stay out of it."""
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        if self.mfma:
            return kernel_name_join(
                self.name,
                f"r{p.KH}s{p.KW}p{p.PAD}",
                f"wv{self.block_waves}",
                f"bh{self.block_h}",
                f"f{self.w_fold}",
                f"pf{self.prefetch_rows}",
                flags={
                    "mfma": True,
                    "bf16": p.dtype == "bf16",
                    "fwd": self.fwd,
                    f"g{p.cpg}": self.grouped,
                    "s2": self.out_stride == 2 or (not self.fwd and p.stride == 2),
                    "dn": self.dense,
                    "sw": self.lds_swz,
                    "xc": self.xcd_tiles,
                    "dma": self.dma,
                    "wd": self.wdma,
                },
            )
        return kernel_name_join(
            self.name,
            f"r{p.KH}s{p.KW}p{p.PAD}",
            f"bw{self.block_w}",
            f"wv{self.block_waves}",
            f"cpl{self.ch_per_lane}",
            f"bh{self.block_h}",
            flags={"dot2": self.dot2, "bf16": p.dtype == "bf16"},
        )

    def validate(self) -> None:
        ok, why = _depthwise_dgrad_win_check(self)
        if not ok:
            raise ValueError(f"DirectDepthwiseDgradWindowedSpec: {why}")


def dw_win_fwd_problem(problem: DirectConvProblem) -> DirectConvProblem:
    """The dgrad problem whose windowed MFMA kernel, with ``fwd=True``, runs
    the depthwise (or grouped) forward convolution ``problem``.

    The forward pass is a dgrad over the rotated filter with the roles of the
    activations swapped: its dX is the forward output, its dY the forward
    input, and its padding ``KH - 1 - PAD`` (the same for "same" padding). At
    stride 2 the dX is the stride-1 grid of ``2 Ho x 2 Wo`` the kernel walks
    (``out_stride=2`` keeps every second row and column). The kernel reads
    the forward kernarg block of ``problem`` itself; this transposed problem
    sizes the spec's launch grid and checks.
    """
    from dataclasses import replace

    if problem.KH != problem.KW:
        # One PAD serves both axes; only a square filter keeps it one value.
        raise ValueError(
            f"the forward windowed kernel needs a square filter "
            f"(got {problem.KH}x{problem.KW})"
        )
    if problem.stride not in (1, 2):
        raise ValueError(
            f"the forward windowed kernel runs stride 1 or 2 (got {problem.stride})"
        )
    # The stride-1 grid the kernel walks: stride x the output extents.
    S = problem.stride
    return replace(
        problem,
        H=S * problem.Ho,
        W=S * problem.Wo,
        PAD=problem.KH - 1 - problem.PAD,
        stride=1,
    )


def _depthwise_dgrad_win_mfma_check(
    spec: DirectDepthwiseDgradWindowedSpec,
) -> Tuple[bool, str]:
    """Knob and resource limits of the MFMA form (``spec.mfma``)."""
    p = spec.problem
    if spec.dot2 or spec.ch_per_lane != 1:
        return False, "mfma excludes dot2 and ch_per_lane > 1"
    if spec.fwd and _dw_toeplitz_lanes(spec.wave_size).k_chunks != 1:
        # The wave32 WMMA runs the depthwise forward (its tap index is
        # computed per K chunk). The grouped form loads its dense A row as
        # one 8-channel K chunk per lane (k_chunks == 1); at k_chunks == 2
        # that A operand would hold the wrong taps. The stride-2 output is
        # validated only on the wave64 MFMA (the gfx950 forward AOT variant).
        if spec.grouped:
            return False, (
                "the grouped fwd form needs the wave64 MFMA (got wave_size=32)"
            )
        if spec.out_stride != 1:
            return False, (
                f"fwd at wave_size=32 needs out_stride=1 (got {spec.out_stride})"
            )
    if spec.dense and not (
        spec.grouped and spec.wave_size == 64 and p.cpg % DW_WIN_DENSE_K == 0
    ):
        return False, (
            f"dense needs the wave64 grouped form with cpg % {DW_WIN_DENSE_K} == 0"
            f" (got cpg={p.cpg}, wave_size={spec.wave_size})"
        )
    if spec.w_fold not in DW_DGRAD_MFMA_W_FOLDS:
        return False, f"w_fold must be 1, 2 or 4 (got {spec.w_fold})"
    if spec.lds_swz and spec.wave_size != 64:
        return False, f"lds_swz needs the wave64 MFMA (got wave_size={spec.wave_size})"
    if spec.xcd_tiles and spec.wave_size != 64:
        return (
            False,
            f"xcd_tiles needs the wave64 MFMA (got wave_size={spec.wave_size})",
        )
    if spec.dma and not (
        spec.lds_swz
        and spec.dense
        and spec.wave_size == 64
        and (spec.fwd or p.stride == 1)
    ):
        return False, "dma needs the dense lds_swz form (wave64, stride-1 window)"
    if spec.wdma and not spec.dma:
        return False, "wdma needs the dma form"
    if spec.prefetch_rows > DW_DGRAD_MFMA_MAX_PREFETCH_ROWS:
        return False, (
            f"prefetch_rows must be <= {DW_DGRAD_MFMA_MAX_PREFETCH_ROWS} "
            f"(got {spec.prefetch_rows})"
        )
    if spec.block_waves > DW_DGRAD_MFMA_MAX_WAVES:
        return False, (
            f"mfma needs block_waves <= {DW_DGRAD_MFMA_MAX_WAVES} "
            f"(got {spec.block_waves})"
        )
    # A plan-time rule: the IR does not depend on the group count. (A grouped
    # forward problem has 8 channels per group, so every count is whole.)
    if not spec.grouped and p.groups % DW_DGRAD_MFMA_CH != 0:
        return False, f"mfma needs groups % {DW_DGRAD_MFMA_CH} == 0 (got {p.groups})"
    if spec.mfma_frag_vgprs() > DW_DGRAD_MFMA_MAX_FRAG_VGPRS:
        return False, (
            f"mfma fragments need {spec.mfma_frag_vgprs()} VGPRs (> "
            f"{DW_DGRAD_MFMA_MAX_FRAG_VGPRS}); lower prefetch_rows or the filter"
        )
    return True, "ok"


def _depthwise_dgrad_win_check(
    spec: DirectDepthwiseDgradWindowedSpec,
) -> Tuple[bool, str]:
    p = spec.problem
    if p.dtype not in ("fp16", "bf16"):
        return False, f"unsupported dtype {p.dtype!r}; expected fp16 or bf16"
    # the dgrad form (not fwd) is grouped too, on the wave64 MFMA.
    grouped = (
        spec.mfma
        and (spec.fwd or spec.wave_size == 64)
        and p.cpg == p.kpg
        and (
            p.cpg % DW_DGRAD_MFMA_CH == 0
            # The forward form also packs 2 or 4 small groups into one
            # 8-channel chunk (block-diagonal A rows).
            or (spec.fwd and p.cpg in DW_WIN_FWD_SUB_GROUP_CH)
        )
        and p.cpg <= DW_WIN_MAX_GROUP_CH
    )
    if (p.cpg != 1 or p.kpg != 1) and not grouped:
        return False, f"requires cpg=kpg=1 (got {p.cpg}, {p.kpg})"
    if grouped and spec.block_ch % p.cpg != 0:
        return False, (
            f"a block must hold whole groups (block_ch={spec.block_ch}, "
            f"cpg={p.cpg})"
        )
    if p.stride != 1:
        # a stride-2 dgrad walks the zero-upsampled dY (wave64 MFMA, an
        # even row tile so every tile starts on a real dY row).
        if not (
            p.stride == 2
            and spec.mfma
            and not spec.fwd
            and spec.wave_size == 64
            and spec.block_h % 2 == 0
        ):
            return (
                False,
                f"requires stride=1, or 2 on the mfma dgrad form (got {p.stride})",
            )
    why = dilation_reason(p)
    if why is not None:
        return False, why
    if p.PAD < 0 or p.Ho <= 0 or p.Wo <= 0:
        return False, f"degenerate geometry (PAD={p.PAD}, Ho={p.Ho}, Wo={p.Wo})"
    if spec.block_w < 1:
        return False, f"block_w must be >= 1 (got {spec.block_w})"
    if spec.block_h < 1:
        return False, (
            f"block_h must be >= 1 (got {spec.block_h}); the image height is a "
            "kernarg, so a block covers a tile of rows"
        )
    if spec.block_waves < 1 or spec.threads_per_block > 1024:
        return False, f"block_waves must give 1..1024 threads (got {spec.block_waves})"
    if spec.ch_per_lane not in (1, 2, 4, 8):
        return False, f"ch_per_lane must be 1, 2, 4 or 8 (got {spec.ch_per_lane})"
    if p.groups % spec.ch_per_lane != 0:
        return False, (
            f"groups={p.groups} is not a multiple of ch_per_lane={spec.ch_per_lane}"
        )
    if spec.dot2 and spec.ch_per_lane != 1:
        return False, f"dot2 requires ch_per_lane=1 (got {spec.ch_per_lane})"
    if spec.prefetch_rows < 1:
        return False, f"prefetch_rows must be >= 1 (got {spec.prefetch_rows})"
    if spec.fwd and not spec.mfma:
        return False, "fwd requires mfma"
    if spec.fwd and p.KH != p.KW:
        # One PAD serves both axes; only a square filter keeps it one value.
        return False, f"fwd requires a square filter (got {p.KH}x{p.KW})"
    if spec.out_stride not in (1, 2) or (spec.out_stride != 1 and not spec.fwd):
        return False, f"out_stride must be 1, or 2 with fwd (got {spec.out_stride})"
    if spec.block_h % spec.out_stride:
        return False, (
            f"block_h={spec.block_h} must be a multiple of out_stride="
            f"{spec.out_stride}"
        )
    if spec.mfma:
        ok, why = _depthwise_dgrad_win_mfma_check(spec)
        if not ok:
            return False, why
    elif spec.w_fold != 1 or spec.prefetch_rows != 1 or spec.dense:
        return False, (
            f"w_fold, prefetch_rows and dense require mfma (got w_fold="
            f"{spec.w_fold}, prefetch_rows={spec.prefetch_rows}, dense={spec.dense})"
        )
    elif spec.lds_swz or spec.xcd_tiles or spec.dma or spec.wdma:
        return False, "lds_swz, xcd_tiles and dma require mfma"
    # A plan-time rule (the IR does not depend on it): every in-range byte
    # offset plus a sentinel must stay a valid unsigned 32-bit offset.
    dy_bytes = p.N * p.Ho * p.Wo * p.total_c * 2
    dx_bytes = p.N * p.H * p.W * p.total_c * 2
    if max(dy_bytes, dx_bytes) > DW_DGRAD_WIN_MAX_TENSOR_BYTES:
        return False, (
            f"dY/dX of {max(dy_bytes, dx_bytes)} bytes exceed the "
            f"{DW_DGRAD_WIN_MAX_TENSOR_BYTES}-byte sentinel addressing range"
        )
    if spec.mfma:
        if spec.unrolled_mfmas() > DW_DGRAD_MFMA_MAX_UNROLL:
            return False, (
                f"unrolled body too large ({spec.unrolled_mfmas()} MFMAs > "
                f"{DW_DGRAD_MFMA_MAX_UNROLL}); lower block_h"
            )
        if spec.mfma_lds_bytes() > DW_DGRAD_MFMA_LDS_BUDGET:
            return False, (
                f"mfma stages {spec.mfma_lds_bytes()} LDS bytes per workgroup "
                f"(budget {DW_DGRAD_MFMA_LDS_BUDGET}); lower block_waves"
            )
    elif spec.unrolled_fmas() > DW_DGRAD_WIN_MAX_UNROLL:
        return False, (
            f"unrolled body too large ({spec.unrolled_fmas()} FMAs > "
            f"{DW_DGRAD_WIN_MAX_UNROLL}); lower block_w or block_h"
        )
    # Grid Z = n_tiles * h_tiles (grid()): images (w_fold per tile in the MFMA
    # form) times the row tiles of H.
    why = _grid_z_reason(spec.n_tiles * spec.h_tiles)
    if why is not None:
        return False, why
    return True, "ok"


def is_valid_depthwise_dgrad_win_spec(
    spec: DirectDepthwiseDgradWindowedSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a windowed depthwise dgrad spec on ``arch``."""
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    if spec.dot2 and arch not in DW_DGRAD_WIN_DOT2_ARCHES:
        return False, f"dot2 needs one of {DW_DGRAD_WIN_DOT2_ARCHES} (got {arch})"
    if spec.mfma:
        if spec.wave_size == 32:
            if arch not in DW_DGRAD_WMMA_ARCHES:
                return (
                    False,
                    f"wave32 mfma needs one of {DW_DGRAD_WMMA_ARCHES} (got {arch})",
                )
        elif arch not in DW_DGRAD_MFMA_ARCHES:
            # A wave32 target runs the form on the WMMA, at wave_size 32.
            hint = "; set wave_size=32" if arch in DW_DGRAD_WMMA_ARCHES else ""
            return (
                False,
                f"mfma needs one of {DW_DGRAD_MFMA_ARCHES} (got {arch}){hint}",
            )
    if spec.xcd_tiles and arch not in _XCD_TILES_ARCHES:
        return False, (
            f"xcd_tiles is built for {sorted(_XCD_TILES_ARCHES)} only (got {arch})"
        )
    return _depthwise_dgrad_win_check(spec)


def _dw_win_byte_strides(b: IRBuilder, params: Dict[str, Value], fwd: bool = False):
    """Byte strides of the dgrad tensors from the element-stride kernargs:
    ``(dy_img, dy_row, dy_px, dx_img, dx_row, dx_px)``. Under the forward
    ABI (``fwd``) dY is the forward input A and dX the forward output D."""
    c2 = b.const_i32(2)
    names = (
        (
            "p_A_stride_n",
            "p_A_stride_hi",
            "p_A_stride_wi",
            "p_D_stride_n",
            "p_D_stride_ho",
            "p_D_stride_wo",
        )
        if fwd
        else (
            "p_dY_stride_n",
            "p_dY_stride_ho",
            "p_dY_stride_wo",
            "p_dX_stride_n",
            "p_dX_stride_hi",
            "p_dX_stride_wi",
        )
    )
    return tuple(b.mul(params[n], c2) for n in names)


def _dw_win_tile(b: IRBuilder, p_Hi: Value, rows: int, bz: Optional[Value] = None):
    """``(image_tile, h0)`` of this block: block z is
    ``image_tile * h_tiles + h_tile`` with ``h_tiles = ceil(p_Hi / rows)``."""
    if bz is None:
        bz = b.block_id_z()
    c_rows = b.const_i32(rows)
    h_tiles = b.div(b.add(p_Hi, b.const_i32(rows - 1)), c_rows)
    n_tile = b.div(bz, h_tiles)
    h0 = b.mul(b.sub(bz, b.mul(n_tile, h_tiles)), c_rows)
    return n_tile, h0


def build_direct_depthwise_dgrad_windowed(
    spec: DirectDepthwiseDgradWindowedSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the windowed depthwise dgrad kernel (stride 1).

    Tensor roles (direct dgrad ABI, ``emit_direct_params(direction="dgrad")``):
      A param — dY: output gradient, shape [N, Ho, Wo, groups], NHWK
      B param — W:  weights,          shape [groups, KH, KW, 1], KRSC
      D param — dX: input gradient,   shape [N, H, W, groups],   NHWC

    dX[n, hi, wi, c] = sum_{r, s} W[c, r, s] * dY[n, hi + PAD - r, wi + PAD - s, c].

    Each block owns ``block_h`` dX rows starting at ``h0``. Local dY row ``y``
    (``ho = h0 + y + PAD - (KH - 1)``) feeds dX local rows
    ``y + r - (KH - 1)``; KH circular slots of ``block_w`` accumulators hold
    the rows in flight, and local row ``y - (KH - 1)`` is flushed after row
    ``y``. dY rows outside [0, p_Ho) read zero through the uniform sentinel;
    dX rows past p_Hi drop their stores the same way.
    """
    spec.validate()
    ok, why = is_valid_depthwise_dgrad_win_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseDgradWindowedSpec for {arch}: {why}")
    if spec.mfma:
        return _build_dw_dgrad_win_toeplitz(spec, arch)

    p = spec.problem
    BW = spec.block_w
    CPL = spec.ch_per_lane
    KH, KW, PAD = p.KH, p.KW, p.PAD
    ROWS = spec.block_h
    WIN = BW + KW - 1
    N_PAIRS = (KW + 1) // 2

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block

    io_type = _io_type(p.dtype)
    params = emit_direct_params(b, direction="dgrad", io_type=io_type)
    p_Hi = params["p_Hi"]
    p_Wi = params["p_Wi"]
    p_Ho = params["p_Ho"]
    p_Wo = params["p_Wo"]

    c0 = b.const_i32(0)
    oob_lane = b.const_i32(DW_DGRAD_WIN_OOB_LANE)
    oob_uniform = b.const_i32(DW_DGRAD_WIN_OOB_UNIFORM)
    zero_f32 = b.const_f32(0.0)
    zero_acc = b.vector_splat(zero_f32, CPL) if CPL > 1 else zero_f32

    tid = b.thread_id_x()
    bx = b.block_id_x()
    by = b.block_id_y()
    n, h0 = _dw_win_tile(b, p_Hi, ROWS)
    wi0 = b.mul(bx, b.const_i32(BW))
    lane_ch = b.mul(tid, b.const_i32(CPL)) if CPL > 1 else tid
    ch = b.add(b.mul(by, b.const_i32(spec.block_ch)), lane_ch)
    ch_ok = b.cmp_lt(ch, params["p_groups"])
    ch_bytes = b.mul(ch, b.const_i32(2))
    w_lane = b.select(ch_ok, b.mul(ch, b.const_i32(KH * KW * 2)), oob_lane)
    dy_img, dy_row_bytes, dy_px, dx_img, dx_row_bytes, dx_px = _dw_win_byte_strides(
        b, params
    )

    a_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    b_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    d_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    def load_half(rsrc: Value, off: Value) -> Value:
        return _buf_load_half(b, p.dtype, rsrc, off, c0)

    # Preload W[ch + i, r, s]: f32 per tap (CPL-wide), or 16-bit tap pairs
    # (s, s + 1) for dot2 with a zero partner for an odd KW.
    weights: List[List[Value]] = []
    if spec.dot2:
        raw_w = [
            [
                load_half(b_rsrc, b.add(w_lane, b.const_i32((r * KW + s) * 2)))
                for s in range(KW)
            ]
            for r in range(KH)
        ]
        weights = _pack_dot2_weights(b, p.dtype, io_type, raw_w, zero_f32)
    else:
        for r in range(KH):
            row: List[Value] = []
            for s in range(KW):
                comps = [
                    b.cast_to_f32(
                        load_half(
                            b_rsrc,
                            b.add(w_lane, b.const_i32(((i * KH + r) * KW + s) * 2)),
                        )
                    )
                    for i in range(CPL)
                ]
                row.append(b.vec_pack(comps, F32) if CPL > 1 else comps[0])
            weights.append(row)

    # Lane parts of the dY window and dX store offsets: window column t reads
    # wo = wi0 + PAD - (KW - 1) + t, store column j writes wi = wi0 + j. Both
    # are row-invariant, so the column guard is folded in once here (wi0 >= 0,
    # so a column at a non-negative offset needs no lower bound).
    win_lane: List[Value] = []
    for t in range(WIN):
        rel = PAD - (KW - 1) + t
        wo = b.add(wi0, b.const_i32(rel))
        ok = b.cmp_lt(wo, p_Wo)
        if rel < 0:
            ok = b.land(b.cmp_ge(wo, c0), ok)
        ok = b.land(ch_ok, ok)
        win_lane.append(b.select(ok, b.add(ch_bytes, b.mul(wo, dy_px)), oob_lane))
    out_lane: List[Value] = []
    for j in range(BW):
        wi = b.add(wi0, b.const_i32(j))
        ok = b.land(ch_ok, b.cmp_lt(wi, p_Wi))
        out_lane.append(b.select(ok, b.add(ch_bytes, b.mul(wi, dx_px)), oob_lane))

    dy_n = b.mul(n, dy_img)
    dx_n = b.mul(n, dx_img)

    row_ok: Dict[int, Value] = {}

    def load_window(y: int) -> List[Value]:
        """Issue the raw dY window loads of local row ``y``."""
        rel_ho = y + PAD - (KH - 1)
        ho = b.add(h0, b.const_i32(rel_ho))
        ok = b.cmp_lt(ho, p_Ho)
        if rel_ho < 0:
            ok = b.land(b.cmp_ge(ho, c0), ok)
        row_ok[y] = ok
        part = b.add(dy_n, b.mul(ho, dy_row_bytes))
        dy_row = b.select(ok, part, oob_uniform)
        raw: List[Value] = []
        for t in range(WIN):
            off = b.add(win_lane[t], dy_row)
            if CPL == 1:
                raw.append(load_half(a_rsrc, off))
            else:
                raw.append(_buf_load_vN(b, p.dtype, a_rsrc, off, c0, CPL // 2))
        b.sched_barrier(0)
        return raw

    def widen(v: Value) -> Value:
        if CPL == 1:
            return b.cast_to_f32(v)
        return b.vec_pack([b.cast_to_f32(b.vec_extract(v, i)) for i in range(CPL)], F32)

    def taps(y: int, rs: List[int], raw: List[Value], accs: List[Value]) -> List[Value]:
        """Row ``y``'s taps into the accumulators of its filter rows ``rs``
        (``accs`` holds ``BW`` per filter row, in ``rs`` order)."""
        out = list(accs)
        if spec.dot2:
            # pair[t] = (x[t], x[t - 1]): taps (s, s + 1) of output column j
            # read window columns j + KW - 1 - s and the one to its left.
            # An odd KW's last pair (w[KW - 1], 0) reads tail[j] = (x[j], 0)
            # so the zero weight never meets a dY value outside the
            # receptive field (0 * Inf would turn a finite dX into NaN).
            # Full pairs then only read t >= 2 (none at all for KW == 1).
            t_lo = 0 if KW % 2 == 0 else (2 if KW > 1 else WIN)
            pair = {
                t: b.vec_pack([raw[t], raw[t - 1] if t > 0 else raw[t]], io_type)
                for t in range(t_lo, WIN)
            }
            tail = (
                [_dot2_tail_pair(b, io_type, raw[j]) for j in range(BW)]
                if KW % 2
                else []
            )
            k_order = _dot2_pair_order(KW)
            for i, r in enumerate(rs):
                for k in k_order:
                    for j in range(BW):
                        if 2 * k + 1 == KW:
                            x = tail[j]
                        else:
                            x = pair[j + KW - 1 - 2 * k]
                        out[i * BW + j] = b.fdot2(weights[r][k], x, out[i * BW + j])
        else:
            win = [widen(v) for v in raw]
            for i, r in enumerate(rs):
                for s in range(KW):
                    for j in range(BW):
                        x = win[j + KW - 1 - s]
                        a_ij = out[i * BW + j]
                        if CPL > 1:
                            out[i * BW + j] = b.vector_fma(weights[r][s], x, a_ij)
                        else:
                            out[i * BW + j] = b.fma(weights[r][s], x, a_ij)
        return out

    # The KH - 1 halo rows of the dY window (the rows outside the tile's own
    # dX rows) are the ones that fall outside the image when a tile covers
    # it. Such a row adds nothing, so its taps run under a block-uniform
    # guard: a one-trip loop carrying the accumulators they touch. (A row
    # inside the tile but past the image still adds zeros; guarding it would
    # cost every full tile.)
    c1 = b.const_i32(1)
    n_rows = ROWS + KH - 1
    pending = load_window(0)
    acc: List[List[Value]] = [[zero_acc] * BW for _ in range(KH)]
    for y in range(n_rows):
        # Filter rows r whose dX row y + r - (KH - 1) this block owns.
        rs = [r for r in range(KH) if 0 <= y + r - (KH - 1) < ROWS]
        slots = [(y + r - (KH - 1)) % KH for r in rs]
        raw = pending
        if y + 1 < n_rows:
            pending = load_window(y + 1)
        accs = [acc[sl][j] for sl in slots for j in range(BW)]
        rel_ho = y + PAD - (KH - 1)
        if rel_ho < 0 or rel_ho >= ROWS:
            trip = b.select(row_ok[y], c1, c0)
            loop = b.scf_for_iter(
                c0,
                trip,
                c1,
                [(f"dww_y{y}_i{i}", v) for i, v in enumerate(accs)],
                iv_name=f"dww_y{y}",
            )
            with loop as (_, carried):
                b.scf_yield(*taps(y, rs, raw, carried))
            accs = loop.results
        else:
            accs = taps(y, rs, raw, accs)
        for i, sl in enumerate(slots):
            acc[sl] = accs[i * BW : (i + 1) * BW]

        hi_local = y - (KH - 1)
        if not 0 <= hi_local < ROWS:
            continue
        slot = hi_local % KH
        hi = b.add(h0, b.const_i32(hi_local))
        part = b.add(dx_n, b.mul(hi, dx_row_bytes))
        dx_row = b.select(b.cmp_lt(hi, p_Hi), part, oob_uniform)
        for j in range(BW):
            off = b.add(out_lane[j], dx_row)
            if CPL == 1:
                if p.dtype == "bf16":
                    b.buffer_store_bf16(
                        d_rsrc, off, c0, b.trunc_f32_to_bf16(acc[slot][j])
                    )
                else:
                    b.buffer_store_f16(
                        d_rsrc, off, c0, b.trunc_f32_to_f16(acc[slot][j])
                    )
            else:
                _buf_store_vN(
                    b,
                    p.dtype,
                    d_rsrc,
                    off,
                    c0,
                    _trunc_f32(b, p.dtype, acc[slot][j]),
                    CPL // 2,
                )
            acc[slot][j] = zero_acc

    return b.kernel


@dataclass(frozen=True)
class _DwToeplitzAtom:
    """The 16x16x32 atom of the Toeplitz form, picked once per kernel from
    ``spec.wave_size``: the MFMA at wave64 (gfx950) or the WMMA at wave32
    (gfx1250). Everything else in :func:`_build_dw_dgrad_win_toeplitz` is
    shared; the atom fixes only the lane layout of the fragments.

    ``k_chunks`` is the number of 8-channel K chunks ``j`` a lane carries:
    1 on the wave64 MFMA (K group ``t = lane // 16``), 2 on the wave32 WMMA
    (``K = 16 t .. 16 t + 15``). A lane's window column offset is then
    ``u = k_chunks * t + j``, and its D fragment holds ``4 * k_chunks`` f32
    accumulators.
    """

    wave: int
    k_chunks: int
    wmma_op: MmaOp | None = None  # None: the MFMA intrinsic

    @property
    def acc_len(self) -> int:
        """f32 accumulators (D channels) per lane."""
        return 4 * self.k_chunks

    @property
    def frag_vgprs(self) -> int:
        """VGPRs of one A, B or D fragment: ``8 * k_chunks`` 16-bit A / B
        slots or ``4 * k_chunks`` f32 accumulators per lane."""
        return 4 * self.k_chunks

    def mma(self, b: IRBuilder, dtype: str, a: Value, x: Value, acc: Value) -> Value:
        if self.wmma_op is None:
            return _mfma(b, dtype, "16x16x32", a, x, acc)
        return b.mma(self.wmma_op, a, x, acc)


def _dw_toeplitz_lanes(wave_size: int) -> _DwToeplitzAtom:
    """The lane geometry of the Toeplitz atom at ``wave_size``, without its op:
    the one place the form's wave size picks the MFMA (wave64, one K chunk per
    lane) or the WMMA (wave32, two). The validator's limits and
    :func:`_dw_toeplitz_atom` both read it."""
    if wave_size == 32:
        return _DwToeplitzAtom(wave=32, k_chunks=2)
    return _DwToeplitzAtom(wave=64, k_chunks=1)


def _dw_toeplitz_atom(
    spec: DirectDepthwiseDgradWindowedSpec, arch: str
) -> _DwToeplitzAtom:
    """The :class:`_DwToeplitzAtom` of ``spec`` on ``arch`` (no IR emitted):
    :func:`_dw_toeplitz_lanes` plus the WMMA op on the wave32 form."""
    lanes = _dw_toeplitz_lanes(spec.wave_size)
    if lanes.k_chunks == 1:
        return lanes
    from rocke.core.arch import ArchTarget

    ab = "bf16" if spec.problem.dtype == "bf16" else "f16"
    op = ArchTarget.from_gfx(arch).mma.op_for_shape(
        family="wmma", a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=16, n=16, k=32
    )
    return _DwToeplitzAtom(wave=lanes.wave, k_chunks=lanes.k_chunks, wmma_op=op)


def _build_dw_dgrad_win_toeplitz(
    spec: DirectDepthwiseDgradWindowedSpec,
    arch: str,
    kernel_name: Optional[str] = None,
) -> KernelDef:
    """Toeplitz form of the windowed depthwise dgrad kernel (``spec.mfma``):
    the 16x16x32 MFMA at wave64 (gfx950) or the 16x16x32 WMMA at wave32
    (gfx1250), picked once by :func:`_dw_toeplitz_atom`.

    Each wave owns 8 channels and one 16x16 fp32 tile per in-flight dX row:
    tile row ``m = 8 q + k`` is channel ``k`` at column parity ``q``, tile
    column ``n`` is the column pair ``n % SUB`` of image ``n // SUB``
    (``SUB = 16 / w_fold``). One 16x16x32 atom contracts 8 channels x 4
    window columns, so a filter row takes ``ceil((KW + 1) / 4)`` passes.
    Lane ``l`` (``t = l // 16``) carries ``k_chunks`` 8-channel K chunks
    ``j`` (1 on the MFMA, 2 on the WMMA), at ``u = k_chunks * t + j``:

    - A: the one-hot weight ``W[k, r, KW - 1 - s]`` at slot ``8 j + k``,
      ``s = 4 ph + u - q`` (zero outside ``[0, KW)``);
    - B: the 8 channels of window column ``2 (n % SUB) + u + 4 ph``
      (one ``ds_read_b128`` per chunk);
    - D, MFMA: channels ``4 (t % 2) .. + 3`` at column ``2 (n % SUB) + t // 2``;
      WMMA: the wave's 8 channels at column ``2 (n % SUB) + t`` (tile rows
      ``8 t .. 8 t + 7`` = channels 0..7 at column parity ``t``).

    The off-diagonal products are discarded work. They are also why a
    non-finite dY value spreads: ``0 * Inf`` is NaN, so it reaches the other
    7 channels of its group, and the zero-weight taps of the passes widen the
    receptive field to ``4 * KWP`` columns (``4 * KWP - KW`` extra ones).

    Memory path: per barrier phase the block writes the next dY window row
    (loaded ``prefetch_rows`` rows ahead with coalesced 16-byte loads) into
    one half of an LDS double buffer and the previous finished dX row into
    one half of a second double buffer, syncs once, then every wave reads its
    B fragments with ``ds_read_b128`` and the block drains the staged dX row
    with 16-byte stores of whole channel runs per pixel. Images of a tile
    past p_N, columns outside the image and channels past p_groups read zero
    and drop their stores through the lane sentinel; rows outside the image
    through the uniform one.

    ``fwd`` reads the rotated filter. Its grouped form and ``out_stride=2``
    are wave64 MFMA modes (the grouped A row below is one K chunk per lane);
    the depthwise ``fwd`` at stride 1 also runs on the wave32 WMMA, where it
    serves the gfx1250 depthwise forward (:mod:`conv_direct_dw_fwd_wmma`,
    which builds through ``kernel_name``). In ``fwd`` the window columns are
    offset by the row padding (the forward ``-pad`` on both axes), so a
    rectangular filter keeps one forward ``PAD``.

    ``kernel_name`` overrides ``spec.kernel_name()`` (no validation here:
    the caller has validated ``spec``).
    """
    p = spec.problem
    KH, KW, PAD = p.KH, p.KW, p.PAD
    F = spec.w_fold
    SUB = 16 // F
    TW = spec.tile_w
    KWP = _dw_mfma_passes(KW)
    U = TW + 4 * KWP - 2  # window columns per image
    DN = spec.dense
    if DN:
        U = TW + KW - 1
    ROWS = spec.block_h
    THREADS = spec.threads_per_block
    BLOCK_CH = spec.block_ch
    PER_PX = BLOCK_CH // DW_DGRAD_MFMA_CH  # 16-byte channel chunks per pixel
    CH_PAD = BLOCK_CH + DW_DGRAD_MFMA_CH
    io_type = _io_type(p.dtype)
    SW = spec.lds_swz
    DMA = spec.dma
    WD = spec.wdma

    FWD = spec.fwd
    S = spec.out_stride
    # a stride-2 dgrad is the stride-1 dgrad over
    # dY upsampled with zeros (dY_up[2 i] = dY[i], odd rows/columns zero). The
    # kernel walks dY_up: odd window rows are skipped at build time (block_h is
    # even, so h0 is), odd window columns read zero.
    IS = 1 if FWD else p.stride
    # First window column relative to the tile: the forward pads both axes
    # by the same amount, the row's (equal to the dgrad's for a square filter).
    COL0 = PAD - (KH - 1) if FWD else PAD - (KW - 1)

    b = IRBuilder(kernel_name or spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, direction="fwd" if FWD else "dgrad", io_type=io_type)
    p_N = params["p_N"]
    if FWD:
        # The forward ABI: the rows this kernel produces (its dX) are the
        # forward output and the rows it streams (its dY) the forward input.
        # A stride-S output is every S-th row and column of the stride-1 grid
        # the kernel walks, S times its extent.
        p_Hi = params["p_Ho"]
        p_Wi = params["p_Wo"]
        if S > 1:
            c_S = b.const_i32(S)
            p_Hi = b.mul(p_Hi, c_S)
            p_Wi = b.mul(p_Wi, c_S)
        p_Ho = params["p_Hi"]
        p_Wo = params["p_Wi"]
    else:
        p_Hi = params["p_Hi"]
        p_Wi = params["p_Wi"]
        p_Ho = params["p_Ho"]
        p_Wo = params["p_Wo"]
    p_G = params["p_groups"]
    G8 = spec.grouped
    CPG = p.cpg
    H8 = spec.cin_chunks
    if G8:
        # The channel count bounding every access: cpg channels per group.
        p_G = b.mul(p_G, b.const_i32(CPG))

    c0 = b.const_i32(0)
    oob_lane = b.const_i32(DW_DGRAD_WIN_OOB_LANE)
    oob_uniform = b.const_i32(DW_DGRAD_WIN_OOB_UNIFORM)
    atom = _dw_toeplitz_atom(spec, arch)
    J = atom.k_chunks
    zero_acc = b.zero_vec_f32(atom.acc_len)
    zero_f32 = b.const_f32(0.0)
    zero_half = _trunc_f32_elem(b, p.dtype, zero_f32)

    tid = b.thread_id_x()
    bx = b.block_id_x()
    by = b.block_id_y()
    bz = None
    if spec.xcd_tiles:
        # Launch order is column tile fastest, then channel block, then
        # (image tile, row band). Remap it to XCD-contiguous runs so the
        # column tiles sharing a window halo land in one L2; the grid comes
        # from the kernargs, only the XCD count is baked.
        xc_gx = b.div(b.add(p_Wi, b.const_i32(TW - 1)), b.const_i32(TW))
        xc_gy = b.div(b.add(p_G, b.const_i32(BLOCK_CH - 1)), b.const_i32(BLOCK_CH))
        xc_gz = b.mul(
            b.div(b.add(p_N, b.const_i32(F - 1)), b.const_i32(F)),
            b.div(b.add(p_Hi, b.const_i32(ROWS - 1)), b.const_i32(ROWS)),
        )
        xc_gxy = b.mul(xc_gx, xc_gy)
        xc_lin = b.add(bx, b.add(b.mul(by, xc_gx), b.mul(b.block_id_z(), xc_gxy)))
        xc_lin = chiplet_transform_chunked_runtime(
            b,
            xc_lin,
            num_wgs=b.mul(xc_gxy, xc_gz),
            num_xcds=_XCD_TILES_ARCHES[arch],
        )
        bx = b.mod(xc_lin, xc_gx)
        by = b.mod(b.div(xc_lin, xc_gx), xc_gy)
        bz = b.div(xc_lin, xc_gxy)
    n_tile, h0 = _dw_win_tile(b, p_Hi, ROWS, bz)
    c_wave_size = b.const_i32(atom.wave)
    lane = b.mod(tid, c_wave_size)
    wave = b.div(tid, c_wave_size)
    x0 = b.mul(bx, b.const_i32(TW))
    img0 = b.mul(n_tile, b.const_i32(F))
    ch_blk = b.mul(by, b.const_i32(BLOCK_CH))
    wave_ch = b.mul(wave, b.const_i32(DW_WIN_DENSE_CH if DN else DW_DGRAD_MFMA_CH))
    c_wave = b.add(ch_blk, wave_ch)
    ch_ok = b.cmp_lt(c_wave, p_G)
    c16 = b.const_i32(16)
    c8 = b.const_i32(8)
    col16 = b.mod(lane, c16)  # tile row m (A) / tile column n (B, D)
    t = b.div(lane, c16)  # K group of A/B; row quad (MFMA) / octet (WMMA) of D
    k = b.mod(col16, c8)
    q = b.div(col16, c8)
    dy_img, dy_row_bytes, dy_px, dx_img, dx_row_bytes, dx_px = _dw_win_byte_strides(
        b, params, fwd=FWD
    )

    a_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    b_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    d_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    # One-hot A fragments weights[r][ph]: W[k, r, KW - 1 - s] at slot 8 j + k.
    # The grouped form (wave64 only) loads the group's dense row instead:
    # weights[r][ph][h] is W[k, ., ., 8h .. 8h+7], one 16-byte load of input
    # chunk h at slots 0..7.
    tap_bytes = CPG * 2
    w_base = b.mul(b.add(c_wave, k), b.const_i32(KH * KW * tap_bytes))
    if G8 and not FWD:
        # The grouped dgrad contracts the group's dY channels: slot j of
        # input chunk h is W[kb + 8 h + j, r, KW - 1 - s, c_loc], gathered with
        # 16-bit loads (the forward layout [K][KH][KW][cpg] keeps the dX
        # channel innermost).
        c_cpg_w = b.const_i32(CPG)
        kb = b.mul(b.div(c_wave, c_cpg_w), c_cpg_w)
        c_loc = b.add(b.mod(c_wave, c_cpg_w), k)
        w_base = b.add(
            b.mul(kb, b.const_i32(KH * KW * tap_bytes)), b.mul(c_loc, b.const_i32(2))
        )
    c_KW = b.const_i32(KW)
    is_k = [] if G8 else [b.cmp_eq(k, b.const_i32(j)) for j in range(DW_DGRAD_MFMA_CH)]
    weights: List[List[Value]] = []
    H32 = CPG // DW_WIN_DENSE_K if DN else 0
    if DN:
        # Dense A fragments weights[r][s][h]: lane (m, t) holds output
        # channel c_wave + m against the 8 input channels 32 h + 8 t .. + 7
        # of its group at tap (r, s) (s = window column - output column).
        kk_bytes = KH * KW * tap_bytes
        c_m = b.add(c_wave, col16)
        if not FWD:
            c_cpg_w = b.const_i32(CPG)
            kb = b.mul(b.div(c_m, c_cpg_w), c_cpg_w)
            c_loc2 = b.mul(b.mod(c_m, c_cpg_w), b.const_i32(2))
        for r in range(0 if WD else KH):
            row = []
            for s_ in range(KW):
                hs = []
                for h in range(H32):
                    kin = b.add(b.mul(t, c8), b.const_i32(DW_WIN_DENSE_K * h))
                    if FWD:
                        tap = (KH - 1 - r) * KW + s_
                        off = b.add(
                            b.mul(c_m, b.const_i32(kk_bytes)),
                            b.add(
                                b.const_i32(tap * tap_bytes), b.mul(kin, b.const_i32(2))
                            ),
                        )
                        hs.append(
                            _buf_load_vN(
                                b,
                                p.dtype,
                                b_rsrc,
                                b.select(ch_ok, off, oob_lane),
                                c0,
                                4,
                            )
                        )
                        continue
                    tap = r * KW + KW - 1 - s_
                    base = b.add(
                        b.mul(b.add(kb, kin), b.const_i32(kk_bytes)),
                        b.add(b.const_i32(tap * tap_bytes), c_loc2),
                    )
                    halves = [
                        _buf_load_half(
                            b,
                            p.dtype,
                            b_rsrc,
                            b.select(
                                ch_ok, b.add(base, b.const_i32(i * kk_bytes)), oob_lane
                            ),
                            c0,
                        )
                        for i in range(DW_DGRAD_MFMA_CH)
                    ]
                    hs.append(b.vec_pack(halves, io_type))
                row.append(hs)
            weights.append(row)
        if WD:
            # Filled row by row from the LDS slots (see ``dma_w``).
            weights = [None] * KH  # type: ignore[list-item]
    for r in range(KH if not DN else 0):
        row: List[Value] = []
        for ph in range(KWP):
            comps: list[Value] = []
            for j in range(J):
                u = t if J == 1 else b.mul(t, b.const_i32(J))
                s = b.sub(b.add(u, b.const_i32(4 * ph + j)), q)
                ok = b.land(ch_ok, b.land(b.cmp_ge(s, c0), b.cmp_lt(s, c_KW)))
                if spec.fwd:
                    # The rotated filter: W[k, KH - 1 - r, s].
                    tap = b.add(b.const_i32((KH - 1 - r) * KW), s)
                else:
                    tap = b.sub(b.const_i32(r * KW + KW - 1), s)
                off = b.select(
                    ok, b.add(w_base, b.mul(tap, b.const_i32(tap_bytes))), oob_lane
                )
                if G8 and not FWD:
                    kk_bytes = KH * KW * tap_bytes
                    comps = []
                    for h in range(H8):
                        halves = [
                            _buf_load_half(
                                b,
                                p.dtype,
                                b_rsrc,
                                b.select(
                                    ok,
                                    b.add(off, b.const_i32((8 * h + i) * kk_bytes)),
                                    oob_lane,
                                ),
                                c0,
                            )
                            for i in range(DW_DGRAD_MFMA_CH)
                        ]
                        comps.append(b.vec_pack(halves, io_type))
                    continue
                if G8 and CPG < DW_DGRAD_MFMA_CH:
                    # Block-diagonal chunk: slot i (channel c_wave + i) is in
                    # channel k's group iff i // cpg == k // cpg; its weight is
                    # W[k, ., ., i % cpg].
                    ws = [
                        _buf_load_half(
                            b, p.dtype, b_rsrc, b.add(off, b.const_i32(2 * i)), c0
                        )
                        for i in range(CPG)
                    ]
                    k_grp = b.div(k, b.const_i32(CPG))
                    comps = [
                        b.vec_pack(
                            [
                                b.select(
                                    b.cmp_eq(k_grp, b.const_i32(i // CPG)),
                                    ws[i % CPG],
                                    zero_half,
                                )
                                for i in range(DW_DGRAD_MFMA_CH)
                            ],
                            io_type,
                        )
                    ]
                    continue
                if G8:
                    comps = [
                        _buf_load_vN(
                            b, p.dtype, b_rsrc, b.add(off, b.const_i32(16 * h)), c0, 4
                        )
                        for h in range(H8)
                    ]
                    continue
                w = _buf_load_half(b, p.dtype, b_rsrc, off, c0)
                comps += [
                    b.select(is_k[i], w, zero_half) for i in range(DW_DGRAD_MFMA_CH)
                ]
            row.append(comps if G8 else b.vec_pack(comps, io_type))
        weights.append(row)
    if G8:
        # The first channel of the wave's group inside the block.
        c_cpg = b.const_i32(max(CPG, DW_DGRAD_MFMA_CH))
        grp_ch = b.mul(b.div(wave_ch, c_cpg), c_cpg)

    # Lane parts shared by the B reads and the D staging.
    c_sub = b.const_i32(SUB)
    f = b.div(col16, c_sub)
    pair2 = b.mul(b.mod(col16, c_sub), b.const_i32(2))
    c_per_px = b.const_i32(PER_PX)

    # dX staging [buffer, image column, channel]: lane (n, t) writes its D
    # fragment (MFMA: 4 channels of column 2 (n % SUB) + t // 2; WMMA: the
    # wave's 8 channels of column 2 (n % SUB) + t); the block then drains each
    # pixel's BLOCK_CH channels in 16-byte chunks.
    sw_memo: Dict[Tuple[int, int, int], Value] = {}

    def sw_at(lay: Tuple[int, int, int], px: Value, ch: Value) -> Tuple[Value, Value]:
        """(chunk, element) of channel ``ch`` of pixel ``px`` in a swizzled
        staging buffer (``lds_swz``; see :func:`_dw_win_swz_layout`)."""
        key = (id(lay), id(px), id(ch))
        if key not in sw_memo:
            w, img, rot = lay
            fi = b.div(px, b.const_i32(w))
            lo = b.mod(px, b.const_i32(w))
            c = b.div(ch, c8)
            if rot:
                c = b.mod(b.add(c, b.div(lo, b.const_i32(rot))), b.const_i32(PER_PX))
            sw_memo[key] = b.add(
                b.add(b.mul(fi, b.const_i32(img)), b.mul(lo, b.const_i32(PER_PX))), c
            )
        return sw_memo[key], b.mod(ch, c8)

    if SW:
        lay_in, lay_out = spec.swz_layout()
        sw_in_n, sw_out_n = spec.swz_chunks()
    if SW:
        o_smem = b.smem_alloc(
            io_type, [2, sw_out_n, DW_DGRAD_MFMA_CH], name_hint="dx_stage"
        )
    else:
        o_smem = b.smem_alloc(io_type, [2, F * TW, CH_PAD], name_hint="dx_stage")
    o_col = b.add(
        b.mul(f, b.const_i32(TW)),
        b.add(pair2, t if J == 2 else b.div(t, b.const_i32(2))),
    )
    if J == 2:
        o_ch = wave_ch
    else:
        o_ch = b.add(wave_ch, b.mul(b.mod(t, b.const_i32(2)), b.const_i32(4)))
    if DN:
        # Lane (n, t): channels wave_ch + 4 t .. + 3 of column n % SUB.
        o_col = b.add(b.mul(f, b.const_i32(TW)), b.mod(col16, c_sub))
        o_ch = b.add(wave_ch, b.mul(t, b.const_i32(4)))
    o_at = sw_at(lay_out, o_col, o_ch) if SW else (o_col, o_ch)
    n_out = F * (TW // S) * PER_PX
    c_TW = b.const_i32(TW)
    if S > 1:
        c_TWS = b.const_i32(TW // S)
        x0_out = b.div(x0, c_S)
    drain: List[Tuple[Value, Value, Value]] = []
    for i in range(-(-n_out // THREADS)):
        idx = b.add(tid, b.const_i32(i * THREADS))
        px = b.div(idx, c_per_px)
        ch8 = b.mul(b.mod(idx, c_per_px), c8)
        if S > 1:
            # Output pixel px is staged column S * (px % (TW / S)) of image
            # px // (TW / S); its stride-1 column bounds it against p_Wi.
            f_o = b.div(px, c_TWS)
            cs = b.mod(px, c_TWS)
            img_o = b.add(img0, f_o)
            px = b.add(b.mul(f_o, c_TW), b.mul(cs, c_S))
            wi_o = b.add(x0, b.mul(cs, c_S))
            wi_st = b.add(x0_out, cs)
        else:
            img_o = b.add(img0, b.div(px, c_TW))
            wi_o = b.add(x0, b.mod(px, c_TW))
            wi_st = wi_o
        ch_o = b.add(ch_blk, ch8)
        ok = b.land(
            b.land(b.cmp_lt(idx, b.const_i32(n_out)), b.cmp_lt(img_o, p_N)),
            b.land(b.cmp_lt(wi_o, p_Wi), b.cmp_lt(ch_o, p_G)),
        )
        g_off = b.add(
            b.mul(img_o, dx_img),
            b.add(b.mul(wi_st, dx_px), b.mul(ch_o, b.const_i32(2))),
        )
        drain.append((px, ch8, b.select(ok, g_off, oob_lane)))

    # dY staging [buffer, window column, channel]: the block loads the U
    # window columns of each image with 16-byte chunks; padding columns,
    # images past p_N and channels past p_groups read zero through the lane
    # sentinel.
    n_in = F * U * PER_PX
    in_passes = -(-n_in // THREADS)
    in_px = -(-in_passes * THREADS // PER_PX)
    if DMA:
        NBUF = spec.prefetch_rows + 1
        NSD = spec.dma_in_chunks()
        i_smem = b.smem_alloc(
            io_type, [NBUF, NSD, DW_DGRAD_MFMA_CH], name_hint="dy_stage"
        )
    elif SW:
        i_smem = b.smem_alloc(
            io_type, [2, sw_in_n, DW_DGRAD_MFMA_CH], name_hint="dy_stage"
        )
    else:
        i_smem = b.smem_alloc(io_type, [2, in_px, CH_PAD], name_hint="dy_stage")
    c_U = b.const_i32(U)
    in_plan: List[Tuple[Value, Value, Value]] = []
    n_dma = NSD // THREADS if DMA else 0
    for i in range(n_dma if DMA else in_passes):
        idx = b.add(tid, b.const_i32(i * THREADS))
        if DMA:
            # LDS slot idx of the swizzled ring buffer: invert sw_at (image
            # pitch, pixel, rotated chunk) to the source pixel and chunk.
            w_l, img_l, rot_l = lay_in
            fi = b.div(idx, b.const_i32(img_l))
            rem = b.mod(idx, b.const_i32(img_l))
            lo = b.div(rem, c_per_px)
            cs = b.mod(rem, c_per_px)
            if rot_l:
                cs = b.mod(
                    b.sub(
                        b.add(cs, c_per_px),
                        b.mod(b.div(lo, b.const_i32(rot_l)), c_per_px),
                    ),
                    c_per_px,
                )
            px = b.add(b.mul(fi, c_U), lo)
            ch8 = b.mul(cs, c8)
            img_i = b.add(img0, fi)
            wo = b.add(x0, b.add(lo, b.const_i32(COL0)))
            slot_ok = b.land(
                b.cmp_lt(fi, b.const_i32(F)), b.cmp_lt(rem, b.const_i32(U * PER_PX))
            )
        else:
            px = b.div(idx, c_per_px)
            ch8 = b.mul(b.mod(idx, c_per_px), c8)
            img_i = b.add(img0, b.div(px, c_U))
            wo = b.add(x0, b.add(b.mod(px, c_U), b.const_i32(COL0)))
            slot_ok = None
        ch_i = b.add(ch_blk, ch8)
        if slot_ok is None:
            slot_ok = b.cmp_lt(idx, b.const_i32(n_in))
        ok = b.land(slot_ok, b.cmp_lt(img_i, p_N))
        if IS > 1:
            # dY_up column wo is dY column wo / 2 when even, zero when odd.
            c_IS = b.const_i32(IS)
            ok = b.land(ok, b.cmp_eq(b.mod(wo, c_IS), c0))
            wo = b.div(wo, c_IS)
        ok = b.land(
            ok,
            b.land(b.land(b.cmp_ge(wo, c0), b.cmp_lt(wo, p_Wo)), b.cmp_lt(ch_i, p_G)),
        )
        g_off = b.add(
            b.mul(img_i, dy_img),
            b.add(b.mul(wo, dy_px), b.mul(ch_i, b.const_i32(2))),
        )
        in_plan.append((px, ch8, b.select(ok, g_off, oob_lane)))
    f_u = b.mul(f, c_U)
    # b_px[ph][j]: window column 2 (n % SUB) + u + 4 ph of chunk j.
    u0 = t if J == 1 else b.mul(t, b.const_i32(J))
    b_px = [
        [b.add(f_u, b.add(pair2, b.add(u0, b.const_i32(4 * ph + j)))) for j in range(J)]
        for ph in range(KWP)
    ]
    # Dense form: lane (n, t) reads window column n % SUB + s of image n // SUB.
    b_px_dn = (
        [b.add(f_u, b.add(b.mod(col16, c_sub), b.const_i32(s_))) for s_ in range(KW)]
        if DN
        else []
    )

    # Dense form: lane (n, t) reads channels grp_ch + 8 t + 32 h.
    dn_ch = (
        [
            b.add(grp_ch, b.add(b.mul(t, c8), b.const_i32(DW_WIN_DENSE_K * h)))
            for h in range(H32)
        ]
        if DN and SW
        else []
    )
    row_ok: Dict[int, Optional[Value]] = {}
    vm_log: List[str] = []  # VMEM ops in issue order: "d<row>" copies, "s" stores
    if DMA:
        dma_base = b.readfirstlane(
            b.trunc(
                b.smem_ptr_add(
                    b.smem_addr_of(i_smem),
                    b.zext(b.mul(wave, b.const_i32(atom.wave * 16)), I64),
                ),
                I32,
            )
        )

    if WD:
        # Per-wave weight slots: slot q of wave w at chunk (q * WAVES + w) * WSC.
        WSC = spec.wdma_slot_chunks()
        NWS = spec.wdma_slots()
        WAVES = spec.block_waves
        w_smem = b.smem_alloc(
            io_type, [NWS * WAVES * WSC, DW_DGRAD_MFMA_CH], name_hint="w_stage"
        )
        w_dma_base = b.readfirstlane(
            b.trunc(
                b.smem_ptr_add(
                    b.smem_addr_of(w_smem),
                    b.zext(b.mul(wave, b.const_i32(WSC * 16)), I64),
                ),
                I32,
            )
        )
        tap_b = CPG * 2
        w_src: List[Value] = []
        for i in range(WSC // atom.wave):
            e = b.add(lane, b.const_i32(i * atom.wave))
            if FWD:
                # Chunk e = channel m's (KW x cpg) filter row, 16 B piece rem.
                per_m = KW * CPG // 8
                off = b.add(
                    b.mul(
                        b.add(c_wave, b.div(e, b.const_i32(per_m))),
                        b.const_i32(kk_bytes),
                    ),
                    b.mul(b.mod(e, b.const_i32(per_m)), c16),
                )
            else:
                # Chunk e = (K row kr, tap column s, half): W[kb + kr, r,
                # KW - 1 - s, c_loc0 + 8 half .. + 7].
                c_cpg_u = b.const_i32(CPG)
                kb_w = b.mul(b.div(c_wave, c_cpg_u), c_cpg_u)
                c_loc0 = b.mod(c_wave, c_cpg_u)
                kr = b.div(e, b.const_i32(2 * KW))
                s_e = b.div(b.mod(e, b.const_i32(2 * KW)), b.const_i32(2))
                half = b.mod(e, b.const_i32(2))
                off = b.add(
                    b.mul(b.add(kb_w, kr), b.const_i32(kk_bytes)),
                    b.add(
                        b.mul(b.sub(b.const_i32(KW - 1), s_e), b.const_i32(tap_b)),
                        b.mul(b.add(c_loc0, b.mul(half, c8)), b.const_i32(2)),
                    ),
                )
            w_src.append(b.select(ch_ok, off, oob_lane))
        if not FWD:
            tr_j = b.div(col16, b.const_i32(4))
            tr_a = b.mod(col16, b.const_i32(4))
            tr_el = b.mul(b.mod(tr_a, b.const_i32(2)), b.const_i32(4))
            tr_half = b.div(tr_a, b.const_i32(2))

    def dma_w(y: int) -> None:
        """Copy the filter row needed first by window row ``y`` (r = KH-1-y)
        into the wave's slot ``y % NWS``."""
        r = KH - 1 - y
        tap_row = (KH - 1 - r) if FWD else r
        soff = b.const_i32(tap_row * KW * tap_b)
        for i, off in enumerate(w_src):
            _dma_lds_at(
                b,
                b_rsrc,
                w_dma_base,
                ((y % NWS) * WAVES * WSC + i * atom.wave) * 16,
                off,
                soff,
            )
            vm_log.append(f"w{y}")

    def read_w(y: int) -> List[List[Value]]:
        """Weights row r = KH-1-y (``weights[r][s][h]``) from slot y % NWS."""
        sb = b.add(b.mul(wave, b.const_i32(WSC)), b.const_i32((y % NWS) * WAVES * WSC))
        row = []
        for s_ in range(KW):
            hs = []
            for h in range(H32):
                if FWD:
                    ch = b.add(
                        sb,
                        b.add(
                            b.mul(col16, b.const_i32(KW * CPG // 8)),
                            b.add(t, b.const_i32(s_ * CPG // 8 + 4 * h)),
                        ),
                    )
                    hs.append(b.smem_load_vN(w_smem, ch, c0, dtype=io_type, n=8))
                    continue
                parts = []
                for pp in range(2):
                    kr = b.add(
                        b.mul(t, c8),
                        b.add(tr_j, b.const_i32(DW_WIN_DENSE_K * h + 4 * pp)),
                    )
                    ch = b.add(
                        sb,
                        b.add(
                            b.mul(
                                b.add(b.mul(kr, b.const_i32(KW)), b.const_i32(s_)),
                                b.const_i32(2),
                            ),
                            tr_half,
                        ),
                    )
                    parts.append(b.ds_read_tr16_b64(w_smem, ch, tr_el, dtype=io_type))
                hs.append(b.vec_concat(*parts))
            row.append(hs)
        return row

    def dma_row(y: int) -> List[Value]:
        """Copy the dY window row ``y`` into ring buffer ``y % NBUF``."""
        if WD and y < KH:
            dma_w(y)
        ho = b.add(h0, b.const_i32(y + PAD - (KH - 1)))
        ok = b.land(b.cmp_ge(ho, c0), b.cmp_lt(ho, p_Ho))
        row_ok[y] = ok
        dy_row = b.select(ok, b.mul(ho, dy_row_bytes), oob_uniform)
        for i, (_, _, off) in enumerate(in_plan):
            _dma_lds_at(
                b,
                a_rsrc,
                dma_base,
                ((y % NBUF) * NSD + i * THREADS) * 16,
                b.add(off, dy_row),
                c0,
            )
            vm_log.append(f"d{y}")
        return []

    def load_row(y: int) -> List[Value]:
        """Issue the 16-byte dY window loads of local row ``y``."""
        if DMA:
            return dma_row(y)
        rel_ho = y + PAD - (KH - 1)
        if IS > 1:
            # dY_up row h0 + rel_ho (h0 even): an odd one is zero (never
            # loaded), an even one is dY row h0 / IS + rel_ho / IS.
            if rel_ho % IS:
                row_ok[y] = None
                return []
            ho = b.add(b.div(h0, b.const_i32(IS)), b.const_i32(rel_ho // IS))
            ok = b.land(b.cmp_ge(ho, c0), b.cmp_lt(ho, p_Ho))
            row_ok[y] = ok
            dy_row = b.select(ok, b.mul(ho, dy_row_bytes), oob_uniform)
            vals = [
                _buf_load_vN(b, p.dtype, a_rsrc, b.add(off, dy_row), c0, 4)
                for _, _, off in in_plan
            ]
            b.sched_barrier(0)
            return vals
        ho = b.add(h0, b.const_i32(rel_ho))
        ok = b.cmp_lt(ho, p_Ho)
        if rel_ho < 0:
            ok = b.land(b.cmp_ge(ho, c0), ok)
        row_ok[y] = ok
        dy_row = b.select(ok, b.mul(ho, dy_row_bytes), oob_uniform)
        vals = [
            _buf_load_vN(b, p.dtype, a_rsrc, b.add(off, dy_row), c0, 4)
            for _, _, off in in_plan
        ]
        b.sched_barrier(0)
        return vals

    def dx_row_part(hi_local: int) -> Value:
        hi = b.add(h0, b.const_i32(hi_local))
        # A stride-S output row is stride-1 row hi / S (block_h keeps hi % S
        # the local row's).
        part = b.mul(b.div(hi, c_S) if S > 1 else hi, dx_row_bytes)
        return b.select(b.cmp_lt(hi, p_Hi), part, oob_uniform)

    def drain_out(buf: Value, dx_row: Value) -> None:
        for px, ch8, g_off in drain:
            if SW:
                v = b.smem_load_vN(
                    o_smem, buf, *sw_at(lay_out, px, ch8), dtype=io_type, n=8
                )
            else:
                v = b.smem_load_vN(o_smem, buf, px, ch8, dtype=io_type, n=8)
            _buf_store_vN(b, p.dtype, d_rsrc, b.add(g_off, dx_row), c0, v, 4)
            vm_log.append("s")

    n_rows = ROWS + KH - 1
    PF = spec.prefetch_rows
    pending: Dict[int, List[Value]] = {}
    for y in range(min(PF, n_rows)):
        pending[y] = load_row(y)

    def stage_row(raw: List[Value], buf: Value) -> None:
        for (px, ch8, _), v in zip(in_plan, raw):
            if SW:
                b.smem_store_vN(i_smem, [buf, *sw_at(lay_in, px, ch8)], v, 8)
            else:
                b.smem_store_vN(i_smem, [buf, px, ch8], v, 8)

    # Swizzled form: every B-read address once, ahead of the guarded rows.
    sw_b: Dict[Tuple[int, int, int], Tuple[Value, Value]] = {}
    if SW and not DN:
        for ph in range(KWP):
            for h in range(H8 if G8 else 1):
                ch_h = b.add(grp_ch, b.const_i32(8 * h)) if G8 else wave_ch
                for j in range(J):
                    sw_b[(ph, j, h)] = sw_at(lay_in, b_px[ph][j], ch_h)

    def b_frag(buf: Value, ph: int, ch: Optional[Value], h: int = 0) -> Value:
        """The B fragment of pass ``ph``: one 8-channel read per K chunk."""
        reads = [
            b.smem_load_vN(
                i_smem,
                buf,
                *(sw_b[(ph, j, h)] if SW else (b_px[ph][j], ch)),
                dtype=io_type,
                n=8,
            )
            for j in range(J)
        ]
        return reads[0] if J == 1 else b.vec_concat(*reads)

    def multiply(accs: List[Value], buf: Value, rs: List[int]) -> List[Value]:
        if DN:
            out = list(accs)
            for s_ in range(KW):
                for h in range(H32):
                    ch_dn = (
                        dn_ch[h]
                        if SW
                        else b.add(
                            grp_ch,
                            b.add(b.mul(t, c8), b.const_i32(DW_WIN_DENSE_K * h)),
                        )
                    )
                    x = b.smem_load_vN(
                        i_smem,
                        buf,
                        *(
                            sw_at(lay_in, b_px_dn[s_], ch_dn)
                            if SW
                            else (b_px_dn[s_], ch_dn)
                        ),
                        dtype=io_type,
                        n=8,
                    )
                    for i, r in enumerate(rs):
                        out[i] = atom.mma(b, p.dtype, weights[r][s_][h], x, out[i])
            return out
        if G8:
            # Input chunk h of the wave's group: its 8 channels at grp_ch + 8h.
            xs = [
                [
                    (
                        b_frag(buf, ph, None, h)
                        if SW
                        else b_frag(buf, ph, b.add(grp_ch, b.const_i32(8 * h)))
                    )
                    for h in range(H8)
                ]
                for ph in range(KWP)
            ]
            out = list(accs)
            for ph in range(KWP):
                for h in range(H8):
                    for i, r in enumerate(rs):
                        out[i] = atom.mma(
                            b, p.dtype, weights[r][ph][h], xs[ph][h], out[i]
                        )
            return out
        xs = [b_frag(buf, ph, wave_ch) for ph in range(KWP)]
        out = list(accs)
        for ph in range(KWP):
            for i, r in enumerate(rs):
                out[i] = atom.mma(b, p.dtype, weights[r][ph], xs[ph], out[i])
        return out

    # The KH - 1 halo rows of the dY window (the rows outside the tile's own
    # dX rows) are the ones that fall outside the image when a tile covers
    # it: such a row adds nothing, so its LDS staging and its MFMAs run under
    # a block-uniform guard -- the staging under an scf.if, the B reads and
    # MFMAs in a one-trip loop carrying the accumulator tiles they touch.
    # Every phase still syncs and drains its finished dX row, so the double
    # buffers keep alternating. (A row inside the tile but past the image
    # still multiplies zeros; guarding it would cost every full tile.)
    if SW:
        # Every other swizzled address ahead of the guarded rows too (the
        # memo must not hand a value defined inside a guard to a later row).
        for px, ch8, _ in in_plan:
            sw_at(lay_in, px, ch8)
        for px, ch8, _ in drain:
            sw_at(lay_out, px, ch8)
        for s_ in range(KW if DN else 0):
            for h in range(H32):
                sw_at(lay_in, b_px_dn[s_], dn_ch[h])
    c1 = b.const_i32(1)
    pend_out: Optional[Tuple[Value, Value]] = None
    acc: List[Value] = [zero_acc] * KH
    for y in range(n_rows):
        # Output rows y + r - (KH - 1) of the tile; a stride-S output keeps
        # every S-th one.
        rs = [
            r
            for r in range(KH)
            if 0 <= y + r - (KH - 1) < ROWS and (y + r - (KH - 1)) % S == 0
        ]
        slots = [(y + r - (KH - 1)) % KH for r in rs]
        raw = pending.pop(y)
        buf = b.const_i32(y % 2)
        ibuf = b.const_i32(y % NBUF) if DMA else buf
        rel_ho = y + PAD - (KH - 1)
        halo = rel_ho < 0 or rel_ho >= ROWS
        if DMA:
            # Row y's copies done (the younger copies and stores may fly).
            last = max(i for i, e in enumerate(vm_log) if e == f"d{y}")
            b.s_waitcnt(vmcnt=len(vm_log) - 1 - last)
            if WD and y < KH:
                # The slot's filter row landed with (before) row y's copies;
                # the empty asm keeps its LDS reads below the wait.
                b.inline_asm(";", "~{memory}")
                weights[KH - 1 - y] = read_w(y)
                if y + NWS < KH:
                    # Slot y % NWS is refilled right after this row's barrier.
                    b.s_waitcnt(lgkmcnt=0)
        elif row_ok[y] is None:
            # A zero row of dY_up (IS > 1): no staging, no MFMAs.
            rs, slots = [], []
        elif halo:
            with b.scf_if(row_ok[y]):
                stage_row(raw, buf)
        else:
            stage_row(raw, buf)
        if pend_out is not None:
            b.smem_store_vN(o_smem, [buf, *o_at], pend_out[0], atom.acc_len)
        b.sync_lds_only()
        if pend_out is not None:
            drain_out(buf, pend_out[1])
            pend_out = None
        if y + PF < n_rows:
            pending[y + PF] = load_row(y + PF)
        if not rs:
            # A stride-2 window row whose output rows are all dropped.
            new = []
        elif halo:
            trip = b.select(row_ok[y], c1, c0)
            loop = b.scf_for_iter(
                c0,
                trip,
                c1,
                [(f"dwm_y{y}_i{i}", acc[sl]) for i, sl in enumerate(slots)],
                iv_name=f"dwm_y{y}",
            )
            with loop as (_, accs):
                b.scf_yield(*multiply(accs, ibuf, rs))
            new = loop.results
        else:
            new = multiply([acc[sl] for sl in slots], ibuf, rs)
        for sl, v in zip(slots, new):
            acc[sl] = v
        hi_local = y - (KH - 1)
        if not 0 <= hi_local < ROWS or hi_local % S:
            continue
        slot = hi_local % KH
        pend_out = (_trunc_f32(b, p.dtype, acc[slot]), dx_row_part(hi_local))
        acc[slot] = zero_acc
    if pend_out is not None:
        buf = b.const_i32(n_rows % 2)
        b.smem_store_vN(o_smem, [buf, *o_at], pend_out[0], atom.acc_len)
        b.sync_lds_only()
        drain_out(buf, pend_out[1])
    return b.kernel


# ---------------------------------------------------------------------------
# Depthwise convolution kernel — cpg = kpg = 1, groups = C = K
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectDepthwiseSpec:
    """Direct depthwise convolution kernel for ``cpg = kpg = 1`` (groups == C == K).

    Each lane owns one channel for the duration of the kernel; no cross-channel
    communication or MFMA is needed.  The inner loop is a scalar
    multiply-accumulate (``fma``) over ``KH × KW`` filter taps.

    Kernel structure:
      - ``block_waves`` logical waves of ``wave_size`` threads share one
        workgroup. The kernel uses no cross-lane operation, so ``wave_size``
        only groups threads and need not be the target's hardware wave size.
      - Lane ``l`` in wave ``w`` handles channel
        ``by * block_ch + w * wave_size + l``.
      - Weights (``KH × KW`` values per channel) are preloaded into registers
        before the H-streaming loop.
      - H-streaming loop (runtime loop over the ``H`` input rows, ``KH`` rows
        per iteration, input rows prefetched a few rows ahead, then a
        load-free loop over the rows that only complete output rows):
        circular ``KH``-slot accumulators per output W position, flushed to
        global memory one output row at a time.  For stride > 1 only input
        rows that align to an output position produce a write.

    Block geometry:
      ``threads_per_block = block_waves * wave_size``
      Grid: ``(ceil(Wo / block_w), ceil(C / block_ch), N)``
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise"
    block_w: int = 8  # output W positions per block
    block_waves: int = 1  # waves per block
    wave_size: int = 64
    # Channels per lane. Above 1 every lane owns a run of ``cpl`` adjacent
    # channels: input and output move as one ``cpl``-wide vector per lane and
    # the taps run as packed ``<2 x f32>`` FMAs over channel pairs.
    cpl: int = 1
    # Stride > 1, cpl > 1: keep accumulators only for the streaming rows that
    # are output rows (ceil(KH / stride) slots per column instead of KH) and
    # issue only their taps. The row loop then walks stride * ceil(KH /
    # stride) rows per iteration so every slot index stays static.
    stride_skip: bool = False
    # cpl > 1: output rows per block, 0 = the whole image. Row blocks run as
    # z = n * ceil(Ho / block_h) + row block, so a launch whose whole-image
    # blocks are too few to hide the row stream's latency trades
    # KH - stride re-read halo rows per block for more of them.
    block_h: int = 0

    @property
    def threads_per_block(self) -> int:
        return self.block_waves * self.wave_size

    @property
    def block_ch(self) -> int:
        return self.block_waves * self.wave_size * self.cpl

    @property
    def acc_rows(self) -> int:
        """Accumulator slots per output column."""
        p = self.problem
        return -(-p.KH // p.stride) if self.stride_skip else p.KH

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        parts = [self.name, p.short(), f"bw{self.block_w}", f"bw{self.block_waves}wv"]
        if self.cpl > 1:
            parts.append(f"cpl{self.cpl}")
        if self.stride_skip:
            parts.append("ss")
        if self.block_h:
            parts.append(f"bh{self.block_h}")
        return kernel_name_join(*parts, flags=_scalar_name_flags(p.dtype))

    def validate(self) -> None:
        p = self.problem
        why = _scalar_dtype_reason("DirectDepthwiseSpec", p.dtype)
        if why is not None:
            raise ValueError(why)
        if p.cpg != 1 or p.kpg != 1:
            raise ValueError(
                f"DirectDepthwiseSpec requires cpg=kpg=1 (got cpg={p.cpg}, kpg={p.kpg})"
            )


# The C++ engine holds the KH x KW depthwise weights (regular and spatial
# forward) in fixed-size register tables sized by ``ROCKE_DCONV_DW_MAX_K{H,W}``
# (``library/cpp/include/rocke/instance_conv_direct_grouped.h``): both engines'
# validators reject above it, so a spec that validates builds in either.
_DW_MAX_KH = 32
_DW_MAX_KW = 32


def _depthwise_filter_reason(p: "DirectConvProblem") -> Optional[str]:
    if p.KH < 1 or p.KH > _DW_MAX_KH:
        return f"KH must be in 1..{_DW_MAX_KH} (got {p.KH})"
    if p.KW < 1 or p.KW > _DW_MAX_KW:
        return f"KW must be in 1..{_DW_MAX_KW} (got {p.KW})"
    return None


#: Register-pressure ceiling for the *preloading* depthwise kernel.  It holds
#: all ``KH*KW`` weights live at once, so past this a large filter would
#: "validate" on geometry and then emit an IR body that neither fits in the
#: VGPR file nor finishes compiling in reasonable time.  The column-streamed
#: variant has no equivalent limit -- that is the whole point of it.
_DW_MAX_PRELOAD_TAPS = 200


def is_valid_depthwise_spec(
    spec: "DirectDepthwiseSpec", arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a :class:`DirectDepthwiseSpec` on ``arch``.

    Geometry and register pressure only; no MFMA atom check is needed because
    the kernel uses only scalar ``fma`` operations.
    """
    why = channel_totals_reason(spec.problem)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)

    p = spec.problem
    why = _scalar_dtype_reason("DirectDepthwiseSpec", p.dtype)
    if why is not None:
        return False, why
    why = forward_padding_reason(p)
    if why is not None:
        return False, why
    if p.cpg != 1 or p.kpg != 1:
        return False, f"cpg and kpg must both be 1 (got cpg={p.cpg}, kpg={p.kpg})"
    why = _depthwise_filter_reason(p)
    if why is not None:
        return False, why
    taps = p.KH * p.KW
    if taps > _DW_MAX_PRELOAD_TAPS:
        return False, (
            f"preloaded filter of {taps} taps (= KH*KW = {p.KH}*{p.KW}) exceeds "
            f"max {_DW_MAX_PRELOAD_TAPS}; use DirectDepthwiseColSpec, whose "
            f"live-register cost is linear in KH and independent of KW"
        )
    why = _depthwise_cpl_reason(spec.cpl, p.groups, p.dtype)
    if why is not None:
        return False, why
    if spec.stride_skip and (spec.cpl == 1 or p.stride == 1):
        return False, "stride_skip needs cpl > 1 and stride > 1"
    if spec.block_h < 0 or (spec.block_h and spec.cpl == 1):
        return False, f"block_h {spec.block_h} needs cpl > 1 (and >= 0)"
    if spec.cpl > 1 and (
        spec.cpl * taps > _DW_MAX_PRELOAD_TAPS
        or spec.cpl * spec.block_w * spec.acc_rows > _DW_CPL_MAX_ACC
    ):
        # Past these the packed weights or accumulator slots spill.
        return False, (
            f"cpl={spec.cpl} holds {spec.cpl * taps} weights and "
            f"{spec.cpl * spec.block_w * spec.acc_rows} accumulator-rows per lane "
            f"(max {_DW_MAX_PRELOAD_TAPS} / {_DW_CPL_MAX_ACC})"
        )
    # Grid Z = N * row blocks (direct_launch_geometry).
    why = _grid_z_reason(p.N * (ceil_div(p.Ho, spec.block_h) if spec.block_h else 1))
    if why is not None:
        return False, why
    return True, "ok"


#: Bound on ``cpl * block_w * KH`` for the channel-packed row-streaming
#: depthwise kernel: its ``KH * block_w`` accumulator slots of ``cpl`` f32
#: each spill past it.
_DW_CPL_MAX_ACC = 192


def _depthwise_cpl_reason(cpl: int, groups: int, dtype: str) -> Optional[str]:
    """Why a depthwise kernel cannot pack ``cpl`` channels per lane, or None."""
    if cpl not in (1, 2, 4):
        return f"cpl must be 1, 2 or 4 (got {cpl})"
    if cpl > 1 and _is_f32_storage(dtype):
        return _CPL_16BIT_ONLY
    if groups % cpl:
        return f"{groups} channels are not a multiple of cpl={cpl}"
    return None


def build_direct_depthwise(
    spec: "DirectDepthwiseSpec", *, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for a scalar depthwise convolution kernel.

    Supports any ``groups = C = K`` shape where ``cpg = kpg = 1``.

    Each wave of 64 lanes processes 64 channels independently.  Weights
    (``KH × KW`` fp16 values per lane/channel) are hoisted into registers
    before the H-streaming loop.  Per output position the kernel issues
    ``KH × KW`` scalar ``buffer_load_f16`` + ``fma`` operations.

    The H-streaming pipeline is identical in structure to the grouped direct
    conv kernels: ``KH`` circular accumulator slots per output W position are
    drained one row at a time as the outer H loop advances.
    """
    spec.validate()
    ok, why = is_valid_depthwise_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseSpec for {arch}: {why}")
    if spec.cpl > 1:
        return _build_direct_depthwise_packed(spec, arch)

    from rocke.core.ir import F32

    p = spec.problem
    BLOCK_W = spec.block_w
    BLOCK_WAVES = spec.block_waves
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    BLOCK_CH = spec.block_ch
    Wo = p.Wo
    c_stride_dw = p.stride

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    io_type = _io_type(p.dtype)

    params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]
    p_Ho = params["p_Ho"]

    c0 = b.const_i32(0)
    c_wave = b.const_i32(WAVE)
    c_W = params["p_Wo"]  # output-width bound for the store guard (runtime)
    c_groups = params["p_groups"]
    # Element bytes (the name predates fp32 storage).
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)

    # Grid layout: bx = W-tile, by = channel-tile, bz = batch.
    bx = b.block_id_x()
    by = b.block_id_y()
    n = b.block_id_z()
    q_tile_start = b.mul(bx, b.const_i32(BLOCK_W))
    # Absolute channel for this lane: by*BLOCK_CH + wave_id*WAVE + lane.
    ch = b.add(
        b.mul(by, b.const_i32(BLOCK_CH)),
        b.add(b.mul(wave_id, c_wave), lane),
    )
    # Guard: lanes beyond groups are inactive (partial last tile).
    ch_in_range = b.cmp_lt(ch, c_groups)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # B[total_k, KH, KW, 1] KRSC descriptor (cpg=1: last dim is always 0).
    b_desc = TensorDescriptor.naive(
        "B",
        lengths=[p.total_k, p.KH, p.KW, 1],
        coord_names=("k", "r", "s", "c"),
    )

    # D[N, Ho, Wo, total_k] NHWK descriptor.
    d_desc = direct_d_descriptor_dynamic(b, params)

    # ---- Preload weights into registers (KH * KW fp16 → f32 values per lane) ----
    # Each lane owns one channel (ch), so weight[ch, r, s, 0] is a scalar.
    # Lanes beyond groups (partial last tile) load from OOB sentinel → zero.
    weights_f32: List[List[Value]] = []
    for r_const in range(p.KH):
        row: List[Value] = []
        for s_const in range(p.KW):
            w_off, _ = b_desc.offset(
                b,
                k=ch,
                r=b.const_i32(r_const),
                s=b.const_i32(s_const),
                c=c0,
            )
            safe_w_off = b.select(ch_in_range, b.mul(w_off, c_half_bytes), oob_sentinel)
            w_h = _scalar_load(b, p.dtype, b_rsrc, safe_w_off, c0)
            w_f32 = b.select(ch_in_range, b.cast_to_f32(w_h), zero_f32)
            row.append(w_f32)
        weights_f32.append(row)

    # ---- H-streaming loop ----
    # AOT: the row count follows the runtime height, so only the
    # grouped-period scf.for form is usable -- the Python-unrolled variant
    # would bake H into the trip count. The loops below walk the rows KH at
    # a time and unroll the KH steps of a group with STATIC slot indices, so
    # the preloaded weights are still referenced directly (no scatter, no
    # runtime weight loads).
    #
    # Streaming row y holds input row hi = y - PAD and completes output row
    # (y - (KH-1)) / stride. Of the H + KH - 1 rows only hi in [0, H) has
    # data: the first PAD rows are halo and are skipped outright (the stream
    # starts at y = PAD), and the last PAD rows only complete output rows.
    # The FMA loop therefore covers ceil(H / KH) groups and a second loop,
    # with no loads and no FMAs, flushes what is left. Without the split the
    # loop iterates (H + KH - 1) / H times per output row -- substantially
    # more than necessary for small H -- and the kernel becomes FMA-bound.
    c1 = b.const_i32(1)
    c_KH = b.const_i32(p.KH)
    c_stride_rv = b.const_i32(c_stride_dw)
    # n_iters = H + KH - 1 rows, the last one completing the last output row.
    n_iters_v = b.add(p_Hi, b.const_i32(p.KH - 1))
    n_fma_groups_v = b.div(b.add(p_Hi, b.const_i32(p.KH - 1)), c_KH)
    n_groups_v = b.div(b.add(p_Hi, b.const_i32(p.PAD + p.KH - 1)), c_KH)

    # One load per distinct input column of a row: tap (w_out, s) reads
    # column w_out * stride + s. ``row_cols`` maps each column to the first
    # tap that reads it, in tap order.
    row_cols: Dict[int, Tuple[int, int]] = {}
    for w_out in range(BLOCK_W):
        for s_const in range(p.KW):
            row_cols.setdefault(w_out * c_stride_dw + s_const, (w_out, s_const))
    n_cols = len(row_cols)

    # Every lane of a wave reads the same input row and column, each at its
    # own channel, so an input offset is the lane's channel plus a
    # wave-uniform term for batch, row and column -- computed on the SALU,
    # one VALU add per load. The uniform term is the OOB sentinel for a tap
    # outside the image, which keeps the sum past the end of the buffer (the
    # descriptor returns zero) as long as the tensor is under 2 GiB, the
    # limit of the i32 offsets anyway. Bounds travel as integers -- one
    # term per column, the sentinel where the column is outside [0, W) --
    # rather than as booleans: a uniform boolean feeding a load offset is a
    # 64-bit lane mask, and a mask per column held across the loop spills
    # the SGPRs. Lanes past the channel count need no guard here: they load
    # whatever lies there and their sums are never stored.
    ch_off = b.mul(ch, c_half_bytes)
    wi_tile = b.add(b.mul(q_tile_start, c_stride_rv), b.const_i32(-p.PAD))
    col_terms: List[Value] = []
    for col in row_cols:
        wi = b.add(wi_tile, b.const_i32(col))
        col_ok = b.land(b.cmp_ge(wi, c0), b.cmp_lt(wi, params["p_Wi"]))
        col_off = b.mul(b.mul(wi, params["p_A_stride_wi"]), c_half_bytes)
        col_terms.append(b.select(col_ok, col_off, oob_sentinel))
    n_off = b.mul(n, params["p_A_stride_n"])

    def load_row(y: Value) -> List[Value]:
        """Raw input values of streaming row ``y``, one per distinct column."""
        hi = b.add(y, b.const_i32(-p.PAD))
        row_ok = b.cmp_lt(hi, p_Hi)
        row_off = b.mul(b.add(n_off, b.mul(hi, params["p_A_stride_hi"])), c_half_bytes)
        vals: List[Value] = []
        for col_term in col_terms:
            s_term = b.select(row_ok, b.add(row_off, col_term), oob_sentinel)
            v_off = b.add(ch_off, s_term)
            vals.append(_scalar_load(b, p.dtype, a_rsrc, v_off, c0))
        return vals

    def row_y(grp_iv: Value, j: int) -> Value:
        """Streaming row of step ``j`` of group ``grp_iv``."""
        return b.add(b.mul(grp_iv, c_KH), b.const_i32(p.PAD + j))

    def flush(grp_iv: Value, j: int, y_j: Value, accs: List[Value]) -> None:
        """Store the output row streaming row ``y_j`` completes; reset its slot."""
        j_valid = b.cmp_lt(y_j, n_iters_v)
        P_FLUSH_j = (p.PAD + j + 1) % p.KH  # STATIC
        p_flush_rv = b.add(y_j, b.const_i32(-(p.KH - 1)))

        # y_j >= KH - 1 holds from group 1 on; in group 0 from step PAD on.
        if j >= p.PAD:
            flush_ge = j_valid
        else:
            flush_ge = b.land(b.cmp_lt(c0, grp_iv), j_valid)

        if c_stride_dw == 1:
            should_flush = flush_ge
        else:
            flush_stride = b.cmp_eq(b.mod(p_flush_rv, c_stride_rv), c0)
            should_flush = b.land(flush_ge, flush_stride)

        ho_row_j = b.div(p_flush_rv, c_stride_rv)

        for w_out in range(BLOCK_W):
            out_q = b.add(q_tile_start, b.const_i32(w_out))
            out_q_ok = b.land(b.cmp_lt(out_q, c_W), ch_in_range)
            store_ok = b.land(out_q_ok, should_flush)
            acc_val = accs[P_FLUSH_j * BLOCK_W + w_out]  # STATIC index
            d_off, _ = d_desc.offset(b, n=n, h=ho_row_j, w=out_q, k=ch)
            safe_d = b.select(store_ok, b.mul(d_off, c_half_bytes), oob_sentinel)
            _scalar_store(b, p.dtype, d_rsrc, safe_d, c0, acc_val)

        for w_out in range(BLOCK_W):
            accs[P_FLUSH_j * BLOCK_W + w_out] = zero_f32

    # The input rows are software-pipelined PF rows ahead: step y issues the
    # loads of row y + PF before computing row y, and the PF rows in flight
    # at the end of an iteration are carried into the next one. Loaded and
    # used in the same step, every load would wait out the full memory
    # latency before the next one issues. Carrying a whole KH-row group
    # instead holds KH x n_cols loads in registers on top of the KH x BLOCK_W
    # accumulators and the KH x KW weights; a few rows hide the latency as
    # well.
    PF = min(p.KH, -(-16 // n_cols))
    n_acc = p.KH * BLOCK_W
    dw_iter_args = [
        (f"dw_acc_kh{kh}_w{w}", zero_f32) for kh in range(p.KH) for w in range(BLOCK_W)
    ]
    for k in range(PF):
        for col, a_h in zip(row_cols, load_row(b.const_i32(p.PAD + k))):
            dw_iter_args.append((f"dw_a_r{k}_c{col}", a_h))
    fma_loop = b.scf_for_iter(
        c0,
        n_fma_groups_v,
        c1,
        dw_iter_args,
        iv_name="dw_grp",
        elide_trailing_barrier=False,
    )
    with fma_loop as (grp_iv, loop_vals):
        new_accs = list(loop_vals[:n_acc])
        window = [
            loop_vals[n_acc + k * n_cols : n_acc + (k + 1) * n_cols] for k in range(PF)
        ]
        col_idx = {col: i for i, col in enumerate(row_cols)}

        for j in range(p.KH):
            y_j = row_y(grp_iv, j)
            # Issue row y_j + PF, then compute row y_j (the oldest in flight).
            window.append(load_row(b.add(y_j, b.const_i32(PF))))
            a_row = [b.cast_to_f32(a_h) for a_h in window.pop(0)]

            for w_out in range(BLOCK_W):
                for s_const in range(p.KW):
                    a_f32 = a_row[col_idx[w_out * c_stride_dw + s_const]]
                    for r_const in range(p.KH):
                        # STATIC slot of output row (y_j - r) / stride.
                        p_idx = (p.PAD + j - r_const) % p.KH
                        idx = p_idx * BLOCK_W + w_out
                        new_accs[idx] = b.fma(
                            weights_f32[r_const][s_const], a_f32, new_accs[idx]
                        )

            flush(grp_iv, j, y_j, new_accs)

        # Pass the accumulators through an empty asm on their way into the
        # next iteration. Without it LLVM's SLP vectorizer pairs the loop-
        # carried FMA chains into v_pk_fma_f32, which requires their operands
        # in adjacent registers; the register copies needed to arrange that
        # consume enough VGPRs to halve occupancy. The asm emits no instruction.
        new_accs = [
            b.inline_asm("", "=v,0", [a], result_type=F32, sideeffect=False)
            for a in new_accs
        ]
        b.scf_yield(*new_accs, *(a_h for row in window for a_h in row))

    # The rows past the image: no input, only output rows to complete.
    flush_loop = b.scf_for_iter(
        n_fma_groups_v,
        n_groups_v,
        c1,
        [
            (f"dw_tail_acc_kh{kh}_w{w}", fma_loop.results[kh * BLOCK_W + w])
            for kh in range(p.KH)
            for w in range(BLOCK_W)
        ],
        iv_name="dw_tail",
        elide_trailing_barrier=False,
    )
    with flush_loop as (grp_iv, loop_vals):
        new_accs = list(loop_vals)
        for j in range(p.KH):
            flush(grp_iv, j, row_y(grp_iv, j), new_accs)
        b.scf_yield(*new_accs)

    return b.kernel


def _dw_packed_helpers(b: IRBuilder, p: "DirectConvProblem", cpl: int):
    """Vector helpers shared by the channel-packed depthwise forward kernels:
    ``load1`` (one 16-bit element), ``loadv`` (a ``cpl``-wide vector),
    ``to_pairs`` (a raw vector as ``cpl / 2`` ``<2 x f32>`` pairs) and
    ``store`` (pairs back to one ``cpl``-wide 16-bit vector store)."""
    from rocke.core.ir import BF16, F16

    elem = BF16 if p.dtype == "bf16" else F16
    c0 = b.const_i32(0)
    NP = cpl // 2

    def load1(rsrc: Value, off: Value) -> Value:
        if p.dtype == "bf16":
            return b.buffer_load_bf16(rsrc, off, c0)
        return b.buffer_load_f16(rsrc, off, c0)

    def loadv(rsrc: Value, off: Value) -> Value:
        return b.buffer_load_vN(rsrc, off, c0, elem, cpl)

    def to_pairs(v: Value) -> List[Value]:
        xs = [b.cast_to_f32(b.vec_extract(v, i)) for i in range(cpl)]
        return [b.vec_pack(xs[2 * k : 2 * k + 2], F32) for k in range(NP)]

    def store(rsrc: Value, off: Value, pairs: List[Value]) -> None:
        halves = [b.vec_cast_f32_to(v, elem) for v in pairs]
        while len(halves) > 1:
            halves = [
                b.vec_concat(halves[i], halves[i + 1]) for i in range(0, len(halves), 2)
            ]
        if p.dtype == "bf16":
            b.buffer_store_vN_bf16(rsrc, off, c0, halves[0], cpl // 2)
        else:
            b.buffer_store_vN_f16(rsrc, off, c0, halves[0], cpl // 2)

    return load1, loadv, to_pairs, store


def _build_direct_depthwise_packed(spec: "DirectDepthwiseSpec", arch: str) -> KernelDef:
    """:func:`build_direct_depthwise` with ``cpl > 1``.

    Same H-streaming schedule; each lane owns ``cpl`` adjacent channels. Input
    rows load and output rows store as one ``cpl``-wide vector per lane, and
    every tap is ``cpl / 2`` packed ``<2 x f32>`` FMAs over channel pairs.
    """
    p = spec.problem
    BLOCK_W = spec.block_w
    CPL = spec.cpl
    NP = CPL // 2
    THREADS = spec.threads_per_block
    S = p.stride

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, io_type=_io_type(p.dtype))
    p_Hi = params["p_Hi"]
    load1, loadv, to_pairs, store = _dw_packed_helpers(b, p, CPL)

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_W = params["p_Wo"]
    c_half = b.const_i32(2)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero2 = b.vec_pack([b.const_f32(0.0), b.const_f32(0.0)], F32)

    tid = b.thread_id_x()
    bx = b.block_id_x()
    by = b.block_id_y()
    BH = spec.block_h
    if BH:
        # z = n * n_h + row block (see direct_launch_geometry).
        c_bh = b.const_i32(BH)
        n_h = b.div(b.add(params["p_Ho"], b.const_i32(BH - 1)), c_bh)
        bz = b.block_id_z()
        n = b.div(bz, n_h)
        y0 = b.mul(b.mul(b.mod(bz, n_h), c_bh), b.const_i32(S))
    else:
        n = b.block_id_z()
    # Streaming row index of the first loaded row: a whole-image block skips
    # the top padding rows (zeros); a row block counts block-local rows from
    # its first input row y0 and bounds-checks every load.
    Y0 = 0 if BH else p.PAD
    q_tile_start = b.mul(bx, b.const_i32(BLOCK_W))
    ch = b.mul(b.add(b.mul(by, b.const_i32(THREADS)), tid), b.const_i32(CPL))
    ch_in_range = b.cmp_lt(ch, params["p_groups"])

    a_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    b_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    d_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])
    d_desc = direct_d_descriptor_dynamic(b, params)

    # Weights B[C, KH, KW, 1]: per channel pair, a <2 x f32> per tap. Lanes past
    # the channel count read the OOB sentinel (zeros) and never store.
    w_ch_off = b.mul(b.mul(ch, b.const_i32(p.KH * p.KW)), c_half)
    weights: List[List[List[Value]]] = []
    for r_const in range(p.KH):
        row = []
        for s_const in range(p.KW):
            vals = []
            for i in range(CPL):
                off = b.add(
                    w_ch_off,
                    b.const_i32(2 * (i * p.KH * p.KW + r_const * p.KW + s_const)),
                )
                safe = b.select(ch_in_range, off, oob_sentinel)
                vals.append(b.cast_to_f32(load1(b_rsrc, safe)))
            row.append([b.vec_pack(vals[2 * k : 2 * k + 2], F32) for k in range(NP)])
        weights.append(row)

    # Streaming loop bounds and column terms as in build_direct_depthwise.
    # SS (stride_skip): NA accumulator rows, one per output row in flight,
    # and a loop period of PER = S * NA streaming rows, a multiple of S whose
    # output rows advance the slot ring by exactly NA -- so whether row j of
    # an iteration is an output row, and its slot, are static.
    SS = spec.stride_skip
    NA = spec.acc_rows
    PER = S * NA if SS else p.KH
    c_KH = b.const_i32(PER)
    c_stride_rv = b.const_i32(S)
    n_iters_v = b.add(p_Hi, b.const_i32(p.KH - 1))
    if BH:
        # Rows [y0, y0 + (BH - 1) * S + KH) clipped to the image; one loop
        # covers them (no load-free tail loop).
        y_end = b.smin(n_iters_v, b.add(y0, b.const_i32((BH - 1) * S + p.KH)))
        n_iters_v = b.sub(y_end, y0)
        n_fma_groups_v = b.div(b.add(n_iters_v, b.const_i32(PER - 1)), c_KH)
        n_groups_v = n_fma_groups_v
    elif SS:
        n_fma_groups_v = b.div(b.add(p_Hi, b.const_i32(PER - 1)), c_KH)
        n_groups_v = b.div(b.add(p_Hi, b.const_i32(p.KH - 1 - p.PAD + PER - 1)), c_KH)
    else:
        n_fma_groups_v = b.div(b.add(p_Hi, b.const_i32(p.KH - 1)), c_KH)
        n_groups_v = b.div(b.add(p_Hi, b.const_i32(p.PAD + p.KH - 1)), c_KH)

    row_cols: Dict[int, Tuple[int, int]] = {}
    for w_out in range(BLOCK_W):
        for s_const in range(p.KW):
            row_cols.setdefault(w_out * S + s_const, (w_out, s_const))
    n_cols = len(row_cols)
    col_idx = {col: i for i, col in enumerate(row_cols)}

    ch_off = b.mul(ch, c_half)
    wi_tile = b.add(b.mul(q_tile_start, c_stride_rv), b.const_i32(-p.PAD))
    col_terms: List[Value] = []
    for col in row_cols:
        wi = b.add(wi_tile, b.const_i32(col))
        col_ok = b.land(b.cmp_ge(wi, c0), b.cmp_lt(wi, params["p_Wi"]))
        col_off = b.mul(b.mul(wi, params["p_A_stride_wi"]), c_half)
        col_terms.append(b.select(col_ok, col_off, oob_sentinel))
    n_off = b.mul(n, params["p_A_stride_n"])

    def load_row(y: Value) -> List[Value]:
        """Raw <CPL x elem> input vectors of streaming row ``y``, one per column."""
        if BH:
            hi = b.add(b.add(y0, y), b.const_i32(-p.PAD))
            row_ok = b.land(b.cmp_ge(hi, c0), b.cmp_lt(hi, p_Hi))
        else:
            hi = b.add(y, b.const_i32(-p.PAD))
            row_ok = b.cmp_lt(hi, p_Hi)
        row_off = b.mul(b.add(n_off, b.mul(hi, params["p_A_stride_hi"])), c_half)
        return [
            loadv(
                a_rsrc, b.add(ch_off, b.select(row_ok, b.add(row_off, t), oob_sentinel))
            )
            for t in col_terms
        ]

    def row_y(grp_iv: Value, j: int) -> Value:
        return b.add(b.mul(grp_iv, c_KH), b.const_i32(Y0 + j))

    def flush(grp_iv: Value, j: int, y_j: Value, slots: List[List[Value]]) -> None:
        if SS:
            # Streaming row Y0 + j completes output row Y0 + j - (KH - 1)
            # of this iteration's frame; only multiples of S are output rows.
            rel = Y0 + j - (p.KH - 1)
            if rel % S:
                return
            P_FLUSH_j = (rel // S) % NA
        else:
            P_FLUSH_j = (Y0 + j + 1) % p.KH
        j_valid = b.cmp_lt(y_j, n_iters_v)
        p_flush_rv = b.add(y_j, b.const_i32(-(p.KH - 1)))
        if BH:
            p_flush_rv = b.add(y0, p_flush_rv)
        if Y0 + j - (p.KH - 1) >= 0 if SS or BH else j >= p.PAD:
            flush_ge = j_valid
        else:
            flush_ge = b.land(b.cmp_lt(c0, grp_iv), j_valid)
        if S == 1 or SS:
            should_flush = flush_ge
        else:
            should_flush = b.land(
                flush_ge, b.cmp_eq(b.mod(p_flush_rv, c_stride_rv), c0)
            )
        ho_row_j = b.div(p_flush_rv, c_stride_rv)
        for w_out in range(BLOCK_W):
            out_q = b.add(q_tile_start, b.const_i32(w_out))
            ok = b.land(b.land(b.cmp_lt(out_q, c_W), ch_in_range), should_flush)
            d_off, _ = d_desc.offset(b, n=n, h=ho_row_j, w=out_q, k=ch)
            store(
                d_rsrc,
                b.select(ok, b.mul(d_off, c_half), oob_sentinel),
                slots[P_FLUSH_j * BLOCK_W + w_out],
            )
            slots[P_FLUSH_j * BLOCK_W + w_out] = [zero2] * NP

    PF = min(p.KH, -(-16 // n_cols))
    n_flat = NA * BLOCK_W
    slot_args = [(f"dwp_acc_{f}_k{k}", zero2) for f in range(n_flat) for k in range(NP)]
    row_args = []
    for k in range(PF):
        for col, v in zip(row_cols, load_row(b.const_i32(Y0 + k))):
            row_args.append((f"dwp_a_r{k}_c{col}", v))
    n_acc = len(slot_args)

    def unflat(vals) -> List[List[Value]]:
        return [list(vals[f * NP : (f + 1) * NP]) for f in range(n_flat)]

    fma_loop = b.scf_for_iter(
        c0,
        n_fma_groups_v,
        c1,
        slot_args + row_args,
        iv_name="dwp_grp",
        elide_trailing_barrier=False,
    )
    with fma_loop as (grp_iv, loop_vals):
        slots = unflat(loop_vals[:n_acc])
        window = [
            list(loop_vals[n_acc + k * n_cols : n_acc + (k + 1) * n_cols])
            for k in range(PF)
        ]
        for j in range(PER):
            y_j = row_y(grp_iv, j)
            window.append(load_row(b.add(y_j, b.const_i32(PF))))
            a_row = [to_pairs(v) for v in window.pop(0)]
            for w_out in range(BLOCK_W):
                for s_const in range(p.KW):
                    a = a_row[col_idx[w_out * S + s_const]]
                    for r_const in range(p.KH):
                        if SS:
                            # Output row Y0 + j - r of the frame, if any.
                            rel = Y0 + j - r_const
                            if rel % S:
                                continue
                            idx = ((rel // S) % NA) * BLOCK_W + w_out
                        else:
                            idx = ((Y0 + j - r_const) % p.KH) * BLOCK_W + w_out
                        w = weights[r_const][s_const]
                        acc = slots[idx]
                        slots[idx] = [
                            b.vector_fma(w[k], a[k], acc[k]) for k in range(NP)
                        ]
            flush(grp_iv, j, y_j, slots)
        b.scf_yield(
            *(v for sl in slots for v in sl), *(v for row in window for v in row)
        )

    flush_loop = b.scf_for_iter(
        n_fma_groups_v,
        n_groups_v,
        c1,
        [(f"dwp_tail_i{i}", fma_loop.results[i]) for i in range(n_acc)],
        iv_name="dwp_tail",
        elide_trailing_barrier=False,
    )
    with flush_loop as (grp_iv, loop_vals):
        slots = unflat(loop_vals)
        for j in range(PER):
            flush(grp_iv, j, row_y(grp_iv, j), slots)
        b.scf_yield(*(v for sl in slots for v in sl))

    return b.kernel


# Registers per lane the row-streaming depthwise kernel can hold without
# spilling (see depthwise_stream_register_reason). Calibrated on gfx950 bf16:
# every config estimated at or below it compiles spill-free, while 293 (13x13,
# block_w 8) already spills.
_DW_STREAM_REG_BUDGET = 288
# The channel-packed kernel (cpl > 1) is built for wave32 targets only (see
# the AOT grid), whose larger register file holds more. Calibrated on gfx1250
# bf16: 7x7 at cpl 4, block_w 4 (estimate 388) compiles to 558 VGPRs without
# spilling.
_DW_STREAM_CPL_REG_BUDGET = 400


def depthwise_stream_register_reason(spec) -> Optional[str]:
    """Why ``spec``'s row-streaming kernel would spill registers, or None.

    ``spec`` is a :class:`DirectDepthwiseSpec` or a
    :class:`DirectDepthwiseSpatialSpec` (one output column per lane). Not a
    validity rule -- a spilling kernel is still correct -- but both hold all
    ``KH x KW`` weights and ``KH`` accumulators per output column in
    registers, and past the register file the backend spends a long time
    spilling a loop body of ``KH^2 x KW`` FMAs per column into a kernel that
    runs much slower. A sweep should leave such shapes to the
    output-stationary kernel (:class:`DirectDepthwiseTiledSpec`). The estimate
    counts the weights, the accumulators and the prefetched input rows.
    """
    p = spec.problem
    cols = spec.block_w if isinstance(spec, DirectDepthwiseSpec) else 1
    n_cols = (cols - 1) * p.stride + p.KW
    pf = min(p.KH, -(-16 // n_cols))
    cpl = getattr(spec, "cpl", 1)
    acc_rows = getattr(spec, "acc_rows", p.KH)
    live = (p.KH * p.KW + acc_rows * cols + pf * n_cols) * cpl
    budget = _DW_STREAM_REG_BUDGET if cpl == 1 else _DW_STREAM_CPL_REG_BUDGET
    if live > budget:
        return (
            f"~{live} live registers per lane exceed the {budget} "
            f"the row-streaming kernel holds without spilling"
        )
    return None


# ---------------------------------------------------------------------------
# Depthwise tiled kernel — output-stationary, one filter row per iteration.
# ---------------------------------------------------------------------------

# Registers per lane the tiled depthwise kernel may plan for (see
# DirectDepthwiseTiledSpec.live_regs). The estimate counts the accumulators,
# the input-row window and two weight rows -- the 256 architectural VGPRs; the
# backend keeps the rest (addresses, temporaries) in the slack the estimate
# leaves, as the FMA operands are consumed one at a time.
_DW_TILED_REG_BUDGET = 256
#: Largest filter extent the rotated-filter dgrad mode takes: its filter-row
#: loop is a runtime loop and only one row (KW taps) is register-resident, so
#: it is bounded by the register budget rather than by _DW_MAX_KH/KW.
_DW_TILED_DGRAD_MAX_K = 64
# FMAs an unrolled filter-row loop may emit (KH iterations of a block_h x
# block_w x KW body). Compile time grows with the unrolled body; the cap keeps
# it bounded.
_DW_TILED_UNROLL_MAX_FMAS = 6144


def _emit_dgrad_as_forward_params(b: IRBuilder, io_type) -> Dict[str, Value]:
    """The dgrad kernarg block bound for a dgrad run as a forward pass.

    A depthwise dgrad is the forward correlation of dY with the rotated
    filter, so the kernel reads dY and writes dX: the forward roles of the
    extents swap (``Hi``/``Ho``, ``Wi``/``Wo``) and the A strides become the
    dY strides. The D slot already is dX.
    """
    params = dict(emit_direct_params(b, direction="dgrad", io_type=io_type))
    params["p_Hi"], params["p_Ho"] = params["p_Ho"], params["p_Hi"]
    params["p_Wi"], params["p_Wo"] = params["p_Wo"], params["p_Wi"]
    params["p_A_stride_n"] = params["p_dY_stride_n"]
    params["p_A_stride_hi"] = params["p_dY_stride_ho"]
    params["p_A_stride_wi"] = params["p_dY_stride_wo"]
    return params


@dataclass(frozen=True)
class DirectDepthwiseTiledSpec:
    """Output-stationary depthwise convolution for ``cpg = kpg = 1``.

    The row-streaming :class:`DirectDepthwiseSpec` keeps all ``KH x KW``
    weights and ``KH`` accumulator slots per output column in registers and
    unrolls ``KH`` streaming rows per loop iteration, so its register use and
    loop body grow with ``KH^2 * KW``. Past 11x11 that spills heavily and
    compiles slowly. This kernel's footprint is linear in the filter width:

      - A block owns a ``block_h x block_w`` output tile of ``block_ch``
        channels (one lane per channel); the grid also splits the output rows,
        so small images still fill the device.
      - A runtime loop walks the filter rows ``r``. Iteration ``r`` holds one
        weight row (``KW`` values, the next row prefetched) and the input rows
        ``ho * stride - PAD + r`` of the tile's ``block_h`` output rows.
      - With stride 1, iteration ``r + 1`` reads the rows of iteration ``r``
        shifted by one, so ``block_h - 1`` rows are carried in registers and a
        single new row is loaded per iteration. A stride ``s`` splits the
        filter rows into ``s`` phases (``r = phase + s * i``) with one such
        window each.

    Outputs are indexed directly, so unlike the row-streaming forward kernels
    this one is not tied to "same" padding.

    Block geometry:
      ``threads_per_block = block_waves * wave_size``
      Grid: ``(ceil(Wo / block_w), ceil(C / block_ch), N * ceil(Ho / block_h))``
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise_tiled"
    block_w: int = 8  # output W positions per block
    block_h: int = 4  # output rows per block
    block_waves: int = 1  # waves per block
    # Unroll the filter-row loop (its trip count is baked): the scheduler can
    # then overlap one row's loads with the previous row's FMAs.
    unroll_rows: bool = False
    wave_size: int = 64
    # Stride-1 depthwise dgrad as a forward pass: dX is the correlation of dY
    # with the filter rotated by 180 degrees at padding KH - 1 - PAD. The
    # kernel then reads dY (extents Ho x Wo) and writes dX (H x W) through the
    # dgrad kernarg block. One channel per lane (cpl 1) only.
    dgrad: bool = False
    # Channels per lane (see DirectDepthwiseSpec.cpl): ``cpl``-wide vector
    # loads and stores, taps as packed ``<2 x f32>`` FMAs over channel pairs.
    cpl: int = 1

    @property
    def threads_per_block(self) -> int:
        return self.block_waves * self.wave_size

    @property
    def block_ch(self) -> int:
        return self.block_waves * self.wave_size * self.cpl

    @property
    def out_hw(self) -> Tuple[int, int]:
        """Extents of the tensor the kernel writes (dX in dgrad mode)."""
        p = self.problem
        return (p.H, p.W) if self.dgrad else (p.Ho, p.Wo)

    @property
    def n_cols(self) -> int:
        """Input columns one row of the tile reads."""
        p = self.problem
        return (self.block_w - 1) * p.stride + p.KW

    @property
    def live_regs(self) -> int:
        """Registers per lane the kernel keeps live across its row loop: the
        accumulators, the ``block_h`` input rows of an iteration and the
        current and prefetched weight rows."""
        return self.cpl * (
            self.block_h * self.block_w
            + self.block_h * self.n_cols
            + 2 * self.problem.KW
        )

    @property
    def unrolled_fmas(self) -> int:
        """FMAs of the filter-row loop body over all its iterations."""
        p = self.problem
        return p.KH * self.block_h * self.block_w * p.KW

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        parts = [
            self.name,
            p.short(),
            f"f{p.KH}x{p.KW}",
            # Only a per-axis padding is named, so a padding equal on both
            # axes keeps its historical name.
            f"p{p.PAD}x{p.PAD_W}" if p.PAD_W != p.PAD else "",
            f"bw{self.block_w}",
            f"bh{self.block_h}",
            f"bw{self.block_waves}wv",
        ]
        if self.cpl > 1:
            parts.append(f"cpl{self.cpl}")
        return kernel_name_join(
            *parts,
            flags={
                "ur": self.unroll_rows,
                "dg": self.dgrad,
                **_scalar_name_flags(p.dtype),
            },
        )

    def validate(self) -> None:
        p = self.problem
        why = pad_w_reason(p)
        if why is not None:
            raise ValueError(f"DirectDepthwiseTiledSpec: {why}")
        if self.dgrad and (p.stride != 1 or p.PAD > p.KH - 1 or p.PAD_W > p.KW - 1):
            raise ValueError(
                "DirectDepthwiseTiledSpec(dgrad=True) needs stride 1 and "
                f"padding below the filter (got stride={p.stride}, "
                f"{p.KH}x{p.KW}, PAD={p.PAD}x{p.PAD_W})"
            )
        if self.dgrad and self.cpl != 1:
            raise ValueError(
                "DirectDepthwiseTiledSpec(dgrad=True) packs one channel per lane "
                f"(got cpl={self.cpl})"
            )
        if not self.dgrad and p.PAD_W != p.PAD:
            raise ValueError("DirectDepthwiseTiledSpec: one padding for both axes")
        why = _scalar_dtype_reason("DirectDepthwiseTiledSpec", p.dtype)
        if why is not None:
            raise ValueError(why)
        if p.cpg != 1 or p.kpg != 1:
            raise ValueError(
                f"DirectDepthwiseTiledSpec requires cpg=kpg=1 "
                f"(got cpg={p.cpg}, kpg={p.kpg})"
            )
        if (
            self.block_w < 1
            or self.block_h < 1
            or self.block_waves < 1
            or self.wave_size < 1
        ):
            raise ValueError(
                "DirectDepthwiseTiledSpec: block_w, block_h, block_waves and "
                "wave_size must be positive"
            )
        if p.stride < 1 or p.PAD < 0:
            raise ValueError(
                f"DirectDepthwiseTiledSpec: stride must be >= 1 and PAD >= 0 "
                f"(got stride={p.stride}, PAD={p.PAD})"
            )
        if p.Ho < 1 or p.Wo < 1:
            raise ValueError(
                f"DirectDepthwiseTiledSpec: filter does not fit the padded "
                f"input: Ho={p.Ho}, Wo={p.Wo} (H={p.H}, W={p.W}, KH={p.KH}, "
                f"KW={p.KW}, PAD={p.PAD}, stride={p.stride})"
            )


def is_valid_depthwise_tiled_spec(
    spec: "DirectDepthwiseTiledSpec", arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a :class:`DirectDepthwiseTiledSpec` on ``arch``."""
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    try:
        spec.validate()
    except ValueError as e:
        return False, str(e)
    p = spec.problem
    why = dilation_reason(p)
    if why is None and not (spec.dgrad and max(p.KH, p.KW) <= _DW_TILED_DGRAD_MAX_K):
        why = _depthwise_filter_reason(p)
    if why is not None:
        return False, why
    if p.stride > p.KH:
        return False, f"stride {p.stride} > KH {p.KH}: some phases see no filter row"
    # A filter larger than the padded input leaves nothing to compute and a
    # non-positive launch grid.
    if p.Ho < 1 or p.Wo < 1:
        return False, (
            f"filter does not fit the padded input: Ho={p.Ho}, Wo={p.Wo} "
            f"(H={p.H}, W={p.W}, KH={p.KH}, KW={p.KW}, PAD={p.PAD}, "
            f"stride={p.stride})"
        )
    if spec.wave_size != target.wave_size:
        return False, f"wave_size {spec.wave_size} != {arch} wave {target.wave_size}"
    if spec.threads_per_block > target.max_threads_per_block:
        return False, f"threads_per_block {spec.threads_per_block} exceeds arch limit"
    why = _depthwise_cpl_reason(spec.cpl, p.groups, p.dtype)
    if why is not None:
        return False, why
    if spec.live_regs > _DW_TILED_REG_BUDGET:
        return False, (
            f"~{spec.live_regs} live registers per lane exceed the "
            f"{_DW_TILED_REG_BUDGET}-register budget: shrink block_h or block_w"
        )
    if spec.unroll_rows and spec.unrolled_fmas > _DW_TILED_UNROLL_MAX_FMAS:
        return False, (
            f"unrolling the filter-row loop emits {spec.unrolled_fmas} FMAs "
            f"(max {_DW_TILED_UNROLL_MAX_FMAS})"
        )
    # Grid Z = N * ceil(out_h / block_h) (direct_launch_geometry).
    why = _grid_z_reason(p.N * ceil_div(spec.out_hw[0], spec.block_h))
    if why is not None:
        return False, why
    return True, "ok"


def build_direct_depthwise_tiled(
    spec: "DirectDepthwiseTiledSpec", arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for the output-stationary depthwise kernel.

    See :class:`DirectDepthwiseTiledSpec`. AOT: the filter, stride, padding
    and the tile are baked; batch, extents and the channel count are kernargs.
    """
    ok, why = is_valid_depthwise_tiled_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseTiledSpec for {arch}: {why}")
    if spec.cpl > 1:
        return _build_direct_depthwise_tiled_packed(spec, arch)

    from rocke.core.ir import F32

    p = spec.problem
    BW = spec.block_w
    TH = spec.block_h
    WAVE = spec.wave_size
    S = p.stride
    KH, KW, PAD = p.KH, p.KW, p.PAD
    n_cols = spec.n_cols
    DG = spec.dgrad

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block

    if DG:
        # Read dY, write dX: the forward roles of the extents and strides swap.
        params = _emit_dgrad_as_forward_params(b, _io_type(p.dtype))
        PAD, PAD_W = KH - 1 - PAD, KW - 1 - p.PAD_W
    else:
        params = emit_direct_params(b, io_type=_io_type(p.dtype))
        PAD_W = PAD
    p_Hi = params["p_Hi"]
    p_Ho = params["p_Ho"]

    def load(rsrc: Value, off: Value) -> Value:
        return _scalar_load(b, p.dtype, rsrc, off, c0)

    EB = _elem_bytes(p.dtype)
    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_wave = b.const_i32(WAVE)
    c_half = b.const_i32(EB)  # element bytes
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)

    # Grid: bx = W tile, by = channel tile, bz = n * n_h_tiles + h tile. The
    # row-tile count follows the runtime output height.
    bx = b.block_id_x()
    by = b.block_id_y()
    bz = b.block_id_z()
    n_h_tiles = b.div(b.add(p_Ho, b.const_i32(TH - 1)), b.const_i32(TH))
    n = b.div(bz, n_h_tiles)
    h_tile = b.mod(bz, n_h_tiles)
    q0 = b.mul(bx, b.const_i32(BW))
    h0 = b.mul(h_tile, b.const_i32(TH))
    ch = b.add(
        b.mul(by, b.const_i32(spec.block_ch)),
        b.add(b.mul(wave_id, c_wave), lane),
    )
    ch_in_range = b.cmp_lt(ch, params["p_groups"])

    a_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    b_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    d_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    # Weights B[C, KH, KW, 1]: the lane's filter starts at ch * KH * KW. A lane
    # past the channel count reads past the end of B (zeros) and never stores.
    w_ch_off = b.mul(b.mul(ch, b.const_i32(KH * KW)), c_half)

    def load_w_row(r: Value) -> List[Value]:
        """Raw weights of filter row ``r`` for the lane's channel."""
        if DG:
            # Rotated filter: row r is stored row KH-1-r, reversed.
            r = b.sub(b.const_i32(KH - 1), r)
            row_off = b.add(w_ch_off, b.mul(r, b.const_i32(KW * EB)))
            return [
                load(b_rsrc, b.add(row_off, b.const_i32(EB * (KW - 1 - s))))
                for s in range(KW)
            ]
        row_off = b.add(w_ch_off, b.mul(r, b.const_i32(KW * EB)))
        return [load(b_rsrc, b.add(row_off, b.const_i32(EB * s))) for s in range(KW)]

    # Input offsets: the lane's channel plus a wave-uniform term per column,
    # the OOB sentinel for a column outside [0, W) (see build_direct_depthwise).
    ch_off = b.mul(ch, c_half)
    wi_tile = b.add(b.mul(q0, b.const_i32(S)), b.const_i32(-PAD_W))
    col_terms: List[Value] = []
    for col in range(n_cols):
        wi = b.add(wi_tile, b.const_i32(col))
        col_ok = b.land(b.cmp_ge(wi, c0), b.cmp_lt(wi, params["p_Wi"]))
        col_off = b.mul(b.mul(wi, params["p_A_stride_wi"]), c_half)
        col_terms.append(b.select(col_ok, col_off, oob_sentinel))
    n_off = b.mul(n, params["p_A_stride_n"])
    hi_tile = b.add(b.mul(h0, b.const_i32(S)), b.const_i32(-PAD))

    def load_row(hi: Value) -> List[Value]:
        """Raw input values of row ``hi``, one per column of the tile."""
        row_ok = b.land(b.cmp_ge(hi, c0), b.cmp_lt(hi, p_Hi))
        row_off = b.mul(b.add(n_off, b.mul(hi, params["p_A_stride_hi"])), c_half)
        return [
            load(
                a_rsrc, b.add(ch_off, b.select(row_ok, b.add(row_off, t), oob_sentinel))
            )
            for t in col_terms
        ]

    def to_f32(vals: List[Value]) -> List[Value]:
        return [b.cast_to_f32(v) for v in vals]

    def fma_row(accs: List[Value], t: int, row: List[Value], w: List[Value]) -> None:
        for w_out in range(BW):
            idx = t * BW + w_out
            for s in range(KW):
                accs[idx] = b.fma(w[s], row[w_out * S + s], accs[idx])

    n_acc = TH * BW
    accs: List[Value] = [zero_f32] * n_acc
    for ph in range(S):
        # Filter rows r = ph + S * i. Output row t of iteration i reads input
        # row hi_tile + ph + S * (i + t): the window slides by one row of the
        # phase per iteration.
        n_r = -(-(KH - ph) // S)
        phase_base = b.add(hi_tile, b.const_i32(ph))
        iter_args = [(f"dwt_acc{ph}_i{i}", a) for i, a in enumerate(accs)]
        for t in range(TH - 1):
            row = to_f32(load_row(b.add(phase_base, b.const_i32(S * t))))
            iter_args += [(f"dwt_x{ph}_r{t}_c{c}", v) for c, v in enumerate(row)]
        w0 = load_w_row(b.const_i32(ph))
        iter_args += [(f"dwt_w{ph}_s{s}", v) for s, v in enumerate(w0)]
        n_win = (TH - 1) * n_cols

        loop = b.scf_for_iter(
            c0,
            b.const_i32(n_r),
            c1,
            iter_args,
            iv_name=f"dwt_r{ph}",
            unroll=spec.unroll_rows,
            elide_trailing_barrier=False,
        )
        with loop as (iv, vals):
            new_accs = list(vals[:n_acc])
            window = vals[n_acc : n_acc + n_win]
            rows = [list(window[t * n_cols : (t + 1) * n_cols]) for t in range(TH - 1)]
            w_cur = to_f32(list(vals[n_acc + n_win :]))
            # The newest row is needed last; the next weight row is prefetched.
            step = b.mul(iv, b.const_i32(S))
            new_row = load_row(
                b.add(b.add(phase_base, step), b.const_i32(S * (TH - 1)))
            )
            w_next = load_w_row(b.add(b.const_i32(ph), b.add(step, b.const_i32(S))))
            for t in range(TH - 1):
                fma_row(new_accs, t, rows[t], w_cur)
            rows.append(to_f32(new_row))
            fma_row(new_accs, TH - 1, rows[TH - 1], w_cur)
            # Keep LLVM's SLP vectorizer from pairing the FMA chains into
            # v_pk_fma_f32 (see build_direct_depthwise).
            new_accs = [
                b.inline_asm("", "=v,0", [a], result_type=F32, sideeffect=False)
                for a in new_accs
            ]
            b.scf_yield(*new_accs, *(v for row in rows[1:] for v in row), *w_next)
        accs = list(loop.results[:n_acc])

    # Epilogue: one store per output of the tile.
    d_desc = None if DG else direct_d_descriptor_dynamic(b, params)
    for t in range(TH):
        ho = b.add(h0, b.const_i32(t))
        h_ok = b.land(b.cmp_lt(ho, p_Ho), ch_in_range)
        for w_out in range(BW):
            wo = b.add(q0, b.const_i32(w_out))
            ok = b.land(h_ok, b.cmp_lt(wo, params["p_Wo"]))
            if DG:
                d_off = b.add(
                    b.add(
                        b.mul(n, params["p_dX_stride_n"]),
                        b.mul(ho, params["p_dX_stride_hi"]),
                    ),
                    b.add(b.mul(wo, params["p_dX_stride_wi"]), ch),
                )
            else:
                d_off, _ = d_desc.offset(b, n=n, h=ho, w=wo, k=ch)
            safe_d = b.select(ok, b.mul(d_off, c_half), oob_sentinel)
            acc = accs[t * BW + w_out]
            _scalar_store(b, p.dtype, d_rsrc, safe_d, c0, acc)

    return b.kernel


def _build_direct_depthwise_tiled_packed(
    spec: "DirectDepthwiseTiledSpec", arch: str
) -> KernelDef:
    """:func:`build_direct_depthwise_tiled` with ``cpl > 1``.

    Same output-stationary tile and filter-row loop; each lane owns ``cpl``
    adjacent channels. Input columns load and outputs store as one
    ``cpl``-wide vector per lane, and every tap is ``cpl / 2`` packed
    ``<2 x f32>`` FMAs over channel pairs.
    """
    p = spec.problem
    BW = spec.block_w
    TH = spec.block_h
    CPL = spec.cpl
    NP = CPL // 2
    THREADS = spec.threads_per_block
    S = p.stride
    KH, KW, PAD = p.KH, p.KW, p.PAD
    n_cols = spec.n_cols

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, io_type=_io_type(p.dtype))
    p_Hi = params["p_Hi"]
    p_Ho = params["p_Ho"]
    load1, loadv, to_pairs, store = _dw_packed_helpers(b, p, CPL)

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_half = b.const_i32(2)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero2 = b.vec_pack([b.const_f32(0.0), b.const_f32(0.0)], F32)

    tid = b.thread_id_x()
    bx = b.block_id_x()
    by = b.block_id_y()
    bz = b.block_id_z()
    n_h_tiles = b.div(b.add(p_Ho, b.const_i32(TH - 1)), b.const_i32(TH))
    n = b.div(bz, n_h_tiles)
    h_tile = b.mod(bz, n_h_tiles)
    q0 = b.mul(bx, b.const_i32(BW))
    h0 = b.mul(h_tile, b.const_i32(TH))
    ch = b.mul(b.add(b.mul(by, b.const_i32(THREADS)), tid), b.const_i32(CPL))
    ch_in_range = b.cmp_lt(ch, params["p_groups"])

    a_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    b_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    d_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    # Weights B[C, KH, KW, 1]: channel ch + i's filter starts at
    # (ch + i) * KH * KW. Lanes past the channel count read the sentinel.
    w_ch_off = b.mul(b.mul(ch, b.const_i32(KH * KW)), c_half)

    def load_w_row(r: Value) -> List[Value]:
        """Raw weights of filter row ``r``: CPL per tap, tap-major."""
        row_off = b.add(w_ch_off, b.mul(r, b.const_i32(KW * 2)))
        out = []
        for s in range(KW):
            for i in range(CPL):
                off = b.add(row_off, b.const_i32(2 * (i * KH * KW + s)))
                out.append(load1(b_rsrc, b.select(ch_in_range, off, oob_sentinel)))
        return out

    def w_pairs(raw: List[Value]) -> List[List[Value]]:
        xs = [b.cast_to_f32(v) for v in raw]
        return [
            [
                b.vec_pack(xs[s * CPL + 2 * k : s * CPL + 2 * k + 2], F32)
                for k in range(NP)
            ]
            for s in range(KW)
        ]

    ch_off = b.mul(ch, c_half)
    wi_tile = b.add(b.mul(q0, b.const_i32(S)), b.const_i32(-PAD))
    col_terms: List[Value] = []
    for col in range(n_cols):
        wi = b.add(wi_tile, b.const_i32(col))
        col_ok = b.land(b.cmp_ge(wi, c0), b.cmp_lt(wi, params["p_Wi"]))
        col_off = b.mul(b.mul(wi, params["p_A_stride_wi"]), c_half)
        col_terms.append(b.select(col_ok, col_off, oob_sentinel))
    n_off = b.mul(n, params["p_A_stride_n"])
    hi_tile = b.add(b.mul(h0, b.const_i32(S)), b.const_i32(-PAD))

    def load_row(hi: Value) -> List[Value]:
        """Raw <CPL x elem> input vectors of row ``hi``, one per column."""
        row_ok = b.land(b.cmp_ge(hi, c0), b.cmp_lt(hi, p_Hi))
        row_off = b.mul(b.add(n_off, b.mul(hi, params["p_A_stride_hi"])), c_half)
        return [
            loadv(
                a_rsrc, b.add(ch_off, b.select(row_ok, b.add(row_off, t), oob_sentinel))
            )
            for t in col_terms
        ]

    def pairs_of(vals: List[Value]) -> List[Value]:
        """Flatten raw column vectors into their ``<2 x f32>`` pairs."""
        return [pr for v in vals for pr in to_pairs(v)]

    def fma_row(accs: List[Value], t: int, row: List[Value], w: List[List[Value]]):
        for w_out in range(BW):
            for s in range(KW):
                col = w_out * S + s
                for k in range(NP):
                    idx = (t * BW + w_out) * NP + k
                    accs[idx] = b.vector_fma(w[s][k], row[col * NP + k], accs[idx])

    n_acc = TH * BW * NP
    accs: List[Value] = [zero2] * n_acc
    n_row = n_cols * NP
    for ph in range(S):
        n_r = -(-(KH - ph) // S)
        phase_base = b.add(hi_tile, b.const_i32(ph))
        iter_args = [(f"dwtp_acc{ph}_i{i}", a) for i, a in enumerate(accs)]
        for t in range(TH - 1):
            row = pairs_of(load_row(b.add(phase_base, b.const_i32(S * t))))
            iter_args += [(f"dwtp_x{ph}_r{t}_c{c}", v) for c, v in enumerate(row)]
        w0 = load_w_row(b.const_i32(ph))
        iter_args += [(f"dwtp_w{ph}_i{i}", v) for i, v in enumerate(w0)]
        n_win = (TH - 1) * n_row

        loop = b.scf_for_iter(
            c0,
            b.const_i32(n_r),
            c1,
            iter_args,
            iv_name=f"dwtp_r{ph}",
            unroll=spec.unroll_rows,
            elide_trailing_barrier=False,
        )
        with loop as (iv, vals):
            new_accs = list(vals[:n_acc])
            window = vals[n_acc : n_acc + n_win]
            rows = [list(window[t * n_row : (t + 1) * n_row]) for t in range(TH - 1)]
            w_cur = w_pairs(list(vals[n_acc + n_win :]))
            step = b.mul(iv, b.const_i32(S))
            new_row = load_row(
                b.add(b.add(phase_base, step), b.const_i32(S * (TH - 1)))
            )
            w_next = load_w_row(b.add(b.const_i32(ph), b.add(step, b.const_i32(S))))
            for t in range(TH - 1):
                fma_row(new_accs, t, rows[t], w_cur)
            rows.append(pairs_of(new_row))
            fma_row(new_accs, TH - 1, rows[TH - 1], w_cur)
            b.scf_yield(*new_accs, *(v for row in rows[1:] for v in row), *w_next)
        accs = list(loop.results[:n_acc])

    d_desc = direct_d_descriptor_dynamic(b, params)
    for t in range(TH):
        ho = b.add(h0, b.const_i32(t))
        h_ok = b.land(b.cmp_lt(ho, p_Ho), ch_in_range)
        for w_out in range(BW):
            wo = b.add(q0, b.const_i32(w_out))
            ok = b.land(h_ok, b.cmp_lt(wo, params["p_Wo"]))
            d_off, _ = d_desc.offset(b, n=n, h=ho, w=wo, k=ch)
            base = (t * BW + w_out) * NP
            store(
                d_rsrc,
                b.select(ok, b.mul(d_off, c_half), oob_sentinel),
                accs[base : base + NP],
            )

    return b.kernel


# ---------------------------------------------------------------------------
# Depthwise column-streamed kernel -- filter column on the outer (runtime) loop
# so only one filter column is register-resident at a time.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectDepthwiseColSpec:
    """Depthwise kernel with the filter-column loop outermost (``cpg = kpg = 1``).

    Same work and same data as :class:`DirectDepthwiseSpec`; only the loop order
    differs, and with it the set of values that must stay live.

    ``DirectDepthwiseSpec`` puts the filter column ``s`` *inside* the H sweep, so
    every one of the ``KH x KW`` weights is referenced on every H step and all of
    them must be preloaded and held.  That is fine for small filters and
    catastrophic for large ones: at ``31 x 31`` it is 961 live f32 per lane, far
    past the VGPR file, so the kernel spills to scratch.

    Here the order is ``s`` (runtime, outer) -> ``y`` (unrolled, inner) -> ``r``:

      - only column ``s`` of the filter is live, i.e. ``KH`` values, reloaded at
        the top of each outer iteration (``KH x KW`` weight loads in total --
        exactly the count the preload variant issues once up front);
      - a band of ``block_h`` output rows is carried instead, ``block_h x
        block_w`` accumulators, so no circular slot reuse and no per-row flush
        is needed;
      - live f32 per lane is therefore ``block_h * block_w + KH`` rather than
        ``KH * KW + KH * block_w``.

    Unrolling ``y`` (not ``s``) is what keeps the accumulator index
    ``ho = (y - r) / stride`` a Python constant: both ``y`` and ``r`` are Python
    loop variables, so each ``fma`` names a fixed register.  A runtime ``y``
    would make ``ho`` a runtime value, which registers cannot be indexed by.

    That unroll is also why the band is a tile rather than the whole image: the
    kernel is AOT, so the image height is a kernarg and cannot set a build-time
    trip count.  ``block_h`` is the build-time capability (like
    :attr:`DirectConvSpec.block_h`); each block covers output rows
    ``[h_tile * block_h, (h_tile + 1) * block_h)`` and bounds its stores
    against the runtime ``Ho``.

    Because ``ho`` is static, taps that fall outside ``[0, block_h)`` -- and, at
    ``stride > 1``, the ``(y - r) % stride != 0`` taps that land between output
    rows -- are dropped at emission time rather than computed and discarded, so
    the kernel issues only the ``fma`` operations that contribute to an output.

    Restriction beyond ``DirectDepthwiseSpec``: ``Ho <= H``.

    Block geometry:
      ``threads_per_block = block_waves * 64``
      Grid: ``(ceil(Wo / block_w), ceil(C / block_ch), N * ceil(Ho / block_h))``
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise_col"
    block_w: int = 1  # output W positions per block
    block_waves: int = 1  # waves per block
    wave_size: int = 64
    # Element type of A, B and D.  Depthwise here is uniform-precision; the
    # accumulator is f32 regardless, so ``live_f32`` is dtype-invariant.
    dtype: str = "fp16"
    # Live-f32 ceiling used by the validator.  ``None`` derives it from the
    # arch VGPR budget; an explicit value overrides that (only downward -- the
    # validator takes the stricter of the two).
    max_live_f32: Optional[int] = None
    # Output rows per block.  This sets the unrolled input-row trip count
    # ``(block_h - 1) * stride + KH``, so it is a build-time capability; the
    # tile's starting row rides in block_id_z and the image height is a
    # kernarg.  It must be > 0: an untiled kernel would have to bake Ho into
    # its trip count, which is exactly what AOT forbids.
    block_h: int = 16

    @property
    def threads_per_block(self) -> int:
        return self.block_waves * self.wave_size

    @property
    def block_ch(self) -> int:
        return self.block_waves * self.wave_size

    @property
    def n_iters(self) -> int:
        """Input rows one block's band can reach.

        Output row ``ho`` of the tile reads input rows ``ho*stride + r`` (in
        padded coordinates), so the last one touched is
        ``(block_h-1)*stride + KH-1``.
        """
        return (self.block_h - 1) * self.problem.stride + self.problem.KH

    @property
    def live_f32(self) -> int:
        """Accumulator band + one filter column, per lane.

        Dtype-invariant: A/B are widened to f32 on load and the accumulator is
        f32 for every supported element type, so fp16 and bf16 both hold the
        same number of live f32 values.
        """
        return self.block_h * self.block_w + self.problem.KH

    def resolve_max_live_f32(self, arch: str = "gfx950") -> int:
        """Live-f32 ceiling for ``arch``, honouring an explicit override.

        Past roughly this many live values the allocator starts inserting
        register shuffles and then scratch spills, which is precisely the
        regime this variant exists to avoid.  Three eighths of the VGPR file
        leaves room for the addressing, load and loop-carried values the band
        does not account for; on a 512-VGPR arch that is 192.

        An explicit ``max_live_f32`` may only tighten the budget -- a caller
        cannot talk the validator into exceeding what the arch has.
        """
        from rocke.core.arch import ArchTarget

        budget = ArchTarget.from_gfx(arch).limits.vgprs * 3 // 8
        if self.max_live_f32 is None:
            return budget
        return min(self.max_live_f32, budget)

    def dtype_tag(self) -> str:
        """Canonical short element-type name, for the kernel name.

        Unresolvable input falls back to a sanitized form of whatever was
        passed, so naming never raises ahead of the validator -- rejecting a
        bad dtype is the validator's job, and its message is the better one.
        ``tf32`` names the fp32 kernel (``f32``): it runs the same exact fp32
        math, so one binary serves both.
        """
        try:
            return _dw_col_storage(self.dtype).name
        except ValueError:
            return "".join(c if c.isalnum() else "_" for c in str(self.dtype))

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        # ``p.short()`` carries only N/H/W/groups/cpg/kpg, so the filter,
        # padding, stride, element type and row tile have to be spelled out
        # here: they all change the emitted kernel, and two specs that differ
        # only in one of them would otherwise collide in the compile cache.
        parts = [
            self.name,
            p.short(),
            f"r{p.KH}x{p.KW}",
            f"p{p.PAD}",
            f"s{p.stride}",
            self.dtype_tag(),
            f"bh{self.block_h}",
            f"bw{self.block_w}",
            f"bw{self.block_waves}wv",
        ]
        return kernel_name_join(*parts)

    def validate(self) -> None:
        """Prerequisite check only (cpg=kpg=1, no dilation, block_h > 0).

        Call :func:`is_valid_depthwise_col_spec` for the full constraint set
        (dtype, geometry, VGPR budget) before dispatch.
        """
        p = self.problem
        if p.cpg != 1 or p.kpg != 1:
            raise ValueError(
                f"DirectDepthwiseColSpec requires cpg=kpg=1 "
                f"(got cpg={p.cpg}, kpg={p.kpg})"
            )
        # The tap indexing has no dilation term.
        why = dilation_reason(p)
        if why is not None:
            raise ValueError(why)
        if self.block_h <= 0:
            raise ValueError(
                f"DirectDepthwiseColSpec block_h must be > 0 (got {self.block_h}): "
                "the input-row loop is unrolled at build time, so an untiled "
                "kernel would have to bake the output height into its trip count "
                "and could not serve other shapes"
            )


#: Element types ``build_direct_depthwise_col`` can emit -- the same set the
#: preload and spatial depthwise variants take.  Accumulation is f32 for all,
#: so this only selects the A/B load and the D store form.  ``tf32`` resolves
#: to ``f32`` storage (see :func:`_dw_col_storage`).
_DW_COL_DTYPES = ("f16", "bf16", "f32")


def _dw_col_storage(dtype):
    """Storage IR type of a column-kernel ``dtype``; ``tf32`` -> ``F32``.

    Raises ``ValueError`` for anything :func:`dtype_to_ir` cannot resolve.
    """
    if dtype is TF32 or str(dtype).lower() == "tf32":
        return F32
    return dtype_to_ir(dtype)


def is_valid_depthwise_col_spec(
    spec: "DirectDepthwiseColSpec", arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a :class:`DirectDepthwiseColSpec` on ``arch``.

    Every rejection names the offending value, because the callers --
    :func:`build_direct_depthwise_col`, which turns the reason into the
    ``ValueError`` message, and the benchmark sweep and AOT cache, which print
    it as the skip reason -- would get nothing useful from a bare "invalid".

    The kernel is AOT: the checks on the problem's extents (``Ho``, ``Wo``)
    gate which shapes a built binary is offered to, since the cache re-runs
    this validator on the real problem before launching.

    Checks run cheapest-first and, more importantly, in dependency order:
    ``stride`` and the filter extents are validated *before* anything reads
    ``p.Ho`` / ``p.Wo``, since those divide by ``stride`` and would raise
    rather than return a reason.
    """
    why = channel_totals_reason(spec.problem)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)

    try:
        dt = _dw_col_storage(spec.dtype).name
    except ValueError:
        dt = None
    if dt not in _DW_COL_DTYPES:
        return False, (
            f"dtype {spec.dtype!r} is not supported; expected fp16, bf16, fp32 "
            "or tf32"
        )

    p = spec.problem
    if p.cpg != 1 or p.kpg != 1:
        return False, f"cpg and kpg must both be 1 (got cpg={p.cpg}, kpg={p.kpg})"
    # The tap indexing has no dilation term.
    why = dilation_reason(p)
    if why is not None:
        return False, why

    # Geometry the Ho/Wo formulas assume before they can be evaluated at all.
    if p.stride < 1:
        return False, f"stride must be >= 1 (got {p.stride})"
    if p.KH < 1 or p.KW < 1:
        return False, f"filter extents must be >= 1 (got KH={p.KH}, KW={p.KW})"
    if p.PAD < 0:
        return False, f"PAD must be >= 0 (got {p.PAD})"

    # A filter larger than the padded input leaves nothing to compute; without
    # this the launch grid would be empty along the row or column axis.
    if p.Ho < 1 or p.Wo < 1:
        return False, (
            f"filter does not fit the padded input: Ho={p.Ho}, Wo={p.Wo} "
            f"(H={p.H}, W={p.W}, KH={p.KH}, KW={p.KW}, PAD={p.PAD}, "
            f"stride={p.stride})"
        )
    if p.Ho > p.H:
        # Over-padded configs (PAD > (KH-1)/2) at stride=1 push Ho > H. They
        # are geometrically valid at stride > 1 but are rejected here because
        # the current builder does not need them. Remove this check if a
        # use-case for full-padding at stride=1 arises.
        return False, f"requires Ho <= H (got Ho={p.Ho}, H={p.H})"
    # PAD >= KH is degenerate -- the first output row's receptive field is then
    # entirely padding, so it is identically zero -- and at stride > 1 the
    # Ho <= H check above no longer bounds it.
    if p.PAD >= p.KH or p.PAD >= p.KW:
        return False, (
            f"PAD {p.PAD} must be < min(KH, KW) = {min(p.KH, p.KW)}; at or "
            "beyond the filter extent the first output row reads only padding"
        )

    if spec.block_h < 1:
        return False, f"block_h must be >= 1 (got {spec.block_h})"
    if spec.block_w < 1:
        return False, f"block_w must be >= 1 (got {spec.block_w})"
    if spec.block_w > p.Wo:
        return False, (
            f"block_w {spec.block_w} > Wo {p.Wo}; "
            "reduce block_w to avoid wasted masked loads"
        )
    if spec.block_waves < 1:
        return False, f"block_waves must be >= 1 (got {spec.block_waves})"
    # The builder derives the per-lane channel index from wave_size, so a spec
    # whose wave_size disagrees with the target's would emit a kernel that
    # silently reads the wrong channel; wave_size=0 divides by zero outright.
    if spec.wave_size != target.wave_size:
        return False, (
            f"wave_size {spec.wave_size} does not match the {arch} wave_size "
            f"{target.wave_size}"
        )
    max_threads = target.limits.max_threads_per_block
    if spec.threads_per_block > max_threads:
        return False, (
            f"threads_per_block {spec.threads_per_block} (= block_waves*"
            f"wave_size = {spec.block_waves}*{spec.wave_size}) exceeds the "
            f"{arch} limit of {max_threads}"
        )

    live = spec.live_f32
    allowed = spec.resolve_max_live_f32(arch)
    if live > allowed:
        return False, (
            f"live f32 per lane {live} (= block_h*block_w + KH = "
            f"{spec.block_h}*{spec.block_w} + {p.KH}) exceeds max_live_f32="
            f"{allowed} on {arch}; lower block_h or block_w"
        )
    # Grid Z = N * ceil(Ho / block_h) (direct_launch_geometry).
    why = _grid_z_reason(p.N * ceil_div(p.Ho, spec.block_h))
    if why is not None:
        return False, why
    return True, "ok"


def build_direct_depthwise_col(
    spec: "DirectDepthwiseColSpec", *, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for the column-streamed depthwise convolution kernel.

    Loop order is ``s`` (runtime scf.for over the ``KW`` filter columns) ->
    ``y`` (Python-unrolled over the ``(block_h - 1) * stride + KH`` input rows
    of the tile) -> ``r`` (Python-unrolled over the ``KH`` filter rows).  The
    ``block_h x block_w`` accumulator band is carried through the outer loop
    as iter_args and stored once, after it closes.

    The kernel is AOT: it declares the direct-conv kernarg block of
    :func:`emit_direct_params`, and the image extents, group count and tensor
    strides are read from it.  Only the filter, PAD, stride and the tile
    geometry are build-time.

    See :class:`DirectDepthwiseColSpec` for why this order is the one that keeps
    register pressure flat in ``KH x KW``.
    """
    spec.validate()
    ok, why = is_valid_depthwise_col_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseColSpec for {arch}: {why}")

    p = spec.problem
    BLOCK_H = spec.block_h
    BLOCK_W = spec.block_w
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    BLOCK_CH = spec.block_ch

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS

    # A, B and D share one element type; only the accumulator is pinned to f32.
    # The validator has already restricted DT to f16/bf16 (2 bytes) or f32
    # (4 bytes; tf32 runs the same exact fp32 math).
    DT = _dw_col_storage(spec.dtype)
    ELEM_BYTES = 4 if DT.name == "f32" else 2

    params = emit_direct_params(b, io_type=DT)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Ho = params["p_Ho"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_wave = b.const_i32(WAVE)
    c_W = params["p_Wo"]  # output-width bound for the store guard (runtime)
    c_groups = params["p_groups"]
    c_elem_bytes = b.const_i32(ELEM_BYTES)
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)

    def load_elem(rsrc: Value, byte_off: Value) -> Value:
        """One element of A or B, widened to f32.

        Dispatched on DT rather than routed through the generic
        ``buffer_load`` so the f16 path emits exactly the ops it did before
        this kernel grew a dtype knob.
        """
        if DT.name == "f16":
            return b.cast_to_f32(b.buffer_load_f16(rsrc, byte_off, c0))
        if DT.name == "f32":
            return _scalar_load(b, "fp32", rsrc, byte_off, c0)
        return b.cast_to_f32(b.buffer_load_bf16(rsrc, byte_off, c0))

    def store_elem(rsrc: Value, byte_off: Value, acc: Value) -> None:
        """Narrow an f32 accumulator to DT and store it."""
        if DT.name == "f16":
            b.buffer_store_f16(rsrc, byte_off, c0, b.trunc_f32_to_f16(acc))
        elif DT.name == "f32":
            b.buffer_store_f32(rsrc, byte_off, c0, acc)
        else:
            b.buffer_store_bf16(rsrc, byte_off, c0, b.trunc_f32_to_bf16(acc))

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)

    bx = b.block_id_x()
    by = b.block_id_y()
    bz = b.block_id_z()
    # H-tiling: bz encodes (n, h_tile) as n*n_h_tiles + h_tile. The tile
    # height is a build-time capability, but how many tiles the image needs
    # follows the runtime output height, so the divisor comes from p_Ho.
    c_block_h = b.const_i32(BLOCK_H)
    n_h_tiles = b.div(b.add(p_Ho, b.const_i32(BLOCK_H - 1)), c_block_h)
    n = b.div(bz, n_h_tiles)
    ho_start = b.mul(b.mod(bz, n_h_tiles), c_block_h)
    # First input row (in padded coordinates) of the tile's receptive field.
    y_start = b.mul(ho_start, b.const_i32(p.stride))
    q_tile_start = b.mul(bx, b.const_i32(BLOCK_W))
    ch = b.add(
        b.mul(by, b.const_i32(BLOCK_CH)),
        b.add(b.mul(wave_id, c_wave), lane),
    )
    # The group count is a kernarg, so whether the last channel tile is
    # partial is a launch-time fact: the guard is always emitted.
    ch_in_range = b.cmp_lt(ch, c_groups)

    def addr(off: Value, cond: Value) -> Value:
        """Byte offset, redirected to the OOB sentinel when ``cond`` is false."""
        return b.select(cond, b.mul(off, c_elem_bytes), oob_sentinel)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # A[N, H, W, C] with runtime extents: h = y_iter - PAD, w = wo*stride +
    # s_off - PAD, both bounds-checked against the kernargs.
    a_desc = direct_a_descriptor_dynamic(
        b, params, pad=p.PAD, stride=p.stride, w_upper=("wo", "s_off")
    )
    b_desc = TensorDescriptor.naive(
        "B", lengths=[p.total_k, p.KH, p.KW, 1], coord_names=("k", "r", "s", "c")
    )
    d_desc = direct_d_descriptor_dynamic(b, params)

    n_iters = spec.n_iters

    # Accumulator band: one f32 per (tile output row, output W position).
    # Unlike the KH-slot circular buffer of DirectDepthwiseSpec these are never
    # recycled -- every filter column contributes to every output row, so
    # nothing can be flushed until the column loop has closed.
    acc_args = [
        (f"dw_acc_h{h}_w{w}", zero_f32) for h in range(BLOCK_H) for w in range(BLOCK_W)
    ]
    col_loop = b.scf_for_iter(
        c0,
        b.const_i32(p.KW),
        c1,
        acc_args,
        iv_name="dw_col",
        elide_trailing_barrier=False,
    )
    with col_loop as (s_iv, loop_accs):
        new_accs = list(loop_accs)

        # One filter column: KH weights live for the whole body.
        w_col: List[Value] = []
        for r_const in range(p.KH):
            w_off, _ = b_desc.offset(b, k=ch, r=b.const_i32(r_const), s=s_iv, c=c0)
            # No value-side zero-fill: ``addr`` already steers a failing lane to
            # an offset past ``num_records``, and a buffer load that misses the
            # bounds check returns 0 -- which is +0.0 in every supported element
            # type and stays +0.0 through the convert.  Selecting over it again
            # is a dead cndmask.
            w_col.append(load_elem(b_rsrc, addr(w_off, ch_in_range)))

        for y in range(n_iters):
            # NOTE: rows with `not 0 <= y - PAD < H` read as zero and their taps
            # cannot contribute, but pruning them here is a measured *regression*
            # -- the ragged tap grid defeats the SLP vectorizer, which then pairs
            # only a fraction of the fmas into v_pk_fma_f32.  Fewer taps, far more
            # instructions.  Prune only together with explicit vector_fma packing.
            # ho = (y - r) / stride, so a filter row lands inside the band only
            # when the division is exact -- at stride > 1 the rows in between
            # two output rows are simply never read, which is the convolution's
            # own definition rather than an optimization.
            taps = [
                r
                for r in range(p.KH)
                if (y - r) % p.stride == 0 and 0 <= (y - r) // p.stride < BLOCK_H
            ]
            if not taps:
                continue
            y_i = b.add(y_start, b.const_i32(y))
            for w_out in range(BLOCK_W):
                w_pos = b.add(q_tile_start, b.const_i32(w_out))
                a_off, valid = a_desc.offset(
                    b, n=n, y_iter=y_i, wo=w_pos, s_off=s_iv, c=ch
                )
                # Zero-fill comes from the hardware bounds check (see w_col).
                a_f32 = load_elem(a_rsrc, addr(a_off, b.land(valid, ch_in_range)))
                for r_const in taps:
                    # STATIC slot: the tap filter above guarantees the division
                    # is exact and the quotient is in [0, block_h).
                    idx = ((y - r_const) // p.stride) * BLOCK_W + w_out
                    new_accs[idx] = b.fma(w_col[r_const], a_f32, new_accs[idx])

        b.scf_yield(*new_accs)

    # Single drain after the column loop: the whole band is complete. The last
    # row tile of an image may be partial, so the rows are bounded by p_Ho.
    final_accs = col_loop.results
    for h_out in range(BLOCK_H):
        out_h = b.add(ho_start, b.const_i32(h_out))
        row_ok = b.land(b.cmp_lt(out_h, p_Ho), ch_in_range)
        for w_out in range(BLOCK_W):
            out_q = b.add(q_tile_start, b.const_i32(w_out))
            store_ok = b.land(row_ok, b.cmp_lt(out_q, c_W))
            d_off, _ = d_desc.offset(b, n=n, h=out_h, w=out_q, k=ch)
            acc_val = final_accs[h_out * BLOCK_W + w_out]
            store_elem(d_rsrc, addr(d_off, store_ok), acc_val)

    return b.kernel


# ---------------------------------------------------------------------------
# Depthwise spatial kernel — groups ≤ wave_size: threads map to both
# channel AND output W-position within one wavefront.
# ---------------------------------------------------------------------------


#: Largest ``DirectDepthwiseSpatialSpec.block_h``. A row tile's walk,
#: ``(block_h - 1) * stride + KH`` padded input rows, is a build-time i32
#: constant of the kernel, so the knob is bounded well inside i32; the AOT grid
#: uses 16..64 (``direct_aot_jobs.DW_SPATIAL_BLOCK_H``).
DW_SPATIAL_MAX_BLOCK_H = 1024


def _dw_spatial_block_h_reason(block_h: int) -> Optional[str]:
    """Why ``block_h`` is out of ``0..DW_SPATIAL_MAX_BLOCK_H``, else ``None``."""
    if block_h < 0:
        return f"block_h must be >= 0 (got {block_h})"
    if block_h > DW_SPATIAL_MAX_BLOCK_H:
        return f"block_h must be <= {DW_SPATIAL_MAX_BLOCK_H} (got {block_h})"
    return None


#: Refusal of a DirectDepthwiseSpatialSpec that sets both row tilings (C++:
#: the same text in the spatial validator).
_SPATIAL_BH_RT_REASON = (
    "block_h (grid z) and row_tile (grid y) are exclusive; set at most one"
)


@dataclass(frozen=True)
class DirectDepthwiseSpatialSpec:
    """Depthwise kernel for groups ≤ wave_size (small-group variant).

    Thread layout within each wavefront:
      ch        = t_in_wave % groups   → which channel this thread owns
      w_in_wave = t_in_wave // groups  → W-position offset within the wave

    Each wave covers ``n_w_per_wave = wave_size // groups`` output W
    positions for ALL channels simultaneously.  Thread utilisation:
    ``floor(wave_size/groups) * groups / wave_size``.

    For groups=3, wave_size=64: n_w=21, utilisation 63/64 = 98.4%.

    Block geometry:
      ``threads_per_block = block_waves * wave_size``
      ``block_w = block_waves * n_w_per_wave``
      Grid: ``(ceil(Wo / block_w), ceil(Ho / row_tile), N * h_tiles)``  — no
      channel tile; ``h_tiles = ceil(Ho / block_h)``, and ``block_h = 0`` /
      ``row_tile = 0`` stream the whole image (one row block).
    """

    problem: DirectConvProblem
    name: str = "direct_depthwise_spatial"
    block_waves: int = 1
    wave_size: int = 64
    # Output rows per block (0: one block walks the whole image). A row tile
    # puts ``ceil(Ho / block_h)`` blocks on each image, each streaming its
    # ``(block_h - 1) * stride + KH`` input rows: the whole-image walk leaves
    # small-N, few-channel maps (C3 480x640) at < 1 wave per CU.
    block_h: int = 0
    # Default-off register-reduction knob: pack 16-bit weight & input tap pairs
    # onto arith.fdot2 (gfx950). Also emits sched_barrier(0) after every row
    # flush so the scheduler keeps each row's fdot2 chain and flush store in
    # order.
    dot2: bool = False
    # Stride-1 depthwise dgrad as a forward pass (see
    # DirectDepthwiseTiledSpec.dgrad): dX is the correlation of dY with the
    # filter rotated by 180 degrees. The kernel reads dY and writes dX through
    # the dgrad kernarg block; "same" padding keeps the rotated padding
    # KH - 1 - PAD equal to PAD, so the row stream is unchanged.
    dgrad: bool = False
    # Output rows per block on grid y, 0 = the whole image; the alternative to
    # block_h (grid z), and the two are exclusive. A block streams
    # (row_tile - 1) * stride + KH input rows clipped to the image, so a
    # few-image launch, whose whole-image blocks are too few to fill the GPU,
    # trades KH - stride re-read halo rows per block for more blocks.
    row_tile: int = 0

    @property
    def n_w_per_wave(self) -> int:
        return self.wave_size // self.problem.groups

    @property
    def block_w(self) -> int:
        return self.block_waves * self.n_w_per_wave

    @property
    def threads_per_block(self) -> int:
        return self.block_waves * self.wave_size

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        flags = {"dg": self.dgrad, **_scalar_name_flags(p.dtype)}
        if self.dot2:
            flags["dot2"] = True
        return kernel_name_join(
            self.name,
            p.short(),
            f"bwv{self.block_waves}",
            *([f"bh{self.block_h}"] if self.block_h else []),
            *([f"ry{self.row_tile}"] if self.row_tile else []),
            flags=flags,
        )

    def validate(self) -> None:
        p = self.problem
        why = _dw_spatial_block_h_reason(self.block_h)
        if why is not None:
            raise ValueError(why)
        why = _scalar_dtype_reason("DirectDepthwiseSpatialSpec", p.dtype)
        if why is not None:
            raise ValueError(why)
        if p.cpg != 1 or p.kpg != 1:
            raise ValueError(
                f"DirectDepthwiseSpatialSpec requires cpg=kpg=1 "
                f"(got cpg={p.cpg}, kpg={p.kpg})"
            )
        if p.groups > self.wave_size:
            raise ValueError(
                f"groups {p.groups} > wave_size {self.wave_size}: "
                f"use DirectDepthwiseSpec instead"
            )
        if self.n_w_per_wave == 0:
            raise ValueError(
                f"groups={p.groups} == wave_size={self.wave_size}: no W positions per wave"
            )
        if self.dgrad and p.stride != 1:
            raise ValueError(
                f"DirectDepthwiseSpatialSpec(dgrad=True) needs stride 1 (got {p.stride})"
            )
        if self.dgrad and p.KH != p.KW:
            raise ValueError(
                f"DirectDepthwiseSpatialSpec(dgrad=True) needs a square filter "
                f"(got {p.KH}x{p.KW})"
            )
        if self.row_tile < 0:
            raise ValueError(f"row_tile must be >= 0 (got {self.row_tile})")
        if self.block_h and self.row_tile:
            raise ValueError(_SPATIAL_BH_RT_REASON)
        why = _dw_spatial_dot2_reason(self)
        if why is not None:
            raise ValueError(why)


def _dw_spatial_dot2_reason(
    spec: "DirectDepthwiseSpatialSpec",
) -> Optional[str]:
    """Shared arch-free validation for ``DirectDepthwiseSpatialSpec.dot2``."""
    why = bool_flag_reason("dot2", spec.dot2)
    if why is not None:
        return why
    if spec.dot2 and _is_f32_storage(spec.problem.dtype):
        return "DirectDepthwiseSpatialSpec: dot2 requires 16-bit storage"
    return None


def is_valid_depthwise_spatial_spec(
    spec: "DirectDepthwiseSpatialSpec", arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a :class:`DirectDepthwiseSpatialSpec`."""
    why = channel_totals_reason(spec.problem)
    if why is not None:
        return False, why
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)

    p = spec.problem
    why = _scalar_dtype_reason("DirectDepthwiseSpatialSpec", p.dtype)
    if why is not None:
        return False, why
    why = forward_padding_reason(p)
    if why is not None:
        return False, why
    # The row stream offsets columns by PAD alone, so a column padding of its
    # own would read and write wrong columns.
    why = one_padding_reason(p)
    if why is not None:
        return False, why
    if p.cpg != 1 or p.kpg != 1:
        return False, f"cpg and kpg must both be 1 (got cpg={p.cpg}, kpg={p.kpg})"
    why = _depthwise_filter_reason(p)
    if why is not None:
        return False, why
    if p.groups > spec.wave_size:
        return False, f"groups {p.groups} > wave_size {spec.wave_size}"
    if spec.n_w_per_wave == 0:
        return False, f"groups={p.groups} == wave_size: no W positions per wave"
    why = _dw_spatial_block_h_reason(spec.block_h)
    if why is not None:
        return False, why
    # bz = image * row tiles + row tile (direct_launch_geometry): a small
    # block_h on a large N * Ho would launch past the z cap.
    grid_z = p.N * (ceil_div(p.Ho, spec.block_h) if spec.block_h else 1)
    why = _grid_z_reason(grid_z)
    if why:
        return False, why
    if spec.dgrad and p.stride != 1:
        return False, f"the dgrad mode needs stride 1 (got {p.stride})"
    if spec.dgrad and p.KH != p.KW:
        return False, f"the dgrad mode needs a square filter (got {p.KH}x{p.KW})"
    if spec.row_tile < 0:
        return False, f"row_tile must be >= 0 (got {spec.row_tile})"
    if spec.block_h and spec.row_tile:
        return False, _SPATIAL_BH_RT_REASON
    why = _dw_spatial_dot2_reason(spec)
    if why is not None:
        return False, why
    if spec.dot2 and arch not in DW_DGRAD_WIN_DOT2_ARCHES:
        return (
            False,
            f"dot2 needs one of {DW_DGRAD_WIN_DOT2_ARCHES} (got {arch})",
        )
    return True, "ok"


def build_direct_depthwise_spatial(
    spec: "DirectDepthwiseSpatialSpec", *, arch: str = "gfx950"
) -> KernelDef:
    """Build the small-group depthwise spatial kernel.

    Thread layout: ``ch = t % groups``, ``w_local = t // groups``.
    Weights preloaded into registers.  Input loaded once per (j, s_const)
    and reused across all KH filter rows — no redundant memory traffic.
    """
    spec.validate()
    ok, why = is_valid_depthwise_spatial_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectDepthwiseSpatialSpec for {arch}: {why}")

    p = spec.problem
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    BLOCK_WAVES = spec.block_waves
    c_stride_dw = p.stride

    # AOT: the row count follows the runtime height, so only the
    # grouped-period scf.for form is usable; the Python-unrolled variant would
    # bake H into the trip count.
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    # Two waves per SIMD: the KH x KW weights and the prefetch window push
    # larger filters just over the threshold for one wave, and the two-wave
    # budget spills a few loop-invariant weights while being faster overall.
    # Small filters fit either way. A row-tiled block (block_h) of the large
    # filters takes one wave per SIMD instead: its tile count already fills
    # the device, and the whole register file keeps the weights out of scratch.
    b.kernel.attrs["waves_per_eu"] = 1 if spec.block_h and p.KH * p.KW > 64 else 2

    io_type = _io_type(p.dtype)
    DG = spec.dgrad

    if DG:
        # Read dY, write dX: the forward roles of the extents and strides swap.
        params = _emit_dgrad_as_forward_params(b, io_type)
    else:
        params = emit_direct_params(b, io_type=io_type)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_Hi = params["p_Hi"]

    c0 = b.const_i32(0)
    c_wave = b.const_i32(WAVE)
    c_groups = params["p_groups"]
    c_Wo = params["p_Wo"]  # output-width bound for the store guard (runtime)
    # Element bytes (the name predates fp32 storage).
    c_half_bytes = b.const_i32(_elem_bytes(p.dtype))
    oob_sentinel = b.const_i32((1 << 31) - 1)
    zero_f32 = b.const_f32(0.0)

    tid = b.thread_id_x()
    wave_id = b.div(tid, c_wave)
    t_in_wave = b.mod(tid, c_wave)

    ch = b.mod(t_in_wave, c_groups)
    w_in_wave = b.div(t_in_wave, c_groups)

    bx = b.block_id_x()
    BH = spec.block_h
    RT = spec.row_tile
    if BH:
        # bz = image * h_tiles + row tile; h_tiles follows the runtime Ho.
        bz = b.block_id_z()
        h_tiles = b.div(b.add(params["p_Ho"], b.const_i32(BH - 1)), b.const_i32(BH))
        n = b.div(bz, h_tiles)
        # First padded input row of the tile (a multiple of the stride).
        y_base = b.mul(b.mod(bz, h_tiles), b.const_i32(BH * c_stride_dw))
    else:
        n = b.block_id_z()
        y_base = None

    # AOT: groups is a kernarg, so the W positions per wave (and with them the
    # block's W tile) are derived at run time; the host sizes the grid with
    # the same n_w = wave_size // groups (see direct_launch_geometry).
    n_w = b.div(c_wave, c_groups)
    q_out = b.add(
        b.mul(bx, b.mul(b.const_i32(BLOCK_WAVES), n_w)),
        b.add(b.mul(wave_id, n_w), w_in_wave),
    )

    # Guard: wasted threads when groups * n_w < wave_size
    w_valid = b.cmp_lt(w_in_wave, n_w)
    q_ok = b.land(b.cmp_lt(q_out, c_Wo), w_valid)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    b_desc = TensorDescriptor.naive(
        "B", lengths=[p.total_k, p.KH, p.KW, 1], coord_names=("k", "r", "s", "c")
    )
    d_desc = None if DG else direct_d_descriptor_dynamic(b, params)

    # Preload weights: KH * KW f32 per thread (one channel each), or packed
    # 16-bit tap pairs for dot2; the dgrad mode reads tap (r, s) from the
    # rotated position (KH-1-r, KW-1-s).
    n_pairs = (p.KW + 1) // 2
    weights_f32: List[List[Value]] = []
    weights_pk: List[List[Value]] = []
    if spec.dot2:
        raw_w: List[List[Value]] = []
        for r_const in range(p.KH):
            row_h: List[Value] = []
            for s_const in range(p.KW):
                r_src = p.KH - 1 - r_const if DG else r_const
                s_src = p.KW - 1 - s_const if DG else s_const
                w_off, _ = b_desc.offset(
                    b, k=ch, r=b.const_i32(r_src), s=b.const_i32(s_src), c=c0
                )
                safe_w = b.select(w_valid, b.mul(w_off, c_half_bytes), oob_sentinel)
                row_h.append(_scalar_load(b, p.dtype, b_rsrc, safe_w, c0))
            raw_w.append(row_h)
        weights_pk = _pack_dot2_weights(b, p.dtype, io_type, raw_w, zero_f32)
    else:
        for r_const in range(p.KH):
            row: List[Value] = []
            for s_const in range(p.KW):
                r_src = p.KH - 1 - r_const if DG else r_const
                s_src = p.KW - 1 - s_const if DG else s_const
                w_off, _ = b_desc.offset(
                    b, k=ch, r=b.const_i32(r_src), s=b.const_i32(s_src), c=c0
                )
                safe_w = b.select(w_valid, b.mul(w_off, c_half_bytes), oob_sentinel)
                w_h = _scalar_load(b, p.dtype, b_rsrc, safe_w, c0)
                row.append(b.select(w_valid, b.cast_to_f32(w_h), zero_f32))
            weights_f32.append(row)

    c1 = b.const_i32(1)
    c_KH = b.const_i32(p.KH)
    c_stride_rv = b.const_i32(c_stride_dw)
    if BH:
        # A row tile walks (BH - 1) * stride + KH padded input rows from y_base.
        n_iters_c = (BH - 1) * c_stride_dw + p.KH
        n_iters_v = b.const_i32(n_iters_c)
        n_groups_v = b.const_i32(-(-n_iters_c // p.KH))
    else:
        # n_iters = H + KH - 1 rows; the loop walks them KH at a time.
        n_iters_v = b.add(p_Hi, b.const_i32(p.KH - 1))
        if RT:
            # Row tile by: output rows [by * RT, by * RT + RT) are the
            # streaming rows [y0, y0 + (RT - 1) * stride + KH), clipped to the
            # image. The loop counts tile-local rows from 0, so the static
            # accumulator slots, the prologue and the "row KH - 1 is the first
            # flush" test are those of a whole-image block; the row loads and
            # the stored output row add y0 back.
            y0 = b.mul(b.mul(b.block_id_y(), b.const_i32(RT)), c_stride_rv)
            y_end = b.smin(
                n_iters_v, b.add(y0, b.const_i32((RT - 1) * c_stride_dw + p.KH))
            )
            n_iters_v = b.sub(y_end, y0)
        n_groups_v = b.div(b.add(n_iters_v, b.const_i32(p.KH - 1)), c_KH)

    def abs_row(y: Value) -> Value:
        """Padded input row of the tile-local step ``y``."""
        return b.add(y_base, y) if BH else y

    # Split each input offset into a per-lane column part and a wave-uniform
    # row part. The column part -- and with it the column bounds and the lane
    # guard -- does not change down the image, so it is computed once here:
    # one VGPR per filter column, the OOB sentinel where the tap falls
    # outside [0, W) or the lane is idle. The row part (batch and input row)
    # is the same for every lane and travels in the load's scalar offset, so
    # a load in the loop needs no vector address arithmetic at all.
    col_offs: List[Value] = []
    for s_const in range(p.KW):
        wi = b.add(b.mul(q_out, c_stride_rv), b.const_i32(s_const - p.PAD))
        col_ok = b.land(b.land(b.cmp_ge(wi, c0), b.cmp_lt(wi, params["p_Wi"])), q_ok)
        col_off = b.mul(b.add(b.mul(wi, params["p_A_stride_wi"]), ch), c_half_bytes)
        col_offs.append(b.select(col_ok, col_off, oob_sentinel))

    def load_row(y: Value) -> List[Value]:
        """Raw input values of row ``y``, one per filter column.

        Halo rows and columns, rows past the image and idle lanes load from
        the OOB sentinel, which the buffer descriptor returns as zero; an
        invalid row also drops its scalar offset so the sentinel stays the
        whole offset.
        """
        if RT:
            y = b.add(y0, y)
        hi = b.add(y, b.const_i32(-p.PAD))
        row_ok = b.land(b.cmp_ge(hi, c0), b.cmp_lt(hi, p_Hi))
        row_off = b.mul(
            b.add(b.mul(n, params["p_A_stride_n"]), b.mul(hi, params["p_A_stride_hi"])),
            c_half_bytes,
        )
        row_off = b.select(row_ok, row_off, c0)
        vals: List[Value] = []
        for col_off in col_offs:
            safe_off = b.select(row_ok, col_off, oob_sentinel)
            vals.append(_scalar_load(b, p.dtype, a_rsrc, safe_off, row_off))
        return vals

    # The input rows are software-pipelined PF rows ahead: step y issues the
    # loads of row y + PF before computing row y, and the PF rows in flight
    # at the end of an iteration are carried into the next one. Loaded and
    # used in the same step, every load would wait out the full memory
    # latency before the next one issues. PF keeps ~16 loads in flight
    # without carrying a whole KH x KW window for the large filters.
    PF = min(p.KH, -(-16 // p.KW))
    iter_args = [(f"sp_acc_kh{kh}", zero_f32) for kh in range(p.KH)]
    for k in range(PF):
        for s_const, a_h in enumerate(load_row(abs_row(b.const_i32(k)))):
            iter_args.append((f"sp_a_r{k}_s{s_const}", a_h))
    group_loop = b.scf_for_iter(
        c0,
        n_groups_v,
        c1,
        iter_args,
        iv_name="sp_grp",
        elide_trailing_barrier=False,
    )
    with group_loop as (grp_iv, loop_vals):
        new_accs = list(loop_vals[: p.KH])
        window = [loop_vals[p.KH + k * p.KW : p.KH + (k + 1) * p.KW] for k in range(PF)]

        for j in range(p.KH):
            y_j = b.add(b.mul(grp_iv, c_KH), b.const_i32(j))
            j_valid = b.cmp_lt(y_j, n_iters_v)
            window.append(load_row(abs_row(b.add(y_j, b.const_i32(PF)))))
            if spec.dot2:
                raw_row = window.pop(0)
                k_order = _dot2_pair_order(p.KW)
                for k in k_order:
                    if 2 * k + 1 == p.KW:
                        a_pk = _dot2_tail_pair(b, io_type, raw_row[2 * k])
                    else:
                        a_pk = b.vec_pack([raw_row[2 * k], raw_row[2 * k + 1]], io_type)
                    for r_const in range(p.KH):
                        p_idx = (j - r_const + p.KH) % p.KH  # STATIC
                        new_accs[p_idx] = b.fdot2(
                            weights_pk[r_const][k], a_pk, new_accs[p_idx]
                        )
            else:
                a_row = [b.cast_to_f32(a_h) for a_h in window.pop(0)]

                for s_const in range(p.KW):
                    a_f32 = a_row[s_const]
                    for r_const in range(p.KH):
                        p_idx = (j - r_const + p.KH) % p.KH  # STATIC
                        new_accs[p_idx] = b.fma(
                            weights_f32[r_const][s_const], a_f32, new_accs[p_idx]
                        )

            P_FLUSH_j = (j + 1) % p.KH  # STATIC
            p_flush_rv = b.add(y_j, b.const_i32(-(p.KH - 1)))
            if RT:
                p_flush_rv = b.add(y0, p_flush_rv)

            if j >= p.KH - 1:
                flush_ge = j_valid
            else:
                flush_ge = b.land(b.cmp_lt(c0, grp_iv), j_valid)

            if c_stride_dw == 1:
                should_flush = flush_ge
            else:
                flush_stride = b.cmp_eq(b.mod(p_flush_rv, c_stride_rv), c0)
                should_flush = b.land(flush_ge, flush_stride)

            ho_row_j = b.div(abs_row(p_flush_rv), c_stride_rv)
            store_ok = b.land(q_ok, should_flush)
            if BH:
                # The row tile's stores: a window flushes only once its start
                # p_flush_rv is >= 0 (flush_ge), so a window that began above
                # y_base (a partial sum) is never stored; j_valid keeps
                # p_flush_rv <= (BH - 1) * stride, the local row below BH, and
                # masks the n_groups * KH - n_iters overshoot. The last row
                # tile may still run past Ho.
                store_ok = b.land(store_ok, b.cmp_lt(ho_row_j, params["p_Ho"]))

            acc_val = new_accs[P_FLUSH_j]  # STATIC index
            if DG:
                # dX[n, ho, wo, ch] through the dgrad block's dX strides.
                d_off = b.add(
                    b.add(
                        b.mul(n, params["p_dX_stride_n"]),
                        b.mul(ho_row_j, params["p_dX_stride_hi"]),
                    ),
                    b.add(b.mul(q_out, params["p_dX_stride_wi"]), ch),
                )
            else:
                d_off, _ = d_desc.offset(b, n=n, h=ho_row_j, w=q_out, k=ch)
            safe_d = b.select(store_ok, b.mul(d_off, c_half_bytes), oob_sentinel)
            _scalar_store(b, p.dtype, d_rsrc, safe_d, c0, acc_val)

            new_accs[P_FLUSH_j] = zero_f32  # unconditional static reset
            if spec.dot2:
                # dot2 only: fence each row flush (store + reset) so the next
                # row's fdot2 chain is not scheduled across it.
                b.sched_barrier(0)

        # The accumulators pass through an empty asm into the next iteration,
        # which keeps the SLP vectorizer from pairing the loop-carried FMA
        # chains into v_pk_fma_f32 (see build_direct_depthwise).
        new_accs = [
            b.inline_asm("", "=v,0", [a], result_type=F32, sideeffect=False)
            for a in new_accs
        ]
        b.scf_yield(*new_accs, *[a_h for row in window for a_h in row])

    return b.kernel


# ---------------------------------------------------------------------------
# 4c dgrad entry -- cpg = kpg = 4 on the batched 4x4x4 MFMA kernel
# ---------------------------------------------------------------------------

#: Default 4c dgrad knobs ``(block_q, block_groups)``.
DGRAD_4C_DEFAULT_BLOCK_Q = 4
DGRAD_4C_DEFAULT_BLOCK_GROUPS = 16


def is_valid_dgrad_4c_problem(problem: DirectConvProblem) -> tuple[bool, str]:
    """Return ``(ok, reason)``: can the 4c kernel serve dgrad of ``problem``?

    The 4c dgrad is the stride-1 identity ``dX = conv(dY, W_T)`` with
    ``W_T[c, r', s', k] = W[k, KH-1-r', KW-1-s', c]`` per group and
    ``PAD' = KH-1-PAD``. The 4c kernel streams output rows 1:1 with input
    rows (``Ho == H``), keeps ``KH`` circular accumulator slots and holds
    ``KH*KW`` weight fragments per lane, so only "same"-padded square filters
    with ``KH in (1, 3)`` qualify. All of these are capabilities except
    ``groups % 16``, which every 4c block size needs.
    """
    p = problem
    if p.dtype not in ("fp16", "bf16"):
        return False, f"unsupported dtype {p.dtype!r}; expected 'fp16' or 'bf16'"
    if p.stride != 1:
        return False, f"4c dgrad requires stride=1 (got {p.stride})"
    if p.cpg != 4 or p.kpg != 4:
        return False, f"4c dgrad requires cpg=kpg=4 (got {p.cpg}, {p.kpg})"
    if p.KH != p.KW or p.KH not in (1, 3):
        return False, f"4c dgrad requires a 1x1 or 3x3 filter (got {p.KH}x{p.KW})"
    if 2 * p.PAD != p.KH - 1:
        return False, (
            f"4c dgrad requires same padding PAD=(KH-1)/2 (got PAD={p.PAD}, KH={p.KH})"
        )
    if p.dil_h != 1 or p.dil_w != 1:
        return False, "4c dgrad requires dilation 1"
    if p.groups % 16 != 0:
        return False, f"4c dgrad requires groups % 16 == 0 (got {p.groups})"
    return True, "ok"


def dgrad_4c_transposed_problem(problem: DirectConvProblem) -> DirectConvProblem:
    """The forward problem a single-kernel stride-1 dgrad runs (the 4c dgrad
    and ``conv_direct_dgrad_pp_mfma``): ``(dY, W_T) -> dX`` with ``H = Ho,
    W = Wo, cpg' = kpg, kpg' = cpg, PAD' = dil_h*(KH-1)-PAD`` and
    ``pad_w' = dil_w*(KW-1)-PAD_W``. An implicit ``pad_w`` (-1) stays -1
    when ``dil_w*(KW-1) == dil_h*(KH-1)`` (the column flip then equals the
    row flip). A negative column flip, or a ``pad_w`` below -1, gives a
    ``pad_w'`` below -1 (never the implicit -1), which the validators refuse.
    The flipped padding is the general one, so the transposed
    problem's ``Ho, Wo`` are the dgrad's ``H, W`` for any dilation (it is
    ``KH-1-PAD`` at dilation 1). Stride and dilation are kept, so the forward
    validators refuse a strided or dilated dgrad (no check here)."""
    p = problem
    return DirectConvProblem(
        N=p.N,
        H=p.Ho,
        W=p.Wo,
        groups=p.groups,
        cpg=p.kpg,
        kpg=p.cpg,
        KH=p.KH,
        KW=p.KW,
        PAD=p.dil_h * (p.KH - 1) - p.PAD,
        stride=p.stride,
        dtype=p.dtype,
        dil_h=p.dil_h,
        dil_w=p.dil_w,
        pad_w=_dgrad_transposed_pad_w(p),
    )


def _dgrad_transposed_pad_w(p: DirectConvProblem) -> int:
    """``pad_w`` of :func:`dgrad_4c_transposed_problem`: the column flip
    ``dil_w*(KW-1)-PAD_W``, left implicit (-1) when it equals the row flip.
    A negative flip maps below -1, so it never reads as the implicit -1."""
    if p.pad_w < -1:
        return p.pad_w
    if p.pad_w == -1 and p.dil_w * (p.KW - 1) == p.dil_h * (p.KH - 1):
        return -1
    flip = p.dil_w * (p.KW - 1) - p.PAD_W
    return flip if flip >= 0 else min(flip, -2)


def make_dgrad_4c_spec(
    problem: DirectConvProblem,
    block_q: int = DGRAD_4C_DEFAULT_BLOCK_Q,
    block_groups: int = DGRAD_4C_DEFAULT_BLOCK_GROUPS,
    dgrad_fused_weights: bool = False,
    dgrad_weights_lds: bool = False,
    stage_rows: bool = False,
) -> DirectConv4cSpec:
    """Build the ``DirectConv4cSpec`` for the transposed-fprop pass of dgrad.

    Same formulation as :func:`make_dgrad_fprop_spec`: the 4c kernel runs as
    a *forward* kernel on ``(dY, W_T)``, launched with the forward ABI over
    the transposed problem (:func:`dgrad_4c_transposed_problem`); ``dtype``
    is carried through (fp16 and bf16).

    ``dgrad_fused_weights=True`` drops the weight pre-pass: the 4c kernel
    then takes the original ``W`` as ``B`` and gathers the flipped, transposed
    fragments itself (single kernel, no workspace); ``dgrad_weights_lds``
    stages them through LDS with transpose reads (gfx950). Without it ``B``
    is the pre-pass output of :func:`build_direct_transpose_weights_dgrad`.

    ``stage_rows=True`` selects the row-staged kernel (needs the fused LDS
    weight form); its ``waves_q`` is ``block_q // 4`` (one wave per 4
    columns).
    """
    ok, why = is_valid_dgrad_4c_problem(problem)
    if not ok:
        raise ValueError(f"make_dgrad_4c_spec: {why}")
    return DirectConv4cSpec(
        problem=dgrad_4c_transposed_problem(problem),
        name="direct_conv_4c_dgrad",
        block_q=block_q,
        block_groups=block_groups,
        dgrad_fused_weights=dgrad_fused_weights,
        dgrad_weights_lds=dgrad_weights_lds,
        stage_rows=stage_rows,
        waves_q=max(1, block_q // 4) if stage_rows else 1,
    )


def dgrad_4c_spec_for_problem(
    problem: DirectConvProblem,
    *,
    arch: str = "gfx950",
    block_q: int | None = None,
    block_groups: int | None = None,
    fused_weights: bool = True,
    stage_rows: bool | None = None,
) -> DirectConv4cSpec | None:
    """Kernel-level helper: the 4c dgrad spec for ``problem``, or ``None``.

    Not a production policy (dispatch picks among the AOT-cached binaries).
    Returns ``None`` when the 4c kernel cannot serve the problem or the spec
    is rejected on ``arch``. ``block_q`` / ``block_groups`` default to
    :data:`DGRAD_4C_DEFAULT_BLOCK_Q` / :data:`DGRAD_4C_DEFAULT_BLOCK_GROUPS`.

    ``fused_weights=True`` (default) returns the single-kernel form, staged
    through LDS with transpose reads where the target has them
    (``dgrad_weights_lds``). ``stage_rows=None`` takes the row-staged kernel
    whenever the fused LDS form is used and the staged spec validates on
    ``arch`` (else the direct-load kernel); ``True`` / ``False`` force it on or
    off (``True`` returns ``None`` where the staged spec is invalid).
    """
    from dataclasses import replace

    ok, _ = is_valid_dgrad_4c_problem(problem)
    if not ok:
        return None
    bq = DGRAD_4C_DEFAULT_BLOCK_Q if block_q is None else block_q
    bg = DGRAD_4C_DEFAULT_BLOCK_GROUPS if block_groups is None else block_groups
    use_lds = False
    if fused_weights:
        from rocke.core.arch import ArchTarget

        try:
            use_lds = bool(ArchTarget.from_gfx(arch).memory.has_ds_read_tr)
        except KeyError:
            return None
    try:
        spec = make_dgrad_4c_spec(
            problem,
            block_q=bq,
            block_groups=bg,
            dgrad_fused_weights=fused_weights,
            dgrad_weights_lds=use_lds,
        )
        spec.validate()
    except ValueError:
        return None
    if not is_valid_spec_4c(spec, arch=arch)[0]:
        return None
    if stage_rows is False or (stage_rows is None and not use_lds):
        return spec
    staged = replace(spec, stage_rows=True, waves_q=max(1, bq // 4))
    if _stage_rows_reject_reason(staged) or not is_valid_spec_4c(staged, arch=arch)[0]:
        return None if stage_rows else spec
    return staged


def build_direct_4c_dgrad(
    spec: DirectConv4cSpec, *, arch: str = "gfx950"
) -> tuple[KernelDef | None, KernelDef]:
    """Build ``(transpose_kernel, main_kernel)`` for 4c dgrad.

    ``spec`` is the transposed spec from :func:`make_dgrad_4c_spec`. The main
    kernel is :func:`build_direct_conv_4c` on ``(dY, W_T) -> dX`` and takes
    the forward ABI over ``spec.problem``. With ``spec.dgrad_fused_weights``
    the transpose kernel is ``None`` and the main kernel reads ``W`` directly;
    otherwise :func:`build_direct_transpose_weights_dgrad` writes ``W_T``
    first (see :func:`direct_4c_dgrad_launch`).
    """
    main_kernel = build_direct_conv_4c(spec, arch=arch)
    if spec.dgrad_fused_weights:
        return None, main_kernel
    transpose_kernel = build_direct_transpose_weights_dgrad(
        DirectTransposeWeightsDgradSpec(problem=_dgrad_4c_original_problem(spec)),
        arch=arch,
    )
    return transpose_kernel, main_kernel


def _dgrad_4c_original_problem(spec: DirectConv4cSpec) -> DirectConvProblem:
    """The dgrad problem a 4c dgrad spec's transposed problem came from."""
    tp = spec.problem
    return DirectConvProblem(
        N=tp.N,
        H=tp.Ho,
        W=tp.Wo,
        groups=tp.groups,
        cpg=tp.kpg,
        kpg=tp.cpg,
        KH=tp.KH,
        KW=tp.KW,
        PAD=tp.KH - 1 - tp.PAD,
        stride=1,
        dtype=tp.dtype,
    )


def direct_4c_dgrad_launch(spec: DirectConv4cSpec) -> dict:
    """Launch geometry of the 4c dgrad pipeline for ``spec`` (transposed).

    ``grid`` / ``block`` launch the 4c kernel; ``transpose_grid`` /
    ``transpose_block`` the weight pre-pass and ``workspace_bytes`` its
    ``W_T`` output (the 4c kernel's ``B``). For a ``dgrad_fused_weights``
    spec the pipeline is the 4c kernel alone: the transpose entries are
    ``None`` and ``workspace_bytes`` is 0.
    """
    grid, block = direct_launch_geometry(spec)
    out = {
        "grid": grid,
        "block": block,
        "transpose_grid": None,
        "transpose_block": None,
        "workspace_bytes": 0,
    }
    if not spec.dgrad_fused_weights:
        orig = _dgrad_4c_original_problem(spec)
        t_grid, t_block = direct_launch_geometry(
            DirectTransposeWeightsDgradSpec(problem=orig)
        )
        out.update(
            transpose_grid=t_grid,
            transpose_block=t_block,
            workspace_bytes=direct_dgrad_workspace_bytes(orig),
        )
    return out


# ---------------------------------------------------------------------------
# Single-kernel generic direct-MFMA dgrad (fused weight transform)
# ---------------------------------------------------------------------------

#: Output-row tile heights the fused generic dgrad is built at. The row loop
#: is unrolled over a tile, so the height is a knob; a pick that would stream
#: the whole image maps to the smallest of these at least as tall as it.
DGRAD_FUSED_BLOCK_H = (4, 8, 16, 32)
#: Wave count below which :func:`direct_dgrad_spec_for_problem` tiles H with
#: 16-row tiles instead of taking one tile for the whole image.
_DGRAD_MIN_WAVES = 2048


def dgrad_fused_block_h(rows: int) -> int:
    """The smallest :data:`DGRAD_FUSED_BLOCK_H` tile covering ``rows`` output
    rows (the tallest one when none does)."""
    for bh in DGRAD_FUSED_BLOCK_H:
        if bh >= rows:
            return bh
    return DGRAD_FUSED_BLOCK_H[-1]


def is_valid_dgrad_fused_problem(problem: DirectConvProblem) -> tuple[bool, str]:
    """Return ``(ok, reason)``: can the fused generic dgrad serve ``problem``?

    The kernel is the forward row stream over the transposed problem
    (``cpg' = kpg``, ``kpg' = cpg``, ``PAD' = KH-1-PAD``), so it needs stride
    1, a "same"-padded square filter and both channel counts in whole
    4-channel slices. All of these are capabilities.
    """
    p = problem
    if p.dtype not in ("fp16", "bf16"):
        return False, f"unsupported dtype {p.dtype!r}; expected 'fp16' or 'bf16'"
    if p.stride != 1:
        return False, f"fused dgrad requires stride=1 (got {p.stride})"
    if p.dil_h != 1 or p.dil_w != 1:
        return False, "fused dgrad requires dilation 1"
    if p.kpg % 4 != 0 or p.kpg < 4 or p.cpg % 4 != 0 or p.cpg < 4:
        return False, (
            f"fused dgrad requires cpg and kpg positive multiples of 4 "
            f"(got {p.cpg}, {p.kpg})"
        )
    if 2 * p.PAD != p.KH - 1 or 2 * p.PAD != p.KW - 1:
        return False, (
            f"fused dgrad requires same padding 2*PAD == KH-1 == KW-1 "
            f"(got KH={p.KH}, KW={p.KW}, PAD={p.PAD})"
        )
    return True, "ok"


def direct_dgrad_spec_for_problem(
    problem: DirectConvProblem,
    *,
    arch: str = "gfx950",
) -> DirectConv4cSpec | DirectConvSpec | None:
    """Kernel-level helper: a single-kernel direct-MFMA dgrad spec, or ``None``.

    Not a production policy (dispatch picks among the AOT-cached binaries);
    a standalone default for tests, sweeps and direct callers. The kernel
    reads the original weight ``W[K, KH, KW, cpg]`` and applies the flip and
    the per-group k<->c transpose in its prologue (``dgrad_fused_weights``),
    so there is no pre-pass kernel and no workspace: launch it with
    ``A = dY``, ``B = W``, ``D = dX`` and the forward direct ABI over
    ``spec.problem`` (the transposed problem).

    * ``cpg == kpg == 4`` (see :func:`is_valid_dgrad_4c_problem`): the batched
      4x4x4 kernel, :func:`dgrad_4c_spec_for_problem`.
    * otherwise (:func:`is_valid_dgrad_fused_problem`): :class:`DirectConvSpec`
      via :func:`make_dgrad_fprop_spec` with ``block_q=16``,
      ``block_groups=2`` while a group's weights are <= 8 KiB (else 1),
      16-row H tiles when one tile per image leaves fewer than
      ``_DGRAD_MIN_WAVES`` waves, else the tile of
      :func:`dgrad_fused_block_h` for the whole image, ``row_guard`` when
      a tile reaches past the image, ``fold_k32`` when ``kpg % 32 == 0``,
      LDS-staged transpose reads where the target has them and the staged
      slice fits, and ``waves_per_eu=4`` for the small (16-channel) preload
      footprint.

    Returns ``None`` when no single-kernel variant is valid (an ineligible
    shape, or preloaded weights over :data:`PRELOAD_WEIGHT_VGPR_BUDGET`).
    Launch geometry: :func:`direct_dgrad_launch`; kernel:
    :func:`build_direct_dgrad`.
    """
    from dataclasses import replace as _replace

    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError:
        return None
    p = problem
    if p.stride != 1 or p.dtype not in ("fp16", "bf16"):
        return None
    spec4c = dgrad_4c_spec_for_problem(p, arch=arch)
    if spec4c is not None:
        return spec4c
    if not is_valid_dgrad_fused_problem(p)[0]:
        return None
    # Two groups per workgroup while the staged raw-weight slice stays small
    # (16-channel groups); one otherwise, which halves the per-workgroup LDS
    # footprint of the transpose staging.
    group_bytes = p.cpg * p.KH * p.KW * p.kpg * 2
    bg = 2 if (p.groups % 2 == 0 and group_bytes <= 8 * 1024) else 1
    # One tile per image re-reads nothing, but needs enough waves to fill the
    # device; otherwise split H into 16-row tiles (each re-reads KH-1 rows).
    n_waves = -(-p.Wo // 16) * p.groups * p.N
    if n_waves < _DGRAD_MIN_WAVES and p.Ho > 16:
        block_h = 16
    else:
        block_h = dgrad_fused_block_h(p.Ho)
    row_guard = p.Ho % block_h != 0
    k32_opts = (True, False) if p.kpg % 32 == 0 else (False,)
    lds_opts = (True, False) if target.memory.has_ds_read_tr else (False,)
    for k32 in k32_opts:
        for use_lds in lds_opts:
            spec = make_dgrad_fprop_spec(
                p,
                block_q=16,
                block_groups=bg,
                block_h=block_h,
                fold_k32=k32,
                dgrad_fused_weights=True,
                dgrad_weights_lds=use_lds,
                row_guard=row_guard,
            )
            if not k32 and preload_weight_vgprs(spec) <= 36:
                spec = _replace(spec, waves_per_eu=4)
            try:
                spec.validate()
            except ValueError:
                continue
            if is_valid_spec(spec, arch=arch)[0]:
                return spec
    return None


def direct_dgrad_launch(spec: DirectConv4cSpec | DirectConvSpec) -> dict:
    """Launch geometry for a :func:`direct_dgrad_spec_for_problem` spec.

    Returns ``grid`` / ``block`` over ``spec.problem`` (the transposed
    problem) and ``workspace_bytes`` (0: single kernel, ``B`` is the original
    ``W``). ``spec`` must have ``dgrad_fused_weights``.
    """
    if not spec.dgrad_fused_weights:
        raise ValueError("direct_dgrad_launch expects a dgrad_fused_weights spec")
    grid, block = direct_launch_geometry(spec)
    return {"grid": grid, "block": block, "workspace_bytes": 0}


def build_direct_dgrad(
    spec: DirectConv4cSpec | DirectConvSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build the single dgrad kernel for a :func:`direct_dgrad_spec_for_problem`
    spec: a forward kernel over the transposed problem that takes the forward
    direct ABI (``A = dY``, ``B = W``, ``D = dX``)."""
    if not spec.dgrad_fused_weights:
        raise ValueError("build_direct_dgrad expects a dgrad_fused_weights spec")
    if isinstance(spec, DirectConv4cSpec):
        return build_direct_conv_4c(spec, arch=arch)
    return build_direct_conv(spec, arch=arch)


# ---------------------------------------------------------------------------
# Launch geometry
# ---------------------------------------------------------------------------

# Blocks a persistent DirectConvSpec kernel is launched with: the platform grid
# helper's XCD count (NUM_XCDS_GFX950) x 32 workgroups, the same constants the kernel decodes its cells against. C twins:
# ROCKE_DIRECT_PERSISTENT_{NUM_XCD,BLOCKS_PER_XCD,BLOCKS}.
DIRECT_PERSISTENT_NUM_XCD = NUM_XCDS_GFX950
DIRECT_PERSISTENT_BLOCKS_PER_XCD = 32
DIRECT_PERSISTENT_BLOCKS = DIRECT_PERSISTENT_NUM_XCD * DIRECT_PERSISTENT_BLOCKS_PER_XCD


def direct_launch_geometry(spec) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """``(grid, block)`` for launching ``spec``'s kernel on ``spec.problem``.

    The grid is the host-side half of each kernel's block-id decode, so it
    lives next to the builders rather than at every launch site: those copies
    drifted when ``DirectConvSpec`` gained H-tiling (``bz`` became
    ``n * n_h_tiles + h_tile``) and the call sites kept launching ``N`` blocks
    along z, silently computing only the first images' first rows.

    Every kernel here takes the problem's extents as kernargs, so the same
    compiled binary is launched with whatever grid the *runtime* problem needs.
    """
    p = spec.problem
    if isinstance(spec, DirectConvSpec):
        if spec.persistent_grid:
            grid = (DIRECT_PERSISTENT_BLOCKS, 1, 1)
        else:
            # The kernel derives the tile count from p_Hi (see build_direct_conv);
            # an xcd_tiles kernel remaps the same grid in place.
            grid = direct_conv_grid(spec)
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectConv4cSpec):
        # bx = output-column tile, by = group block, bz = image; every row is
        # streamed in-kernel up to p_Hi.
        grid = (ceil_div(p.Wo, spec.block_q), p.groups // spec.block_groups, p.N)
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectDepthwiseSpatialSpec):
        # Every channel of the image lives in one wavefront; bz = image * row
        # tiles + row tile with block_h, by = the row tile with row_tile, and
        # one tile without either. The dgrad mode tiles dX.
        out_h, out_w = (p.H, p.W) if spec.dgrad else (p.Ho, p.Wo)
        h_tiles = ceil_div(out_h, spec.block_h) if spec.block_h else 1
        n_h = ceil_div(out_h, spec.row_tile) if spec.row_tile else 1
        grid = (ceil_div(out_w, spec.block_w), n_h, p.N * h_tiles)
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectDepthwiseSpec):
        n_h = ceil_div(p.Ho, spec.block_h) if spec.block_h else 1
        grid = (
            ceil_div(p.Wo, spec.block_w),
            ceil_div(p.groups, spec.block_ch),
            p.N * n_h,
        )
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectDepthwiseTiledSpec):
        out_h, out_w = spec.out_hw
        grid = (
            ceil_div(out_w, spec.block_w),
            ceil_div(p.groups, spec.block_ch),
            p.N * ceil_div(out_h, spec.block_h),
        )
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectDepthwiseColSpec):
        # bz = n * n_h_tiles + h_tile; the kernel derives n_h_tiles from p_Ho.
        grid = (
            ceil_div(p.Wo, spec.block_w),
            ceil_div(p.groups, spec.block_ch),
            p.N * ceil_div(p.Ho, spec.block_h),
        )
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectDepthwiseDgradWindowedSpec):
        # bz = image_tile * h_tiles + h_tile; the kernel derives h_tiles from
        # p_Hi with the same ceiling.
        return spec.grid(), (spec.threads_per_block, 1, 1)
    if isinstance(spec, (DirectDepthwiseDgradStreamSpec, DirectDepthwiseDgradSpec)):
        # dgrad tiles the gradient's *input* width.
        grid = (ceil_div(p.W, spec.block_w), ceil_div(p.groups, spec.block_ch), p.N)
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectConvDgradSpec):
        block_ch = spec.block_groups * spec.wave_size
        grid = (ceil_div(p.W, spec.block_q), ceil_div(p.total_c, block_ch), p.N)
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectConvWgradSpec):
        # bx = (group * n_k_tiles + k_tile) * n_c_tiles + c_tile
        # by = input-row block, bz = n * n_q_blocks + q_block. The kernel
        # derives n_q_blocks from p_Wo with the same ceilings as the spec.
        n_k_tiles = ceil_div(p.kpg, spec.block_k)
        if spec.small_c:
            n_k_tiles = ceil_div(spec.sc_kpg, spec.block_k)
            # bx = k_tile * n_n_tiles + n_tile, by = pixel block.
            n_n_tiles = ceil_div(spec.small_c_n, spec.block_c)
            return (n_k_tiles * n_n_tiles, spec.row_blocks, 1), (
                spec.threads_per_block,
                1,
                1,
            )
        n_c_tiles = ceil_div(p.cpg, spec.block_c)
        grid = (
            p.groups * n_k_tiles * n_c_tiles,
            spec.n_ho_blocks(),
            p.N * spec.n_q_blocks(),
        )
        return grid, (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectDepthwiseWgradSpec):
        return spec.grid(), (spec.threads_per_block, 1, 1)
    if isinstance(spec, DirectTransposeWeightsDgradSpec) and spec.tiled:
        if p.cpg % 8 or p.kpg % 8:
            # 16-byte granules: a count off a multiple of 8 would store across
            # the next row and race with the neighbouring thread's writes.
            raise ValueError(
                "tiled dgrad filter transpose needs cpg and kpg to be multiples "
                f"of 8 (got cpg={p.cpg}, kpg={p.kpg})"
            )
        return (p.groups * p.KH * p.KW, ceil_div(p.kpg, 64), ceil_div(p.cpg, 64)), (
            256,
            1,
            1,
        )
    if isinstance(spec, DirectTransposeWeightsDgradSpec):
        # One (group, r, s) per x, a 64-wide kpg tile per y, one cpg per z.
        return (p.groups * p.KH * p.KW, ceil_div(p.kpg, 64), p.cpg), (64, 1, 1)
    if isinstance(spec, DirectReorganizeWeightsSpec):
        k_atom = 32 if spec.fold_k32 else 16
        n_blocks = (
            p.groups * p.KH * p.KW * ceil_div(p.kpg, k_atom) * ceil_div(p.cpg, 16)
        )
        return (n_blocks, 1, 1), (64, 1, 1)
    if hasattr(spec, "launch_geometry"):
        return spec.launch_geometry()
    raise TypeError(f"no launch geometry for {type(spec).__name__}")
