# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Implicit-GEMM backward-weight convolution (wgrad) kernel instance.

Computes the weight gradient of a 2-D (or 3-D) convolution:

    dW[k, y, x, c] = sum_{n, ho, wo} dY[n, ho, wo, k] * X[n, hi, wi, c]
    where  hi = ho*sH - pH + y*dH,  wi = wo*sW - pW + x*dW

This is an implicit-GEMM of shape:

    M     = K             (output-channel / weight row dimension)
    N_wg  = Y*X*C         (weight column dimension — filter spatial × input channel)
    K_wg  = N*Ho*Wo       (reduction dimension — over output spatial positions)

So:
    A operand: dY (output gradient), layout NHWK  →  GEMM A: (K_wg, M)ᵀ = (N*Ho*Wo, K)
    B operand: X  (input activations), layout NHWC →  GEMM B: (K_wg, N_wg) = (N*Ho*Wo, Y*X*C)
    D operand: dW (weight gradient),   layout KYXC →  GEMM D: (M, N_wg)   = (K, Y*X*C)

The B descriptor reuses :func:`make_a_descriptor` from
:mod:`._conv_implicit_gemm_common`: the convolution address map for the input
tensor X is exactly the same as in the forward pass, with ``k_wg`` playing the
role of the K tile column (it unpacks via the same ``unmerge('k' → y,x,c)``
chain).  The A descriptor (dY) is a simple NHWK naive tensor unmerged over the
``k_wg`` reduction axis.

Authoring style (what the kernel writer types)::

    spec = WgradConvSpec(
        problem=ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3,
                            sH=1, sW=1, pH=1, pW=1, dH=1, dW=1),
        tile_m=64, tile_n=64, tile_k=64,
        warp_m=2, warp_n=2,
        warp_tile_m=32, warp_tile_n=32, warp_tile_k=16,
    )
    kernel = build_implicit_gemm_conv_wgrad(spec)

GEMM dimension mapping
----------------------
Forward::

    GEMM-M   = N*Ho*Wo      (output spatial positions)
    GEMM-N   = K            (output channels)
    GEMM-K   = Y*X*C        (filter × input channel)

Wgrad::

    GEMM-M   = K            (output channels, weight rows)
    GEMM-N   = Y*X*C        (filter spatial × input channel, weight cols)
    GEMM-K   = N*Ho*Wo      (output spatial positions, reduction)

Pipeline and epilogue options match the forward builder; see
:class:`WgradConvSpec` for the field descriptions.

Split-K
-------
Wgrad is reduction-heavy: K_wg = N*Ho*Wo can be orders of magnitude larger
than the M*N tile area (e.g. K_wg = 25,088 vs M*N = 64*576 for the bake-off
shape).  When the M×N grid is too small to saturate the device, split-K
partitions K_wg into ``split_k`` equal slices along the Z grid dimension and
atomic-adds each CTA's partial f32 accumulator directly into ``dW`` via
``global_atomic_add``.

Supported output dtypes for split-K:
  - ``fp32``: scalar ``global_atomic_add`` (f32 atomicrmw fadd, gfx940+).
  - ``bf16``: packed ``global_atomic_add_pk_bf16`` (<2 x bfloat>, gfx940+).
  - ``fp16``: packed ``global_atomic_add_pk_f16`` (<2 x half>, gfx940+).

The ``dW`` pointer type and the kernel ABI are identical between
split_k=1 and split_k>1 — no extra parameters.

Caller contract (``split_k > 1``):
  1. **Zero-initialise the ``dW`` buffer before every launch.**  The kernel only
     issues atomic-adds, never a direct store, so any non-zero initial content
     accumulates into the result.  Forgetting this step produces silently wrong
     gradients with no runtime error.
  2. Launch with grid ``(ceil(wg_N/tile_n), ceil(wg_M/tile_m), split_k)``.

When ``split_k == 1`` the kernel writes ``dW`` normally (no atomics).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace as dc_replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from rocke.core.ir import (
    BF16,
    F16,
    F32,
    I32,
    IRBuilder,
    KernelDef,
    PtrType,
    Type,
    Value,
)
from rocke.helpers.atoms import MfmaAtom, mfma_atom
from rocke.helpers.epilogues import CShuffleEpilogue, DirectEpilogue
from rocke.helpers.geometry import WarpGrid
from rocke.helpers.io import concat_tree
from rocke.helpers.layouts import LdsLayout
from rocke.helpers.loads import AsyncTileLoader, CoalescedTileLoader
from rocke.helpers.mfma_gemm_inner import decode_mfma_lanes
from rocke.helpers.pipeline import SoftwarePipeline
from rocke.helpers.schedule import SchedulePolicy
from rocke.helpers.spec import kernel_name_join
from rocke.helpers.tensor_view import make_buffer_resource
from rocke.helpers.transforms import (
    TensorDescriptor,
    DynamicTensorDescriptor,
    pad,
    unmerge_magic,
)
from kernels.common.conv_abi import conv_arg_names
from kernels.common._conv_layouts import ConvKOuterFragmentReader
from kernels.common._conv_implicit_gemm_common import (
    ConvAccumulatorEpilogue,
    ConvDataSpec,
    ConvProblem,
    _apply_accumulator_epilogue,
    _emit_frag_smem_load,
    _emit_mfma,
    _ir_dtype,
    _smem_dtype_for,
    _TF32_LDS_LOAD_MAX,
    _load_mma_operand,
    _mfma_issues_per_mma,
    _to_mma_operand,
    _emit_tf32_presplit_mma,
    _tf32_presplit_store,
    _tf32_conv_spec_reason,
    emit_param_block,
    make_a_descriptor,
    make_a_descriptor_dynamic,
    make_b_descriptor_dynamic,
    spatial_unmerge_dynamic,
    vector_width_reason,
    magic_divmod,
)


# ---------------------------------------------------------------------
# Wgrad-specific GEMM dimension helpers
# ---------------------------------------------------------------------


def _wg_M(p: ConvProblem) -> int:
    """Wgrad GEMM-M: output channels (per group)."""
    return p.kpg


def _wg_N(p: ConvProblem) -> int:
    """Wgrad GEMM-N: filter spatial × input channels (per group)."""
    z = p.Z if p.is_3d else 1
    return z * p.Y * p.X * p.cpg


def _wg_K(p: ConvProblem) -> int:
    """Wgrad GEMM-K (reduction): output spatial positions."""
    base = p.N * p.Ho * p.Wo
    return base * p.Do if p.is_3d else base


# Longest reduction one CTA may accumulate into a dW element, by (arch, MMA
# compute dtype). An implicit-GEMM wgrad CTA sums its whole K slice -- all of
# wg_K = N*[Do*]Ho*Wo unsplit, wg_K / split_k per slice -- into one fp32
# accumulator per output element, and the rounding error of that chain grows
# about linearly with its length. Measured on gfx950 TF32 (bf16x3) K-outer
# wgrad with U(-1, 1) data (three 3-D problems with wg_K = 8192000, four seeds
# each, every split-K degree 1..32), the worst peak-normalised error
# max|dW - ref| / max|ref| per slice length was 3.0e-4 at 8.2M, 1.7e-4 at
# 4.1M, 8.6e-5 at 2M and 5.4e-5 at 1M: about 1e-5 + 4.3e-11 per element, so
# a slice of 2.5M or more can fail the 1e-4 TF32 verify bound. The limit
# keeps the worst measured error near half the bound. fp32 math (16x16x4 fp32
# MFMA) measured 7.2e-5 unsplit at 8.2M against its 1e-3 bound, and native
# TF32 (gfx942) verifies against 2**-8, so neither has a limit.
WGRAD_MAX_SLICE_K: Dict[Tuple[str, str], int] = {("gfx950", "tf32"): 1 << 20}


def wgrad_accuracy_min_split_k(wg_K: int, arch: str, compute_dtype: str) -> int:
    """Smallest split-K degree that keeps an implicit-GEMM wgrad accurate.

    ``ceil(wg_K / limit)`` for an (arch, compute dtype) with a
    :data:`WGRAD_MAX_SLICE_K` entry, else 1. A slice is ``wg_K / split_k``
    rounded up to whole K tiles, so it may pass the limit by under one tile.
    """
    limit = WGRAD_MAX_SLICE_K.get((arch, compute_dtype))
    if limit is None or wg_K <= limit:
        return 1
    return -(-wg_K // limit)


def wgrad_atomic_store_vec(
    p: ConvProblem, dtype_d: str, vector_size_c: Optional[int] = None
) -> int:
    """The dW store-vector width the packed-atomic cshuffle epilogue will use.

    Mirrors the width computation in
    :func:`_emit_wgrad_split_k_cshuffle_epilogue` so callers can see the number
    the emitter will pick without building the kernel.
    """
    if vector_size_c is not None:
        return vector_size_c
    grouped = p.groups > 1
    _vc_C = p.cpg if grouped else p.C
    _vc_K = p.kpg if grouped else p.K
    # split_k=1 semantics: the cshuffle atomic path is not contraindicated by a
    # wide store_vec, so it asks for the widest that divides the channel dim.
    _, __, vec_c = WgradConvSpec.default_vector_sizes(_vc_C, _vc_K, dtype_d, split_k=1)
    return vec_c


def wgrad_atomic_epilogue_available(
    p: ConvProblem,
    dtype_d: str,
    vector_size_c: Optional[int] = None,
    wave_size: int = 64,
    epilogue: str = "default",
) -> Tuple[bool, str]:
    """Can split-K reach this problem through the *packed atomic* epilogue?

    The single source of truth for that question, shared by
    :meth:`WgradConvSpec.validate`, :func:`is_valid_wgrad_spec` and the
    dispatcher's split-K resolution. Three copies of this rule is how the
    dispatcher came to hand the builder a spec the builder then rejected.

    A 16-bit dW is written with ``global_atomic_pk_add_bf16``/``_f16``, which
    stores a ``<2 x dtype>`` pair at a flat ``m * wg_N + n`` element index with
    ``n`` rounded down to even. That needs both:

    * an even dW row length ``wg_N = Z*Y*X*(C/groups)`` -- otherwise the pair is
      not dword-aligned; and
    * an even store-vector width -- the epilogue emits ``sv/2`` pairs per
      thread, so ``sv == 1`` (which is what a depthwise ``cpg == 1`` yields)
      produces no pair at all. Not for the WMMA default epilogue
      (``wave_size == 32``): it issues one pair per accumulator element, value
      in its half and zero in the partner, and never reads the store width.
      The WMMA ``cshuffle`` epilogue pairs from LDS like MFMA's and needs it.

    gfx9 has no scalar 16-bit atomic add to fall back on, so when this returns
    False the only ways to keep ``split_k > 1`` are the two-stage f32-workspace
    path or an fp32 dW. An fp32 dW uses a scalar ``atomicrmw fadd f32`` and is
    unconditionally fine.
    """
    if dtype_d not in ("bf16", "fp16"):
        return True, "ok"
    wgN = _wg_N(p)
    wmma_default = wave_size == 32 and epilogue != "cshuffle"
    sv = 2 if wmma_default else wgrad_atomic_store_vec(p, dtype_d, vector_size_c)
    if wgN % 2 != 0 or sv % 2 != 0:
        return False, (
            f"split_k atomic with dtype_d={dtype_d!r} requires an even dW row "
            f"length wg_N=Z*Y*X*(C/groups) and an even store-vector width (packed "
            f"<2 x dtype> atomic pairs are dword-aligned only on an even row, and "
            f"sv=1 leaves no partner); got wg_N={wgN}, store_vec={sv} "
            f"(Z={p.Z if p.is_3d else 1}, Y={p.Y}, X={p.X}, cpg={p.cpg}). Use "
            f"two_stage=True to reach split-K via the f32 scratch path, whose "
            f"scalar atomicrmw fadd f32 has no such alignment constraint."
        )
    return True, "ok"


# ---------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------


def make_dy_descriptor(p: ConvProblem, dtype: str = "fp16") -> TensorDescriptor:
    """Build the (k_wg, m_wg) -> N[D]HWK offset descriptor for dY (output gradient).

    dY is stored in NHWK layout.  In the wgrad GEMM:
      - the M dimension indexes output channels  ``k_out ∈ [0, K)``
      - the K_wg reduction dimension indexes output positions  ``m_fwd ∈ [0, N*Ho*Wo)``

    The descriptor unpacks ``k_wg = m_fwd`` back into ``(n, ho, wo)`` (or
    ``(n, do, ho, wo)`` for 3-D) via :func:`~._conv_implicit_gemm_common.unmerge_magic`
    so each thread can compute its NHWK byte offset directly.

    2-D::

        naive(NHWK):         (n, ho, wo, k_out)
        unmerge('k_wg' → n, ho, wo)   →  user-facing: (k_wg, k_out=m_wg)

    3-D::

        naive(NDHWK):        (n, do, ho, wo, k_out)
        unmerge('k_wg' → n, do, ho, wo)  →  user-facing: (k_wg, k_out=m_wg)
    """
    if p.is_3d:
        return TensorDescriptor.naive(
            "dY_ndhwk",
            lengths=[p.N, p.Do, p.Ho, p.Wo, p.K],
            dtype=_ir_dtype(dtype),
            coord_names=["n", "do", "ho", "wo", "k_out"],
        ).transform(
            unmerge_magic(
                "k_wg", into=["n", "do", "ho", "wo"], dims=[p.N, p.Do, p.Ho, p.Wo]
            )
        )
    return TensorDescriptor.naive(
        "dY_nhwk",
        lengths=[p.N, p.Ho, p.Wo, p.K],
        dtype=_ir_dtype(dtype),
        coord_names=["n", "ho", "wo", "k_out"],
    ).transform(unmerge_magic("k_wg", into=["n", "ho", "wo"], dims=[p.N, p.Ho, p.Wo]))


def make_x_wgrad_descriptor(p: ConvProblem, dtype: str = "fp16") -> TensorDescriptor:
    """Build the (k_wg, n_wg) -> N[D]HWC offset descriptor for X (input activations).

    In the wgrad GEMM, X is the B operand:
      - the K_wg reduction dimension indexes output positions ``k_wg = m_fwd``
      - the N_wg dimension indexes filter+channel positions ``n_wg ∈ [0, Y*X*C)``

    The descriptor is the same coordinate-transform DAG as the forward A
    descriptor (see :func:`~._conv_implicit_gemm_common.make_a_descriptor`),
    with the ``k_wg`` role replacing ``m`` and ``n_wg`` replacing ``k``.
    Reusing ``make_a_descriptor`` with ``decompose_m=True`` gives exactly this:
    it maps ``(m=k_wg, k=n_wg)`` → NHWC offset with the convolution embed +
    boundary-check pad chain.
    """
    return make_a_descriptor(p, decompose_m=True, dtype=dtype)


def make_dw_descriptor(p: ConvProblem, dtype: str = "fp16") -> TensorDescriptor:
    """Build the (m_wg, n_wg) -> K[Z]YXC offset descriptor for dW (weight gradient).

    dW is stored in KYXC (2-D) or KZYXC (3-D) layout:
      - m_wg indexes output channels ``k_out ∈ [0, K)``
      - n_wg indexes filter+channel positions ``∈ [0, Y*X*C)``

    This mirrors :func:`~.conv_implicit_gemm.make_b_descriptor` from the
    forward pass — the weight tensor has the same layout for both reading
    (forward B) and writing (wgrad D).

    2-D::

        naive(KYXC):          (k_out, y, x, c)
        unmerge('n_wg' → y, x, c)   →  user-facing: (k_out=m_wg, n_wg)
        pad('y'), pad('x')           →  partial-tile boundary guard

    3-D::

        naive(KZYXC):         (k_out, z, y, x, c)
        unmerge('n_wg' → z, y, x, c)
        pad('z'), pad('y'), pad('x')
    """
    # Grouped (groups>1): the weight-gradient tensor is PACKED per group —
    # dW is [K, [Z,] Y, X, cpg] (PyTorch grouped weight [K, C/groups, kH, kW]),
    # NOT dense over the full C.  The output channel ``k_out`` (∈ [0, K)) already
    # encodes the group (g = k_out // kpg); the caller passes the group-absolute
    # ``k_out = group*kpg + k_out_in_group``.  The n_wg reduction spans only
    # ``Y*X*cpg``, so the C dim is simply ``cpg`` and there is no group→c embed
    # (the group's channel slab is the whole packed C dim of this tensor).
    cdim = p.cpg if p.groups > 1 else p.C
    if p.is_3d:
        return TensorDescriptor.naive(
            "dW_kzyxc",
            lengths=[p.K, p.Z, p.Y, p.X, cdim],
            dtype=_ir_dtype(dtype),
            coord_names=["k_out", "z", "y", "x", "c"],
        ).transform(
            unmerge_magic(
                "n_wg", into=["z", "y", "x", "c"], dims=[p.Z, p.Y, p.X, cdim]
            ),
            pad("z", lo=0, hi=p.Z),
            pad("y", lo=0, hi=p.Y),
            pad("x", lo=0, hi=p.X),
        )
    return TensorDescriptor.naive(
        "dW_kyxc",
        lengths=[p.K, p.Y, p.X, cdim],
        dtype=_ir_dtype(dtype),
        coord_names=["k_out", "y", "x", "c"],
    ).transform(
        unmerge_magic("n_wg", into=["y", "x", "c"], dims=[p.Y, p.X, cdim]),
        pad("y", lo=0, hi=p.Y),
        pad("x", lo=0, hi=p.X),
    )


# -----------------------------------------------------------------------
# Dynamic (AOT) descriptor builders for wgrad
# -----------------------------------------------------------------------


def make_dy_descriptor_dynamic(
    b: IRBuilder, params: Dict[str, Value], *, is_3d: bool = False
):
    """AOT counterpart of :func:`make_dy_descriptor`: ``(k_wg, k_out) -> N[D]HWK``.

    ``k_wg`` is the wgrad reduction index over output positions, so it
    decomposes exactly like the forward ``m``. The group (when grouped) rides
    in the stride-1 ``k_out`` coord that the caller supplies, so the descriptor
    itself is group-agnostic.
    """
    if is_3d:
        coord_names = ["n", "do", "ho", "wo", "k_out"]
        strides = [
            params["p_dY_stride_n"],
            params["p_dY_stride_do"],
            params["p_dY_stride_ho"],
            params["p_dY_stride_wo"],
            b.const_i32(1),
        ]
        name = "dY_ndhwk"
    else:
        coord_names = ["n", "ho", "wo", "k_out"]
        strides = [
            params["p_dY_stride_n"],
            params["p_dY_stride_ho"],
            params["p_dY_stride_wo"],
            b.const_i32(1),
        ]
        name = "dY_nhwk"
    return DynamicTensorDescriptor.create(
        name, coord_names=coord_names, strides=strides
    ).transform(spatial_unmerge_dynamic(params, upper="k_wg", prefix="k_", is_3d=is_3d))


def make_x_wgrad_descriptor_dynamic(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    is_3d: bool = False,
    grouped: bool = False,
):
    """AOT counterpart of :func:`make_x_wgrad_descriptor`: ``(k_wg, n_wg) -> N[D]HWC``.

    Structurally identical to the forward A descriptor -- which is why the
    static version simply reuses ``make_a_descriptor`` -- so the upper coord
    names stay ``m`` (output position) and ``k`` (filter+channel), matching
    what the load closures pass. Only the magic-pair family and the stride
    names differ, because wgrad numbers those axes ``k_wg`` / ``n_wg``.
    """
    return make_a_descriptor_dynamic(
        b,
        params,
        is_3d=is_3d,
        grouped=grouped,
        spatial_prefix="k_",
        channel_prefix="n_",
        stride_prefix="p_X_stride_",
        name="X_ndhwc" if is_3d else "X_nhwc",
    )


def make_dw_descriptor_dynamic(
    b: IRBuilder, params: Dict[str, Value], *, is_3d: bool = False
):
    """AOT counterpart of :func:`make_dw_descriptor`: ``(k_out, n_wg) -> K[Z]YXC``."""
    return make_b_descriptor_dynamic(
        b,
        params,
        is_3d=is_3d,
        channel_upper="n_wg",
        channel_prefix="n_",
        stride_prefix="p_dW_stride_",
        name="dW_kzyxc" if is_3d else "dW_kyxc",
    )


# ---------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------

# Default scratch replica count for the two-stage path. See the ``ws_replicas``
# field docs on :class:`WgradConvSpec` for why more than one slab is needed.
_DEFAULT_WS_REPLICAS = 8


@dataclass(frozen=True)
class WgradConvSpec:
    """One concrete implicit-GEMM backward-weight convolution configuration.

    GEMM orientation:
      M     = K             (output channels — weight rows)
      N_wg  = Y*X*C         (filter spatial × input channel — weight cols)
      K_wg  = N*Ho*Wo       (output positions — reduction)

    Pipeline, epilogue, and async-DMA options are the same as
    :class:`~.conv_implicit_gemm.ImplicitGemmConvSpec`.  Grouped convolution
    (``groups > 1``) is supported via grid-per-group (the group index rides on
    block_id_z) and is orthogonal to the epilogue and split-K: every epilogue
    (direct, cshuffle, wmma-direct, and the split-K atomic path) threads the
    per-group ``k_out += group*kpg`` fold.  Only grouped pointwise (1x1) wgrad
    remains a follow-on.
    """

    problem: ConvProblem
    name: str = "conv_igemm_wgrad"
    data: ConvDataSpec = field(default_factory=ConvDataSpec)

    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 64

    warp_m: int = 2
    warp_n: int = 2

    warp_tile_m: int = 32
    warp_tile_n: int = 32
    warp_tile_k: int = 16

    wave_size: int = 64

    pipeline: str = "mem"
    epilogue: str = "default"
    async_dma: bool = False
    unroll_k: bool = False
    lds_k_pad: Optional[int] = None

    vector_size_a: Optional[int] = None
    vector_size_b: Optional[int] = None
    vector_size_c: Optional[int] = None

    lds_layout: Optional[LdsLayout] = None

    # Store the A/B tiles K-outer -- ``LDS[k][m]`` / ``LDS[k][n]`` -- instead of
    # the default M-outer ``LDS[m][k]``, and feed the MFMA with gfx950
    # ``ds_read_b64_tr_b16`` transpose reads.
    #
    # Why: wgrad's stride-1 global axis is the GEMM *free* axis (k_out for dY,
    # inner C for X), never the reduction axis K_wg. The M-outer tile therefore
    # forces a transpose *on store*: one ``ds_write_b16`` per element, 32 of them
    # per K-step per wave, and -- because the M-outer row stride is a multiple of
    # the 32-dword bank period -- every one of them bank-conflicts. The forward
    # conv runs the identical machinery with no bank conflicts at all, because
    # its reduction axis is stride-1 in global and it needs no transpose.
    #
    # K-outer removes the transpose from the store side entirely: the 8 elements
    # a thread loads along the free axis are LDS-contiguous, so one
    # ``ds_write_b128`` replaces eight ``ds_write_b16``. The transpose then
    # happens for free inside the read instruction: the store side becomes a few
    # wide vector writes with no cross-lane permutes, and the transpose cost
    # moves into the ds_read_b64_tr_b16 operand fetch.
    #
    # Default False: the flag is strictly additive, so every existing config
    # emits byte-identical IR.
    lds_k_outer: bool = False

    # Number of conv groups a single workgroup computes ("Gm"; CK calls it
    # NumGroupsToMerge). 1 is grid-per-group, the historical behaviour.
    #
    # A depthwise group has cpg == kpg == 1, so its per-group GEMM is
    # 1 x (Y*X) x (N*Ho*Wo) and its operands are single channels of an NHWC
    # tensor: consecutive K-steps are C elements apart, the free axis is one
    # element wide, and every load degenerates to a scalar. Merging Gm adjacent
    # groups into one workgroup makes the free axis a run of Gm consecutive
    # channels -- contiguous in NHWC -- so the same work is issued as vector
    # loads and one (n, ho, wo) address decode is amortised over Gm channels
    # instead of repeated per channel.
    #
    # The merged tile computes a Gm x Gm block of group pairs, of which only the
    # diagonal is wanted; the epilogue masks the rest (see
    # ``_emit_wgrad_workspace_store_epilogue``). CK gets the same effect with an
    # xor onto a padded descriptor dim, which costs an extra magic-division scan
    # here and buys nothing, since these epilogues already guard the store with
    # a predicate an extra term can fold into.
    #
    # Default 1: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name.
    group_merge: int = 1

    # Carry each A/B chunk's global byte offset across K iterations
    # ("prefetch the address").
    #
    # The kernel is shape-generic: the problem dims, strides and magic-number
    # pairs are kernargs, so turning a K_wg index into an (n, ho, wo) global
    # address is a chain of runtime divides, multiplies and bounds compares per
    # chunk. In the plain K loop that chain runs between the back-edge and the
    # first buffer_load of the iteration, i.e. on the critical path of every
    # tile. With this flag the loop carries the offsets of the *current* tile
    # as iteration arguments: each iteration issues all its buffer loads first,
    # derives the next tile's offsets while those loads are in flight, then
    # writes LDS. The data dependency is unchanged; only the address math moves
    # off the load latency.
    #
    # The cost is one more live value per chunk across the loop, which can
    # outweigh the hidden latency on large, MFMA-bound tiles -- see
    # ``default_prefetch_addr`` for the selection policy. Applies to the single-buffer synchronous K loop shared by the
    # mem/compv3/compv4/basic pipelines; async_dma and unroll_k have their own
    # loops and reject it.
    #
    # Default False: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name.
    prefetch_addr: bool = False

    # Under pipeline="compv3" with prefetch_addr, go one step further (CK's
    # compv3: one LDS buffer, the next tile prefetched into registers): a
    # prologue stages the first tile, and each iteration issues the next
    # tile's loads into registers while the current tile's MFMAs run out of
    # LDS, then barriers and overwrites LDS. Unlike plain ``prefetch_addr``
    # this DOES change the data dependency -- LDS is published a full
    # iteration later than the plain loop -- so it gets its own flag rather
    # than reusing pipeline="compv3" + prefetch_addr's existing identity.
    # Ignored (and untagged) off pipeline="compv3"; "mem"/compv4/basic keep
    # the plain prefetch_addr loop regardless of this flag.
    #
    # Default False: strictly additive, so every existing config -- including
    # pipeline="compv3" + prefetch_addr=True -- emits byte-identical IR and
    # keeps its kernel name.
    register_prefetch: bool = False

    # Register prefetch in the single-buffer synchronous K loop of every
    # pipeline that takes it (mem/compv3/compv4/basic), without carried
    # offsets: tile k+1's global reads are issued right after the barrier that
    # publishes tile k, stay in VGPRs under tile k's MFMAs, and are written to
    # LDS at the top of the next iteration. Both barriers of that loop are
    # LDS-only: a full barrier would also drain the outstanding global reads
    # and serialise them with the MFMAs again. The read issued in the last
    # iteration is never stored. async_dma, unroll_k, prefetch_addr and
    # stream-K have their own K loops and reject it. Not the same loop as
    # ``register_prefetch`` above (tag ``rpf``, the compv3 + prefetch_addr
    # loop with carried offsets); this one is tagged ``pgr``.
    #
    # Default False: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name.
    prefetch_global_regs: bool = False

    # Decode the reduction index per K tile instead of per loaded row: the
    # tile base k0 is uniform, so its (n, [do,] ho, wo) digits come from
    # scalar divisions, and every row of the tile lies on k0's output row or
    # the next one (one compare picks which). Each load offset is then a
    # uniform part plus a loop-invariant lane part -- no per-row division or
    # vector multiply in the K loop. Requires Wo >= tile_k (a K tile spans at
    # most one wo carry): the binary is shape-generic, so the problems it
    # serves are filtered by that rule (validate() checks the spec's own
    # problem). Non-pointwise, ungrouped-merge, wave64, synchronous K loops.
    #
    # Default False: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name. Tagged ``ukd``.
    uniform_k_decode: bool = False

    # XCD-contiguous tile walk. The hardware hands workgroups to the XCDs
    # round-robin in launch order (blockIdx.x fastest), and each XCD has its
    # own L2, so the N tiles of one K slice -- which read the same dY rows and
    # overlapping X rows -- land on different XCDs and every XCD refetches
    # them. With the flag the flat (x, y, z) launch id is remapped so each XCD
    # walks one contiguous range of (z, m, n) tiles (helpers.grid.xcd_remap,
    # mode "contiguous"), and the tile and the K slice / group are decoded
    # from the remapped id. A pure permutation of the tiles: the result is the
    # plain kernel's. Targets in _WGRAD_XCD_TILE_ORDER_ARCHES only; rejected
    # with stream-K (its own 1-D walk) and chiplet_swizzle (another remap).
    #
    # Default False: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name. Tagged ``xcd``.
    xcd_tile_order: bool = False
    # In-kernel dW clear for the atomic split-K kernel (no separate memset).
    # K slice 0 of every output tile stores zeros over the tile, releases them
    # and sets the tile's ready word pair in ``zf_flags`` to the launch token
    # (``zf_tok_lo``, ``zf_tok_hi``); the other slices wait for that pair
    # before their atomics. The words need no clearing: the caller passes a
    # token that differs from the previous launch's on the same buffer (see
    # :func:`wgrad_zero_flag_workspace_nbytes`). Slice 0 of a tile precedes its
    # other slices in launch order and waits on nothing, so the waits always
    # complete. The launch contract (buffer size, unique tokens, no graph
    # replay, one launch in flight, dispatch order) is :class:`ZeroFlagBuffer`. fp32 dW (fp32 / TF32) on MFMA targets; rejected with
    # two-stage, stream-K, group merging and the tile remaps.
    #
    # Default False: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name. Tagged ``zf``.
    zero_flag: bool = False
    # TF32 global pre-split, per GEMM operand (A = dY, B = X). When set, the
    # operand's buffer is not the fp32 tensor but its pre-split image
    # (``kernels.common.conv_tf32_presplit``: per chunk of the loader's vector
    # width, the bf16 ``big`` halves then the ``small`` halves, in the fp32
    # chunk's own bytes), written by the pre-pass ahead of this kernel. The
    # pre-split K-outer LDS store (:func:`_wgrad_tf32_presplit`) then takes the
    # two halves straight from the loaded vector instead of splitting it: same
    # values, same MFMA order, so the result is bit-for-bit the in-kernel
    # split's. Both wgrad operands are activations: each dY element is split
    # once per N tile and each X element once per filter tap and M tile in the
    # kernel, against once per launch in the pre-pass (about 8 bytes of DRAM
    # traffic per element). The caller owns the workspace and the pre-pass
    # (``tf32_global_presplit_groups`` gives each image's chunk width).
    # Default False: strictly additive; tagged ``gpsa`` / ``gpsb``.
    tf32_global_presplit_a: bool = False
    tf32_global_presplit_b: bool = False
    # Zero-halo X image (B operand). The X buffer is not the [N, D, H, W, C]
    # tensor but a copy zero-padded by the problem's own pads on every spatial
    # axis ([N, D + 2 pD, H + 2 pH, W + 2 pW, C]; the TF32 pre-split image when
    # ``tf32_global_presplit_b`` is also set), written by the halo pre-pass
    # ahead of this kernel. The caller launches the kernel on the haloed
    # problem (its input extents and strides, pads 0; the output extents are
    # unchanged), so every tap read of a valid output row is inside the image
    # and the uniform-decode loader needs no per-element bounds mask: the
    # coordinates past the reduction range or the N tile fall outside the
    # buffer (read zero) or into columns that are never stored. Requires
    # ``uniform_k_decode``. Default False: strictly additive; tagged ``hlo``.
    x_halo_image: bool = False

    chiplet_swizzle: bool = False
    chiplet_wgm: int = 8
    chiplet_num_xcds: int = 8
    chiplet_chunk_size: int = 64

    waves_per_eu: Optional[int] = None
    acc_epilogue: ConvAccumulatorEpilogue = field(
        default_factory=ConvAccumulatorEpilogue
    )
    # Split-K: partition K_wg into slices along block_id_z.
    # -1 = auto (resolved by build_implicit_gemm_conv_wgrad via the CK formula).
    #  1 = disabled (default, normal store).
    # >1 = the split-K kernel: partial sums are atomic-added into a caller-zeroed
    #      dW (or, with two_stage, into the f32 scratch). The degree itself is
    #      never compiled in -- it is a launch parameter (``ks_count`` / ``ks``)
    #      and always > 1 -- so every value > 1 builds the same kernel; the
    #      value only serves the host helpers as the default launch degree.
    # ABI for >1: dW is not writeonly; K_wg is padded as needed.
    split_k: int = 1
    # Two-stage mode (requires a split: split_k > 1).
    # When True, Stage 1 f32-atomic-adds its partial sums into a scratch
    # buffer (ws_ptr) instead of 16-bit-atomic-adding into dW.  The caller
    # must zero the scratch first and launch a Stage 2 cast kernel
    # (conv_wgrad_workspace_reduce) afterwards on the same stream.
    # Scratch size: groups * ws_replicas * wg_M * wg_N * 4 bytes (always f32) --
    # ``ws_replicas`` copies of the per-group dW slab, with no split_k factor
    # since the slices accumulate on top of each other within those copies.
    # Derive it from ``wgrad_two_stage_workspace_nbytes`` rather than by hand.
    # This is how split-K reaches a 16-bit dW whose row length wg_N is odd,
    # which the packed <2 x dtype> atomic cannot address.
    two_stage: bool = False
    # Number of scratch slabs a group's K-slices spread their atomics over.
    #
    # The scratch is dW-sized, which for a wgrad is a filter-sized handful of
    # elements -- a few dozen cache lines. Pointing every CTA's atomics at it
    # serialises them in L2 per line, and Stage 1 then gets *slower* as split_k
    # grows instead of faster. Spreading over R slabs cuts the per-line traffic
    # R-fold; Stage 2 sums the R slabs, which is a fixed unrolled fold, not a
    # loop over the reduction degree.
    #
    # R = 1 is the pure atomic form; R = split_k would be per-slice slabs with
    # no atomics at all. The useful settings are in between: enough replicas to
    # take the contention off L2, few enough that Stage 2 stays trivial.
    # Scratch size scales with R: groups * R * wg_M * wg_N * 4 bytes.
    #
    # The default was picked on gfx950 as the point past which extra replicas
    # stop taking contention off Stage 1 while the scratch is still small. It
    # is a knob, not a constant: another arch or a different filter shape can
    # want a different contention-versus-footprint tradeoff.
    ws_replicas: int = _DEFAULT_WS_REPLICAS
    # Stream-K execution (CK Tile StreamKTilePartitioner). "off" keeps the
    # classic grid-per-tile kernel. "dp_sk" launches one CTA per data-parallel
    # tile plus ``streamk_ctas`` stream-K CTAs, each owning a balanced,
    # contiguous range of MAC iterations that may straddle output tiles.
    # "persistent" launches exactly ``streamk_ctas`` CTAs that round-robin the
    # data-parallel tiles and then run their stream-K range.
    #
    # Default "off": strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name.
    streamk: str = "off"
    # How the CTAs that share an output tile combine their partial K-sums.
    #   "linear"    -- the tile owner waits on each later contributor's flag
    #                  and folds its partial in order, then stores dW once.
    #                  Deterministic; dW needs no pre-zeroing.
    #   "tree"      -- pairwise fan-in with doubling stride; the owner stores.
    #                  Deterministic; dW needs no pre-zeroing.
    #   "atomic"    -- every contributor f32-atomic-adds into dW (dtype_d fp32
    #                  only). The caller zeroes dW before every launch.
    #   "workspace" -- every contributor f32-atomic-adds into the two-stage
    #                  scratch; the Stage 2 reduce kernel casts it into dW.
    # linear/tree hand partials over a flag table; their workspace is
    # ``wgrad_streamk_workspace_nbytes`` and only its flag region has to be
    # zeroed before each launch.
    streamk_reduction: str = "linear"
    # The CTA pool the stream-K remainder is spread over (CK max_active_wgs).
    # -1 = auto, resolved by the builder via wgrad_streamk_default_ctas: sized
    # to the occupancy target for the reductions that never wait, one per CU
    # for linear/tree. Any explicit value > 0 is safe: those two wait only on
    # later CTAs, which ascending dispatch always starts (see
    # wgrad_streamk_default_ctas).
    streamk_ctas: int = -1

    @property
    def block_size(self) -> int:
        return self.warp_m * self.warp_n * self.wave_size

    @property
    def k_atoms_per_tile_k(self) -> int:
        return self.tile_k // self.warp_tile_k

    @property
    def mfmas_per_warp_m(self) -> int:
        return self.tile_m // (self.warp_m * self.warp_tile_m)

    @property
    def mfmas_per_warp_n(self) -> int:
        return self.tile_n // (self.warp_n * self.warp_tile_n)

    @property
    def atom(self) -> MfmaAtom:
        # Keyed on the MMA dtype, not storage: a TF32 spec stores fp32 and
        # issues a tf32 atom. Equal to dtype_a for every other spec.
        return mfma_atom(
            self.data.mma_a, self.warp_tile_m, self.warp_tile_n, self.warp_tile_k
        )

    # ---- wgrad GEMM dimensions ----

    @property
    def wg_M(self) -> int:
        # GEMM-M: per-group output channels kpg (== K when groups==1).
        return _wg_M(self.problem)

    @property
    def wg_N(self) -> int:
        # GEMM-N: per-group Y*X*cpg (== Y*X*C when groups==1).
        return _wg_N(self.problem)

    @property
    def wg_K(self) -> int:
        return _wg_K(self.problem)

    # ---- group merging (Gm) ----
    #
    # ``wg_M``/``wg_N`` above stay the TRUE per-group dims: they size the dW
    # tensor and the two-stage workspace, neither of which merges. The ``grid_*``
    # properties below are the dims the *tile* covers. At group_merge == 1 the
    # two are equal, which is what keeps the default path byte-identical.

    @property
    def merged_problem(self) -> ConvProblem:
        """``problem`` with Gm groups folded into one.

        ``cpg``/``kpg`` are derived as ``C // groups`` / ``K // groups``, so
        dividing the group count multiplies both -- and nothing else moves.
        That is the whole trick: every consumer that asks the problem how wide
        a channel run is then sees ``Gm`` instead of 1.
        """
        if self.group_merge <= 1:
            return self.problem
        return dc_replace(self.problem, groups=self.problem.groups // self.group_merge)

    @property
    def grid_M(self) -> int:
        # GEMM-M the tile covers: kpg*Gm (CK's GemmM = K * NumGroupsToMerge).
        return _wg_M(self.merged_problem)

    @property
    def grid_N(self) -> int:
        # GEMM-N the tile covers: Z*Y*X*cpg*Gm (CK's GemmN = C*X*Y*Gm).
        return _wg_N(self.merged_problem)

    @property
    def grid_groups(self) -> int:
        # Conv groups actually launched; gridDim.z is grid_groups * split_k.
        return self.problem.groups // max(1, self.group_merge)

    def wg_K_padded(self, split_k: Optional[int] = None) -> int:
        """K_wg rounded up to the nearest multiple of ``tile_k * split_k``.

        ``split_k`` is the launch degree; it defaults to the spec's.
        """
        sk = split_k if split_k is not None else self.split_k
        if sk <= 0:
            raise ValueError(
                "wg_K_padded requires a concrete split_k degree (>= 1); "
                f"got {sk!r}. Pass the launch-time degree explicitly."
            )
        stride = self.tile_k * sk
        k = _wg_K(self.problem)
        return ((k + stride - 1) // stride) * stride

    def kernel_name(self) -> str:
        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"t{self.tile_m}x{self.tile_n}x{self.tile_k}",
            f"w{self.warp_m}x{self.warp_n}",
            f"a{self.warp_tile_m}x{self.warp_tile_n}x{self.warp_tile_k}",
            f"{self.pipeline}_{self.epilogue}",
            self.acc_epilogue.tag(),
            flags={
                "async": self.async_dma,
                "kouter": self.lds_k_outer,
                # An explicit lds_k_pad changes the LDS row stride and so the
                # emitted code, but nothing else in the name reflects it. Two
                # pads would otherwise collide on one symbol and the compile
                # cache -- which keys on kernel.name -- would hand every pad the
                # same binary, silently making a pad sweep measure one kernel
                # N times. Only tagged when set explicitly, so a spec that
                # leaves it None keeps its historical name and golden.
                f"pad{self.lds_k_pad}": self.lds_k_pad is not None,
                # The degree is a launch parameter, so the name records only
                # that the kernel splits -- every degree > 1 is one binary.
                "spk": self.split_k > 1,
                "spkauto": self.split_k == -1,
                # Gm changes the emitted code but nothing else in the name
                # reflects it -- p.short() carries the true group count either
                # way. Untagged, a Gm sweep would collide on one symbol and the
                # compile cache would hand every degree the same binary. Same
                # reasoning as lds_k_pad above; only tagged when > 1, so the
                # default keeps its historical name and golden.
                f"gm{self.group_merge}": self.group_merge > 1,
                "twostage": self.two_stage,
                # Same reasoning as gm/pad: changes the scratch addressing and
                # so the emitted code. Gated on two_stage as well as on the
                # default, because there is no scratch at all on the atomic
                # path -- tagging it there renamed every single-stage wgrad
                # kernel (and churned its golden) over a knob its body never
                # reads. Tracks the `twostage` flag above so the two move
                # together.
                f"wsr{self.ws_replicas}": self.two_stage and self.ws_replicas > 1,
                # unroll_k hand-rolls a double-buffered K-loop -- a different
                # body under the same name otherwise. Only tagged when set, so
                # every other kernel keeps its name.
                "unroll": self.unroll_k,
                # A different K-loop body; only tagged when set.
                "pfa": self.prefetch_addr,
                # validate()/is_valid_wgrad_spec() reject register_prefetch=True
                # unless prefetch_addr and pipeline="compv3" both hold, so the
                # flag alone is enough to tag it here.
                "rpf": self.register_prefetch,
                # A different K-loop body; only tagged when set.
                "pgr": self.prefetch_global_regs,
                # A different load-address decode; only tagged when set.
                "ukd": self.uniform_k_decode,
                # A different tile walk; only tagged when set.
                "xcd": self.xcd_tile_order,
                # A different prologue and epilogue and three more kernargs;
                # only tagged when set.
                "zf": self.zero_flag,
                # Stream-K changes the grid decode, the K ranges and the
                # epilogue, and the launch mode and the reduction both change
                # the emitted body. The CTA pool does not: like the split-K
                # degree it is a launch parameter, so it is not in the name.
                "sk": self.streamk != "off",
                "skpers": self.streamk == "persistent",
                f"skr{self.streamk_reduction}": self.streamk != "off"
                and self.streamk_reduction != "linear",
                "gpsa": self.tf32_global_presplit_a,
                "gpsb": self.tf32_global_presplit_b,
                "hlo": self.x_halo_image,
                # The name carries no dtype, and on gfx950 the TF32 and BF16
                # atoms share a shape tag (a32x32x16), so without this a TF32
                # kernel could collide with a BF16 one in the compile cache.
                # Last, and only when set, so every other name is unchanged.
                "tf32": self.data.is_tf32,
            },
        )

    def validate(self) -> None:
        _tf32_why = _wgrad_tf32_reason(self)
        if _tf32_why:
            raise ValueError(_tf32_why)
        if self.tile_m % (self.warp_m * self.warp_tile_m) != 0:
            raise ValueError(
                f"tile_m {self.tile_m} not divisible by warp_m * warp_tile_m "
                f"({self.warp_m} * {self.warp_tile_m})"
            )
        if self.tile_n % (self.warp_n * self.warp_tile_n) != 0:
            raise ValueError(
                f"tile_n {self.tile_n} not divisible by warp_n * warp_tile_n "
                f"({self.warp_n} * {self.warp_tile_n})"
            )
        if self.tile_k % self.warp_tile_k != 0:
            raise ValueError(
                f"tile_k {self.tile_k} not divisible by warp_tile_k {self.warp_tile_k}"
            )
        if self.block_size > 1024:
            raise ValueError(f"block_size {self.block_size} > 1024")
        if self.split_k < -1 or self.split_k == 0:
            raise ValueError(
                f"split_k must be -1 (auto), 1 (disabled), or >1 (split-K, "
                f"degree chosen at launch); got {self.split_k}"
            )
        if self.two_stage and self.split_k == 1:
            raise ValueError(
                "two_stage=True requires split_k > 1 (or split_k=-1 for auto); "
                "with split_k=1 there is nothing to reduce and two_stage is a no-op"
            )
        if self.ws_replicas < 1:
            raise ValueError(
                f"ws_replicas must be >= 1 (got {self.ws_replicas}); it is the "
                f"number of scratch slabs a group's K-slices spread over"
            )
        _sk_ok, _sk_why = wgrad_streamk_available(self)
        if not _sk_ok:
            raise ValueError(_sk_why)
        # Delegate rather than re-derive -- is_valid_wgrad_spec calls the same
        # predicate, so the two cannot drift apart.
        _gm_ok, _gm_why = wgrad_group_merge_available(self)
        if not _gm_ok:
            raise ValueError(_gm_why)
        # Two-stage is in effect whenever the reduction is split; the scratch
        # slab index does not depend on the degree. Must match the builder's
        # `_is_two_stage` exactly, or a spec could pass the atomic gates below
        # and then build the other epilogue.
        _effective_two_stage = self.two_stage and self.split_k > 1
        _needs_atomic = self.split_k > 1 and not _effective_two_stage
        if _needs_atomic:
            if self.data.dtype_d not in ("fp32", "bf16", "fp16"):
                raise ValueError(
                    f"split_k atomic requires dtype_d in fp32/bf16/fp16 "
                    f"(got {self.data.dtype_d!r})"
                )
            # The packed <2 x dtype> atomic addresses dW as a flat
            # `m * wg_N + n` element index and always rounds n down to even, so
            # the pair occupies elements (2i, 2i+1) of a dW *row*. The pair is
            # therefore dword-aligned iff the row length wg_N = Y*X*cpg is even.
            # Gate on wg_N, not on cpg alone: cpg odd with an even Y*X (e.g.
            # cpg=3, X=2) is perfectly safe, and rejecting it needlessly pushed
            # depthwise-adjacent shapes off split-K entirely.
            _ok, _why = wgrad_atomic_epilogue_available(
                self.problem,
                self.data.dtype_d,
                self.vector_size_c,
                self.wave_size,
                self.epilogue,
            )
            if not _ok:
                raise ValueError(_why)
        # The cshuffle requirement is an atomic-epilogue constraint only. Neither
        # split_k == 1 (direct store) nor two_stage (f32 scratch atomic) emits
        # packed atomics, so the default epilogue is fine for both. Gating on
        # _needs_atomic rather than on dtype alone keeps the non-atomic 16-bit
        # output path reachable -- it is the only one WMMA wgrad can use, since
        # WMMA rejects cshuffle.
        #
        # Wave32 is exempt: WMMA split-K never reaches the MFMA epilogue this
        # rule protects. It routes to _emit_wgrad_split_k_epilogue_wmma, which
        # forms each pair itself (value in its half, zero in the partner) from
        # the WMMA C-fragment layout. Which wave32 arches may use it is an arch
        # question, so is_valid_wgrad_spec (wgrad_wmma_split_k_available) owns it.
        if (
            _needs_atomic
            and self.data.dtype_d in ("bf16", "fp16")
            and self.epilogue == "default"
            and self.wave_size != 32
        ):
            raise ValueError(
                f"split_k atomic with dtype_d={self.data.dtype_d!r} requires "
                f"epilogue='cshuffle' (default emits zero-fill packed atomics with "
                f"scattered MFMA layout; cshuffle produces contiguous pairs)"
            )
        # two_stage uses an f32 scratch atomic, not LDS cshuffle; cshuffle is
        # both redundant and misleading in the kernel name.
        if _effective_two_stage and self.epilogue == "cshuffle":
            raise ValueError(
                "two_stage wgrad uses an f32 scratch-atomic epilogue; "
                "epilogue='cshuffle' is invalid (use epilogue='default')"
            )
        if self.async_dma and not self.lds_k_outer:
            # Direct global->LDS load is only correct on the K-outer tile.
            # `raw_ptr_buffer_load_lds` moves N *contiguous global* elements into
            # N *contiguous LDS* elements, so the LDS axis that is contiguous has
            # to be the global stride-1 axis. On the M-outer tile the loader is
            # driven with (row=m, col=k_wg), but wgrad's reduction axis K_wg is
            # stride-K in dY (NHWK) and stride-C in X (NHWC) -- never stride-1.
            # Each lane would deposit `elems_per_chunk` consecutive *channels*
            # where consecutive *spatial positions* were required, and the
            # boundary pad predicate would be lost as well, because one
            # buffer_load...lds carries a single predicate for elements that
            # have different (hi, wi) validity.
            #
            # The K-outer tile fixes both: a chunk then runs along the FREE axis
            # at a fixed (n, ho, wo, y, x), which is contiguous in global and
            # shares one predicate.
            raise ValueError(
                "wgrad async_dma requires lds_k_outer=True: the direct "
                "global->LDS load needs a stride-1 reduction axis, which wgrad "
                "only has once the tile is stored K-outer"
            )
        if self.lds_k_outer and _kouter_plain_read(self):
            # fp32 storage reads its K-outer fragments in place down k (one
            # element per lane for the fp32 atoms, eight for the gfx950 TF32
            # atoms): no transpose read is involved. wave64 MFMA only.
            if self.wave_size != 64 or (
                self.warp_tile_m,
                self.warp_tile_n,
                self.warp_tile_k,
            ) not in (_KOUTER_TF32_ATOMS if self.data.is_tf32 else _KOUTER_FP32_ATOMS):
                raise ValueError(
                    "lds_k_outer with fp32 A/B requires a wave64 MFMA atom in "
                    f"{sorted(_KOUTER_FP32_ATOMS)} (fp32) or "
                    f"{sorted(_KOUTER_TF32_ATOMS)} (tf32); got "
                    f"{self.warp_tile_m}x{self.warp_tile_n}x{self.warp_tile_k} "
                    f"on wave{self.wave_size}"
                )
            if self.lds_k_pad is not None:
                raise ValueError(
                    "lds_k_outer does not honour an explicit lds_k_pad: the "
                    "K-outer row stride is fixed by the bank analysis, not by "
                    f"the layout; got lds_k_pad={self.lds_k_pad}"
                )
        elif self.lds_k_outer:
            # The transpose read is a 16-bit-lane instruction in both regimes.
            # wave64 (gfx950, ds_read_b64_tr_b16): the fragment formula is
            # derived per 16-lane group over a 16- or 32-wide atom edge and
            # carries the per-lane fragment length (4 for 16x16x16, 8 for
            # 16x16x32 and 32x32x16) rather than assuming 8, so every 16-bit
            # atom on those edges is covered.
            # wave32 (gfx1250, ds_load_tr16_b128): one atom, 16x16x32, whose
            # 16-element fragment is two 8-element reads.
            if self.data.dtype_a not in ("bf16", "fp16") or self.data.dtype_b not in (
                "bf16",
                "fp16",
            ):
                raise ValueError(
                    "lds_k_outer requires 16-bit A/B dtypes (ds_read_b64_tr_b16 "
                    f"is a 16-bit transpose read); got dtype_a={self.data.dtype_a!r} "
                    f"dtype_b={self.data.dtype_b!r}"
                )
            if self.warp_tile_m not in (16, 32) or self.warp_tile_n not in (16, 32):
                raise ValueError(
                    "lds_k_outer requires warp_tile_m/n in (16, 32) -- the "
                    "transpose-read lane mapping is derived per 16-lane group "
                    f"over the atom edge; got {self.warp_tile_m}x{self.warp_tile_n}"
                )
            if self.wave_size not in (64, 32):
                raise ValueError(
                    "lds_k_outer requires wave_size 64 (ds_read_b64_tr_b16) or "
                    f"32 (ds_load_tr16_b128); got {self.wave_size}"
                )
            if self.wave_size == 32 and (
                self.warp_tile_m != 16
                or self.warp_tile_n != 16
                or self.warp_tile_k != 32
            ):
                # The wave32 regime has exactly one atom: gfx1250 WMMA
                # 16x16x32, whose A/B fragment is 16 elements per lane and
                # whose B lane map is col = lane % 16, k = (lane // 16) * 16 + i.
                # Nothing else in the wave32 lane map is derived.
                raise ValueError(
                    "lds_k_outer on wave32 supports only the 16x16x32 atom "
                    f"(got {self.warp_tile_m}x{self.warp_tile_n}x{self.warp_tile_k})"
                )
            if self.lds_k_pad is not None:
                # The K-outer tile derives its row stride from _KOUTER_PAD in
                # the builder, not from effective_lds_layout(), so an explicit
                # pad never reaches the emitted body. It would still fork the
                # kernel name and change the LDS budget is_valid_wgrad_spec
                # charges, i.e. change which specs are admissible without
                # changing any of them. Reject rather than ignore.
                raise ValueError(
                    "lds_k_outer does not honour an explicit lds_k_pad: the "
                    "K-outer row stride is fixed by the transpose-read bank "
                    f"analysis, not by the layout; got lds_k_pad={self.lds_k_pad}"
                )
        _pfa_why = _prefetch_addr_conflict(self)
        if _pfa_why:
            raise ValueError(_pfa_why)
        _rpf_why = _register_prefetch_conflict(self)
        if _rpf_why:
            raise ValueError(_rpf_why)
        _pgr_why = _prefetch_global_regs_conflict(self)
        if _pgr_why:
            raise ValueError(_pgr_why)
        _ukd_why = _uniform_k_decode_conflict(self)
        if _ukd_why:
            raise ValueError(_ukd_why)
        _xcd_why = _xcd_tile_order_conflict(self)
        if _xcd_why:
            raise ValueError(_xcd_why)
        _zf_why = _zero_flag_conflict(self)
        if _zf_why:
            raise ValueError(_zf_why)
        _gps_why = _wgrad_tf32_global_presplit_reason(self)
        if _gps_why:
            raise ValueError(_gps_why)
        _hlo_why = _wgrad_x_halo_reason(self)
        if _hlo_why:
            raise ValueError(_hlo_why)
        layout = self.effective_lds_layout()
        if self.async_dma:
            layout.validate_for_async()
        if self.async_dma and self.lds_k_pad not in (None, 0):
            raise ValueError(
                "async_dma requires lds_k_pad to be 0/None because "
                "raw_ptr_buffer_load_lds writes a packed lane-contiguous tile"
            )
        if (
            self.acc_epilogue.clamp_min is not None
            and self.acc_epilogue.clamp_max is not None
            and self.acc_epilogue.clamp_min > self.acc_epilogue.clamp_max
        ):
            raise ValueError(
                "acc_epilogue clamp_min must be <= clamp_max "
                f"(got {self.acc_epilogue.clamp_min} > {self.acc_epilogue.clamp_max})"
            )

    def effective_lds_layout(self) -> LdsLayout:
        if self.lds_layout is not None:
            layout = self.lds_layout
        elif self.lds_k_pad is not None:
            layout = LdsLayout.padded_k(self.tile_k, self.lds_k_pad)
        elif self.async_dma:
            layout = LdsLayout.packed_async(self.tile_k)
        else:
            layout = LdsLayout.padded_k(self.tile_k, 8 if self.tile_k >= 16 else 0)
        layout.validate()
        return layout

    @staticmethod
    def default_vector_sizes(
        C: int, K: int, dtype: str, split_k: int = 1, dtype_d: "Optional[str]" = None
    ) -> "Tuple[int, int, int]":
        """Return ``(vec_a, vec_b, vec_c)`` for a wgrad problem.

        Wgrad memory layout:
          A (dY):  NHWK → last dim K → vec_a
          B (X):   NHWC → last dim C → vec_b
          D (dW):  KYXC → last dim C → vec_c

        ``dtype`` is the A/B *storage* dtype and sizes vec_a/vec_b only. For a
        TF32 spec pass ``"fp32"`` (``spec.data.dtype_a``), never ``"tf32"``:
        the ladder keys on element width, and ``"tf32"`` would select 8-wide
        loads of a 4-byte type.
        ``dtype_d`` is the dW dtype and sizes vec_c only; it defaults to
        ``dtype``. They are separate because the element width sets the
        candidate ladder, so folding an fp32 dW into ``dtype`` would clamp the
        reported A/B widths to 4 while the kernel still loads 8 wide.

        When ``split_k != 1`` the epilogue is ``default`` (direct scalar store), which does not support
        vec_c > 1, so vec_c is forced to 1.
        """

        def _vec(n: int, dt: str) -> int:
            sizes = [8, 4, 2, 1] if dt != "fp32" else [4, 2, 1]
            return next(v for v in sizes if n % v == 0)

        vec_c = 1 if split_k != 1 else _vec(C, dtype_d or dtype)
        return _vec(K, dtype), _vec(C, dtype), vec_c

    @staticmethod
    def default_lds_k_outer(
        *,
        arch: str,
        dtype_a: str,
        dtype_b: str,
        warp_tile_m: int,
        warp_tile_n: int,
        wave_size: int = 64,
        warp_tile_k: Optional[int] = None,
        tf32: bool = False,
    ) -> bool:
        """Whether a wgrad spec should default to the K-outer LDS layout.

        Selection policy only -- it never touches the frozen kernel body, and
        the ``lds_k_outer`` field itself still defaults to ``False`` so the
        goldens stay layout-stable. Callers that build specs for dispatch (as
        opposed to for a golden) ask this what to pass.

        The M-outer tile transposes on *store*: one ``smem_store_vN`` per
        free-axis element, so a ``load_vec``-wide global load becomes
        ``load_vec`` narrow LDS writes plus their address arithmetic. The
        K-outer tile is contiguous in LDS along the same axis the global load
        is contiguous in, so that store collapses to a single wide write and
        the transpose moves to the ``ds_read_b64_tr_b16`` operand fetch. It is
        a strict instruction-count win wherever the transpose read exists,
        which is the whole of the gate below; there is no shape regime where
        the scatter is preferable. Because the answer is a pure function of
        arch/dtype/atom with nothing shape-dependent in it, this is the single
        selection point: there is no benchmark flag and no env override, and
        both the sweep driver and dispatch call this rather than keeping their
        own copies.

        ``dtype_a`` / ``dtype_b`` are the *storage* dtypes
        (``spec.data.dtype_a``), not the MMA dtype; a TF32 caller passes
        ``"fp32"`` and ``tf32=True``.

        fp32 storage on gfx950: the K-outer tile needs no transpose read --
        each fragment is read in place down ``k``, one element per read (one
        in all for the fp32 atoms, eight for the TF32 BF16x3 atoms) -- while
        the M-outer tile scatters every global vector into single-dword LDS
        writes whose row stride bank-conflicts. Turned on for the atoms of
        the math in use (``tf32`` picks the TF32 ones), which ``warp_tile_k``
        names; without it the answer for fp32 storage stays ``False``.
        """
        # Mirrors the validate() gate: a 16-bit wave64 transpose read over a
        # 16- or 32-wide atom edge, which today is gfx950 only.
        if arch not in _LDS_K_OUTER_ARCH_WAVE:
            return False
        if wave_size != _LDS_K_OUTER_ARCH_WAVE[arch]:
            return False
        if dtype_a == "fp32" and dtype_b == "fp32":
            atoms = _KOUTER_TF32_ATOMS if tf32 else _KOUTER_FP32_ATOMS
            return (
                arch == _LDS_K_OUTER_ARCH
                and (warp_tile_m, warp_tile_n, warp_tile_k) in atoms
            )
        if dtype_a not in ("bf16", "fp16") or dtype_b not in ("bf16", "fp16"):
            return False
        if wave_size == 32:
            # The wave32 regime has one atom (gfx1250 WMMA 16x16x32); the lane
            # mapping is not derived for anything else.
            return warp_tile_m == 16 and warp_tile_n == 16
        return warp_tile_m in (16, 32) and warp_tile_n in (16, 32)

    @staticmethod
    def default_lds_k_pad(
        *,
        arch: str,
        tile_k: int,
        dtype_a: str,
        dtype_b: str,
        lds_k_outer: bool = False,
        async_dma: bool = False,
        wave_size: int = 64,
    ) -> Optional[int]:
        """The bank-conflict-free LDS row pad for an M-outer wgrad tile.

        Returns ``None`` for the regimes this does not model, meaning "leave
        ``lds_k_pad`` unset and take the dataclass default". Selection policy
        only: the field still defaults to ``None`` so an untouched spec keeps
        its historical name and golden, and callers that build specs for
        dispatch or for a sweep ask this what to pass -- the same arrangement
        as :meth:`default_lds_k_outer`.

        The default the spec falls back to is a flat ``8`` for every
        ``tile_k >= 16`` (see :meth:`effective_lds_layout`), which is not a
        derived number and is conflict-prone on gfx942. The M-outer tile is
        ``(tile_mn, tile_k + pad)``, so the pad *is* the LDS row stride, and the
        stride is what decides how many of the 32 four-byte banks an operand
        read touches. Two constraints fix it:

        1. **Fragment alignment.** The MFMA operand fetch is ``ds_read_b64`` /
           ``ds_read2_b64`` -- 8 bytes, i.e. 4 elements at 16-bit. A row stride
           that is not a multiple of 4 elements leaves odd rows 8-byte
           unaligned and the reads split into narrower ones.
        2. **Bank spread.** Consecutive rows land ``(tile_k + pad) / 2`` dwords
           apart, so a fragment read reaches ``32 / gcd(stride_dwords, 32)``
           distinct banks. Constraint 1 forces ``stride_dwords`` even, so
           ``gcd == 2`` (16 banks) is the best reachable, and it needs
           ``tile_k + pad == 4 (mod 8)``.

        Constraint 2 is written against a **32-dword** ``ds_read_b64`` conflict
        period, which is why this is gated on ``arch`` and not on ``wave_size``
        alone: gfx950 is wave64 CDNA too, but its period is 64 dwords (see
        ``dsl_docs/optimization/arch/gfx950.md``), so the congruence above
        solves for the wrong modulus there and would hand back a pad that is
        not conflict-free. Relying on gfx950 deducing the K-outer layout to
        keep it out of this body is not enough -- the AOT cache sweep leaves
        ``lds_k_outer`` at its ``False`` default for every arch, so gfx950
        reaches here on the M-outer path.

        Both were established by sweeping the pad on gfx942 bf16 wgrad with
        every other lever held, not assumed. Run time was monotone in
        ``gcd(stride_dwords, 32)`` across the whole ladder -- the 16-bank pads
        fastest, then 8-bank, 4-bank, 2-bank -- and every pad that broke
        constraint 1 fell behind all of them regardless of its bank spread, so
        alignment is the stronger of the two and is applied first. (Per the
        compliance rules the measurements themselves stay out of the repo; the
        ordering is the part that generalises.)

        Among the pads that satisfy both, take the **smallest**: the pad is
        charged per row of both the A and the B tile, and a larger one can push
        the tile past an occupancy step. At ``tile_k=32`` the next two
        conflict-free pads up are equally bank-clean but grow A/B past 32 KB,
        which halves the workgroups resident per CU, and they measured slower
        for exactly that reason.

        Restricted to what the arithmetic above actually covers: a 16-bit A/B
        M-outer tile fed by the **wave64 CDNA MFMA** operand fetch. Everything
        else returns ``None`` -- "leave the default alone" -- rather than a
        guess:

        * An ``arch`` outside ``_LDS_B64_CONFLICT_PERIOD_32`` -- see constraint
          2 above.
        * ``lds_k_outer`` derives its row stride from ``_KOUTER_PAD`` in the
          builder and rejects an explicit pad outright.
        * ``async_dma`` needs the packed (pad 0) layout
          ``raw_ptr_buffer_load_lds`` writes.
        * ``wave_size != 64`` is the RDNA WMMA path, which assembles its
          fragments from 8-wide ``ds_read_b128`` chunks on a 32-lane wave, not
          from ``ds_read_b64`` on a 64-lane one. Both constraints are stated in
          terms of that 8-byte read and its lane-to-bank mapping, so neither
          carries over unexamined -- and no RDNA wgrad was measured here.
        * An fp32 tile puts one element per dword, which changes both
          constraints, and no fp32 wgrad was measured either.

        ``dtype_a`` / ``dtype_b`` are the *storage* dtypes
        (``spec.data.dtype_a``). A TF32 spec stores fp32 and so takes the fp32
        answer, ``None``; the default pad of 8 also meets its fragment
        alignment rule.
        """
        if arch not in _LDS_B64_CONFLICT_PERIOD_32:
            return None
        if lds_k_outer or async_dma:
            return None
        if wave_size != 64:
            return None
        if dtype_a not in ("bf16", "fp16") or dtype_b not in ("bf16", "fp16"):
            return None
        if tile_k % 4 != 0:
            # Constraint 1 is unreachable: no pad makes a stride that is not a
            # whole number of 4-element groups 8-byte aligned on every row.
            return None
        # Smallest pad >= 0 with pad % 4 == 0 and (tile_k + pad) % 8 == 4.
        return (4 - tile_k) % 8

    def default_prefetch_addr(
        *,
        arch: str,
        tile_m: int,
        tile_n: int,
        tile_k: int,
        lds_k_outer: bool,
        wave_size: int = 64,
        async_dma: bool = False,
        unroll_k: bool = False,
    ) -> bool:
        """Whether a wgrad spec should carry its K-loop byte offsets.

        Selection policy only, in the same role as ``default_lds_k_outer``:
        the ``prefetch_addr`` field itself defaults to ``False`` and callers
        that build specs for a sweep or a cache ask this what to pass.

        Carrying the offsets takes the per-chunk address chain off the path
        to the loads, which is what a latency-bound K loop is waiting on. It
        also keeps one more value live per chunk across the loop. The trade
        splits on the A+B K-tile footprint: tiles up to
        ``_PREFETCH_ADDR_MAX_TILE_ELEMS`` are the ones suited to latency-bound
        problems, where the address chain is exposed; larger tiles suit
        compute-bound problems, where the chain is already hidden behind the
        MFMAs and the extra live state only adds register pressure. The footprint is a property of the
        binary, so the decision needs no problem extents and holds for a
        shape-generic AOT kernel.

        Gated to the measured regime -- gfx950 wave64 with the K-outer LDS
        tile -- and to the loop the flag rewrites. Elsewhere it stays off
        until measured. Takes no dtype; a TF32 spec cannot use the K-outer
        tile, so it always gets ``False``.
        """
        if arch != "gfx950" or wave_size != 64:
            return False
        if async_dma or unroll_k or not lds_k_outer:
            return False
        return (tile_m + tile_n) * tile_k <= _PREFETCH_ADDR_MAX_TILE_ELEMS


# Largest A+B K-tile, in elements per K step ((tile_m + tile_n) * tile_k), for
# which default_prefetch_addr turns the flag on. A 320 x 64 footprint keeps
# 128x128x64, 256x64x64 and every 32-deep tile in, and leaves 256x128x64 and
# 128x256x64 out.
_PREFETCH_ADDR_MAX_TILE_ELEMS = 320 * 64


# ---------------------------------------------------------------------
# Arch-aware spec validation
# ---------------------------------------------------------------------


# The K-outer LDS tile is fed by an LDS transpose read that exists in two
# regimes -- ds_read_tr16_b64 on gfx950 (wave64) and ds_load_tr16_b128 on
# gfx1250 (wave32). Emitting either for a target that lacks it produces IR the
# assembler will reject, so this gates both the selection policy and the
# arch-aware validator.
# Architectures whose LDS transpose read can feed a K-outer tile, and the wave
# size each one requires. Two regimes, not one:
#   gfx950  wave64 MFMA  -- ds_read_b64_tr_b16, 4 elements per lane
#   gfx1250 wave32 WMMA  -- ds_load_tr16_b128, 8 elements per lane
# The IR op is the same in both cases; core/isa/backend.py selects the opcode.
_LDS_K_OUTER_ARCH_WAVE = {"gfx950": 64, "gfx1250": 32}
_LDS_K_OUTER_ARCH = "gfx950"  # retained: the wave64 regime's arch

# Arches whose ``ds_read_b64`` bank-conflict period is 32 dwords, which is the
# modulus WgradConvSpec.default_lds_k_pad solves its row stride against. gfx950
# is deliberately absent: it is wave64 CDNA like gfx942, but doubles both the
# bank count and the period to 64, so the same congruence yields a stride that
# is not conflict-free there. Per dsl_docs/optimization/arch/{gfx942,gfx950}.md.
# Restrict the derived pad policy to gfx942, where the pad ordering was swept.
_LDS_B64_CONFLICT_PERIOD_32 = frozenset({"gfx942"})


def _wgrad_tf32_reason(spec: "WgradConvSpec", arch: Optional[str] = None) -> str:
    """The shared TF32 gate (:func:`_tf32_conv_spec_reason`) for wgrad, whose
    direct global->LDS load (``async_dma``) needs the K-outer tile."""
    return _tf32_conv_spec_reason(
        spec, arch, async_needs_k_outer=True, k_outer_plain_read=True
    )


def _prefetch_addr_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.prefetch_addr`` cannot be honoured, or ``""`` if it can.

    The flag rewrites the single-buffer synchronous K loop. The async_dma
    ping-pong and the unroll_k double-buffered loop are separate bodies that
    never reach it, so accepting the flag there would only rename a kernel
    whose code it does not change. Shared by ``validate`` and
    ``is_valid_wgrad_spec`` so the hard and soft gates cannot drift apart.
    """
    if not spec.prefetch_addr:
        return ""
    if spec.async_dma:
        return (
            "prefetch_addr is not supported with async_dma: the direct "
            "global->LDS ping-pong has its own K loop"
        )
    if spec.unroll_k:
        return (
            "prefetch_addr is not supported with unroll_k: the double-buffered "
            "K loop has its own address schedule"
        )
    return ""


def _register_prefetch_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.register_prefetch`` cannot be honoured, or ``""`` if it can.

    The flag only changes the ``pipeline="compv3"`` body, and only together
    with ``prefetch_addr``; accepting it anywhere else would tag a
    byte-identical kernel under a new name. Shared by ``validate`` and
    ``is_valid_wgrad_spec`` so the hard and soft gates cannot drift apart.
    """
    if not spec.register_prefetch:
        return ""
    if not spec.prefetch_addr:
        return "register_prefetch requires prefetch_addr=True"
    if spec.pipeline != "compv3":
        return (
            f"register_prefetch requires pipeline='compv3'; got "
            f"pipeline={spec.pipeline!r}"
        )
    return ""


def _prefetch_global_regs_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.prefetch_global_regs`` cannot be honoured, or ``""`` if it can.

    The flag rewrites the plain single-buffer synchronous K loop; together
    with ``unroll_k`` it builds the overlapped two-buffer loop instead (the
    next tile's loads, and its LDS stores between the MFMAs of this one). The
    async_dma ping-pong and the prefetch_addr carried-offset loop are
    separate bodies that never reach it, so accepting the flag there would
    only rename a kernel whose code it does not change. Shared by ``validate`` and ``is_valid_wgrad_spec`` so the
    hard and soft gates cannot drift apart.
    """
    if not spec.prefetch_global_regs:
        return ""
    if spec.async_dma:
        return (
            "prefetch_global_regs is not supported with async_dma: the direct "
            "global->LDS ping-pong has its own K loop"
        )
    if spec.prefetch_addr:
        return (
            "prefetch_global_regs is not supported with prefetch_addr: the "
            "carried-offset K loop has its own schedule"
        )
    chunks = _sync_staged_chunks(spec)
    if chunks is not None:
        for operand, n in zip("AB", chunks):
            if n > _PGR_MAX_STAGED_CHUNKS:
                return (
                    f"prefetch_global_regs carries at most {_PGR_MAX_STAGED_CHUNKS} "
                    f"global loads per thread per operand; the {operand} tile "
                    f"needs {n} (use a wider vector or a smaller tile)"
                )
    return ""


def wgrad_uniform_k_decode_problem_reason(tile_k: int, problem) -> Optional[str]:
    """Why a ``uniform_k_decode`` wgrad kernel of K tile ``tile_k`` cannot serve
    ``problem``, or ``None``.

    The per-tile decode lets a K tile cross at most one output row: every row
    of a tile sits on the tile base's output row or the next one, so the
    problem needs ``Wo >= tile_k``. A narrower output would map rows two or
    more apart onto the next row (a wrong dW), and under ``x_halo_image`` the
    loader has no bounds mask left to contain the wrong address. The binary
    takes N and the extents as kernargs, so the check runs against the problem
    actually launched, at every place that admits a kernel to a problem:
    :meth:`WgradConvSpec.validate` and :func:`is_valid_wgrad_spec` (the spec's
    own problem), :func:`kernels.conv.kernel_identity.identity_supports_problem`
    (a cached binary against a request) and the launch plan of the benchmark
    (``_cached_bind``). The C++ mirror is
    ``rocke_wgrad_uniform_k_decode_serves``.

    A K tile that crosses a batch boundary needs no extra rule: the next row
    of the last output row of image n is the first row of image n + 1, which
    the ``n`` carry of the tile decode (and, with ``x_halo_image``, the
    ``ho`` / ``do`` carry steps) addresses.
    """
    wo = int(problem.Wo)
    if wo < tile_k:
        return f"uniform_k_decode needs Wo >= tile_k; Wo={wo}, tile_k={tile_k}"
    return None


def _uniform_k_decode_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.uniform_k_decode`` cannot be honoured, or ``""`` if it can.

    The per-tile decode replaces the implicit-GEMM dY / X descriptors of the
    synchronous wave64 loaders. The pointwise flat addressing, the group-merged
    channel decode, stream-K's per-item K ranges and the async loaders do not
    take those descriptors, so the flag would only rename their kernels. A K
    tile may cross at most one output row, so the problem needs Wo >= tile_k.
    Shared by ``validate`` and ``is_valid_wgrad_spec``.
    """
    if not spec.uniform_k_decode:
        return ""
    if spec.problem.is_pointwise:
        return "uniform_k_decode does not apply to the pointwise flat addressing"
    if spec.group_merge > 1:
        return "uniform_k_decode is not supported with group_merge > 1"
    if spec.streamk != "off":
        return "uniform_k_decode is not supported with stream-K"
    if spec.async_dma:
        return "uniform_k_decode is not supported with async_dma"
    if spec.wave_size != 64:
        return "uniform_k_decode is implemented for the wave64 MFMA loaders only"
    return wgrad_uniform_k_decode_problem_reason(spec.tile_k, spec.problem) or ""


# Targets whose wgrad kernels can walk their tiles XCD-contiguous
# (WgradConvSpec.xcd_tile_order), and the XCD count of each. Evaluated on
# gfx950 only. Mirrors ROCKE_WGRAD_XCD_TILE_ORDER_ARCH.
_WGRAD_XCD_TILE_ORDER_ARCHES = {"gfx950": 8}


def _xcd_tile_order_conflict(spec: "WgradConvSpec", arch: Optional[str] = None) -> str:
    """Why ``spec.xcd_tile_order`` cannot be honoured, or ``""`` if it can.

    ``validate`` calls it arch-free, ``is_valid_wgrad_spec`` with the arch.
    """
    if not spec.xcd_tile_order:
        return ""
    if spec.streamk != "off":
        return "xcd_tile_order is not supported with stream-K (its own tile walk)"
    if spec.chiplet_swizzle:
        return "xcd_tile_order and chiplet_swizzle both remap the tile grid"
    if arch is not None and arch not in _WGRAD_XCD_TILE_ORDER_ARCHES:
        return f"xcd_tile_order is evaluated on {sorted(_WGRAD_XCD_TILE_ORDER_ARCHES)} only"
    return ""


def _zero_flag_conflict(spec: "WgradConvSpec", arch: Optional[str] = None) -> str:
    """Why ``spec.zero_flag`` cannot be honoured, or ``""`` if it can.

    ``validate`` calls it arch-free, ``is_valid_wgrad_spec`` with the arch.
    """
    if not spec.zero_flag:
        return ""
    if spec.split_k == 1:
        return "zero_flag clears dW for the atomic split-K reduction; split_k is 1"
    if spec.two_stage:
        return "zero_flag is the atomic split-K reduction; two_stage folds a workspace"
    if spec.streamk != "off":
        return "zero_flag is not supported with stream-K"
    if spec.data.dtype_d != "fp32":
        return f"zero_flag needs an fp32 dW (got dtype_d={spec.data.dtype_d!r})"
    if spec.group_merge > 1:
        return "zero_flag is not supported with group_merge"
    if spec.xcd_tile_order or spec.chiplet_swizzle:
        return (
            "zero_flag needs the plain launch order: slice 0 of a tile must "
            "precede the slices that wait for it"
        )
    if spec.wave_size != 64 or (
        arch is not None and arch not in _WGRAD_ZERO_FLAG_ARCHES
    ):
        return f"zero_flag is evaluated on {sorted(_WGRAD_ZERO_FLAG_ARCHES)} (wave64 MFMA) only"
    return ""


# Targets whose split-K wgrad kernels can clear dW in-kernel
# (WgradConvSpec.zero_flag). Mirrors ROCKE_WGRAD_ZERO_FLAG_ARCH.
_WGRAD_ZERO_FLAG_ARCHES = ("gfx950",)


def wgrad_zero_flag_workspace_nbytes(problem, tile_m: int, tile_n: int) -> int:
    """Bytes of the ``zf_flags`` buffer of a ``zero_flag`` kernel.

    One pair of i32 ready words per output tile, ``(group, m tile, n tile)``
    with the N tile fastest. The buffer is never cleared: a launch passes a
    token pair ``(zf_tok_lo, zf_tok_hi)`` that differs from the pair of the
    previous launch on the same buffer, and slice 0 of each tile writes it
    after clearing the tile. A waiting slice proceeds once both words hold
    the launch's pair, so stale words from any earlier launch never match;
    an unrelated value matches only if it equals the 64-bit pair (pick the
    high word at random per process so that no data pattern lands on it).
    """
    return (
        max(1, problem.groups)
        * -(-_wg_M(problem) // tile_m)
        * -(-_wg_N(problem) // tile_n)
        * 8
    )


class ZeroFlagLaunchRefused(RuntimeError):
    """A ``zero_flag`` launch the handshake cannot make safe (see
    :class:`ZeroFlagBuffer`): a graph capture, or a second stream."""


_ZF_MASK64 = (1 << 64) - 1


class ZeroFlagTokenCounter:
    """Monotonic 64-bit launch-token counter of one ready-word buffer.

    A token is the pair ``(zf_tok_lo, zf_tok_hi)`` = the low and high words of
    the counter value. Every :meth:`take` advances the counter, so no two
    tokens drawn from one counter are equal until it wraps after 2**64 draws,
    and consecutive launches on the buffer always differ -- the property the
    handshake needs: a waiting slice proceeds once both ready words equal the
    launch's token, so a word left by the previous launch must never match.
    The start is random (and never zero), so a buffer that holds some data
    pattern, or words of another process, does not match the first token
    either, save by a 2**-64 coincidence. Thread-safe.
    """

    def __init__(self) -> None:
        import secrets
        import threading

        self._lock = threading.Lock()
        self._value = secrets.randbits(64) | (1 << 32)

    def take(self, n: int = 1) -> List[Dict[str, int]]:
        def _i32(v: int) -> int:
            v &= 0xFFFFFFFF
            return v - (1 << 32) if v >= (1 << 31) else v

        out = []
        with self._lock:
            for _ in range(n):
                self._value = (self._value + 1) & _ZF_MASK64 or 1
                out.append(
                    {
                        "zf_tok_lo": _i32(self._value),
                        "zf_tok_hi": _i32(self._value >> 32),
                    }
                )
        return out


class ZeroFlagBuffer:
    """The ready words (``zf_flags``) of ``zero_flag`` launches, with the
    launch contract the in-kernel handshake rests on.

    The kernel treats ``zf_flags[w] == token`` as proof that slice 0 of the
    tile has stored its zeros. That holds only if:

    1. **Size.** The buffer holds one pair of i32 words per output tile
       (:func:`wgrad_zero_flag_workspace_nbytes`, 8 bytes; at least two words
       per tile). A smaller buffer makes tiles share or overrun words:
       ``__init__`` refuses it.
    2. **Unique tokens.** Every launch on the buffer carries a token that
       differs from the previous launch's: :meth:`tokens` draws them from the
       buffer's own monotonic 64-bit counter (:class:`ZeroFlagTokenCounter`).
       A launch that replays an earlier token -- a captured graph replayed
       with frozen kernargs, a packed argument buffer launched twice in a
       row -- lets the waiting slices see the previous launch's words, skip
       the wait and run their atomics before or during slice 0's zero stores:
       partial sums are lost silently. Pre-packed launches are safe only if
       they alternate between at least two distinct tokens on one stream.
       :meth:`check_launch` refuses a launch on a stream that is being
       captured.
    3. **One launch in flight.** Two launches in flight at once must not
       share the buffer (the later token overwrites the earlier one before
       its waiters read it: a hang). The buffer is bound to the first stream
       it is launched on and :meth:`check_launch` refuses any other.
    4. **Dispatch order.** Slice 0 of a tile has a lower linear workgroup id
       than the tile's other slices and waits on nothing; the waiters only
       spin. Forward progress needs the hardware to dispatch workgroups in
       increasing id order on each XCD, not co-residency. This is why the
       tile remaps (``xcd_tile_order``, ``chiplet_swizzle``), stream-K and
       group merging are refused (:func:`_zero_flag_conflict`).
    """

    def __init__(self, ptr, nbytes: int, required_nbytes: int) -> None:
        if required_nbytes < 8 or required_nbytes % 8:
            raise ValueError(
                f"zero_flag ready-word buffer needs two i32 words per tile; the "
                f"launch asks for {required_nbytes} bytes"
            )
        if nbytes < required_nbytes or nbytes % 4:
            raise ValueError(
                f"zero_flag ready-word buffer holds {nbytes} bytes; the launch's "
                f"tiles need {required_nbytes} (two i32 words per tile)"
            )
        self.ptr = ptr
        self.nbytes = nbytes
        self.required_nbytes = required_nbytes
        self._counter = ZeroFlagTokenCounter()
        self._stream = None

    def tokens(self, n: int = 1) -> List[Dict[str, int]]:
        """``n`` fresh launch tokens for this buffer."""
        return self._counter.take(n)

    def check_launch(self, stream, capturing: bool = False) -> None:
        """Refuse a launch the handshake cannot make safe: on a stream that is
        being captured into a graph (``capturing``), or on another stream than
        the one the buffer was first launched on."""
        if capturing:
            raise ZeroFlagLaunchRefused(
                "zero_flag launch on a stream that is being captured: a replay "
                "reuses the captured token, so the waiting slices could run "
                "their atomics before the clear; launch it outside the capture"
            )
        if self._stream is None:
            self._stream = stream
        elif self._stream != stream:
            raise ZeroFlagLaunchRefused(
                "zero_flag ready words are bound to one stream; a launch on "
                "another stream could be in flight with the first one and "
                "overwrite its token"
            )


_PROCESS_ZF_COUNTER: Optional[ZeroFlagTokenCounter] = None


def zero_flag_tokens(
    n: int, buffer: Optional[ZeroFlagBuffer] = None
) -> List[Dict[str, int]]:
    """``n`` launch tokens for ``zero_flag`` kernels: ``zf_tok_lo`` / ``zf_tok_hi``.

    With a ``buffer`` the tokens come from that buffer's own counter
    (:meth:`ZeroFlagBuffer.tokens`), the form every launch helper uses; without
    one they come from a process-wide :class:`ZeroFlagTokenCounter`, which also
    never repeats a token within the process. Both are signed i32 kernargs.

    Callers must draw a token for every launch: a launch that replays an
    earlier launch's token on the same ready words (a captured graph replayed
    with frozen kernargs, one packed argument buffer launched twice in a row)
    lets the waiting slices skip the wait and race the clear. And two
    launches in flight at the same time must not share a ready-word buffer:
    the later token can overwrite the earlier one before its waiters read it.
    See :class:`ZeroFlagBuffer` for the whole contract.
    Shared by the wgrad and dgrad (DgradConvSpec.zero_flag) kernels.
    """
    global _PROCESS_ZF_COUNTER
    if buffer is not None:
        return buffer.tokens(n)
    if _PROCESS_ZF_COUNTER is None:
        _PROCESS_ZF_COUNTER = ZeroFlagTokenCounter()
    return _PROCESS_ZF_COUNTER.take(n)


# The register-prefetch loop carries every global load of the next tile as a
# loop value. The C++ engine stages them in ROCKE_CTL_MAX_VECS_PER_THREAD slots
# per operand (helper_rocke.helpers.loads.h); both engines refuse more.
_PGR_MAX_STAGED_CHUNKS = 32


def _sync_staged_chunks(spec: "WgradConvSpec") -> Optional[Tuple[int, int]]:
    """The (A, B) global loads per thread of the synchronous tile loaders.

    The same widths the builder picks for ``a_sync_loader`` / ``b_sync_loader``
    when async_dma is off: the free-axis width along the row on an M-outer
    tile (scalar when no width above 1 fits), along the column on a K-outer
    one. ``None`` when the tile admits no width at all; the builder reports
    that itself.
    """
    p = spec.merged_problem
    threads = spec.block_size
    caps = (
        _wgrad_free_axis_vec(p.kpg, spec.data.dtype_a, spec.vector_size_a),
        _wgrad_free_axis_vec(p.cpg, spec.data.dtype_b, spec.vector_size_b),
    )
    chunks = []
    for free, cap in zip((spec.tile_m, spec.tile_n), caps):
        try:
            if spec.lds_k_outer:
                vec = CoalescedTileLoader.choose_vec(
                    tile_rows=spec.tile_k,
                    tile_cols=free,
                    block_size=threads,
                    max_vec=cap,
                    vector_axis="col",
                )
            else:
                vec = CoalescedTileLoader.choose_vec(
                    tile_rows=free,
                    tile_cols=spec.tile_k,
                    block_size=threads,
                    max_vec=cap,
                    vector_axis="row",
                )
        except ValueError:
            return None
        chunks.append(free * spec.tile_k // (vec * threads))
    return chunks[0], chunks[1]


# Group-merge degrees the merged-tile index math is written for. Powers of two
# keep the group split (`m // kpg`, `(n // cpg) % Gm`) and the diagonal test to
# shifts and an xor; CK constrains its own Gm to the same set.
_GROUP_MERGE_DEGREES = (2, 4, 8, 16, 32, 64)


def _gm_coord_splitter(b: IRBuilder, p: ConvProblem, gm: int):
    """Return ``(split, c_zero)`` for decomposing merged accumulator coords.

    Under group merging a tile covers ``Gm`` conv groups on each side, so an
    accumulator element ``(m, n)`` carries an M-side group ``m // kpg`` and an
    N-side group ``(n // cpg) % Gm``. Only the diagonal -- where the two agree
    -- is real work; the rest is the off-diagonal filler the epilogue drops.

    ``split(b_, c_m, c_n)`` returns ``(gm_m, km, gm_n, yx, cc)``: the two group
    indices, the row within the group's dW slab, the filter-spatial index and
    the channel within the group. Every caller needs the same five, and a
    second copy of this arithmetic is how a decompaction bug gets into one
    epilogue and not another.

    The ``kpg``/``cpg`` guards are load-bearing: :class:`IRBuilder` does no
    constant folding, so a div or mod by 1 emits real instructions rather than
    disappearing.

    ``kpg`` and ``cpg`` stay compile-time here, unlike everywhere else in the
    AOT builder, because :func:`wgrad_group_merge_available` only admits
    ``group_merge > 1`` for depthwise (``cpg == kpg == 1``). They are therefore
    a *capability* of the compiled kernel, not a property of the shape it is
    launched on, and the AOT cache filter refuses any problem that disagrees.
    """
    c_gm = b.const_i32(gm)
    c_kpg = b.const_i32(p.kpg)
    c_cpg = b.const_i32(p.cpg)
    c_gm_cpg = b.const_i32(gm * p.cpg)
    c_zero = b.const_i32(0)

    def split(b_: IRBuilder, c_m: Value, c_n: Value):
        gm_m = b_.div(c_m, c_kpg) if p.kpg > 1 else c_m
        km = b_.mod(c_m, c_kpg) if p.kpg > 1 else c_zero
        gm_n = b_.mod(b_.div(c_n, c_cpg) if p.cpg > 1 else c_n, c_gm)
        yx = b_.div(c_n, c_gm_cpg)
        cc = b_.mod(c_n, c_cpg) if p.cpg > 1 else c_zero
        return gm_m, km, gm_n, yx, cc

    return split, c_zero


def _gm_dw_addr_fn(
    b: IRBuilder,
    spec: WgradConvSpec,
    dW_desc,
    gm_group: Value,
):
    """Build a dW ``addr_fn`` for a group-merged tile.

    The accumulator is indexed by merged coords; dW is not merged, so the
    address is rebuilt from true coords while the diagonal test rides along in
    the ``valid`` predicate the epilogue already ANDs into its store guard.
    Off-diagonal elements therefore cost no store at all.
    """
    p = spec.problem
    gm = spec.group_merge
    split, c_zero = _gm_coord_splitter(b, p, gm)
    c_gm = b.const_i32(gm)
    c_kpg = b.const_i32(p.kpg)
    c_cpg = b.const_i32(p.cpg)

    def dw_addr(b_: IRBuilder, m_val: Value, n_val: Value):
        gm_m, km, gm_n, yx, cc = split(b_, m_val, n_val)
        # True conv group, then its row in the global [K, ...] dW slab.
        group_true = b_.add(b_.mul(gm_group, c_gm), gm_m)
        k_out = b_.add(b_.mul(group_true, c_kpg), km) if p.kpg > 1 else group_true
        n_wg = b_.mul(yx, c_cpg) if p.cpg > 1 else yx
        if p.cpg > 1:
            n_wg = b_.add(n_wg, cc)
        off, valid = dW_desc.offset(b_, k_out=k_out, n_wg=n_wg)
        diag = b_.cmp_eq(b_.xor(gm_m, gm_n), c_zero)
        return off, (b_.land(valid, diag) if valid is not None else diag)

    return dw_addr


# Stream-K is MFMA-only: the flag/fence fixup and the per-CTA partial slots
# are validated on these targets.
_STREAMK_ARCHES = ("gfx942", "gfx950")


def wgrad_wmma_split_k_available(arch: str) -> bool:
    """Whether wave32 ``arch`` admits split-K through the WMMA atomic epilogue.

    _emit_wgrad_split_k_epilogue_wmma issues one atomic per accumulator element:
    a scalar f32 add, or a packed ``<2 x dtype>`` add with the value in its half
    and zero in the partner. It builds the pair itself, so it does not need
    cshuffle the way the MFMA path does. It is admitted only where the arch
    catalog marks those float global atomics as run on a device
    (``MemoryCapabilities.has_global_float_atomic_add``); the C++ validator reads
    the same flag.
    """
    from rocke.core.arch import ArchTarget

    return ArchTarget.from_gfx(arch).memory.has_global_float_atomic_add


def _kouter_pad(spec: "WgradConvSpec") -> int:
    """Row pad (elements) of the 16-bit K-outer LDS tile.

    8 spreads the transpose read's row groups across banks (see the builder).
    The gfx9 direct load (``buffer_load_lds``) deposits lane-contiguous packed
    bytes and cannot skip a pad, so its async path uses 0. The gfx1250 async
    copy writes a per-lane LDS address and keeps the bank-friendly pad.
    The fp32 K-outer tile takes its pads from :func:`_kouter_fp32_pad`.
    """
    return 0 if spec.async_dma and spec.wave_size == 64 else 8


# fp32 MFMA atoms (m, n, k) whose A/B fragment is one element per lane, so a
# K-outer tile feeds them with a plain read at (k, free).
_KOUTER_FP32_ATOMS = frozenset({(16, 16, 4), (32, 32, 2)})
# The gfx950 TF32 (BF16x3) atoms: fp32 fragments of 8 along k, read on a
# K-outer tile as 8 single-element reads.
_KOUTER_TF32_ATOMS = frozenset({(32, 32, 16), (16, 16, 32)})


def _kouter_plain_read(spec: "WgradConvSpec") -> bool:
    """Whether a K-outer spec reads its fragments without a transpose.

    True for fp32 storage (fp32 or TF32 math): the fragment is read in place
    down ``k`` at its free-axis column -- one read for the one-element fp32
    atoms, one per element for the TF32 atoms. The 16-bit K-outer tile needs
    the transpose read instead.
    """
    return spec.data.dtype_a == "fp32" and spec.data.dtype_b == "fp32"


def _kouter_storage_pad(spec: "WgradConvSpec", tile_mn: int, warp_tile_mn: int) -> int:
    """Row pad of an fp32-storage K-outer tile: :func:`_kouter_fp32_pad` for
    fp32 math, 0 for TF32 read in place (its 8-row fragments meet every
    stride alike), and for the pre-split TF32 tile (:func:`_wgrad_tf32_presplit`)
    the transpose read's pad (:data:`_PRESPLIT_KOUTER_PAD`)."""
    if _wgrad_tf32_presplit(spec):
        return _PRESPLIT_KOUTER_PAD
    return 0 if spec.data.is_tf32 else _kouter_fp32_pad(tile_mn, warp_tile_mn)


# Row pad (fp32 elements) of the pre-split TF32 K-outer tiles. Mirrors
# ROCKE_WGRAD_PRESPLIT_KOUTER_PAD. A bf16 row holds both halves, 2 * (tile_mn
# + pad) elements, so its stride is 4 * (tile_mn + pad) bytes. One 32-lane
# phase of the 32-wide atom's transpose read covers four consecutive K rows
# of 64 bytes each, which land in four distinct 64-byte bank groups (of the
# 256-byte bank period) when the stride is 64 modulo 128 bytes: a pad of 16
# for every tile width that is a multiple of 32. The 16-wide atom's phase
# holds two groups of four rows eight rows apart, which no row stride keeps
# apart; it stays two-way at this pad as at the previous one (8).
_PRESPLIT_KOUTER_PAD = 16


def _wgrad_tf32_presplit(spec: "WgradConvSpec") -> bool:
    """Whether a TF32 wgrad kernel stages its K-outer tiles pre-split.

    Each fp32 element is split into its BF16x3 ``big`` / ``small`` halves once,
    on the LDS store (the shared ``_tf32_presplit_*`` helpers), instead of in
    every wave's fragment read: both K-outer tiles hold, per K row, ``big`` at
    columns ``[0, S)`` and ``small`` at ``[S, 2 S)`` (``S`` the fp32 row stride)
    in the fp32 tile's bytes, and the MFMA phase reads both halves with the
    16-bit transpose read and issues the three physical BF16 MFMAs. The
    register-staged loops only (the plain and carried-offset ones, and the
    register-prefetch loop in its overlapped ``unroll_k`` form, which splits
    the next tile between the MFMAs): not the async direct load nor the
    single-buffer register-prefetch loop. A K-outer TF32 spec is
    gfx950 wave64, where TF32 is the BF16x3 emulation. Mirrors
    ``rocke_wgrad_tf32_presplit``.
    """
    return (
        spec.data.is_tf32
        and spec.lds_k_outer
        and spec.wave_size == 64
        and not spec.async_dma
        and (not spec.prefetch_global_regs or spec.unroll_k)
    )


def _wgrad_tf32_global_presplit_reason(spec: "WgradConvSpec") -> str:
    """Why ``spec.tf32_global_presplit_{a,b}`` cannot be honoured, or ``""``.

    A pre-split operand is consumed by the pre-split K-outer LDS store
    (:func:`_wgrad_tf32_presplit`), so the kernel must stage pre-split tiles:
    TF32 compute on the K-outer wave64 tile with register-staged loads. Mirrors
    ``rocke_wgrad_tf32_global_presplit_reason``.
    """
    if not (spec.tf32_global_presplit_a or spec.tf32_global_presplit_b):
        return ""
    if not spec.data.is_tf32:
        return "tf32_global_presplit needs TF32 compute"
    if not _wgrad_tf32_presplit(spec):
        return (
            "tf32_global_presplit needs the pre-split K-outer TF32 tiles "
            "(lds_k_outer, wave64, register-staged loads: not async_dma nor the "
            "single-buffer register-prefetch loop)"
        )
    return ""


def _wgrad_x_halo_reason(spec: "WgradConvSpec") -> str:
    """Why ``spec.x_halo_image`` cannot be honoured, or ``""``. The halo image
    is read by the uniform-decode loader only. Mirrors
    ``rocke_wgrad_x_halo_reason``."""
    if not spec.x_halo_image:
        return ""
    if not spec.uniform_k_decode:
        return "x_halo_image needs uniform_k_decode"
    return ""


def tf32_global_presplit_groups(
    spec: "WgradConvSpec",
) -> Tuple[Optional[int], Optional[int]]:
    """``(group_a, group_b)``: the chunk width of the pre-split image each
    operand of ``spec`` reads (A = dY, B = X; the K-outer loader's vector
    width along the channel axis), ``None`` for an operand that is not
    pre-split. The pre-pass must write the image with this group."""
    p = spec.merged_problem
    caps = (
        _wgrad_free_axis_vec(p.kpg, spec.data.dtype_a, spec.vector_size_a),
        _wgrad_free_axis_vec(p.cpg, spec.data.dtype_b, spec.vector_size_b),
    )
    return _wgrad_gps_groups(
        (spec.tf32_global_presplit_a, spec.tf32_global_presplit_b),
        (spec.tile_m, spec.tile_n),
        spec.tile_k,
        spec.block_size,
        caps,
    )


# Fewest filter taps per input element (Z*Y*X over the stride volume) at which
# a wgrad binary on TF32 global pre-split operands is offered. The kernel
# splits an X element once per tap that reads it (and per M tile), the
# pre-pass once per launch at the cost of one more pass over the tensor:
# 3x3x3 stride 1 (27) pays; 3x3 stride 1 (9), any stride-2 filter and the
# 1x1 layers do not.
WGRAD_GPS_MIN_TAPS_PER_ELEMENT = 16


def wgrad_tf32_global_presplit_problem_reason(problem) -> Optional[str]:
    """Why a wgrad binary on TF32 global pre-split operands is not offered
    for ``problem``, or ``None``: too few filter taps read each input element
    (:data:`WGRAD_GPS_MIN_TAPS_PER_ELEMENT`)."""
    taps = problem.Y * problem.X
    stride = problem.sH * problem.sW
    if problem.is_3d:
        taps *= problem.Z
        stride *= problem.sD
    if taps < WGRAD_GPS_MIN_TAPS_PER_ELEMENT * stride:
        return (
            f"tf32_global_presplit wgrad needs >= "
            f"{WGRAD_GPS_MIN_TAPS_PER_ELEMENT} filter taps per input element; "
            f"problem has {taps}/{stride}"
        )
    return None


def tf32_global_presplit_identity_groups(ident) -> Tuple[Optional[int], Optional[int]]:
    """:func:`tf32_global_presplit_groups` of an AOT wgrad identity: its load
    widths are the recorded ``vector_size_a`` / ``_b`` caps, narrowed to what
    the K-outer tile spreads evenly over the block (a 32-wide dY tile over 512
    threads loads 2-wide), exactly as the builder picks them."""
    return _wgrad_gps_groups(
        (ident.tf32_global_presplit_a, ident.tf32_global_presplit_b),
        (ident.tile_m, ident.tile_n),
        ident.tile_k,
        ident.warp_m * ident.warp_n * ident.wave_size,
        (ident.vector_size_a, ident.vector_size_b),
    )


def _wgrad_gps_groups(flags, frees, tile_k, threads, caps):
    return tuple(
        (
            CoalescedTileLoader.choose_vec(
                tile_rows=tile_k,
                tile_cols=free,
                block_size=threads,
                max_vec=cap,
                vector_axis="col",
            )
            if flag
            else None
        )
        for flag, free, cap in zip(flags, frees, caps)
    )


class _PresplitStores:
    """A sync tile loader whose LDS stores split each fp32 element into its
    BF16x3 halves (``big`` at ``[row, col]``, ``small`` ``small_col`` columns to
    the right); everything else is the wrapped loader's. With ``pre_split``
    the operand is a pre-split image and the store takes the halves apart."""

    def __init__(self, loader, small_col: int, pre_split: bool = False) -> None:
        self._loader = loader
        self._small_col = small_col
        self._pre_split = pre_split

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def store_lds(self, b, *, smem_dst, staged) -> None:
        for row, col, v in staged:
            _tf32_presplit_store(
                b,
                smem_dst,
                row,
                col,
                v,
                self._loader.load_vec,
                self._small_col,
                pre_split=self._pre_split,
            )

    def load(self, b, *, tid, smem_dst, descriptor, rsrc=None, ptr=None) -> None:
        staged = self._loader.load_global(
            b, tid=tid, descriptor=descriptor, rsrc=rsrc, ptr=ptr
        )
        self.store_lds(b, smem_dst=smem_dst, staged=staged)


def _kouter_fp32_pad(tile_mn: int, warp_tile_mn: int) -> int:
    """Row pad (elements) of one fp32 K-outer operand tile.

    An fp32 MFMA lane reads one dword at ``k * stride + mn``. ``ds_read_b32``
    serves a wave in two 32-lane phases whose addresses conflict modulo 32
    dwords. The 32-wide atom puts 32 consecutive ``mn`` of one ``k`` row in a
    phase, which no stride can make conflict, so it takes no pad. The 16-wide
    atom puts two ``k`` rows of 16 in a phase: they share no bank when the row
    stride is 16 modulo 32. The pad is the smallest one that makes it so; it is
    a multiple of 4 elements, so every row stays 16-byte aligned for the
    ``ds_write_b128`` store.
    """
    if warp_tile_mn != 16:
        return 0
    return (16 - tile_mn) % 32


def _wgrad_free_axis_vec(chan: int, dtype: str, override: Optional[int] = None) -> int:
    """Auto free-axis load width, clamped by an explicit spec override.

    ``vector_size_a`` / ``vector_size_b`` are a cap, not a replacement: a wider
    request than the channel run allows would read across a stride-1 boundary
    (wrong data), so the divisibility rule still wins. The forward and dgrad
    instances honour the same two fields; wgrad was the only conv family that
    declared and ignored them.
    """
    widths = (8, 4, 2, 1) if dtype != "fp32" else (4, 2, 1)
    auto = next(v for v in widths if chan % v == 0)
    return auto if override is None else min(auto, override)


def _wmma_async_vecs(spec: "WgradConvSpec") -> Tuple[int, int]:
    """The (A, B) K-outer chunk widths the gfx1250 async loader issues.

    The same choose_vec the synchronous K-outer loader makes, so the async and
    sync paths load the identical tile partition.
    """
    a_vec = CoalescedTileLoader.choose_vec(
        tile_rows=spec.tile_k,
        tile_cols=spec.tile_m,
        block_size=spec.block_size,
        max_vec=_wgrad_free_axis_vec(spec.problem.kpg, spec.data.dtype_a),
        vector_axis="col",
    )
    b_vec = CoalescedTileLoader.choose_vec(
        tile_rows=spec.tile_k,
        tile_cols=spec.tile_n,
        block_size=spec.block_size,
        max_vec=_wgrad_free_axis_vec(spec.problem.cpg, spec.data.dtype_b),
        vector_axis="col",
    )
    return a_vec, b_vec


def _wmma_async_available(spec: "WgradConvSpec", arch: str) -> Tuple[bool, str]:
    """Whether a wave32 spec can take the gfx1250 async global->LDS K loop.

    gfx1250 has no gfx9 ``buffer_load_lds``; its direct load is the per-lane
    ``global_load_async_to_lds_b{32,64,128}``, which moves 4, 8 or 16 bytes. A
    16-bit chunk therefore needs at least two elements, i.e. an even channel
    run on both operands. The copy carries no buffer-resource range check, so
    out-of-range chunks are zero-filled with a plain LDS store instead.
    """
    from rocke.core.arch import ArchTarget

    if not ArchTarget.from_gfx(arch).memory.has_async_global_lds:
        return (
            False,
            f"WMMA wgrad async_dma needs global_load_async_to_lds (not on {arch})",
        )
    if not spec.lds_k_outer:
        return False, "WMMA wgrad async_dma requires lds_k_outer=True"
    try:
        vecs = _wmma_async_vecs(spec)
    except ValueError as e:
        return False, str(e)
    elem_bytes = 4 if spec.data.dtype_a == "fp32" else 2
    for side, v in zip(("A", "B"), vecs):
        if v * elem_bytes not in (4, 8, 16):
            return False, (
                f"WMMA wgrad async_dma needs a 4/8/16-byte {side} chunk "
                f"(global_load_async_to_lds width); got {v} x {elem_bytes} B"
            )
    return True, "ok"


def wgrad_two_stage_available(arch: str) -> bool:
    """Whether ``arch`` has the two-stage (f32 scratch) split-K wgrad path.

    The scratch-store epilogue decodes the result fragment through the MFMA atom
    on wave64 and through the WMMA result layout (``op.dst_layout()``) on wave32. Its
    f32 scratch adds are global float atomics, so a wave32 target needs the
    same catalog flag as the WMMA split-K atomics
    (:func:`wgrad_wmma_split_k_available`: gfx1250). is_valid_wgrad_spec
    rejects a two-stage spec wherever this is False, so a caller choosing
    between the split paths can ask the same question before it builds.
    """
    family = _wgrad_mma_family(arch)
    if family == "wmma":
        return wgrad_wmma_split_k_available(arch)
    return family == "mma"


_STREAMK_MODES = ("off", "dp_sk", "persistent")
_STREAMK_REDUCTIONS = ("linear", "tree", "atomic", "workspace")


def wgrad_streamk_available(spec: "WgradConvSpec") -> Tuple[bool, str]:
    """Arch-independent stream-K gates, shared by ``validate()`` and
    :func:`is_valid_wgrad_spec` so the two cannot drift apart.

    Stream-K owns the K range and the tile mapping, so every knob that also
    partitions K, remaps tiles, or pipelines the K loop is rejected alongside
    it.
    """
    if spec.streamk not in _STREAMK_MODES:
        return False, (
            f"streamk must be 'off', 'dp_sk' or 'persistent' (got {spec.streamk!r})"
        )
    if spec.streamk == "off":
        return True, "ok"
    if spec.streamk_reduction not in _STREAMK_REDUCTIONS:
        return False, (
            "streamk_reduction must be 'linear', 'tree', 'atomic' or 'workspace' "
            f"(got {spec.streamk_reduction!r})"
        )
    if spec.streamk_ctas == 0 or spec.streamk_ctas < -1:
        return False, f"streamk_ctas must be -1 (auto) or > 0 (got {spec.streamk_ctas})"
    if spec.wave_size != 64:
        return (
            False,
            f"stream-K wgrad is MFMA wave64 only (got wave_size={spec.wave_size})",
        )
    if spec.split_k != 1:
        return False, (
            f"streamk and split_k both partition K_wg; use split_k=1 with streamk "
            f"(got split_k={spec.split_k})"
        )
    if spec.two_stage:
        return False, (
            "two_stage is the split-K scratch path; use "
            "streamk_reduction='workspace' for the stream-K equivalent"
        )
    if spec.async_dma or spec.unroll_k:
        return False, (
            "streamk runs one plain K loop per work item; async_dma/unroll_k "
            "pipeline the K loop across items"
        )
    if spec.prefetch_addr:
        return False, (
            "streamk runs its own K loop per work item; prefetch_addr rewrites "
            "the data-parallel K loop, which stream-K never reaches"
        )
    if spec.prefetch_global_regs:
        return False, (
            "streamk runs its own K loop per work item; prefetch_global_regs rewrites "
            "the data-parallel K loop, which stream-K never reaches"
        )
    if spec.epilogue != "default":
        return False, (
            f"streamk requires epilogue='default' (got {spec.epilogue!r}): the "
            "epilogue runs once per tile inside the stream-K tile loop"
        )
    if spec.chiplet_swizzle:
        return False, (
            "chiplet_swizzle remaps the 2-D tile grid; stream-K decodes its "
            "tiles from a linear CTA index instead"
        )
    if spec.group_merge > 1:
        return False, (
            f"streamk folds conv groups into GEMM-M; use group_merge=1 "
            f"(got {spec.group_merge})"
        )
    if spec.streamk_reduction == "atomic" and spec.data.dtype_d != "fp32":
        return False, (
            f"streamk_reduction='atomic' needs dtype_d='fp32' (got "
            f"{spec.data.dtype_d!r}); use 'linear', 'tree' or 'workspace'"
        )
    if not spec.acc_epilogue.is_identity():
        return False, (
            "streamk supports only the identity acc_epilogue: partial K-sums "
            "are combined after the per-tile accumulation"
        )
    return True, "ok"


# CTAs per CU in the default pool of the stream-K reductions that never wait.
# Each resident CTA streams its own K range, so this is the number of
# independent reduction streams a CU keeps in flight to hide memory latency.
# Counted in CTAs rather than waves: a wider CTA does not add streams. One per
# CU leaves a single stream per CU; past four the CTAs mostly contend for the
# same caches.
_STREAMK_CTAS_PER_CU = 4


def wgrad_streamk_default_ctas(spec: "WgradConvSpec", arch: str) -> int:
    """Default stream-K CTA pool for ``spec`` on ``arch`` (``streamk_ctas=-1``).

    The reductions that never wait on another CTA (``workspace``, ``atomic``)
    are sized for throughput: ``_STREAMK_CTAS_PER_CU`` CTAs per CU. Nothing
    there requires the pool to be resident at once, so a CTA that does not fit
    only runs later.

    ``linear`` and ``tree`` get one CTA per CU: those fixups get slower, not
    faster, with more contributors per tile (the owner folds every partial).
    Their pool need not be resident at once. A CTA waits only on higher-index
    CTAs and publishes its own partial before it waits, so with workgroups
    dispatched in ascending order only the CTAs of the tile straddling the
    dispatch front can wait on one that has not started, and they hold a
    bounded number of slots (one for linear, about one per round for tree).
    """
    return wgrad_streamk_default_pool(spec.streamk_reduction, arch)


def wgrad_streamk_default_pool(reduction: str, arch: str) -> int:
    """:func:`wgrad_streamk_default_ctas` for a bare ``reduction`` name.

    Lets selection policy size the pool a launch will use before any spec
    exists.
    """
    from rocke.helpers.split_k import num_cus as arch_num_cus

    num_cus = arch_num_cus(arch)
    if reduction in ("linear", "tree"):
        return num_cus
    return num_cus * _STREAMK_CTAS_PER_CU


def wgrad_streamk_launch(spec: "WgradConvSpec", *, arch: str = "gfx950"):
    """The :class:`~kernels.common.conv_args.StreamKLaunch` of ``spec``.

    The pool is ``spec.streamk_ctas``, or the arch default for ``-1``. It is
    a launch parameter: the kernel reads the partition it implies from its
    kernargs, so the same binary runs with any pool.
    """
    from kernels.common.conv_args import StreamKLaunch

    if spec.streamk == "off":
        raise ValueError("wgrad_streamk_launch requires streamk != 'off'")
    # Same contract as the validator and the C port (rocke_wgrad_conv_streamk_ctas):
    # -1 is auto, anything else not > 0 is an error rather than the auto pool.
    if spec.streamk_ctas == 0 or spec.streamk_ctas < -1:
        raise ValueError(
            f"streamk_ctas must be -1 (auto) or > 0 (got {spec.streamk_ctas})"
        )
    pool = (
        spec.streamk_ctas
        if spec.streamk_ctas > 0
        else wgrad_streamk_default_ctas(spec, arch)
    )
    return StreamKLaunch(
        pool=pool,
        persistent=spec.streamk == "persistent",
        reduction=spec.streamk_reduction,
    )


def _wgrad_streamk_launch_problem(spec: WgradConvSpec, problem=None) -> ConvProblem:
    """The launch shape, checked against what the kernel baked in.

    One stream-K binary serves any shape that keeps its build-time modes:
    grouping, 2-D/3-D (the kernarg list), pointwise addressing, and channel
    runs at least as wide as the built load/store vectors. Anything else would
    launch the wrong code, so it is rejected rather than silently mis-run.
    """
    built = spec.problem
    if problem is None:
        return built

    def _vec(chan: int, dtype: str, cap: int | None) -> int:
        widths = (8, 4, 2, 1) if dtype != "fp32" else (4, 2, 1)
        auto = next(v for v in widths if chan % v == 0)
        return auto if cap is None else min(auto, cap)

    checks = (
        ("grouping (groups > 1)", built.groups > 1, problem.groups > 1),
        ("is_3d", built.is_3d, problem.is_3d),
        ("is_pointwise", built.is_pointwise, problem.is_pointwise),
    )
    for what, want, got in checks:
        if want != got:
            raise ValueError(
                f"launch problem is incompatible with the built kernel: {what} "
                f"differs (built {want}, launch {got}); build a kernel for this shape"
            )
    # Both X (operand B) and dW (operand D) run along cpg, with their own
    # vector widths, so each check names the operand it guards.
    chans = (
        ("dY", "kpg", built.kpg, problem.kpg, spec.data.dtype_a, spec.vector_size_a),
        ("X", "cpg", built.cpg, problem.cpg, spec.data.dtype_b, spec.vector_size_b),
        ("dW", "cpg", built.cpg, problem.cpg, spec.data.dtype_d, spec.vector_size_c),
    )
    for operand, what, want, got, dtype, cap in chans:
        width = _vec(want, dtype, cap)
        if got % width:
            raise ValueError(
                f"launch problem is incompatible with the built kernel: {what}="
                f"{got} is not a multiple of the built {width}-wide {operand} "
                f"vector ({what}={want}); build a kernel for this shape"
            )
    return problem


def _wgrad_streamk_args(spec: "WgradConvSpec", problem=None):
    from kernels.common.conv_args import ConvArgs

    return ConvArgs.from_problem(
        _wgrad_streamk_launch_problem(spec, problem),
        direction="wgrad",
        tile_m=spec.tile_m,
        tile_n=spec.tile_n,
        tile_k=spec.tile_k,
    )


def wgrad_streamk_partition(
    spec: "WgradConvSpec", *, arch: str = "gfx950", problem=None
):
    """The :class:`~rocke.helpers.streamk.StreamKIterPartition` of a launch.

    ``problem`` is the launch shape and defaults to ``spec.problem``. Output
    tiles are ``ceil(wg_M / tile_m) * groups`` by ``ceil(wg_N / tile_n)``; the
    conv groups fold into GEMM-M per group, so a partial last M tile of one
    group never spills into the next.
    """
    sk = wgrad_streamk_launch(spec, arch=arch)
    return _wgrad_streamk_args(spec, problem).streamk_partition(
        sk.pool, persistent=sk.persistent
    )


def wgrad_streamk_grid(
    spec: "WgradConvSpec", *, arch: str = "gfx950", problem=None
) -> Tuple[int, int, int]:
    """Launch grid of a stream-K wgrad kernel (one-dimensional)."""
    return (wgrad_streamk_partition(spec, arch=arch, problem=problem).grid_size, 1, 1)


def wgrad_streamk_workspace_layout(
    spec: "WgradConvSpec", *, arch: str = "gfx950", problem=None
) -> Tuple[int, int]:
    """``(flags_bytes, partials_bytes)`` of a linear/tree stream-K launch.

    One i32 flag per (stream-K CTA, wave), padded to 256 bytes, then one f32
    tile of partial sums per stream-K CTA. Pass the base as ``sk_flags`` and
    ``base + flags_bytes`` as ``sk_partials``. Only the flag region has to be
    zeroed before each launch; partials are always written before being read.
    """
    if spec.streamk_reduction not in ("linear", "tree"):
        return 0, 0
    part = wgrad_streamk_partition(spec, arch=arch, problem=problem)
    flags_bytes = part.flags_bytes(spec.warp_m * spec.warp_n)
    partials_bytes = part.sk_ctas * spec.tile_m * spec.tile_n * 4
    return flags_bytes, partials_bytes


def wgrad_streamk_workspace_nbytes(
    spec: "WgradConvSpec", *, arch: str = "gfx950", problem=None
) -> int:
    """Device workspace a stream-K wgrad launch needs, in bytes.

    linear/tree: the flag table plus the partial slots. workspace: the
    two-stage f32 scratch (``groups * ws_replicas * wg_M * wg_N * 4``) that the
    Stage 2 reduce kernel consumes. atomic: none.
    """
    if spec.streamk == "off" or spec.streamk_reduction == "atomic":
        return 0
    if spec.streamk_reduction == "workspace":
        p = _wgrad_streamk_launch_problem(spec, problem)
        return p.groups * spec.ws_replicas * _wg_M(p) * _wg_N(p) * 4
    flags_bytes, partials_bytes = wgrad_streamk_workspace_layout(
        spec, arch=arch, problem=problem
    )
    return flags_bytes + partials_bytes


def wgrad_streamk_signature(spec: "WgradConvSpec") -> list:
    """Launch signature of a stream-K wgrad kernel.

    The wgrad conv ABI with the stream-K extras of ``spec``'s reduction: the
    ``ws_ptr``/``ws_bytes`` scratch for ``workspace``, ``sk_flags``/
    ``sk_partials`` for ``linear``/``tree``, then the partition block.
    Binding is positional, as for every AOT conv kernel.
    """
    from kernels.common.conv_abi import conv_args_signature

    return conv_args_signature(
        spec.data.dtype_a,
        direction="wgrad",
        dtype_b=spec.data.dtype_b,
        dtype_d=spec.data.dtype_d,
        is_3d=spec.problem.is_3d,
        streamk=spec.streamk_reduction,
    )


def wgrad_streamk_launch_values(
    spec: "WgradConvSpec",
    dY_ptr: int,
    X_ptr: int,
    dW_ptr: int,
    dY_bytes: int,
    X_bytes: int,
    dW_bytes: int,
    *,
    arch: str = "gfx950",
    problem=None,
    ws_ptr: Optional[int] = None,
    ws_bytes: Optional[int] = None,
    sk_flags: Optional[int] = None,
    sk_partials: Optional[int] = None,
) -> Dict[str, int]:
    """The kernarg ``values`` of a stream-K wgrad launch.

    ``problem`` is the launch shape (default ``spec.problem``); the partition
    block is computed from it and from the pool of
    :func:`wgrad_streamk_launch`.
    """
    return _wgrad_streamk_args(spec, problem).to_launch_values(
        dY_ptr,
        X_ptr,
        dW_ptr,
        dY_bytes,
        X_bytes,
        dW_bytes,
        streamk=wgrad_streamk_launch(spec, arch=arch),
        ws_ptr=ws_ptr,
        ws_bytes=ws_bytes,
        sk_flags=sk_flags,
        sk_partials=sk_partials,
    )


def wgrad_group_merge_available(
    spec: WgradConvSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for ``spec.group_merge``.

    Single source of truth for :meth:`WgradConvSpec.validate` and
    :func:`is_valid_wgrad_spec`. Two copies of a wgrad gate is exactly how the
    dispatcher came to hand the builder a spec the builder then rejected, so
    both delegate here rather than re-deriving.
    """
    gm = spec.group_merge
    if gm == 1:
        return True, "ok"
    if gm not in _GROUP_MERGE_DEGREES:
        return False, (
            f"group_merge must be 1 or one of {_GROUP_MERGE_DEGREES}; got {gm}"
        )
    p = spec.problem
    if p.groups % gm != 0:
        return False, (
            f"group_merge {gm} does not divide groups {p.groups}: a workgroup "
            f"would own a partial group"
        )
    if p.cpg != 1 or p.kpg != 1:
        return False, (
            f"group_merge is implemented for depthwise only (cpg == kpg == 1); "
            f"got cpg={p.cpg} kpg={p.kpg}. The merged index math is correct for "
            f"wider groups but is not covered, so it is gated off."
        )
    if spec.wave_size != 64:
        return False, (
            f"group_merge is MFMA-only (wave_size 64); got wave_size="
            f"{spec.wave_size}"
        )
    # Merging and split-K fix different things -- merging widens the loads and
    # divides the grid by Gm, split-K multiplies the grid back -- so they
    # compose, and the best depthwise configuration generally uses both. What a
    # merged tile cannot use is the packed-atomic split-K epilogue: it has no
    # way to drop an off-diagonal group pair, so it would accumulate garbage
    # into a live dW element instead of skipping the store. Route split-K
    # through two-stage, whose scratch atomic carries the mask.
    _effective_two_stage = spec.two_stage and spec.split_k > 1
    if spec.split_k > 1 and not _effective_two_stage:
        return False, (
            f"group_merge with split_k={spec.split_k} needs the two-stage path "
            f"(two_stage=True); the packed-atomic split-K epilogue cannot drop "
            f"off-diagonal group pairs"
        )
    # The merged GEMM must fit one tile, or a tile would straddle group pairs
    # the diagonal mask cannot separate. Mirrors CK's GemmM <= MPerBlock &&
    # GemmN <= NPerBlock gate.
    if spec.grid_M > spec.tile_m:
        return False, (
            f"merged GEMM-M {spec.grid_M} (kpg*{gm}) exceeds tile_m {spec.tile_m}"
        )
    if spec.grid_N > spec.tile_n:
        return False, (
            f"merged GEMM-N {spec.grid_N} (Z*Y*X*cpg*{gm}) exceeds tile_n "
            f"{spec.tile_n}"
        )
    return True, "ok"


def is_valid_wgrad_spec(spec: WgradConvSpec, arch: str = "gfx950") -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for ``spec`` on ``arch``.

    Checks geometry divisibility, block-size cap, MMA-atom availability, and
    LDS budget — the same gates as the forward :func:`~.conv_implicit_gemm.is_valid_spec`
    but applied to the wgrad GEMM dimensions (M=K, N=Y*X*C, K_red=N*Ho*Wo).
    """
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)

    # First: a TF32 spelling mix-up would otherwise be sized as a 2-byte dtype
    # by the vector-width and LDS gates below.
    _tf32_why = _wgrad_tf32_reason(spec, arch)
    if _tf32_why:
        return False, _tf32_why

    _gm_ok, _gm_why = wgrad_group_merge_available(spec, arch)
    if not _gm_ok:
        return False, _gm_why

    if spec.tile_m % (spec.warp_m * spec.warp_tile_m):
        return False, "tile_m not divisible by warp_m * warp_tile_m"
    if spec.tile_n % (spec.warp_n * spec.warp_tile_n):
        return False, "tile_n not divisible by warp_n * warp_tile_n"
    if spec.tile_k % spec.warp_tile_k:
        return False, "tile_k not divisible by warp_tile_k"
    if spec.block_size > target.max_threads_per_block:
        return False, (
            f"block_size {spec.block_size} > {target.max_threads_per_block} "
            f"(hardware cap) on {arch}"
        )
    if (
        spec.vector_size_c is not None
        and spec.vector_size_c > 1
        and spec.epilogue == "default"
    ):
        return False, (
            f"default epilogue is not supported with vector size c: {spec.vector_size_c}"
        )
    _why = vector_width_reason(
        (
            ("a", spec.vector_size_a, spec.data.dtype_a),
            ("b", spec.vector_size_b, spec.data.dtype_b),
            ("c", spec.vector_size_c, spec.data.dtype_d),
        )
    )
    if _why is not None:
        return False, _why

    family = "wmma" if target.wave_size == 32 else "mma"
    if spec.wave_size != target.wave_size:
        return False, (
            f"spec wave_size {spec.wave_size} != {arch} wave_size {target.wave_size}"
        )
    if spec.streamk != "off" and arch not in _STREAMK_ARCHES:
        return False, (
            f"stream-K wgrad supports only {', '.join(_STREAMK_ARCHES)} "
            f"(got {arch})"
        )
    _sk_ok, _sk_why = wgrad_streamk_available(spec)
    if not _sk_ok:
        return False, _sk_why

    sk = spec.split_k
    if sk < -1 or sk == 0:
        return False, f"split_k must be -1 (auto), 1, or >1 (got {sk})"
    # Mirror of validate(): two_stage has nothing to reduce at split_k == 1.
    # Without this the public predicate blesses a spec that then raises inside
    # the builder's spec.validate() call.
    if spec.two_stage and sk == 1:
        return False, (
            "two_stage=True requires split_k > 1 (or split_k=-1 for auto); "
            "with split_k=1 there is nothing to reduce and two_stage is a no-op"
        )
    if spec.ws_replicas < 1:
        return False, (
            f"ws_replicas must be >= 1 (got {spec.ws_replicas}); it is the "
            f"number of scratch slabs a group's K-slices spread over"
        )
    # -1 = auto: resolved at build time; always valid at the spec-check stage.
    _is_atomic = sk > 1
    # Mirrors the builder's `_is_two_stage`: two-stage applies whenever the
    # reduction is split. See the matching comment in WgradConvSpec.validate().
    _effective_two_stage = spec.two_stage and _is_atomic
    # The two-stage scratch-atomic epilogue decodes the WMMA result through
    # op.dst_layout() and the MFMA one through the atom; its f32 scratch adds need
    # the arch's float global atomics on wave32 (wgrad_two_stage_available).
    # Reject it here, where every pre-filter (dispatch support(), the sweep
    # drivers, benchmarks) can see it.
    if _effective_two_stage and not wgrad_two_stage_available(arch):
        return False, (
            f"two-stage wgrad on WMMA needs validated float global atomics "
            f"(has_global_float_atomic_add; got {arch}): the scratch epilogue "
            f"adds f32 partials atomically"
        )
    # WMMA split-K is enabled for every dW dtype where the arch catalog marks
    # the float global atomics as run on a device.
    if _is_atomic and family == "wmma" and not wgrad_wmma_split_k_available(arch):
        return False, (
            f"WMMA split_k atomic is enabled only on arches with validated float "
            f"global atomics (has_global_float_atomic_add; got {arch})"
        )
    _needs_atomic = _is_atomic and not _effective_two_stage
    if _needs_atomic and spec.data.dtype_d not in ("fp32", "bf16", "fp16"):
        return False, (
            f"split_k atomic requires dtype_d in fp32/bf16/fp16 "
            f"(got {spec.data.dtype_d!r})"
        )
    # Mirror of the wg_N-parity gate in WgradConvSpec.validate(); see the
    # rationale there. The invariant is an even dW *row length*, not an even
    # cpg, and it does not apply when the epilogue is the f32 scratch atomic.
    if _needs_atomic:
        _ok, _why = wgrad_atomic_epilogue_available(
            spec.problem,
            spec.data.dtype_d,
            spec.vector_size_c,
            spec.wave_size,
            spec.epilogue,
        )
        if not _ok:
            return False, _why
    # Atomic-epilogue constraint only: the packed atomic store emits zero-fill
    # pairs at the scattered MFMA layout, so it needs cshuffle's contiguous
    # pairs. Two cases are not on it. At split_k == 1 the epilogue is a direct
    # store, and under two_stage it is an f32 scratch atomic; neither emits
    # packed atomics, so 'default' is fine. WMMA is exempt too: its 'default'
    # split-K (admitted above only on wgrad_wmma_split_k_available arches) goes
    # through the WMMA epilogue, which forms each packed pair itself with a zero
    # partner, and its 'cshuffle' split-K pairs through LDS exactly as on MFMA.
    # (_effective_two_stage is computed above, with the split-K validity gates.)
    if (
        _is_atomic
        and not _effective_two_stage
        and spec.data.dtype_d in ("bf16", "fp16")
        and spec.epilogue == "default"
        and family != "wmma"
    ):
        return False, (
            f"split_k atomic with dtype_d={spec.data.dtype_d!r} requires "
            f"epilogue='cshuffle' (default emits zero-fill packed atomics with "
            f"scattered MFMA layout; cshuffle produces contiguous pairs)"
        )
    if _effective_two_stage and spec.epilogue == "cshuffle":
        return False, (
            "two_stage wgrad uses an f32 scratch-atomic epilogue; "
            "epilogue='cshuffle' is invalid (use epilogue='default')"
        )

    if spec.lds_k_outer and spec.lds_k_pad is not None:
        # Mirror of the validate() gate: the K-outer row stride comes from
        # _KOUTER_PAD in the builder, so an explicit pad changes the kernel name
        # and the LDS budget charged here without changing a single emitted op.
        return False, (
            "lds_k_outer does not honour an explicit lds_k_pad: the K-outer row "
            "stride is fixed by the transpose-read bank analysis, not by the "
            f"layout; got lds_k_pad={spec.lds_k_pad}"
        )
    if spec.lds_k_outer and arch not in _LDS_K_OUTER_ARCH_WAVE:
        # validate() covers the dtype/atom/wave_size half of the gate, but it
        # has no arch to check against. Without this an older target builds
        # cleanly and emits a transpose read the ISA does not have.
        return False, (
            f"lds_k_outer requires one of {sorted(_LDS_K_OUTER_ARCH_WAVE)} "
            f"(the LDS transpose read); got {arch}"
        )
    if spec.lds_k_outer and spec.wave_size != _LDS_K_OUTER_ARCH_WAVE[arch]:
        # Pin the pairing: the lane mapping is derived per wave size, so a
        # wave64 spec on gfx1250 (or vice versa) would emit a formula the
        # hardware does not implement.
        return False, (
            f"lds_k_outer on {arch} requires wave_size="
            f"{_LDS_K_OUTER_ARCH_WAVE[arch]}; got {spec.wave_size}"
        )
    if spec.async_dma and not spec.lds_k_outer:
        # Mirror of the WgradConvSpec.validate() gate: the async intrinsic maps
        # contiguous-global to contiguous-LDS, and wgrad only has a stride-1
        # reduction axis once the tile is stored K-outer.
        return False, (
            "wgrad async_dma requires lds_k_outer=True: the direct global->LDS "
            "load needs a stride-1 reduction axis, which wgrad only has once "
            "the tile is stored K-outer"
        )
    if spec.async_dma:
        # Soft mirror of the validate() gate. An explicit ``lds_layout`` object
        # beats the scalar ``lds_k_pad`` field in effective_lds_layout(), and
        # xor_swizzled has no scalar analogue at all, so the pad check above
        # cannot stand in for this. Without it the sweep drivers turn the
        # builder's late ValueError into a silent skip with no reason string.
        try:
            spec.effective_lds_layout().validate_for_async()
        except ValueError as e:
            return False, str(e)

    for _nm, _v, _chan in (
        ("vector_size_a", spec.vector_size_a, spec.problem.kpg),
        ("vector_size_b", spec.vector_size_b, spec.problem.cpg),
    ):
        if _v is None:
            continue
        # The A/B load widths are a cap on the free-axis auto-selection, so an
        # inadmissible request must be rejected rather than silently downgraded
        # by choose_vec -- otherwise the knob looks like it took effect and did
        # not.
        if spec.async_dma:
            return False, (
                f"{_nm} is not honoured on the async_dma path (the direct "
                "global->LDS intrinsic derives its own width); leave it None"
            )
        _cap = 4 if spec.data.dtype_a == "fp32" else 8
        if _v < 1 or _v > _cap:
            return False, f"{_nm}={_v} out of range 1..{_cap} for this dtype"
        if _chan % _v:
            return False, (
                f"{_nm}={_v} must divide the stride-1 channel run ({_chan}); a "
                "wider vector would read across the contiguous boundary"
            )

    if spec.pipeline == "basic" and spec.async_dma:
        return False, "pipeline='basic' is incompatible with async_dma=True"
    _pfa_why = _prefetch_addr_conflict(spec)
    if _pfa_why:
        return False, _pfa_why
    _rpf_why = _register_prefetch_conflict(spec)
    if _rpf_why:
        return False, _rpf_why
    _pgr_why = _prefetch_global_regs_conflict(spec)
    if _pgr_why:
        return False, _pgr_why
    _ukd_why = _uniform_k_decode_conflict(spec)
    if _ukd_why:
        return False, _ukd_why
    _xcd_why = _xcd_tile_order_conflict(spec, arch)
    if _xcd_why:
        return False, _xcd_why
    _zf_why = _zero_flag_conflict(spec, arch)
    if _zf_why:
        return False, _zf_why
    _gps_why = _wgrad_tf32_global_presplit_reason(spec)
    if _gps_why:
        return False, _gps_why
    _hlo_why = _wgrad_x_halo_reason(spec)
    if _hlo_why:
        return False, _hlo_why
    # The wgrad builder has no load/math wave split, so a "wavelet" spec built
    # silently as "mem" under another name. Reject it instead of benchmarking
    # one kernel twice.
    if spec.pipeline == "wavelet":
        return False, (
            "pipeline='wavelet' is not implemented for wgrad (it would build the "
            "'mem' kernel); use pipeline='mem'"
        )

    atom = (spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k)
    # The MMA dtypes, not storage: a TF32 spec stores fp32 and asks the
    # catalog for its (tf32, tf32, fp32) atom.
    if not target.mma.has_shape(
        family=family,
        a_dtype=spec.data.mma_a,
        b_dtype=spec.data.mma_b,
        c_dtype="fp32",
        m=spec.warp_tile_m,
        n=spec.warp_tile_n,
        k=spec.warp_tile_k,
    ):
        return False, f"unsupported {spec.data.mma_a} warp_tile {atom} on {arch}"

    # Grouped wgrad (groups>1): grid-per-group, the group index on block_id_z.
    # Grouping is orthogonal to the epilogue/vec/split_k -- it only shifts the dW
    # output-channel slab, and every epilogue (direct, cshuffle, wmma-direct, and
    # the split-K atomic path) threads the per-group fold ``k_out += group*kpg``.
    # When split_k>1 the group and the K-slice share the z axis
    # (z = groups*split_k; see the kernel body).  Only grouped pointwise (1x1)
    # remains a follow-on.
    if spec.problem.groups > 1:
        if spec.problem.is_pointwise:
            return False, "grouped pointwise (1x1) wgrad is not yet supported"

    _ab_dtype_bytes = 4 if spec.data.dtype_a in ("fp32",) else 2
    _lds_layout = spec.effective_lds_layout()
    if spec.lds_k_outer:
        # The K-outer tile transposes the LDS allocation: the builder allocates
        # (tile_k, tile_mn + _KOUTER_PAD) rather than the M-outer
        # (tile_mn, tile_k + pad). Charging the M-outer shape here under-counts
        # whenever tile_k > tile_mn -- for 32x32x64 that is 1 KB per spec -- so a
        # spec that overflows the cap passes validation and fails later at
        # smem_alloc. Keep this in sync with the _KOUTER_PAD block in the builder.
        if _kouter_plain_read(spec):
            _a_shape = (
                spec.tile_k,
                spec.tile_m + _kouter_storage_pad(spec, spec.tile_m, spec.warp_tile_m),
            )
            _b_shape = (
                spec.tile_k,
                spec.tile_n + _kouter_storage_pad(spec, spec.tile_n, spec.warp_tile_n),
            )
        else:
            _KOUTER_PAD = _kouter_pad(spec)
            _a_shape = (spec.tile_k, spec.tile_m + _KOUTER_PAD)
            _b_shape = (spec.tile_k, spec.tile_n + _KOUTER_PAD)
    else:
        _a_shape = _lds_layout.storage_shape(spec.tile_m)
        _b_shape = _lds_layout.storage_shape(spec.tile_n)
    _ab_bytes = (
        _a_shape[0] * _a_shape[1] + _b_shape[0] * _b_shape[1]
    ) * _ab_dtype_bytes
    # Only async_dma and unroll_k reach a K-loop that actually alternates between
    # the two LDS buffers: async_dma takes the SoftwarePipeline branch and
    # unroll_k hand-rolls a ping-pong. "compv4" on its own shares the plain
    # single-buffer scf.for_iter body with "mem"/"compv3" -- it differs only in
    # scheduling hints -- so charging it for a second A/B tile rejected specs for
    # LDS the kernel never allocates. (compv3 with register_prefetch stages the
    # next tile in registers, not in a second LDS tile.)
    _double = spec.async_dma or spec.unroll_k
    _ab_lds = _ab_bytes * (2 if _double else 1)
    _c_dtype_bytes = 4 if spec.data.dtype_d == "fp32" else 2
    _c_lds = (
        spec.tile_m * spec.tile_n * _c_dtype_bytes if spec.epilogue == "cshuffle" else 0
    )
    # The cshuffle C tile aliases onto the A/B pool rather than adding to it:
    # wgrad never passes ``no_alias`` to CShuffleEpilogue, so the C view is built
    # with ``exclusive=False`` and reuses the A/B bytes. Charging the sum here
    # rejected specs the hardware has room for -- it capped tile_k well below
    # what the emitted code object actually asks for, and a larger tile_k is what
    # amortises the wgrad K-loop address-decode VALU over each LDS row. The
    # forward (:func:`~.conv_implicit_gemm.is_valid_spec`) and dgrad validators
    # already charge the max; wgrad was the outlier. The ``wavelet`` pipeline is
    # the one case that would keep A/B live across the epilogue, and it is
    # rejected for wgrad above, so there is no additive case left to spell out.
    _total_lds = max(_ab_lds, _c_lds)
    if not target.fits_lds(_total_lds):
        return False, (
            f"LDS budget {_total_lds} bytes "
            f"(A/B={'x2 ' if _double else ''}{_ab_bytes}, C={_c_lds}, aliased) "
            f"> {target.lds_capacity_bytes} cap on {arch}"
        )

    if family == "wmma":
        # 16x16x16 is the RDNA WMMA hero (gfx1151/gfx1201); 16x16x32 is the
        # gfx1250 hero (its only fp16/bf16 WMMA atom -- there is no 16x16x16 on
        # gfx1250). Both feed the same emit_wmma_phase fragment machinery
        # (a_frag_len 8 vs 16, assembled from 8-wide ds_read chunks).
        if atom not in ((16, 16, 16), (16, 16, 32)):
            return False, (
                f"WMMA wgrad supports only 16x16x16 or 16x16x32 (got {atom}) on {arch}"
            )
        if spec.pipeline != "mem":
            return False, (
                f"WMMA wgrad supports only the 'mem' pipeline "
                f"(got {spec.pipeline!r}) on {arch}"
            )
        # cshuffle reads the results through op.dst_layout(), the same WMMA
        # path the forward and dgrad cshuffle epilogues use.
        if spec.epilogue not in ("default", "cshuffle"):
            return False, (
                f"WMMA wgrad supports only the 'default' and 'cshuffle' epilogues "
                f"(got {spec.epilogue!r}) on {arch}"
            )
        for flag, label in (
            (spec.unroll_k, "unroll_k"),
            (spec.chiplet_swizzle, "chiplet_swizzle"),
            (spec.prefetch_addr, "prefetch_addr"),
            (spec.prefetch_global_regs, "prefetch_global_regs"),
        ):
            if flag:
                return False, f"WMMA wgrad does not support {label} on {arch}"
        # async_dma is the gfx1250 global_load_async_to_lds K loop.
        if spec.async_dma:
            _async_ok, _async_why = _wmma_async_available(spec, arch)
            if not _async_ok:
                return False, _async_why

    return True, "ok"


def _wgrad_mma_family(arch: str) -> str:
    from rocke.core.arch import ArchTarget

    return "wmma" if ArchTarget.from_gfx(arch).wave_size == 32 else "mma"


def _resolve_wgrad_op(spec: WgradConvSpec, arch: str):
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    op = target.mma.op_for_shape(
        family=_wgrad_mma_family(arch),
        a_dtype=spec.data.mma_a,
        b_dtype=spec.data.mma_b,
        c_dtype="fp32",
        m=spec.warp_tile_m,
        n=spec.warp_tile_n,
        k=spec.warp_tile_k,
    )
    if op is None:
        raise ValueError(
            f"no MMA atom for wgrad warp_tile "
            f"({spec.warp_tile_m},{spec.warp_tile_n},{spec.warp_tile_k}) on {arch}"
        )
    return op


# ---------------------------------------------------------------------
# Kernel body
# ---------------------------------------------------------------------


def build_implicit_gemm_conv_wgrad(
    spec: WgradConvSpec,
    *,
    arch: str = "gfx950",
) -> KernelDef:
    """Build the IR for one implicit-GEMM backward-weight conv kernel.

    GEMM shape:
        M     = K             (output channels)
        N_wg  = Y*X*C         (filter spatial × input channel)
        K_wg  = N*Ho*Wo       (output spatial positions, reduction)

    Operands:
        A (dY): output-gradient tensor, NHWK layout.
                GEMM role: A (M=K rows × K_wg=N*Ho*Wo cols after transpose).
        B (X):  input-activation tensor, NHWC layout.
                GEMM role: B (K_wg=N*Ho*Wo rows × N_wg=Y*X*C cols).
                Uses the same coordinate-transform DAG as the forward A
                descriptor (convolution affine embed + boundary pad).
        D (dW): weight-gradient output, KYXC layout.
                GEMM role: D (M=K rows × N_wg=Y*X*C cols).

    Pipeline and epilogue options mirror the forward builder.

    When ``spec.split_k == -1`` the degree is chosen by the shared conv
    split-K resolver (:func:`kernels.common.conv_split_k.resolve_conv_split_k`)
    for the packed-atomic reduction this builder emits; it may resolve to 1 (a
    plain store). The two-stage path has its own builder.
    """
    # Resolve split_k=-1 (auto) before validate() so validation sees the real value.
    if spec.split_k == -1:
        from kernels.common.conv_split_k import resolve_conv_split_k

        resolved = resolve_conv_split_k(
            "wgrad",
            spec.problem,
            arch=arch,
            dtype=spec.data.dtype_d,
            tile_m=spec.tile_m,
            tile_n=spec.tile_n,
            tile_k=spec.tile_k,
            block_size=spec.block_size,
            group_merge=spec.group_merge,
            ws_replicas=spec.ws_replicas,
            reduction="workspace" if spec.two_stage else "atomic",
            epilogue=None if spec.two_stage else spec.epilogue,
            # A two-stage spec is a split-K kernel: degree 1 would not validate.
            allow_unsplit=not spec.two_stage,
            compute_dtype=spec.data.mma_a,
        )
        spec = dc_replace(spec, split_k=resolved.split_k)

    spec.validate()
    ok, why = is_valid_wgrad_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid wgrad spec for {arch}: {why}")

    p = spec.problem
    # Grouped wgrad is grid-per-group: one workgroup per conv group, the group
    # index riding on block_id_z.  The load side (dY, X, GEMM dims, grid) is built
    # straight from the per-group problem.
    #
    # Under group merging the load side is built from a SYNTHETIC problem with
    # Gm groups folded into one instead. ``cpg``/``kpg`` are derived from
    # ``groups``, so that single substitution widens every channel run the
    # loaders see -- GEMM bounds, dY/X vector widths, the X channel-slab embed
    # and the async contiguity check all read ``p_load`` and need no further
    # change. The epilogue keeps using the TRUE ``p``: dW and the two-stage
    # workspace are per-group and do not merge.
    p_load = spec.merged_problem
    ir_dtype_a = _ir_dtype(spec.data.dtype_a)
    ir_dtype_b = _ir_dtype(spec.data.dtype_b)
    ir_dtype_d = _ir_dtype(spec.data.dtype_d)

    _is_split_k = spec.split_k > 1
    # Two-stage: the scratch slab index is group * R + z % R and the group
    # decode reads ks_count, so nothing in the body depends on the degree.
    _is_two_stage = _is_split_k and spec.two_stage
    _is_streamk = spec.streamk != "off"
    # Stream-K reductions that accumulate atomically instead of storing once.
    _streamk_atomic = _is_streamk and spec.streamk_reduction in ("atomic", "workspace")
    # At group_merge == groups the merged problem has a single group, but the
    # kernel still has to decode the K-slice off z and the epilogue still has to
    # mask off-diagonal pairs -- so the grouped path stays engaged. Without this
    # term the decode below is skipped and the group index is never bound.
    _grouped = p_load.groups > 1 or spec.group_merge > 1

    b = IRBuilder(spec.kernel_name())
    if spec.waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu

    # ---- Kernel arguments (AOT) ---------------------------------------------
    # Emitted straight from the ordered ABI list so the kernel's parameter
    # order and conv_args_signature(direction="wgrad") cannot drift apart. Kernargs
    # are packed positionally (see rocke.runtime.packing), so a divergence
    # would silently shift every later argument rather than raise.
    # library/tests/test_conv_abi.py pins the two together for every
    # variant combination.
    #
    # Pointer roles: dY is the A operand (K rows, K_wg reduction), X the B
    # operand (K_wg reduction, N_wg cols), dW the output D.
    #   split_k == 1        : dW is a normal writeonly store.
    #   split_k > 1 atomic  : atomic-add into a caller-zeroed dW; not writeonly.
    #   split_k > 1 two-stage: Stage 1 never touches dW (Stage 2 writes it),
    #                         but dW stays in the ABI so the atomic and
    #                         two-stage signatures line up.
    #   stream-K linear/tree: the tile owner stores dW once (writeonly); the
    #                         atomic and workspace reductions read-modify-write
    #                         their target.
    _dw_writeonly = not _is_split_k and not _streamk_atomic

    def _declare_wgrad_ptr(name: str, kind: str) -> Value:
        if kind == "a":
            return b.param(
                name,
                PtrType(ir_dtype_a, "global"),
                noalias=True,
                readonly=True,
                align=16,
            )
        if kind == "b":
            return b.param(
                name,
                PtrType(ir_dtype_b, "global"),
                noalias=True,
                readonly=True,
                align=16,
            )
        if kind == "d":
            return b.param(
                name,
                PtrType(ir_dtype_d, "global"),
                noalias=True,
                writeonly=_dw_writeonly,
                align=16,
            )
        if kind == "i32*":
            # Stream-K linear/tree ready flags, read back by the tile owner.
            return b.param(name, PtrType(I32, "global"), noalias=True, align=16)
        # Two-stage / stream-K workspace scratch: f32 accumulator every K-slice
        # atomic-adds into, size groups*ws_replicas*wg_M*wg_N*4; or the stream-K
        # linear/tree partial slots. Not ``writeonly``: both are read back.
        return b.param(name, PtrType(F32, "global"), noalias=True, align=16)

    params = emit_param_block(
        b,
        conv_arg_names(
            direction="wgrad",
            is_3d=p.is_3d,
            two_stage=_is_two_stage,
            streamk=spec.streamk_reduction if _is_streamk else None,
            zero_flag=spec.zero_flag,
        ),
        declare_ptr=_declare_wgrad_ptr,
    )
    dY = params["dY"]
    X = params["X"]
    dW = params["dW"]
    dY_bytes = params["dY_bytes"]
    X_bytes = params["X_bytes"]
    dW_bytes = params["dW_bytes"]
    p_N = params["p_N"]
    p_Hi = params["p_Hi"]
    p_Wi = params["p_Wi"]
    p_C = params["p_C"]
    p_K = params["p_K"]
    p_Y = params["p_Y"]
    p_X = params["p_X"]
    p_groups = params["p_groups"]
    p_Ho = params["p_Ho"]
    p_Wo = params["p_Wo"]
    p_cpg = params["p_cpg"]
    p_kpg = params["p_kpg"]
    p_wg_M = params["p_wg_M"]  # kpg (weight rows)
    p_wg_N = params["p_wg_N"]  # [Z*]Y*X*cpg (weight cols)
    p_wg_K = params["p_wg_K"]  # N*[Do*]Ho*Wo (reduction)
    p_num_pid_m = params["p_num_pid_m"]
    p_num_pid_n = params["p_num_pid_n"]
    # Variant-specific extras; absent from the parameter list when unused.
    ws_ptr = params.get("ws_ptr")
    sk_flags = params.get("sk_flags")
    sk_partials = params.get("sk_partials")
    # Slice width and slice count, always kernargs. ks_count is what decodes
    # block_id_z = group*ks_count + slice; ks is how wide each slice is. They
    # are different numbers, so one cannot stand in for the other.
    _ks_param = params["ks"]
    _ks_count_param = params["ks_count"]
    # -------------------------------------------------------------------------

    op = _resolve_wgrad_op(spec, arch)
    atom = spec.atom if op.family == "mma" else None
    a_per_lane = op.a_frag_len
    b_per_lane = op.b_frag_len
    # wgrad flips BOTH operands under K-outer, so both fragment lengths have to
    # divide the width the transpose read returns per lane: ds_read_tr16_b64
    # returns 4 (wave64), ds_load_tr16_b128 returns 8 (wave32). A length that
    # does not divide it builds the fragment from an empty/truncated `parts`
    # list in _tr_frag. dgrad carries the same guard for its single flipped
    # operand.
    if spec.lds_k_outer and not _kouter_plain_read(spec):
        _tr_lanes = 8 if spec.wave_size == 32 else 4
        _tr_insn = "ds_load_tr16_b128" if spec.wave_size == 32 else "ds_read_tr16_b64"
        for _side, _n in (("A", a_per_lane), ("B", b_per_lane)):
            if _n % _tr_lanes != 0:
                raise ValueError(
                    f"lds_k_outer needs a {_side} fragment length that is a "
                    f"multiple of {_tr_lanes} ({_tr_insn} returns {_tr_lanes} "
                    f"elements per lane on wave{spec.wave_size}); got "
                    f"{_side.lower()}_per_lane={_n} for atom "
                    f"{spec.warp_tile_m}x{spec.warp_tile_n}x{spec.warp_tile_k}"
                )
    # The LDS element type follows STORAGE: a TF32 kernel keeps fp32 tiles and
    # reinterprets each fragment it reads (_to_mma_operand). Keying it on
    # op.a_dtype sent tf32 down the f16 path. Identical for every other spec,
    # whose op.a_dtype is its dtype_a.
    _smem_dtype: Optional[Type] = _smem_dtype_for(spec.data.dtype_a)
    c_per_lane = op.dst.frag_len
    # Scheduling-hint multipliers: what one fragment read and one logical MMA
    # become in the ISA. 1 and 1 for every non-TF32 spec, so its hints (and
    # IR) are unchanged. Under TF32 a fragment is N fp32 -- 8 on gfx950, two
    # ds_read_b128; 2 on gfx942, one ds_read_b64 -- and an emulated atom
    # issues three BF16 MFMAs (bf16x3); a native xf32 atom issues one.
    _ds_reads_per_frag = 1
    _mfma_issues_per_atom = 1
    if spec.data.is_tf32:
        _ds_reads_per_frag = -(-a_per_lane // _TF32_LDS_LOAD_MAX)
        _mfma_issues_per_atom = _mfma_issues_per_mma(op)

    # Wgrad GEMM dims (per group): kpg × Y*X*cpg, reduction N*Ho*Wo.
    wg_M = _wg_M(p_load)  # kpg  (K when groups==1)
    wg_N = _wg_N(p_load)  # Y*X*cpg  (Y*X*C when groups==1)
    wg_K = _wg_K(p_load)  # N*Ho*Wo (reduction; group-independent)

    block_m, block_n, block_k = spec.tile_m, spec.tile_n, spec.tile_k

    grid = WarpGrid.from_atom(
        op,
        tile_m=block_m,
        tile_n=block_n,
        tile_k=block_k,
        warp_m=spec.warp_m,
        warp_n=spec.warp_n,
        wave_size=spec.wave_size,
    ).bind(b, block_m_axis="y", block_n_axis="x")
    tid = grid.tid
    lane = grid.lane
    warp_id = grid.warp_id
    warp_m_idx = grid.warp_m_idx
    warp_n_idx = grid.warp_n_idx

    c0 = b.const_i32(0)
    c_block_k = b.const_i32(block_k)
    c_wg_K = p_wg_K  # runtime Value (was b.const_i32(wg_K))

    # Grouped wgrad: the group index rides on ``block_id_z`` (grid-per-group,
    # matching forward).  The group and the K-slice SHARE the z axis: the grid
    # launches z = groups * ks_count and every CTA decodes
    # ``group = block_id_z // ks_count`` and ``slice = block_id_z % ks_count``,
    # with the degree ``ks_count`` and slice width ``ks`` both kernargs.
    # ``group_v`` stays None on the ungrouped path so all groups==1 IR is
    # byte-identical to the pre-grouped kernel.
    grouped = _grouped
    group_v = None
    # K-slice index within the group, needed by the merged two-stage epilogue to
    # rebuild the true workspace slab. None whenever merging is off.
    slice_v = None
    if grouped:
        c_kpg = p_kpg  # runtime Value — dY output-channel slab stride
        if spec.group_merge > 1:
            # The load side reads the MERGED problem: Gm groups' output
            # channels form one slab of kpg*Gm, indexed by the merged group.
            # The kernargs describe the true problem, so scale in-kernel (Gm
            # is a build-time knob). The epilogue keeps the true kpg.
            c_kpg = b.mul(p_kpg, b.const_i32(spec.group_merge))

    # Split-K K-slice bounds. The degree is a launch parameter (``ks_count``),
    # never a compile-time constant, so there is exactly one shape of decode:
    #
    #     group = z // ks_count ;  slice = z % ks_count
    #     k_lo  = slice * ks    ;  k_hi  = k_lo + ks
    #
    # An unsplit launch passes ks_count = 1 and ks = wg_K rounded up to a whole
    # number of K tiles, which collapses that to group = z, k_lo = 0,
    # k_hi = padded wg_K. The tail past wg_K reads zero through the descriptor
    # bounds, so the padding contributes nothing -- which is what lets the split
    # and unsplit cases share one bound computation instead of two branches
    # that have to be kept in step.
    #
    # Stream-K launches a one-dimensional grid and folds the group into its
    # linear tile index, so it skips this decode and binds both per work item.
    c_ks = _ks_param
    # XCD-contiguous tile walk: remap the flat launch id (x fastest, then y,
    # then z) so each XCD walks one contiguous range, and decode the N tile,
    # the M tile and z (group * ks_count + slice) from the remapped id.
    xcd_z = None
    if spec.xcd_tile_order and not _is_streamk:
        from rocke.helpers.grid import xcd_remap

        n_xy = b.mul(p_num_pid_n, p_num_pid_m)
        n_z = b.mul(p_groups, _ks_count_param) if grouped else _ks_count_param
        flat = b.add(
            b.add(b.mul(b.block_id_z(), n_xy), b.mul(b.block_id_y(), p_num_pid_n)),
            b.block_id_x(),
        )
        tile_id = b.to_sgpr_u32(
            xcd_remap(
                b,
                flat,
                num_wgs=b.mul(n_xy, n_z),
                num_xcds=_WGRAD_XCD_TILE_ORDER_ARCHES[arch],
                mode="contiguous",
            )
        )
        tile_n = b.mod(tile_id, p_num_pid_n)
        tile_mz = b.div(tile_id, p_num_pid_n)
        tile_m = b.mod(tile_mz, p_num_pid_m)
        xcd_z = b.to_sgpr_u32(b.div(tile_mz, p_num_pid_m))
        grid = dc_replace(
            grid,
            block_m_off=b.mul(tile_m, b.const_i32(block_m)),
            block_n_off=b.mul(tile_n, b.const_i32(block_n)),
        )
    if not _is_streamk:
        z_id = b.block_id_z() if xcd_z is None else xcd_z
        if grouped:
            group_v = b.to_sgpr_u32(b.div(z_id, _ks_count_param))
            slice_id = b.mod(z_id, _ks_count_param)
            if spec.group_merge > 1:
                slice_v = slice_id
        else:
            slice_id = b.mod(z_id, _ks_count_param)
        k_lo = b.to_sgpr_u32(b.mul(slice_id, c_ks))
        k_hi = b.to_sgpr_u32(b.add(k_lo, c_ks))

    # Chiplet swizzle (same logic as forward; tile counts from wgrad GEMM dims).
    # The tile counts are runtime kernargs — the host computes them from the
    # launch shape and the tile size it dispatched.
    if spec.chiplet_swizzle:
        from rocke.helpers.grid import chiplet_aware_super_tile_dynamic

        wgid_flat = b.add(b.mul(b.block_id_y(), p_num_pid_n), b.block_id_x())
        swz = chiplet_aware_super_tile_dynamic(
            b,
            wgid_flat,
            num_pid_m=p_num_pid_m,
            num_pid_n=p_num_pid_n,
            wgm=spec.chiplet_wgm,
            num_xcds=spec.chiplet_num_xcds,
            chunk_size=spec.chiplet_chunk_size,
        )
        block_m_off_v = b.mul(swz.row, b.const_i32(block_m))
        block_n_off_v = b.mul(swz.col, b.const_i32(block_n))
        grid = dc_replace(grid, block_m_off=block_m_off_v, block_n_off=block_n_off_v)
    else:
        block_m_off_v = grid.block_m_off
        block_n_off_v = grid.block_n_off

    # In-kernel dW clear (zero_flag): slice 0 clears the tile and publishes the
    # launch token; the other slices wait for it before their atomics.
    zf_wait = None
    if spec.zero_flag:
        zf_wait = _emit_wgrad_zero_flag_clear(
            b,
            spec,
            params,
            dW,
            tid,
            slice_id,
            group_v,
            block_m_off_v,
            block_n_off_v,
        )

    lds_layout = spec.effective_lds_layout()
    if spec.async_dma:
        lds_layout.validate_for_async()

    if spec.lds_k_outer:
        # K-outer: rows are K, columns are the free axis (M for A, N for B).
        #
        # The row stride must NOT be a multiple of the 32-dword LDS bank period,
        # or the transpose read degenerates. Lane l reads 8 bytes at
        #   (k_base + ((l%16)//4)) * stride + mn_base + ((l%MN)//16)*16 + (l%4)*4
        # so the ((l%16)//4) term -- the only term that walks rows -- contributes
        # zero bank spread whenever (stride_elems * 2 / 4) % 32 == 0, i.e. exactly
        # the pathology the M-outer tile already has. A pad of 8 elements makes
        # the stride 36 dwords for a 64-wide tile (36 % 32 == 4), which spreads
        # the four row-groups across banks. 8 elements also keeps the row 16-byte
        # aligned, which the b128 store side needs.
        # Direct load deposits lane-contiguous *packed* bytes and cannot skip a
        # row pad, so the async path must use a pad of 0. The transpose read is
        # insensitive to the row stride, so dropping the pad costs nothing here.
        if _kouter_plain_read(spec):
            a_kouter_stride = block_m + _kouter_storage_pad(
                spec, block_m, spec.warp_tile_m
            )
            b_kouter_stride = block_n + _kouter_storage_pad(
                spec, block_n, spec.warp_tile_n
            )
        else:
            _KOUTER_PAD = _kouter_pad(spec)
            a_kouter_stride = block_m + _KOUTER_PAD
            b_kouter_stride = block_n + _KOUTER_PAD
        _a_shape = (block_k, a_kouter_stride)
        _b_shape = (block_k, b_kouter_stride)
    else:
        a_kouter_stride = b_kouter_stride = 0
        _a_shape = lds_layout.storage_shape(block_m)
        _b_shape = lds_layout.storage_shape(block_n)

    # Pre-split TF32 (_wgrad_tf32_presplit): bf16 K-outer tiles of the fp32
    # tiles' bytes, big at columns [0, S) and small at [S, 2 S) of each K row.
    presplit = _wgrad_tf32_presplit(spec)
    # TF32 global pre-split: the operand buffers hold pre-split images, which
    # only the pre-split LDS store consumes.
    if (spec.tf32_global_presplit_a or spec.tf32_global_presplit_b) and not presplit:
        raise ValueError(
            "tf32_global_presplit needs the pre-split K-outer TF32 tiles of the "
            "register-staged loads"
        )
    if presplit:
        if op.emulation is None or op.emulation.recipe.value != "bf16x3":
            raise ValueError(
                f"pre-split TF32 wgrad needs the BF16x3 TF32 atom; {arch} has "
                f"{op.op_id}"
            )
        _a_shape = (block_k, 2 * a_kouter_stride)
        _b_shape = (block_k, 2 * b_kouter_stride)
    _lds_dtype_a = BF16 if presplit else ir_dtype_a
    _lds_dtype_b = BF16 if presplit else ir_dtype_b
    A_smem = b.smem_alloc(_lds_dtype_a, _a_shape, name_hint="A_smem")
    B_smem = b.smem_alloc(_lds_dtype_b, _b_shape, name_hint="B_smem")
    # See the LDS budget note in is_valid_*_spec: "compv4" alone does not reach a
    # buffer-alternating K-loop, so allocating a second tile for it produced a
    # dead allocation that the LDS pool then stripped anyway.
    double_buffer = spec.async_dma or spec.unroll_k
    if double_buffer:
        A_smem2 = b.smem_alloc(_lds_dtype_a, _a_shape, name_hint="A_smem2")
        B_smem2 = b.smem_alloc(_lds_dtype_b, _b_shape, name_hint="B_smem2")
    else:
        A_smem2 = A_smem
        B_smem2 = B_smem

    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n
    k_atoms = spec.k_atoms_per_tile_k

    acc_init = b.zero_vec_f32(op.srcs[2].frag_len)
    accs = [
        (f"acc_m{mi}_n{ni}", acc_init) for mi in range(mfmas_m) for ni in range(mfmas_n)
    ]

    threads = spec.block_size
    # A (dY, NHWK) and B (X, NHWC) have their GEMM reduction axis K_wg = N*Ho*Wo,
    # which is NOT the stride-1 tensor axis: in NHWK the stride between adjacent
    # K_wg positions is K, in NHWC it is C.  A naive vectorised load along K_wg
    # would read consecutive *channel* values at one spatial position instead of
    # the next spatial position (wrong data) -- hence the historical vec=1.
    #
    # The stride-1 axis is instead the GEMM *free* axis: k_out (= M) for dY and
    # the inner C of N_wg for X.  So vectorise the global load along that free
    # (row) axis and transpose it into the row-major (M/N, K) LDS tile on store
    # (CoalescedTileLoader vector_axis="row").  The transpose-on-store fills the
    # SAME row-major (M/N, K) LDS tile the scalar path produced (identical LDS
    # contents; only the load/store instructions differ), so the MMA consumer --
    # MFMA or WMMA -- reads it unchanged.
    #
    # Enabled for every sync path (MFMA and WMMA); only the async
    # (raw_ptr_buffer_load_lds) path is excluded, because it writes
    # lane-contiguous LDS and cannot host a transpose-on-store.  Correctness
    # requires the free-axis vector to stay within one stride-1 run -- vec_a | K
    # (dY's k_out is contiguous over the whole K dim) and vec_b | C (an X vector
    # must not cross a (y,x) filter boundary) -- and choose_vec additionally
    # enforces even tile distribution.  When a width > 1 is not admissible the
    # loader falls back to the scalar vector_axis="col" path, keeping those
    # configs byte-identical.
    axis_a = axis_b = "col"
    load_vec_a = 1
    load_vec_b = 1
    # gfx1250 async: the per-lane global_load_async_to_lds K loop. It reuses the
    # synchronous K-outer loaders for the slot partition and the descriptors,
    # and only swaps the global->register->LDS hop for one async copy.
    _wmma_async = spec.async_dma and op.family == "wmma"
    if not spec.async_dma:

        va = CoalescedTileLoader.choose_vec(
            tile_rows=block_m,
            tile_cols=block_k,
            block_size=threads,
            max_vec=_wgrad_free_axis_vec(
                p_load.kpg, spec.data.dtype_a, spec.vector_size_a
            ),
            vector_axis="row",
        )
        vb = CoalescedTileLoader.choose_vec(
            tile_rows=block_n,
            tile_cols=block_k,
            block_size=threads,
            max_vec=_wgrad_free_axis_vec(
                p_load.cpg, spec.data.dtype_b, spec.vector_size_b
            ),
            vector_axis="row",
        )
        if va > 1:
            load_vec_a, axis_a = va, "row"
        if vb > 1:
            load_vec_b, axis_b = vb, "row"

    # For pointwise (Y=X=1, stride 1, pad 0) all descriptors collapse to flat
    # 2-D address arithmetic — no unmerge/embed/pad, just multiply+add:
    #   dY: offset = k_wg * K + k_out   (NHWK with M=N*Ho*Wo pre-multiplied)
    #   X:  offset = k_wg * C + n_wg    (NHWC, n_wg == c directly)
    #   dW: offset = k_out * C + n_wg   (KC, n_wg == c directly)
    if p.is_pointwise:
        dY_desc = None
        X_desc = None
        _c_K_ir = p_kpg
        _c_C_ir = p_cpg
        _c_wgM_ir = p_wg_M
        _c_wgN_ir = p_wg_N
        _c_wgK_ir = p_wg_K
    else:
        dY_desc = make_dy_descriptor_dynamic(b, params, is_3d=p.is_3d)
        x_params = params
        if spec.group_merge > 1:
            # X's channel decode must run over the merged per-group channel run
            # (cpg*Gm) and the merged group's slab -- not the true cpg the host
            # packed. Merging is depthwise-only (wgrad_group_merge_available),
            # so that run is exactly Gm, a build-time constant: fold it and its
            # magic pair here instead of reading the kernargs. The epilogue
            # keeps the true cpg through ``params``.
            from rocke.helpers.magic_division import calculate_magic_numbers

            _merged_cpg = p_load.cpg
            _mult, _shift = calculate_magic_numbers(_merged_cpg)
            x_params = dict(
                params,
                p_cpg=_merged_cpg,
                p_magic_n_cpg_mult=_mult,
                p_magic_n_cpg_shift=_shift,
            )
        X_desc = make_x_wgrad_descriptor_dynamic(
            b, x_params, is_3d=p.is_3d, grouped=_grouped
        )
        _c_K_ir = _c_C_ir = _c_wgM_ir = _c_wgN_ir = _c_wgK_ir = None

    dy_buf_rsrc = make_buffer_resource(b, dY, num_bytes=dY_bytes)
    x_buf_rsrc = make_buffer_resource(b, X, num_bytes=X_bytes)
    dw_buf_rsrc = make_buffer_resource(b, dW, num_bytes=dW_bytes)
    dy_rsrc = dy_buf_rsrc.rsrc
    x_rsrc = x_buf_rsrc.rsrc
    dw_rsrc = dw_buf_rsrc.rsrc

    k_off_capture: List[Optional[Value]] = [None]

    # uniform_k_decode: the reduction index k_wg = k0 + r of a loaded row
    # (r < tile_k <= Wo, the row's offset inside the K tile) is the K tile's
    # base k0 -- uniform, so its digits (n, [do,] ho, wo) come from scalar
    # magic divisions once per tile -- plus at most one wo carry, which moves
    # the row onto the next output row. Both candidate rows' offsets and
    # coordinates are uniform, so a row picks its pair with one compare
    # (r >= Wo - wo0) and adds a loop-invariant lane term: no vector multiply
    # is left in the K loop. The binary serves problems with Wo >= tile_k.
    ukd = spec.uniform_k_decode
    halo = spec.x_halo_image
    if ukd:
        is3 = p.is_3d
        p_sH = params["p_sH"]
        p_sW = params["p_sW"]
        s_dy = [params["p_dY_stride_n"]]
        s_x = [params["p_X_stride_n"]]
        if is3:
            s_dy.append(params["p_dY_stride_do"])
            s_x.append(b.mul(params["p_sD"], params["p_X_stride_di"]))
        s_dy += [params["p_dY_stride_ho"], params["p_dY_stride_wo"]]
        s_x += [
            b.mul(p_sH, params["p_X_stride_hi"]),
            b.mul(p_sW, params["p_X_stride_wi"]),
        ]
        c1_ukd = b.const_i32(1)
        if halo:
            # Loop-invariant X offset steps from one output row to the next:
            # [0] plain (ho + 1, wo - Wo), [1] with the ho carry, [2] with the
            # do carry as well (3-D).
            if is3:
                halo_k = [
                    b.sub(s_x[2], b.mul(p_Wo, s_x[3])),
                    b.sub(s_x[1], b.mul(p_Ho, s_x[2])),
                    b.sub(s_x[0], b.mul(params["p_Do"], s_x[1])),
                ]
            else:
                halo_k = [
                    b.sub(s_x[1], b.mul(p_Wo, s_x[2])),
                    b.sub(s_x[0], b.mul(p_Ho, s_x[1])),
                ]
        # (k0 Value, tile uniforms): computed on the first descriptor call of
        # each K tile and shared by every slot of both operands.
        ukd_tile: List[Optional[object]] = [None, None]

        def _ukd_dot(b_: IRBuilder, digits, st) -> Value:
            acc = b_.mul(digits[0], st[0])
            for d_, s_ in zip(digits[1:], st[1:]):
                acc = b_.add(acc, b_.mul(d_, s_))
            return acc

        def _ukd_uniforms(b_: IRBuilder):
            k0 = k_off_capture[0]
            if ukd_tile[0] is k0:
                return ukd_tile[1]
            q_wo, wo0 = magic_divmod(
                b_, k0, params["p_magic_k_Wo_mult"], params["p_magic_k_Wo_shift"], p_Wo
            )
            if is3:
                q_ho, ho0 = magic_divmod(
                    b_,
                    q_wo,
                    params["p_magic_k_Ho_mult"],
                    params["p_magic_k_Ho_shift"],
                    p_Ho,
                )
                n0, do0 = magic_divmod(
                    b_,
                    q_ho,
                    params["p_magic_k_Do_mult"],
                    params["p_magic_k_Do_shift"],
                    params["p_Do"],
                )
            else:
                n0, ho0 = magic_divmod(
                    b_,
                    q_wo,
                    params["p_magic_k_Ho_mult"],
                    params["p_magic_k_Ho_shift"],
                    p_Ho,
                )
            if halo:
                # dY is dense NHWK, so its offset is linear in k_wg; the next
                # output row's X offset is this row's plus a constant per carry.
                ho1 = b_.add(ho0, c1_ukd)
                c_ho = b_.cmp_ge(ho1, p_Ho)
                x0 = _ukd_dot(b_, [n0, do0, ho0, wo0] if is3 else [n0, ho0, wo0], s_x)
                step = b_.add(b_.select(c_ho, halo_k[1], c0), halo_k[0])
                if is3:
                    c_do = b_.land(c_ho, b_.cmp_ge(b_.add(do0, c1_ukd), params["p_Do"]))
                    step = b_.add(step, b_.select(c_do, halo_k[2], c0))
                u = dict(
                    thr=b_.sub(p_Wo, wo0),
                    dy=b_.mul(k0, s_dy[-1]),
                    x0=x0,
                    x1=b_.add(x0, step),
                )
                ukd_tile[0], ukd_tile[1] = k0, u
                return u
            # The next output row: ho + 1, carried into do (3-D) and n.
            ho1 = b_.add(ho0, c1_ukd)
            c_ho = b_.cmp_ge(ho1, p_Ho)
            ho1 = b_.select(c_ho, c0, ho1)
            if is3:
                do1 = b_.add(do0, b_.zext(c_ho, I32))
                c_do = b_.cmp_ge(do1, params["p_Do"])
                do1 = b_.select(c_do, c0, do1)
                n1 = b_.add(n0, b_.zext(c_do, I32))
            else:
                n1 = b_.add(n0, b_.zext(c_ho, I32))
            # A row past the carry has wo = wo0 + r - Wo.
            wo1 = b_.sub(wo0, p_Wo)
            if is3:
                row0 = [n0, do0, ho0, wo0]
                row1 = [n1, do1, ho1, wo1]
            else:
                row0 = [n0, ho0, wo0]
                row1 = [n1, ho1, wo1]
            u = dict(
                thr=b_.sub(p_Wo, wo0),
                dy0=_ukd_dot(b_, row0, s_dy),
                dy1=_ukd_dot(b_, row1, s_dy),
                x0=_ukd_dot(b_, row0, s_x),
                x1=_ukd_dot(b_, row1, s_x),
            )
            if not halo:
                u.update(
                    w0=b_.mul(wo0, p_sW),
                    w1=b_.mul(wo1, p_sW),
                    h0=b_.mul(ho0, p_sH),
                    h1=b_.mul(ho1, p_sH),
                )
                if is3:
                    u["d0"] = b_.mul(do0, params["p_sD"])
                    u["d1"] = b_.mul(do1, params["p_sD"])
            ukd_tile[0], ukd_tile[1] = k0, u
            return u

        def dy_offset_ukd(b_: IRBuilder, k_out: Value, r: Value):
            u = _ukd_uniforms(b_)
            if halo:
                off = b_.add(u["dy"], b_.mul(r, s_dy[-1]))
                return b_.add(off, k_out), None
            nxt = b_.cmp_ge(r, u["thr"])
            off = b_.add(b_.select(nxt, u["dy1"], u["dy0"]), b_.mul(r, s_dy[-1]))
            return b_.add(off, k_out), None

        def x_offset_ukd(b_: IRBuilder, n_wg: Value, r: Value):
            # The filter tap and channel of this column (loop-invariant).
            q_c, c = magic_divmod(
                b_,
                n_wg,
                params["p_magic_n_cpg_mult"],
                params["p_magic_n_cpg_shift"],
                p_cpg,
            )
            q_x, x = magic_divmod(
                b_, q_c, params["p_magic_n_X_mult"], params["p_magic_n_X_shift"], p_X
            )
            if is3:
                z, y = magic_divmod(
                    b_,
                    q_x,
                    params["p_magic_n_Y_mult"],
                    params["p_magic_n_Y_shift"],
                    p_Y,
                )
            else:
                y = q_x
            if halo:
                # The image carries the pads: tap coordinates start at 0.
                yo = b_.mul(y, params["p_dH"])
                xo = b_.mul(x, params["p_dW"])
            else:
                yo = b_.sub(b_.mul(y, params["p_dH"]), params["p_pH"])
                xo = b_.sub(b_.mul(x, params["p_dW"]), params["p_pW"])
            if grouped:
                c = b_.add(b_.mul(group_v, p_cpg), c)
            tap = b_.add(
                b_.add(
                    b_.mul(yo, params["p_X_stride_hi"]),
                    b_.mul(xo, params["p_X_stride_wi"]),
                ),
                c,
            )
            if is3:
                if halo:
                    zo = b_.mul(z, params["p_dD"])
                else:
                    zo = b_.sub(b_.mul(z, params["p_dD"]), params["p_pD"])
                tap = b_.add(b_.mul(zo, params["p_X_stride_di"]), tap)
            u = _ukd_uniforms(b_)
            nxt = b_.cmp_ge(r, u["thr"])
            off = b_.add(
                b_.add(b_.select(nxt, u["x1"], u["x0"]), b_.mul(r, s_x[-1])), tap
            )
            if halo:
                # No bounds mask: every tap read of a valid row is inside the
                # zero-halo image; rows past the reduction range read past its
                # end, columns past N_wg are never stored.
                return off, None
            # Bounds: each coordinate is the picked row's uniform part plus the
            # tap's offset, in range iff below the extent as unsigned.
            wi = b_.add(b_.add(b_.select(nxt, u["w1"], u["w0"]), b_.mul(r, p_sW)), xo)
            hi = b_.add(b_.select(nxt, u["h1"], u["h0"]), yo)
            ok = b_.land(b_.cmp_ult(hi, p_Hi), b_.cmp_ult(wi, p_Wi))
            if is3:
                di = b_.add(b_.select(nxt, u["d1"], u["d0"]), zo)
                ok = b_.land(b_.cmp_ult(di, params["p_Di"]), ok)
                # Columns past N_wg decode to z >= Z.
                ok = b_.land(ok, b_.cmp_lt(z, params["p_Z"]))
            else:
                ok = b_.land(ok, b_.cmp_lt(y, p_Y))
            return off, ok

    def dy_descriptor(b_: IRBuilder, row: Value, col: Value):
        k_out = b_.add(block_m_off_v, row)
        if grouped:
            # dY is NHWK with the full K; group g owns the output-channel slab
            # [g*kpg, (g+1)*kpg).  Fold the group base into the (stride-1) k_out
            # coord — no descriptor change needed.
            k_out = b_.add(k_out, b_.mul(group_v, c_kpg))
        k_wg_red = b_.add(k_off_capture[0], col)
        if p.is_pointwise:
            # Flat: offset = k_wg_red * K + k_out
            off = b_.add(b_.mul(k_wg_red, _c_K_ir), k_out)
            kred_ok = b_.cmp_lt(k_wg_red, _c_wgK_ir)
            kout_ok = b_.cmp_lt(k_out, _c_wgM_ir)
            return off, b_.land(kred_ok, kout_ok)
        if ukd:
            return dy_offset_ukd(b_, k_out, col)
        return dY_desc.offset(b_, k_wg=k_wg_red, k_out=k_out)

    def x_descriptor(b_: IRBuilder, row: Value, col: Value):
        k_val = b_.add(block_n_off_v, row)  # N_wg: filter+channel position
        m_val = b_.add(k_off_capture[0], col)  # K_wg: output spatial position
        if p.is_pointwise:
            # Flat: offset = k_wg * C + n_wg (n_wg == c for 1x1)
            off = b_.add(b_.mul(m_val, _c_C_ir), k_val)
            kwg_ok = b_.cmp_lt(m_val, _c_wgK_ir)
            nwg_ok = b_.cmp_lt(k_val, _c_wgN_ir)
            return off, b_.land(kwg_ok, nwg_ok)
        if ukd:
            return x_offset_ukd(b_, k_val, col)
        if grouped:
            # X (NHWC, full C): the grouped make_a_descriptor selects the group's
            # channel slab via the ``group`` embed (c = group*cpg + c_in_group).
            return X_desc.offset(b_, m=m_val, k=k_val, group=group_v)
        return X_desc.offset(b_, m=m_val, k=k_val)

    if spec.async_dma and not _wmma_async:
        # K-outer: rows are K_wg, columns are the free axis. A chunk is then a
        # run along the free axis at one k_wg, which is contiguous in global for
        # both operands -- exactly what the intrinsic requires.
        # contig_cols: a chunk must stay inside one contiguous global run. For dY
        # (NHWK) the free axis is k_out, dense over kpg; for X (NHWC) it is the
        # inner c of N_wg=(y,x,c), dense only over cpg -- a wider chunk would
        # cross a filter position and silently fetch the wrong elements.
        # max_dwords: the arch's own cap on how many dwords per lane its
        # buffer_load_lds can move (CDNA3 has only the dword form; the b96/b128
        # forms arrived with CDNA4). Over-wide is not diagnosed -- the backend
        # aborts the process -- so the cap belongs here, at the width choice.
        from rocke.core.arch import ArchTarget

        _async_max_dwords = ArchTarget.from_gfx(arch).async_lds_max_dwords
        a_loader = AsyncTileLoader.from_tile(
            tile_rows=block_k,
            tile_cols=block_m,
            block_size=threads,
            wave_size=spec.wave_size,
            elem_dtype=ir_dtype_a,
            max_dwords=_async_max_dwords,
            contig_cols=p_load.kpg,
        )
        b_loader = AsyncTileLoader.from_tile(
            tile_rows=block_k,
            tile_cols=block_n,
            block_size=threads,
            wave_size=spec.wave_size,
            elem_dtype=ir_dtype_b,
            max_dwords=_async_max_dwords,
            contig_cols=p_load.cpg,
        )
        a_sync_loader = None
        b_sync_loader = None
    else:
        a_loader = None
        b_loader = None
        if spec.lds_k_outer:
            # K-outer tile: rows are K_wg, columns are the free axis (M for dY,
            # inner-C of N_wg for X). The free axis is stride-1 in global AND
            # contiguous in LDS, so the classic vector_axis="col" loader applies
            # directly and its store collapses to a single wide smem_store_vN --
            # no transpose-on-store, no per-element scatter.
            a_tile_rows, a_tile_cols = block_k, block_m
            b_tile_rows, b_tile_cols = block_k, block_n
            a_axis = b_axis = "col"
            a_vec = CoalescedTileLoader.choose_vec(
                tile_rows=a_tile_rows,
                tile_cols=a_tile_cols,
                block_size=threads,
                max_vec=_wgrad_free_axis_vec(
                    p_load.kpg, spec.data.dtype_a, spec.vector_size_a
                ),
                vector_axis="col",
            )
            b_vec = CoalescedTileLoader.choose_vec(
                tile_rows=b_tile_rows,
                tile_cols=b_tile_cols,
                block_size=threads,
                max_vec=_wgrad_free_axis_vec(
                    p_load.cpg, spec.data.dtype_b, spec.vector_size_b
                ),
                vector_axis="col",
            )
        else:
            a_tile_rows, a_tile_cols = block_m, block_k
            b_tile_rows, b_tile_cols = block_n, block_k
            a_axis, b_axis = axis_a, axis_b
            a_vec, b_vec = load_vec_a, load_vec_b

        a_sync_loader = CoalescedTileLoader(
            tile_rows=a_tile_rows,
            tile_cols=a_tile_cols,
            block_size=threads,
            load_vec=a_vec,
            elem_dtype=ir_dtype_a,
            vector_axis=a_axis,
        )
        b_sync_loader = CoalescedTileLoader(
            tile_rows=b_tile_rows,
            tile_cols=b_tile_cols,
            block_size=threads,
            load_vec=b_vec,
            elem_dtype=ir_dtype_b,
            vector_axis=b_axis,
        )
        if presplit:
            a_sync_loader = _PresplitStores(
                a_sync_loader, a_kouter_stride, spec.tf32_global_presplit_a
            )
            b_sync_loader = _PresplitStores(
                b_sync_loader, b_kouter_stride, spec.tf32_global_presplit_b
            )

    # The gfx1250 async loop keeps the plain pipeline's (hint-free) policy; the
    # MFMA async loop keeps its own.
    schedule = SchedulePolicy.for_pipeline(
        "async_dma" if spec.async_dma and not _wmma_async else spec.pipeline
    )
    schedule.emit_prologue(b)

    def emit_load_phase(k_off: Value, A_dst: Value, B_dst: Value) -> None:
        k_off_capture[0] = k_off

        if spec.lds_k_outer:
            # The K-outer tile is indexed (k, free); the descriptors take
            # (free, k). Swap the two coordinates -- the descriptors themselves
            # are unchanged, so the global addressing stays byte-identical.
            # Shared by the synchronous and the direct-load paths.
            def _dy_kouter(b_, row, col):
                return dy_descriptor(b_, col, row)

            def _x_kouter(b_, row, col):
                return x_descriptor(b_, col, row)

            a_desc_fn, b_desc_fn = _dy_kouter, _x_kouter
        else:
            a_desc_fn, b_desc_fn = dy_descriptor, x_descriptor

        if _wmma_async:
            a_sync_loader.load_async_to_lds(
                b,
                tid=tid,
                smem_dst=A_dst,
                descriptor=a_desc_fn,
                ptr=dY,
                num_bytes=dY_bytes,
            )
            b_sync_loader.load_async_to_lds(
                b,
                tid=tid,
                smem_dst=B_dst,
                descriptor=b_desc_fn,
                ptr=X,
                num_bytes=X_bytes,
            )
            return

        if spec.async_dma:
            from rocke.core.ir import CACHE_STREAM

            a_slot = a_loader.bind(b, smem_dst=A_dst, wave_id=warp_id)
            a_slot.issue(
                b,
                tid=tid,
                rsrc=dy_rsrc,
                descriptor=a_desc_fn,
                coherency=CACHE_STREAM,
            )
            b_slot = b_loader.bind(b, smem_dst=B_dst, wave_id=warp_id)
            b_slot.issue(
                b, tid=tid, rsrc=x_rsrc, descriptor=b_desc_fn, coherency=CACHE_STREAM
            )
            return

        a_sync_loader.load(
            b, tid=tid, smem_dst=A_dst, descriptor=a_desc_fn, rsrc=dy_rsrc
        )
        b_sync_loader.load(
            b, tid=tid, smem_dst=B_dst, descriptor=b_desc_fn, rsrc=x_rsrc
        )

    def _split_desc_fns():
        """The (A, B) descriptor callbacks for the split global-read path.

        Mirrors the ``lds_k_outer`` coordinate swap inside
        :func:`emit_load_phase`: the K-outer tile is indexed ``(k, free)`` while
        the descriptors take ``(free, k)``. Emits no IR, so hoisting it out of
        the loader call cannot perturb SSA numbering.
        """
        if spec.lds_k_outer:

            def _dy_kouter(b_, row, col):
                return dy_descriptor(b_, col, row)

            def _x_kouter(b_, row, col):
                return x_descriptor(b_, col, row)

            return _dy_kouter, _x_kouter
        return dy_descriptor, x_descriptor

    def emit_wmma_phase(
        A_src: Value, B_src: Value, iter_vars: Sequence[Value]
    ) -> List[Value]:
        a_map = op.a_layout()
        b_map = op.b_layout()
        a_row_in_atom, a_k_in_atom = a_map.coord(b, lane, 0)
        b_k_in_atom, b_col_in_atom = b_map.coord(b, lane, 0)
        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        new_accs: List[Value] = list(iter_vars)
        for kk in range(k_atoms):
            k_tile_base = b.const_i32(kk * spec.warp_tile_k)
            a_rows = []
            for mi in range(mfmas_m):
                atom_row = b.add(warp_m_off, b.const_i32(mi * spec.warp_tile_m))
                if spec.lds_k_outer:
                    a_rows.append(
                        _tr_frag(
                            A_src, atom_row, k_tile_base, spec.warp_tile_m, a_per_lane
                        )
                    )
                    continue
                a_rows.append(
                    _emit_frag_smem_load(
                        b,
                        A_src,
                        a_row_in_atom,
                        a_k_in_atom,
                        atom_row,
                        k_tile_base,
                        a_per_lane,
                        smem_dtype=_smem_dtype,
                    )
                )
            b_cols = []
            for ni in range(mfmas_n):
                atom_row = b.add(warp_n_off, b.const_i32(ni * spec.warp_tile_n))
                if spec.lds_k_outer:
                    b_cols.append(
                        _tr_frag(
                            B_src, atom_row, k_tile_base, spec.warp_tile_n, b_per_lane
                        )
                    )
                    continue
                b_cols.append(
                    _emit_frag_smem_load(
                        b,
                        B_src,
                        b_col_in_atom,
                        b_k_in_atom,
                        atom_row,
                        k_tile_base,
                        b_per_lane,
                        smem_dtype=_smem_dtype,
                    )
                )
            flat = 0
            for mi in range(mfmas_m):
                for ni in range(mfmas_n):
                    new_accs[flat] = b.mma(op, a_rows[mi], b_cols[ni], new_accs[flat])
                    flat += 1
        return new_accs

    # ---- K-outer transpose-read fragment feed -------------------------------
    # For a K-outer tile ``T[k][mn]`` the MFMA operand of lane ``l`` is obtained
    # with ``n//4`` ``ds_read_b64_tr_b16`` at
    #     row(r) = k_base + (l // MN)*n + ((l % 16)//4) + 4*r   r in [0, n//4)
    #     col    = mn_base + ((l % MN)//16)*16 + (l % 4)*4
    # after which lane ``l`` holds ``T[k_base .. k_base+n-1][mn_base + l % MN]``
    # -- exactly the ``n`` K-contiguous elements the atom wants for its column.
    #
    # ``n`` is the per-lane operand length, which is what sets the k-stride
    # between lane groups: MFMA lane ``l`` owns ``k = (l // MN)*n .. +n-1``.
    # It is 8 for 32x32x16 and 16x16x32, and 4 for 16x16x16. Hardcoding the
    # stride at 8 made the 16x16x16 atom read k rows 8..27 of a 16-row tile --
    # past the end of the K-outer tile, so the fragment was garbage. The
    # emitted IR is unchanged for the two 8-element atoms.
    # test_lds_k_outer_matches_default pins the mapping against the M-outer path.
    # These are only materialised on the K-outer path: emitting them
    # unconditionally would add IR ops to every existing config and move the
    # golden. Guarded so the default path stays byte-identical.
    if spec.lds_k_outer and (presplit or not _kouter_plain_read(spec)):
        _tr_reader = ConvKOuterFragmentReader(wave_size=spec.wave_size, arch=arch).bind(
            b, lane
        )

    def _tr_frag(
        smem: Value,
        mn_base: Value,
        k_base: Value,
        mn_atom: int,
        n: int,
        dtype: Optional[Type] = None,
    ):
        """One MMA operand fragment from a K-outer tile via transpose reads.

        Thin binding of :class:`ConvKOuterFragmentReader`, which owns the lane
        mapping for both wave regimes and is shared with the other backward
        instance. The mapping is the part that is easy to get subtly wrong --
        two engines agreeing on the same wrong formula still reads a transposed
        operand -- so it lives in one place, mirroring ``rocke_conv_tr_frag`` in
        the C++ engine.
        """
        return _tr_reader.fragment(
            b,
            smem,
            mn_base,
            k_base,
            mn_atom=mn_atom,
            n=n,
            dtype=dtype or (_smem_dtype if _smem_dtype is not None else F16),
        )

    def _presplit_frag(
        smem: Value, mn_base: Value, k_base: Value, mn_atom: int, n: int, small_col: int
    ):
        """Both bf16 halves of a pre-split K-outer fragment (transpose reads)."""
        big = _tr_frag(smem, mn_base, k_base, mn_atom, n, BF16)
        small = _tr_frag(
            smem, b.add(mn_base, b.const_i32(small_col)), k_base, mn_atom, n, BF16
        )
        return big, small

    def _kouter_operand(smem: Value, k_row: Value, mn_col: Value, n: int) -> Value:
        """An fp32-storage K-outer fragment: ``n`` elements down ``k`` at
        column ``mn_col``, one single-element read each (one in all for the
        fp32 atoms), joined in k order and handed to the MMA."""
        if n == 1:
            return _load_mma_operand(
                b, smem, k_row, mn_col, 1, smem_dtype=_smem_dtype, data=spec.data
            )
        parts = [
            b.smem_load_vN(
                smem,
                k_row if i == 0 else b.add(k_row, b.const_i32(i)),
                mn_col,
                dtype=F32,
                n=1,
            )
            for i in range(n)
        ]
        return _to_mma_operand(b, concat_tree(b, parts), spec.data)

    def emit_mfma_phase(
        A_src: Value,
        B_src: Value,
        iter_vars: Sequence[Value],
        between_steps: Optional[Callable[[int, int], None]] = None,
    ) -> List[Value]:
        """One K tile of MFMAs; ``between_steps(kk, k_atoms)`` (when given)
        runs after each of the ``k_atoms`` steps, for a K loop that places
        other work among the MFMAs."""
        if op.family == "wmma":
            return emit_wmma_phase(A_src, B_src, iter_vars)

        decoded = decode_mfma_lanes(b, atom, lane)
        m_in_atom = decoded.m_in_atom
        n_in_atom = decoded.n_in_atom
        k_blk = decoded.k_blk

        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        new_accs: List[Value] = list(iter_vars)

        for kk in range(k_atoms):
            col_base = b.add(
                b.mul(k_blk, b.const_i32(a_per_lane)),
                b.const_i32(kk * spec.warp_tile_k),
            )
            a_rows = []
            for mi in range(mfmas_m):
                if presplit:
                    a_rows.append(
                        _presplit_frag(
                            A_src,
                            b.add(warp_m_off, b.const_i32(mi * spec.warp_tile_m)),
                            b.const_i32(kk * spec.warp_tile_k),
                            spec.warp_tile_m,
                            a_per_lane,
                            a_kouter_stride,
                        )
                    )
                    continue
                if spec.lds_k_outer and _kouter_plain_read(spec):
                    # One element per lane, read in place at (k, m).
                    a_rows.append(
                        _kouter_operand(
                            A_src,
                            col_base,
                            b.add(
                                warp_m_off,
                                b.add(b.const_i32(mi * spec.warp_tile_m), m_in_atom),
                            ),
                            a_per_lane,
                        )
                    )
                    continue
                if spec.lds_k_outer:
                    a_rows.append(
                        _tr_frag(
                            A_src,
                            b.add(warp_m_off, b.const_i32(mi * spec.warp_tile_m)),
                            b.const_i32(kk * spec.warp_tile_k),
                            spec.warp_tile_m,
                            a_per_lane,
                        )
                    )
                    continue
                a_row = b.add(
                    warp_m_off, b.add(b.const_i32(mi * spec.warp_tile_m), m_in_atom)
                )
                # Once per fragment, outside the (mi, ni) MMA loop: the TF32
                # reinterpret is free, and the gfx950 split it feeds is shared
                # by every MMA that reuses the fragment. Exactly the old
                # _emit_smem_load unless tf32.
                a_rows.append(
                    _load_mma_operand(
                        b,
                        A_src,
                        a_row,
                        col_base,
                        a_per_lane,
                        smem_dtype=_smem_dtype,
                        data=spec.data,
                    )
                )

            b_cols = []
            for ni in range(mfmas_n):
                if presplit:
                    b_cols.append(
                        _presplit_frag(
                            B_src,
                            b.add(warp_n_off, b.const_i32(ni * spec.warp_tile_n)),
                            b.const_i32(kk * spec.warp_tile_k),
                            spec.warp_tile_n,
                            b_per_lane,
                            b_kouter_stride,
                        )
                    )
                    continue
                if spec.lds_k_outer and _kouter_plain_read(spec):
                    b_cols.append(
                        _kouter_operand(
                            B_src,
                            col_base,
                            b.add(
                                warp_n_off,
                                b.add(b.const_i32(ni * spec.warp_tile_n), n_in_atom),
                            ),
                            b_per_lane,
                        )
                    )
                    continue
                if spec.lds_k_outer:
                    b_cols.append(
                        _tr_frag(
                            B_src,
                            b.add(warp_n_off, b.const_i32(ni * spec.warp_tile_n)),
                            b.const_i32(kk * spec.warp_tile_k),
                            spec.warp_tile_n,
                            b_per_lane,
                        )
                    )
                    continue
                b_row = b.add(
                    warp_n_off, b.add(b.const_i32(ni * spec.warp_tile_n), n_in_atom)
                )
                b_cols.append(
                    _load_mma_operand(
                        b,
                        B_src,
                        b_row,
                        col_base,
                        b_per_lane,
                        smem_dtype=_smem_dtype,
                        data=spec.data,
                    )
                )

            flat = 0
            for mi in range(mfmas_m):
                for ni in range(mfmas_n):
                    if presplit:
                        acc = _emit_tf32_presplit_mma(
                            b, op, a_rows[mi], b_cols[ni], new_accs[flat]
                        )
                    else:
                        acc = _emit_mfma(
                            b, atom, a_rows[mi], b_cols[ni], new_accs[flat]
                        )
                    new_accs[flat] = acc
                    flat += 1

            schedule.emit_after_mfma_step(
                b,
                # Pre-split: two transpose reads per bf16 half, two halves.
                ds_read_count=(mfmas_m + mfmas_n)
                * _ds_reads_per_frag
                * (2 if presplit else 1),
                mfma_count=mfmas_m * mfmas_n * _mfma_issues_per_atom,
            )
            if between_steps is not None:
                between_steps(kk, k_atoms)

        return new_accs

    def _emit_streamk_tiles() -> None:
        """Stream-K body: a loop over this CTA's work items.

        A work item is one output tile plus the slice of its MAC iterations this
        CTA owns. A non-persistent CTA walks the tiles its iteration range
        touches (exactly one whole tile for a data-parallel CTA); a persistent
        CTA first round-robins the data-parallel tiles and then walks its
        stream-K range. Every item runs the ordinary K loop over its slice and
        then the configured fixup, so the GEMM body is emitted once.

        The kernel is shape- and pool-agnostic: the partition arrives as the
        ``sk_*`` kernargs (see ``ConvArgs.streamk_partition``), so every loop
        bound below is a CTA-uniform runtime value.

        The tile mapping and group fold rebind the offsets the descriptor
        closures read, exactly as the split-K path binds its K slice.
        """
        nonlocal block_m_off_v, block_n_off_v, group_v, grid
        from rocke.helpers.streamk import (
            StreamKIterArgs,
            emit_streamk_iter_range,
            emit_streamk_sk_start_iter,
        )

        reduction = spec.streamk_reduction
        persistent = spec.streamk == "persistent"
        c_one = b.const_i32(1)
        c_ipt = params["sk_iters_per_tile"]
        c_dp_tiles = params["sk_dp_tiles"]
        c_sk_ctas = params["sk_ctas"]
        c_per_cta = params["sk_iters_per_cta"]
        c_extra = params["sk_extra_iters"]
        sk_args = StreamKIterArgs(
            iters_per_tile=c_ipt,
            dp_tiles=c_dp_tiles,
            total_dp_iters=b.to_sgpr_u32(b.mul(c_dp_tiles, c_ipt)),
            iters_per_sk_cta=c_per_cta,
            extra_iters=c_extra,
        )
        cta = b.to_sgpr_u32(b.block_id_x())
        if persistent:
            c_pool = params["sk_pool"]
            # DP tiles cta, cta + pool, ... : ceil((dp_tiles - cta) / pool).
            # cta < pool, so the numerator is never negative.
            n_dp = b.div(b.add(b.sub(c_dp_tiles, cta), b.sub(c_pool, c_one)), c_pool)
            rng = emit_streamk_iter_range(b, cta, sk_args, dp=False)
            first_tile = b.div(rng.start, c_ipt)
            last_tile = b.div(b.sub(rng.end, c_one), c_ipt)
            n_sk = b.add(b.sub(last_tile, first_tile), c_one)
            # An all-DP partition has no stream-K CTAs; persistent CTAs are
            # either all stream-K CTAs or none of them.
            n_sk = b.select(b.cmp_lt(cta, c_sk_ctas), n_sk, c0)
            n_items = b.to_sgpr_u32(b.add(n_dp, n_sk))
            sk_cta = cta
        else:
            rng = emit_streamk_iter_range(b, cta, sk_args, dp=True)
            first_tile = b.div(rng.start, c_ipt)
            last_tile = b.div(b.sub(rng.end, c_one), c_ipt)
            n_items = b.to_sgpr_u32(b.add(b.sub(last_tile, first_tile), c_one))
            sk_cta = rng.sk_cta

        n_waves = spec.warp_m * spec.warp_n
        n_slots = len(accs) * c_per_lane

        def _flag_idx(sk_idx: Value) -> Value:
            # One flag per (stream-K CTA, wave): a consumer lane only ever
            # reads the partial its own wave's lane wrote, so each wave can
            # release and acquire independently with no workgroup barrier.
            return b.add(b.mul(sk_idx, b.const_i32(n_waves)), warp_id)

        def _slot_base(sk_idx: Value) -> Value:
            # Partials are [sk_cta][slot][tid] f32: lanes of one slot are
            # adjacent, so every partial store and load is fully coalesced.
            return b.add(b.mul(sk_idx, b.const_i32(n_slots * threads)), tid)

        def _store_partial(sk_idx: Value, vals: Sequence[Value]) -> None:
            base = _slot_base(sk_idx)
            for ai, acc in enumerate(vals):
                for i in range(c_per_lane):
                    off = b.add(base, b.const_i32((ai * c_per_lane + i) * threads))
                    b.global_store(sk_partials, off, b.vec_extract(acc, i), align=4)
            b.fence(scope="agent", ordering="release")
            b.global_flag_store(sk_flags, _flag_idx(sk_idx), c_one)

        def _load_partial(sk_idx: Value) -> List[Value]:
            base = _slot_base(sk_idx)
            out = []
            for ai in range(len(accs)):
                comps = [
                    b.global_load_f32(
                        sk_partials,
                        b.add(base, b.const_i32((ai * c_per_lane + i) * threads)),
                    )
                    for i in range(c_per_lane)
                ]
                out.append(b.vec_pack(comps, F32))
            return out

        def _sk_cta_of(it: Value) -> Value:
            # The stream-K CTA owning global iteration ``it``: CTAs below
            # extra_iters own iters_per_sk_cta + 1 iterations, the rest one fewer.
            rel = b.sub(it, sk_args.total_dp_iters)
            wide = b.add(c_per_cta, c_one)
            boundary = b.mul(c_extra, wide)
            lead = b.div(rel, wide)
            tail = b.add(c_extra, b.div(b.sub(rel, boundary), c_per_cta))
            return b.select(b.cmp_lt(rel, boundary), lead, tail)

        def _store_tile(vals: Sequence[Value]) -> None:
            _emit_wgrad_direct_epilogue(
                b, spec, vals, grid, dw_rsrc, params, group=group_v
            )

        loop = b.scf_for(c0, n_items, c_one, iv_name="sk_item")
        with loop as item:
            if persistent:
                is_dp = b.cmp_lt(item, n_dp)
                dp_tile = b.add(cta, b.mul(item, c_pool))
                sk_tile = b.add(first_tile, b.sub(item, n_dp))
                tile = b.to_sgpr_u32(b.select(is_dp, dp_tile, sk_tile))
                dp_start = b.mul(tile, c_ipt)
                item_start = b.select(is_dp, dp_start, rng.start)
                item_end = b.select(is_dp, b.add(dp_start, c_ipt), rng.end)
            else:
                tile = b.to_sgpr_u32(b.add(first_tile, item))
                item_start = rng.start
                item_end = rng.end
            tile_start = b.mul(tile, c_ipt)
            tile_end = b.add(tile_start, c_ipt)
            lo = b.sub(b.smax(item_start, tile_start), tile_start)
            hi = b.sub(b.smin(item_end, tile_end), tile_start)

            # Tile -> (group, m_tile, n_tile). Groups are folded into GEMM-M
            # group-fastest, CK's i_g = tile_m % GemmBatch; m_tiles is defined
            # per group, so the fold is exact for any wg_M.
            n_tile = b.mod(tile, p_num_pid_n)
            m_idx = b.div(tile, p_num_pid_n)
            if grouped:
                group_v = b.to_sgpr_u32(b.mod(m_idx, p_groups))
                m_tile = b.div(m_idx, p_groups)
            else:
                m_tile = m_idx
            block_m_off_v = b.to_sgpr_u32(b.mul(m_tile, b.const_i32(block_m)))
            block_n_off_v = b.to_sgpr_u32(b.mul(n_tile, b.const_i32(block_n)))
            grid = dc_replace(
                grid, block_m_off=block_m_off_v, block_n_off=block_n_off_v
            )

            k_lo_t = b.to_sgpr_u32(b.mul(lo, c_block_k))
            k_hi_t = b.to_sgpr_u32(b.mul(hi, c_block_k))
            for_op = b.scf_for_iter(k_lo_t, k_hi_t, c_block_k, accs, iv_name="k0")
            with for_op as (k0, iter_vars):
                emit_load_phase(k0, A_smem, B_smem)
                b.sync()
                new_accs = emit_mfma_phase(A_smem, B_smem, iter_vars)
                b.sync()
                b.scf_yield(*new_accs)
            tile_accs = for_op.results

            if reduction in ("linear", "tree"):
                # Whether this item covers the start / the end of its tile. A
                # data-parallel tile (and every tile of an all-DP partition)
                # has both. Built only for the flag-handoff fixups, so the
                # atomic and workspace bodies carry no dead compares.
                started = b.cmp_eq(lo, c0)
                ended = b.cmp_eq(hi, c_ipt)

            if reduction == "atomic":
                _emit_wgrad_split_k_epilogue(
                    b,
                    spec,
                    atom,
                    tile_accs,
                    warp_m_idx,
                    warp_n_idx,
                    lane,
                    block_m_off_v,
                    block_n_off_v,
                    dW,
                    c_per_lane,
                    params,
                    group=group_v,
                )
            elif reduction == "workspace":
                _emit_wgrad_workspace_store_epilogue(
                    b,
                    spec,
                    atom,
                    tile_accs,
                    warp_m_idx,
                    warp_n_idx,
                    lane,
                    block_m_off_v,
                    block_n_off_v,
                    ws_ptr,
                    c_per_lane,
                    params,
                    gm_group=group_v,
                    replica_sel=cta,
                )
            elif reduction == "linear":
                # A data-parallel tile has started and ended, so it folds no
                # partners and stores.
                with b.scf_if_else(started) as (owner, contributor):
                    with owner:
                        # Fold every later contributor in order, then store once.
                        last = _sk_cta_of(b.sub(tile_end, c_one))
                        n_partners = b.select(ended, c0, b.sub(last, sk_cta))
                        fold = b.scf_for_iter(
                            c_one,
                            b.to_sgpr_u32(b.add(n_partners, c_one)),
                            c_one,
                            [(f"sk_{nm}", v) for (nm, _), v in zip(accs, tile_accs)],
                            iv_name="sk_p",
                        )
                        with fold as (pi, folded):
                            partner = b.add(sk_cta, pi)
                            b.global_flag_wait_eq(sk_flags, _flag_idx(partner), c_one)
                            parts = _load_partial(partner)
                            b.scf_yield(
                                *[b.vector_add(v, q) for v, q in zip(folded, parts)]
                            )
                        _store_tile(fold.results)
                    with contributor:
                        _store_partial(sk_cta, tile_accs)
            else:
                # Tree: round r pairs CTAs 2^r apart within the tile. A receiver
                # folds its partner in; the first round in which a contributor
                # is not a receiver it publishes its sum and drops out. The
                # round count is a kernarg (0 for an all-DP partition), so the
                # rounds are a runtime loop carrying the partial sums, the pair
                # stride and a dropped-out flag; every predicate is uniform.
                not_started = b.lnot(started)
                local = b.sub(sk_cta, _sk_cta_of(tile_start))
                zero_acc = b.zero_vec_f32(c_per_lane)
                c_two = b.const_i32(2)
                n_acc = len(accs)
                rounds = b.scf_for_iter(
                    c0,
                    params["sk_tree_rounds"],
                    c_one,
                    [(f"skt_{nm}", v) for (nm, _), v in zip(accs, tile_accs)]
                    + [("skt_stride", c_one), ("skt_done", c0)],
                    iv_name="sk_r",
                )
                with rounds as (_r, carried):
                    vals = list(carried[:n_acc])
                    stride = carried[n_acc]
                    live = b.cmp_eq(carried[n_acc + 1], c0)
                    partner = b.add(sk_cta, stride)
                    in_tile = b.land(
                        b.lnot(ended),
                        b.cmp_lt(
                            emit_streamk_sk_start_iter(b, partner, sk_args), tile_end
                        ),
                    )
                    is_recv = b.cmp_eq(b.mod(local, b.mul(stride, c_two)), c0)
                    recv = b.land(b.land(is_recv, in_tile), live)
                    with b.scf_if(recv):
                        b.global_flag_wait_eq(sk_flags, _flag_idx(partner), c_one)
                    # Non-receivers read slot 0 (always in bounds) and discard it.
                    parts = _load_partial(b.select(recv, partner, c0))
                    vals = [
                        b.vector_add(v, b.select(recv, q, zero_acc))
                        for v, q in zip(vals, parts)
                    ]
                    send = b.land(b.land(not_started, b.lnot(is_recv)), live)
                    with b.scf_if(send):
                        _store_partial(sk_cta, vals)
                    b.scf_yield(
                        *vals,
                        b.mul(stride, c_two),
                        b.select(send, c_one, carried[n_acc + 1]),
                    )
                with b.scf_if(started):
                    _store_tile(list(rounds.results[:n_acc]))

    if _is_streamk:
        _emit_streamk_tiles()
        return b.kernel

    # ---- K loop ----
    # k_lo / k_hi select the slice this CTA processes: k_lo = slice*ks,
    # k_hi = k_lo + ks (SGPR-pinned, scalar arith); an unsplit launch passes
    # ks_count = 1, which makes that the whole padded reduction.
    _k_upper = c_wg_K if k_hi is None else k_hi

    # Where a prefetch past the slice end is sent. The double-buffered loops
    # compute two tiles per step, and with an odd tile count the second one
    # lies past _k_upper; that reads zero only at the real end of the tensor.
    # Under split-K _k_upper is a slice end inside it, so the stray tile would
    # be the next slice's first -- redirect it to wg_K, which zero-fills.
    _k_zero_fill = None if k_hi is None else c_wg_K

    if spec.prefetch_global_regs and spec.unroll_k:
        # Overlapped register-prefetch K loop on two LDS buffers (the forward
        # kernel's, with the split-K redirect of the unroll_k loop). The phase
        # of tile t first issues tile t+2's global reads into VGPRs, then runs
        # tile t's MFMAs out of one buffer while it stores (splits, for
        # pre-split TF32 tiles) the tile t+1 it carries in VGPRs into the
        # other buffer, the stores spread between the MFMA steps so the split
        # shares the issue with the MFMAs. One LDS-only barrier per phase
        # publishes the stored buffer and orders this tile's fragment reads
        # ahead of the stores that reuse its buffer two tiles later. The body
        # is unrolled twice to bind each phase to a build-time buffer; a read
        # past _k_upper (the trailing phase of an odd tile count, the
        # prefetches of the last phases) is sent to the zero-filled wg_K under
        # split-K and reads zero past the tensor otherwise, so the extra
        # phase adds nothing.
        c_2block_k = b.const_i32(2 * block_k)
        _a_fn, _b_fn = _split_desc_fns()

        def _clamp(k_next: Value) -> Value:
            if _k_zero_fill is None:
                return k_next
            return b.select(b.cmp_lt(k_next, _k_upper), k_next, _k_zero_fill)

        def _load_regs(k_off: Value):
            k_off_capture[0] = k_off
            a_st = a_sync_loader.load_global(b, tid=tid, descriptor=_a_fn, rsrc=dy_rsrc)
            b_st = b_sync_loader.load_global(b, tid=tid, descriptor=_b_fn, rsrc=x_rsrc)
            return a_st, b_st

        def _chunks(staged, A_dst, B_dst):
            return [(a_sync_loader, A_dst, item) for item in staged[0]] + [
                (b_sync_loader, B_dst, item) for item in staged[1]
            ]

        def _overlapped_phase(bufs, accs_in, staged):
            A_src, B_src, A_dst, B_dst = bufs
            work = _chunks(staged, A_dst, B_dst)
            done = [0]

            def _store_until(end: int) -> None:
                while done[0] < end:
                    loader, dst, item = work[done[0]]
                    loader.store_lds(b, smem_dst=dst, staged=[item])
                    done[0] += 1

            def _between(kk: int, steps: int) -> None:
                _store_until((len(work) * (kk + 1)) // steps)

            out = emit_mfma_phase(A_src, B_src, accs_in, between_steps=_between)
            _store_until(len(work))
            return out

        def _with_values(template, values):
            return [(r, c, v) for (r, c, _), v in zip(template, values)]

        # Prologue: tile k_lo into buffer 0, tile k_lo + 1 in flight in VGPRs.
        _a0, _b0 = _load_regs(k_lo)
        for loader, dst, item in _chunks((_a0, _b0), A_smem, B_smem):
            loader.store_lds(b, smem_dst=dst, staged=[item])
        _a1, _b1 = _load_regs(_clamp(b.add(k_lo, c_block_k)))
        b.sync_lds_only()
        _n_acc = len(accs)
        _n_a = len(_a1)
        _iter = (
            list(accs)
            + [(f"pgra{i}", v) for i, (_, _, v) in enumerate(_a1)]
            + [(f"pgrb{i}", v) for i, (_, _, v) in enumerate(_b1)]
        )
        for_op = b.scf_for_iter(k_lo, _k_upper, c_2block_k, _iter, iv_name="k_unroll")
        with for_op as (k_unroll, iter_vars):
            carried = (
                _with_values(_a1, iter_vars[_n_acc : _n_acc + _n_a]),
                _with_values(_b1, iter_vars[_n_acc + _n_a :]),
            )
            k_odd = b.add(k_unroll, c_block_k)
            # Phase A: tile k out of buffer 0, tile k+1 into buffer 1.
            loaded = _load_regs(_clamp(b.add(k_unroll, c_2block_k)))
            k_off_capture[0] = k_unroll
            accs_a = _overlapped_phase(
                (A_smem, B_smem, A_smem2, B_smem2), list(iter_vars[:_n_acc]), carried
            )
            b.sync_lds_only()
            # Phase B: the buffers swap roles.
            carried = _load_regs(_clamp(b.add(k_unroll, b.const_i32(3 * block_k))))
            k_off_capture[0] = k_odd
            accs_b = _overlapped_phase(
                (A_smem2, B_smem2, A_smem, B_smem), accs_a, loaded
            )
            b.sync_lds_only()
            b.scf_yield(
                *accs_b, *[v for _, _, v in carried[0]], *[v for _, _, v in carried[1]]
            )
        final_accs = list(for_op.results)[:_n_acc]
    elif spec.unroll_k:
        # AOT double-buffered K-loop, same shape as the forward conv's: the
        # trip count is runtime, so an LDS buffer cannot be picked by
        # ``bufs[it % 2]``. The body is unrolled twice and steps by
        # 2*block_k, which binds each phase to a build-time buffer while still
        # alternating them. One barrier per tile publishes the prefetched
        # buffer and orders the current tile's ds_reads ahead of the prefetch
        # that reuses that buffer two tiles later.
        c_2block_k = b.const_i32(2 * block_k)

        # Prologue: stage the first tile of the slice into buf0 and publish it.
        emit_load_phase(k_lo, A_smem, B_smem)
        b.sync()

        for_op_uk = b.scf_for_iter(k_lo, _k_upper, c_2block_k, accs, iv_name="k_unroll")
        with for_op_uk as (k_unroll, iter_accs):
            k_odd = b.add(k_unroll, c_block_k)
            k_nxt_pair = b.add(k_unroll, c_2block_k)
            k_odd_load = (
                k_odd
                if _k_zero_fill is None
                else b.select(b.cmp_lt(k_odd, _k_upper), k_odd, _k_zero_fill)
            )

            # Phase A: prefetch tile k+1 into buf1, MFMA tile k out of buf0.
            emit_load_phase(k_odd_load, A_smem2, B_smem2)
            k_off_capture[0] = k_unroll
            accs_a = emit_mfma_phase(A_smem, B_smem, list(iter_accs))
            # Publishes buf1 and drains buf0's ds_reads.
            b.sync()

            # Phase B: the buffers swap roles.
            emit_load_phase(k_nxt_pair, A_smem, B_smem)
            k_off_capture[0] = k_odd
            accs_b = emit_mfma_phase(A_smem2, B_smem2, accs_a)
            b.sync()

            b.scf_yield(*accs_b)
        final_accs = list(for_op_uk.results)
    elif spec.prefetch_global_regs:
        # Register-prefetch K loop. The prologue issues tile k_lo's global
        # reads into VGPRs. Each iteration writes the tile it carries to LDS,
        # publishes it, and only then issues tile k+1's reads, which stay in
        # flight under tile k's MFMAs and arrive as the next iteration's
        # carried values. Both barriers are LDS-only: a full barrier would
        # wait for those reads too. validate()/is_valid_wgrad_spec() keep
        # async_dma, unroll_k and prefetch_addr off this branch. The reads
        # issued in the last iteration lie past _k_upper and are never
        # stored (past the tensor they read zero: buffer loads).
        _a_fn, _b_fn = _split_desc_fns()

        def _load_regs(k_off: Value):
            k_off_capture[0] = k_off
            a_st = a_sync_loader.load_global(b, tid=tid, descriptor=_a_fn, rsrc=dy_rsrc)
            b_st = b_sync_loader.load_global(b, tid=tid, descriptor=_b_fn, rsrc=x_rsrc)
            return a_st, b_st

        _a0, _b0 = _load_regs(k_lo)
        _n_acc = len(accs)
        _n_a = len(_a0)
        _iter = (
            list(accs)
            + [(f"pgra{i}", v) for i, (_, _, v) in enumerate(_a0)]
            + [(f"pgrb{i}", v) for i, (_, _, v) in enumerate(_b0)]
        )
        for_op = b.scf_for_iter(k_lo, _k_upper, c_block_k, _iter, iv_name="k0")
        with for_op as (k0, iter_vars):
            # The (row, col) of each chunk depends only on tid, so the
            # prologue's slots address the carried values of every tile.
            _av = iter_vars[_n_acc : _n_acc + _n_a]
            _bv = iter_vars[_n_acc + _n_a :]
            a_sync_loader.store_lds(
                b, smem_dst=A_smem, staged=[(r, c, v) for (r, c, _), v in zip(_a0, _av)]
            )
            b_sync_loader.store_lds(
                b, smem_dst=B_smem, staged=[(r, c, v) for (r, c, _), v in zip(_b0, _bv)]
            )
            b.sync_lds_only()
            _an, _bn = _load_regs(b.add(k0, c_block_k))
            k_off_capture[0] = k0
            new_accs = emit_mfma_phase(A_smem, B_smem, list(iter_vars[:_n_acc]))
            b.sync_lds_only()
            b.scf_yield(*new_accs, *[v for _, _, v in _an], *[v for _, _, v in _bn])
        final_accs = list(for_op.results)[:_n_acc]
    elif spec.prefetch_addr:
        # Same loop as below, with the global byte offsets of the current tile
        # carried as iteration arguments. Each iteration issues every buffer
        # load from the carried offsets, derives the next tile's offsets while
        # those loads are in flight, and only then writes LDS. The per-thread
        # (row, col) slot decode is loop-invariant and emitted once up front.
        # The last iteration computes offsets for a tile past _k_upper that no
        # load ever consumes.
        #
        # pipeline="compv3" with register_prefetch goes one step further (CK's
        # compv3: one LDS buffer, the next tile prefetched into registers):
        # the loads of tile k+1 are issued before tile k's MFMAs and only
        # written to LDS after them, so the global latency overlaps the math
        # instead of preceding it. Its last iteration loads a tile past
        # _k_upper into LDS that no MFMA reads -- a buffer load, so past the
        # tensor it reads zero. Off register_prefetch, pipeline="compv3" takes
        # the same loop as every other pipeline here.
        _a_fn, _b_fn = _split_desc_fns()
        _a_slots = a_sync_loader.plan_slots(b, tid=tid)
        _b_slots = b_sync_loader.plan_slots(b, tid=tid)

        def _tile_offsets(k_off: Value) -> List[Value]:
            k_off_capture[0] = k_off
            return a_sync_loader.slot_offsets(
                b, slots=_a_slots, descriptor=_a_fn
            ) + b_sync_loader.slot_offsets(b, slots=_b_slots, descriptor=_b_fn)

        _offs0 = _tile_offsets(k_lo)
        _n_acc = len(accs)
        _n_a = len(_a_slots)
        if spec.register_prefetch:
            # validate()/is_valid_wgrad_spec() reject register_prefetch=True
            # unless pipeline="compv3" (and we are already inside the
            # prefetch_addr branch), so the flag alone decides the body here.
            # Prologue: stage tile k_lo into LDS and publish it.
            _st_a = a_sync_loader.issue_slots(
                b, rsrc=dy_rsrc, slots=_a_slots, offsets=_offs0[:_n_a]
            )
            _st_b = b_sync_loader.issue_slots(
                b, rsrc=x_rsrc, slots=_b_slots, offsets=_offs0[_n_a:]
            )
            _offs1 = _tile_offsets(b.add(k_lo, c_block_k))
            a_sync_loader.store_lds(b, smem_dst=A_smem, staged=_st_a)
            b_sync_loader.store_lds(b, smem_dst=B_smem, staged=_st_b)
            b.sync()
            _iter = list(accs) + [(f"pfa_off{i}", v) for i, v in enumerate(_offs1)]
            for_op = b.scf_for_iter(k_lo, _k_upper, c_block_k, _iter, iv_name="k0")
            with for_op as (k0, iter_vars):
                _cur = list(iter_vars[_n_acc:])
                _a_staged = a_sync_loader.issue_slots(
                    b, rsrc=dy_rsrc, slots=_a_slots, offsets=_cur[:_n_a]
                )
                _b_staged = b_sync_loader.issue_slots(
                    b, rsrc=x_rsrc, slots=_b_slots, offsets=_cur[_n_a:]
                )
                _next = _tile_offsets(b.add(k0, b.const_i32(2 * block_k)))
                new_accs = emit_mfma_phase(A_smem, B_smem, list(iter_vars[:_n_acc]))
                b.sync()
                a_sync_loader.store_lds(b, smem_dst=A_smem, staged=_a_staged)
                b_sync_loader.store_lds(b, smem_dst=B_smem, staged=_b_staged)
                b.sync()
                b.scf_yield(*new_accs, *_next)
            final_accs = list(for_op.results)[:_n_acc]
        else:
            _iter = list(accs) + [(f"pfa_off{i}", v) for i, v in enumerate(_offs0)]
            for_op = b.scf_for_iter(k_lo, _k_upper, c_block_k, _iter, iv_name="k0")
            with for_op as (k0, iter_vars):
                _cur = list(iter_vars[_n_acc:])
                _a_staged = a_sync_loader.issue_slots(
                    b, rsrc=dy_rsrc, slots=_a_slots, offsets=_cur[:_n_a]
                )
                _b_staged = b_sync_loader.issue_slots(
                    b, rsrc=x_rsrc, slots=_b_slots, offsets=_cur[_n_a:]
                )
                _next = _tile_offsets(b.add(k0, c_block_k))
                a_sync_loader.store_lds(b, smem_dst=A_smem, staged=_a_staged)
                b_sync_loader.store_lds(b, smem_dst=B_smem, staged=_b_staged)
                b.sync()
                new_accs = emit_mfma_phase(A_smem, B_smem, list(iter_vars[:_n_acc]))
                b.sync()
                b.scf_yield(*new_accs, *_next)
            final_accs = list(for_op.results)[:_n_acc]
    elif _wmma_async:
        # gfx1250 async ping-pong, one barrier per tile. Each phase waits for its
        # own tile's copies (asynccnt 0: nothing else is in flight then), and the
        # barrier both publishes that tile -- the copies and the zero-fill
        # stores of every wave -- and retires the ds_reads of the tile computed
        # out of the other buffer one phase earlier. Only then is the next tile
        # issued into that buffer, and its copies stream while this tile's
        # WMMAs run. The body is unrolled twice so each phase binds a build-time
        # buffer; an odd tile count makes the last phase B compute a tile past
        # _k_upper, redirected to the zero-filled wg_K as the unroll_k loop does.
        c_2block_k = b.const_i32(2 * block_k)

        def _next_load(k_next: Value) -> Value:
            if _k_zero_fill is None:
                return k_next
            return b.select(b.cmp_lt(k_next, _k_upper), k_next, _k_zero_fill)

        emit_load_phase(k_lo, A_smem, B_smem)
        for_op_as = b.scf_for_iter(k_lo, _k_upper, c_2block_k, accs, iv_name="k_async")
        with for_op_as as (k_async, iter_accs):
            k_odd = b.add(k_async, c_block_k)
            k_nxt_pair = b.add(k_async, c_2block_k)

            # Phase A: compute tile k out of buf0 while tile k+1 streams into buf1.
            b.s_wait_asynccnt(0)
            b.sync_lds_only()
            emit_load_phase(_next_load(k_odd), A_smem2, B_smem2)
            k_off_capture[0] = k_async
            accs_a = emit_mfma_phase(A_smem, B_smem, list(iter_accs))

            # Phase B: the buffers swap roles.
            b.s_wait_asynccnt(0)
            b.sync_lds_only()
            emit_load_phase(_next_load(k_nxt_pair), A_smem, B_smem)
            k_off_capture[0] = k_odd
            accs_b = emit_mfma_phase(A_smem2, B_smem2, accs_a)

            b.scf_yield(*accs_b)
        # The last phase left one tile in flight; drain it and the zero-fill
        # stores before the epilogue reuses LDS.
        b.s_wait_asynccnt(0)
        b.sync()
        final_accs = list(for_op_as.results)
    elif not spec.async_dma:
        # mem/compv3/compv4/basic: scf_for_iter with dynamic _k_upper (= p_wg_K or k_hi)
        for_op = b.scf_for_iter(k_lo, _k_upper, c_block_k, accs, iv_name="k0")
        with for_op as (k0, iter_vars):
            emit_load_phase(k0, A_smem, B_smem)
            b.sync()
            new_accs = emit_mfma_phase(A_smem, B_smem, iter_vars)
            b.sync()
            b.scf_yield(*new_accs)
        final_accs = for_op.results
    else:
        # async_dma: dynamic ping-pong.
        bufs = [(A_smem, B_smem), (A_smem2, B_smem2)]
        pipeline = SoftwarePipeline(
            num_iters=1,  # unused: the dynamic path takes its bounds as arguments
            double_buffer=double_buffer,
            wait_vmcnt=True,
            sync_after_wait=True,
            sync_before_issue=True,
            overlap_vmcnt=True,
        )

        def issue_load_dyn_wg(k_offset_val, buf_pair):
            emit_load_phase(k_offset_val, buf_pair[0], buf_pair[1])

        def compute_dyn_wg(k_offset_val, buf_pair, state):
            k_off_capture[0] = k_offset_val
            return emit_mfma_phase(buf_pair[0], buf_pair[1], state)

        final_accs = pipeline.run_ping_pong_dynamic(
            b,
            k_extent=_k_upper,
            block_k=block_k,
            k_lo=k_lo,
            k_zero_fill=_k_zero_fill,
            buffers=bufs,
            iter_args=accs,
            issue_load_fn=issue_load_dyn_wg,
            compute_fn=compute_dyn_wg,
            schedule=schedule,
        )

    # ---- epilogue ----
    final_accs = _apply_accumulator_epilogue(b, spec.acc_epilogue, final_accs)
    if zf_wait is not None:
        zf_wait()

    if _is_two_stage:
        # Two-stage: f32 atomic-add into the scratch accumulator.
        # ws_ptr is defined above only when _is_two_stage=True.
        _emit_wgrad_workspace_store_epilogue(
            b,
            spec,
            atom,
            final_accs,
            warp_m_idx,
            warp_n_idx,
            lane,
            block_m_off_v,
            block_n_off_v,
            ws_ptr,
            c_per_lane,
            params,
            gm_group=group_v,
            **({"op": op} if op.family == "wmma" else {}),
        )
    elif _is_split_k and op.family == "wmma" and spec.epilogue != "cshuffle":
        # WMMA split-K: atomic-add via the WMMA C-fragment layout (fp32/bf16/fp16).
        _emit_wgrad_split_k_epilogue_wmma(
            b,
            spec,
            op,
            final_accs,
            warp_m_idx,
            warp_n_idx,
            lane,
            block_m_off_v,
            block_n_off_v,
            dW,
            params,
            group=group_v,
        )
    elif _is_split_k and spec.epilogue == "cshuffle":
        # Split-K + cshuffle (MFMA or WMMA): scatter to LDS then paired
        # pk_atomic from smem. Avoids the zero-fill workaround of the direct
        # split-K path for bf16/fp16.
        _emit_wgrad_split_k_cshuffle_epilogue(
            b,
            spec,
            atom,
            op,
            final_accs,
            grid,
            dW,
            params,
            group=group_v,
        )
    elif _is_split_k:
        # MFMA split-K: supports fp32, bf16, fp16 via packed atomics.
        _emit_wgrad_split_k_epilogue(
            b,
            spec,
            atom,
            final_accs,
            warp_m_idx,
            warp_n_idx,
            lane,
            block_m_off_v,
            block_n_off_v,
            dW,
            c_per_lane,
            params,
            group=group_v,
        )
    elif spec.epilogue == "cshuffle":
        _emit_wgrad_cshuffle_epilogue(
            b, spec, op, final_accs, grid, dw_rsrc, params, group=group_v
        )
    elif op.family == "wmma":
        _emit_wgrad_direct_epilogue_wmma(
            b,
            spec,
            op,
            final_accs,
            warp_m_idx,
            warp_n_idx,
            lane,
            block_m_off_v,
            block_n_off_v,
            dw_rsrc,
            c0,
            params,
            group=group_v,
        )
    else:
        _emit_wgrad_direct_epilogue(
            b, spec, final_accs, grid, dw_rsrc, params, group=group_v
        )

    return b.kernel


# ---------------------------------------------------------------------
# Epilogues
# ---------------------------------------------------------------------


def _emit_wgrad_zero_flag_clear(
    b: IRBuilder,
    spec: "WgradConvSpec",
    params: Dict[str, Value],
    dw_ptr: Value,
    tid: Value,
    slice_id: Value,
    group: Optional[Value],
    block_m_off: Value,
    block_n_off: Value,
) -> Callable[[], None]:
    """Clear this workgroup's dW tile in-kernel (``WgradConvSpec.zero_flag``).

    K slice 0 of the tile stores zeros over its in-bounds ``tile_m x tile_n``
    elements, releases them at agent scope, and after a workgroup barrier
    thread 0 writes the launch token into the tile's ready words of
    ``zf_flags`` (low word, then high word). Returns the epilogue half: every
    other slice spins until both words hold the token before its atomics.

    Slice 0 waits on nothing and precedes the other slices of its tile in
    launch order, so the waits complete. The words are never cleared; a
    launch's token differs from the previous launch's on the same buffer, and
    a waiter needs both words, so stale words never match.
    """
    wg_M_v = params["p_wg_M"]
    wg_N_v = params["p_wg_N"]
    zf_flags = params["zf_flags"]
    tok_lo = params["zf_tok_lo"]
    tok_hi = params["zf_tok_hi"]
    c0 = b.const_i32(0)
    tile_m, tile_n = spec.tile_m, spec.tile_n
    # Ready-word pair of the tile: (group, m tile, n tile), N tile fastest.
    tile_idx = b.add(b.mul(b.block_id_y(), params["p_num_pid_n"]), b.block_id_x())
    if group is not None:
        tile_idx = b.add(
            b.mul(group, b.mul(params["p_num_pid_m"], params["p_num_pid_n"])),
            tile_idx,
        )
    w_lo = b.to_sgpr_u32(b.mul(tile_idx, b.const_i32(2)))
    w_hi = b.to_sgpr_u32(b.add(w_lo, b.const_i32(1)))
    row0 = block_m_off
    if group is not None:
        row0 = b.add(row0, b.mul(group, params["p_kpg"]))
    is_first = b.cmp_eq(slice_id, c0)
    with b.scf_if(is_first):
        elems = tile_m * tile_n
        loop = b.scf_for(
            c0, b.const_i32(elems), b.const_i32(spec.block_size), iv_name="zf_e"
        )
        with loop as e0:
            e = b.add(e0, tid)
            m = b.div(e, b.const_i32(tile_n))
            n = b.mod(e, b.const_i32(tile_n))
            c_m = b.add(block_m_off, m)
            c_n = b.add(block_n_off, n)
            ok = b.land(
                b.cmp_lt(e, b.const_i32(elems)),
                b.land(b.cmp_lt(c_m, wg_M_v), b.cmp_lt(c_n, wg_N_v)),
            )
            with b.scf_if(ok):
                off = b.add(b.mul(b.add(row0, m), wg_N_v), c_n)
                b.global_store(dw_ptr, off, b.const_f32(0.0), align=4)
        b.fence(scope="agent", ordering="release")
        b.sync()
        with b.scf_if(b.cmp_eq(tid, c0)):
            # High word first, then the releasing low word the waiters poll.
            b.global_flag_store(zf_flags, w_hi, tok_hi, ordering="monotonic")
            b.global_flag_store(zf_flags, w_lo, tok_lo)

    def _wait() -> None:
        # One wave polls, then the barrier holds the others. Relaxed polls:
        # what follows the wait is agent-scope atomics, performed past the L2
        # where the released zeros already are, so no acquire (and no L2
        # invalidate per poll) is needed. A waiter needs both words; the high
        # word went out before the low one.
        with b.scf_if(b.cmp_ne(slice_id, c0)):
            with b.scf_if(b.cmp_lt(tid, b.const_i32(spec.wave_size))):
                b.global_flag_wait_eq(zf_flags, w_lo, tok_lo, ordering="monotonic")
                b.global_flag_wait_eq(zf_flags, w_hi, tok_hi, ordering="monotonic")
            b.sync()

    return _wait


def _grid_mn_runtime(b: IRBuilder, spec: "WgradConvSpec", params: Dict[str, Value]):
    """Runtime ``(grid_M, grid_N)`` — the GEMM extent one tile is bounded by.

    Mirrors :attr:`WgradConvSpec.grid_M` / :attr:`~WgradConvSpec.grid_N`:
    a group-merged tile covers ``Gm`` conv groups per side, so the per-group
    wgrad extents are scaled by the merge degree. ``Gm`` is a build-time knob;
    the extents themselves are kernargs. At ``Gm == 1`` this is the kernarg
    unchanged, with no multiply emitted.
    """
    gm = spec.group_merge
    if gm <= 1:
        return params["p_wg_M"], params["p_wg_N"]
    c_gm = b.const_i32(gm)
    return b.mul(params["p_wg_M"], c_gm), b.mul(params["p_wg_N"], c_gm)


def _emit_wgrad_split_k_epilogue(
    b: IRBuilder,
    spec: WgradConvSpec,
    atom: MfmaAtom,
    accs: Sequence[Value],
    warp_m_idx: Value,
    warp_n_idx: Value,
    lane: Value,
    block_m_off: Value,
    block_n_off: Value,
    dw_ptr: Value,
    c_per_lane: int,
    params: Dict[str, Value],
    group: Optional[Value] = None,
) -> None:
    """Atomic-add partial accumulator directly into dW for all split-K slices.

    Each CTA owns one K-slice.  Its MFMA accumulator (f32) holds the partial
    sum over that slice.  We scatter every per-lane slot to its
    ``(k_out * wg_N + n_wg)`` element index in dW and issue an atomic-add
    so all ``split_k`` CTAs converge without a second reduction pass.
    The caller must zero-init dW before launch.

    Dispatch by dtype_d:
      fp32 — scalar ``global_atomic_add`` (atomicrmw fadd f32, gfx940+).
      bf16 — packed ``global_atomic_add_pk_bf16`` (<2 x bfloat>, gfx940+);
              f32 accumulators are truncated to bf16 and paired per even index.
      fp16 — packed ``global_atomic_add_pk_f16`` (<2 x half>, gfx940+);
              f32 accumulators are truncated to fp16 and paired per even index.

    For bf16/fp16, slots are processed in pairs (i, i+1).  Within each pair
    the even slot's element index is used as the base; the odd slot's value
    occupies the high element of the <2 x dtype> vector.  Both slots must
    share the same row (c_m) — for the standard MFMA C-fragment layout
    this is guaranteed because consecutive ``c_per_lane`` indices within
    one ``(mi, ni)`` atom iterate along the N axis (same row, adjacent
    columns) in groups of ``kc_m1`` which is always ≥ 2 for the atoms
    we support.  If ``c_per_lane`` is odd the last element falls back to
    a scalar f32 atomic-add to avoid reading out of bounds.
    """
    from rocke.helpers.atoms import c_warp_params, make_c_warp_dstr_encoding
    from rocke.helpers.distribution import make_static_tile_distribution

    dtype_d = spec.data.dtype_d
    p = spec.problem
    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n

    warp_m_off = b.mul(warp_m_idx, b.const_i32(mfmas_m * spec.warp_tile_m))
    warp_n_off = b.mul(warp_n_idx, b.const_i32(mfmas_n * spec.warp_tile_n))
    block_warp_m_off = b.add(block_m_off, warp_m_off)
    block_warp_n_off = b.add(block_n_off, warp_n_off)

    _, __, kc_m1, kc_nlane = c_warp_params(atom)
    c_dist = make_static_tile_distribution(make_c_warp_dstr_encoding(atom))

    c_nlane = b.const_i32(kc_nlane)
    n_in_atom = b.mod(lane, c_nlane)
    m_blk = b.div(lane, c_nlane)
    p_lane = [m_blk, n_in_atom]

    # Decode all (row, col) pairs for the c_per_lane accumulator slots.
    rows: List[Value] = []
    cols: List[Value] = []
    for i in range(c_per_lane):
        ys = [b.const_i32(i // kc_m1), b.const_i32(i % kc_m1)]
        x_row, x_col = c_dist.calculate_x(b, ys=ys, ps=[p_lane])
        rows.append(x_row)
        cols.append(x_col)

    wg_M_v = params["p_wg_M"]
    wg_N_v = params["p_wg_N"]

    # Grouped: the accumulator row ``c_m`` is per-group ([0, kpg)); the atomic
    # address must land in the group's absolute dW output-channel slab
    # (k_out = group*kpg + c_m).  Bounds checks stay on the per-group ``c_m``.
    # Ungrouped (group is None) leaves every address byte-identical.
    _c_kpg = params["p_kpg"] if group is not None else None

    def _row_addr(c_m: Value) -> Value:
        if group is None:
            return c_m
        return b.add(c_m, b.mul(group, _c_kpg))

    def _to_dtype(v_f32: Value) -> Value:
        """Convert f32 accumulator value to dtype_d."""
        if dtype_d == "fp32":
            return v_f32
        if dtype_d == "bf16":
            return b.trunc_f32_to_bf16(v_f32)
        return b.trunc_f32_to_f16(v_f32)

    def _emit_single_packed_atomic(c_m: Value, c_n: Value, val_f32: Value) -> None:
        """OOB-guarded single-element atomic for bf16/fp16.

        The packed intrinsic requires a 32-bit-aligned pair; to update only
        one element we need to know whether c_n is even or odd and pair it
        with a zero in the appropriate slot.  We check parity at build time
        if c_n is a constant, or emit a runtime branch otherwise.
        This emits one ``<2 x dtype>`` atomic per element, with the unused
        slot holding zero — the hardware adds zero to its slot, which is
        the identity and is safe.
        """
        zero = _to_dtype(b.const_f32(0.0))
        val = _to_dtype(val_f32)
        m_ok = b.cmp_lt(c_m, wg_M_v)
        n_ok = b.cmp_lt(c_n, wg_N_v)
        with b.scf_if(b.land(m_ok, n_ok)):
            # Make c_n even: if c_n is odd, use c_n-1 as base and put val in slot 1.
            c_n_is_odd = b.mod(c_n, b.const_i32(2))
            is_odd = b.cmp_ne(c_n_is_odd, b.const_i32(0))
            c_n_even = b.sub(c_n, c_n_is_odd)  # c_n - (c_n % 2)
            c_off_even = b.add(b.mul(_row_addr(c_m), wg_N_v), c_n_even)
            # Slot 0 = even position, slot 1 = odd position.
            v_even = b.select(is_odd, zero, val)
            v_odd = b.select(is_odd, val, zero)
            vec = b.vec_pack([v_even, v_odd], val.type)
            if dtype_d == "bf16":
                b.global_atomic_add_pk_bf16(dw_ptr, c_off_even, vec)
            else:
                b.global_atomic_add_pk_f16(dw_ptr, c_off_even, vec)

    def _emit_scalar_atomic(c_m: Value, c_n: Value, val_f32: Value) -> None:
        """OOB-guarded scalar atomic-add, dispatching on dtype_d."""
        if dtype_d == "fp32":
            c_off = b.add(b.mul(_row_addr(c_m), wg_N_v), c_n)
            with b.scf_if(b.land(b.cmp_lt(c_m, wg_M_v), b.cmp_lt(c_n, wg_N_v))):
                b.global_atomic_add(dw_ptr, c_off, val_f32)
        else:
            _emit_single_packed_atomic(c_m, c_n, val_f32)

    flat = 0
    for mi in range(mfmas_m):
        atom_m_base = b.add(block_warp_m_off, b.const_i32(mi * spec.warp_tile_m))
        for ni in range(mfmas_n):
            acc = accs[flat]
            flat += 1
            atom_n_base = b.add(block_warp_n_off, b.const_i32(ni * spec.warp_tile_n))

            if dtype_d == "fp32":
                # rows[i] / cols[i] are the per-slot (row, col) within the atom,
                # decoded directly from the MFMA C-fragment distribution.
                for i in range(c_per_lane):
                    c_m = b.add(atom_m_base, rows[i])
                    c_n = b.add(atom_n_base, cols[i])
                    _emit_scalar_atomic(c_m, c_n, b.vec_extract(acc, i))
            else:
                # bf16 / fp16: one _emit_single_packed_atomic per acc slot.
                # A packed <2 x dtype> atomic requires the two elements to be at
                # the same row (same c_m) AND adjacent N-columns.  For MFMA atoms
                # the C-fragment layout assigns one *row* position per slot
                # (rows[i] = m_blk * kc_m1 + i%kc_m1), so consecutive slots i and
                # i+1 always have rows[i] != rows[i+1].  Attempting to pair them
                # under the same c_m silently writes both values to the wrong row
                # (the row of slot i only).  Use one atomic per slot instead.
                for i in range(c_per_lane):
                    c_m_i = b.add(atom_m_base, rows[i])
                    c_n_i = b.add(atom_n_base, cols[i])
                    _emit_single_packed_atomic(c_m_i, c_n_i, b.vec_extract(acc, i))


def _emit_wgrad_split_k_epilogue_wmma(
    b: IRBuilder,
    spec: WgradConvSpec,
    op,
    accs: Sequence[Value],
    warp_m_idx: Value,
    warp_n_idx: Value,
    lane: Value,
    block_m_off: Value,
    block_n_off: Value,
    dw_ptr: Value,
    params: Dict[str, Value],
    group: Optional[Value] = None,
) -> None:
    """Atomic-add partial WMMA accumulator directly into dW for split-K.

    Mirrors :func:`_emit_wgrad_split_k_epilogue` but uses the WMMA C-fragment
    layout (``op.dst_layout()``) instead of the MFMA distribution decoder.

    Dispatch by dtype_d:
      fp32 — scalar ``global_atomic_add`` (atomicrmw fadd f32).
      bf16 — packed ``global_atomic_add_pk_bf16`` (<2 x bfloat>); requires C%2==0.
      fp16 — packed ``global_atomic_add_pk_f16`` (<2 x half>); requires C%2==0.

    For bf16/fp16 each slot is issued as a single packed atomic with zero in the
    unused lane (same approach as the MFMA split-K epilogue).  The parity of c_n
    is checked at runtime to place the value in the correct half of the pair.
    ``is_valid_wgrad_spec`` enforces C%2==0 so the 32-bit-aligned base address
    assumption always holds within a filter position.

    ``group`` (grouped wgrad only): the accumulator row ``c_m`` is per-group
    ([0, kpg)); fold ``group*kpg`` into the atomic address so each group writes
    to its own output-channel slab in dW.  Ungrouped (group is None) leaves
    every address byte-identical to the pre-grouped path.

    The caller must zero-initialise dW before launch.
    """
    p = spec.problem
    dtype_d = spec.data.dtype_d
    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n

    warp_m_off = b.mul(warp_m_idx, b.const_i32(mfmas_m * spec.warp_tile_m))
    warp_n_off = b.mul(warp_n_idx, b.const_i32(mfmas_n * spec.warp_tile_n))
    block_warp_m_off = b.add(block_m_off, warp_m_off)
    block_warp_n_off = b.add(block_n_off, warp_n_off)

    wg_M_v = params["p_wg_M"]
    wg_N_v = params["p_wg_N"]

    _c_kpg = params["p_kpg"] if group is not None else None

    def _row_addr(c_m: Value) -> Value:
        if group is None:
            return c_m
        return b.add(c_m, b.mul(group, _c_kpg))

    c_map = op.dst_layout()

    def _to_dtype(v_f32: Value) -> Value:
        if dtype_d == "fp32":
            return v_f32
        if dtype_d == "bf16":
            return b.trunc_f32_to_bf16(v_f32)
        return b.trunc_f32_to_f16(v_f32)

    def _emit_single_packed_atomic(c_m: Value, c_n: Value, val_f32: Value) -> None:
        zero = _to_dtype(b.const_f32(0.0))
        val = _to_dtype(val_f32)
        m_ok = b.cmp_lt(c_m, wg_M_v)
        n_ok = b.cmp_lt(c_n, wg_N_v)
        with b.scf_if(b.land(m_ok, n_ok)):
            c_n_is_odd = b.mod(c_n, b.const_i32(2))
            is_odd = b.cmp_ne(c_n_is_odd, b.const_i32(0))
            c_n_even = b.sub(c_n, c_n_is_odd)
            c_off_even = b.add(b.mul(_row_addr(c_m), wg_N_v), c_n_even)
            v_even = b.select(is_odd, zero, val)
            v_odd = b.select(is_odd, val, zero)
            vec = b.vec_pack([v_even, v_odd], val.type)
            if dtype_d == "bf16":
                b.global_atomic_add_pk_bf16(dw_ptr, c_off_even, vec)
            else:
                b.global_atomic_add_pk_f16(dw_ptr, c_off_even, vec)

    flat = 0
    for mi in range(mfmas_m):
        atom_m_base = b.add(block_warp_m_off, b.const_i32(mi * spec.warp_tile_m))
        for ni in range(mfmas_n):
            acc = accs[flat]
            flat += 1
            atom_n_base = b.add(block_warp_n_off, b.const_i32(ni * spec.warp_tile_n))
            for i in range(op.dst.frag_len):
                row_off, col_off = c_map.coord(b, lane, i)
                c_m = b.add(atom_m_base, row_off)
                c_n = b.add(atom_n_base, col_off)
                if dtype_d == "fp32":
                    m_ok = b.cmp_lt(c_m, wg_M_v)
                    n_ok = b.cmp_lt(c_n, wg_N_v)
                    c_off = b.add(b.mul(_row_addr(c_m), wg_N_v), c_n)
                    with b.scf_if(b.land(m_ok, n_ok)):
                        b.global_atomic_add(dw_ptr, c_off, b.vec_extract(acc, i))
                else:
                    _emit_single_packed_atomic(c_m, c_n, b.vec_extract(acc, i))


def _cshuffle_epilogue(op, atom, grid, kwargs: dict) -> CShuffleEpilogue:
    """The cshuffle epilogue for this result layout.

    WMMA reads the fragment through ``op.dst_layout()`` (``from_grid_op``, as the
    forward and dgrad WMMA cshuffle epilogues do); MFMA through the atom.
    """
    if op.family == "wmma":
        return CShuffleEpilogue.from_grid_op(op=op, grid=grid, **kwargs)
    return CShuffleEpilogue.from_grid(atom=atom, grid=grid, **kwargs)


def _emit_wgrad_split_k_cshuffle_epilogue(
    b: IRBuilder,
    spec: WgradConvSpec,
    atom: Optional[MfmaAtom],
    op,
    accs: Sequence[Value],
    grid,
    dW: Value,
    params: Dict[str, Value],
    group: Optional[Value] = None,
) -> None:
    """Split-K epilogue via cshuffle + packed atomic-adds into dW.

    After the GEMM loop each CTA holds a partial dW tile.  This epilogue:
      1. Scatters the MFMA accumulator to an LDS staging buffer in row-major
         order (identical to the non-atomic cshuffle epilogue).
      2. Issues a barrier.
      3. Reads back ``sv``-wide chunks per thread and issues atomic-adds:
           fp32 — scalar ``global_atomic_add`` per element.
           bf16 — ``global_atomic_add_pk_bf16`` (<2 x bfloat>) per pair.
           fp16 — ``global_atomic_add_pk_f16`` (<2 x half>) per pair.

    For bf16/fp16: adjacent elements in the sv-wide chunk share the same row
    and consecutive N-positions after the shuffle, so they form a genuine
    <2 x dtype> pair — no zero-fill required (contrast with the direct
    split-K epilogue's ``_emit_single_packed_atomic``).

    ``group`` (grouped wgrad only): fold ``group*kpg`` into the atomic address
    so each group writes to its own output-channel slab in dW.
    """
    p = spec.problem
    dtype_d = spec.data.dtype_d

    _cshuffle_kwargs: dict = {"out_dtype": dtype_d}
    if spec.vector_size_c is not None:
        _cshuffle_kwargs["max_store_vec"] = spec.vector_size_c
    else:
        _vc_C = p.cpg if group is not None else p.C
        _vc_K = p.kpg if group is not None else p.K
        # Pass split_k=1 so default_vector_sizes does not force vec_c=1; the
        # cshuffle atomic path reads from smem in sv-wide chunks and issues paired
        # pk_atomics, so a wide store_vec is beneficial (not contraindicated).
        _, __, vec_c = WgradConvSpec.default_vector_sizes(
            _vc_C, _vc_K, dtype_d, split_k=1
        )
        _cshuffle_kwargs["max_store_vec"] = vec_c

    wg_N_v = params["p_wg_N"]

    # Grouped: shift block_m_off by group*kpg so the atomic addresses land in
    # the group's absolute output-channel slab.  N axis is unaffected.
    if group is not None:
        c_kpg = params["p_kpg"]
        eff_grid = dc_replace(
            grid, block_m_off=b.add(grid.block_m_off, b.mul(group, c_kpg))
        )
        # The M bound must follow the offset into absolute-row space, and it
        # has to be this group's slab END, not the global K.
        #
        # Two ways to get it wrong, both of which produce a wrong answer rather
        # than a crash:
        #   - bounding against the PER-GROUP wg_M (=kpg) leaves the guard
        #     `m < kpg` false for every group above 0, so the grid silently
        #     drops its atomics and only group 0's dW slab is written;
        #   - bounding against the global K lets a CTA whose tile_m exceeds kpg
        #     (the depthwise/thin-group case, e.g. kpg=8 with tile_m=64) spill
        #     its tail rows into the NEXT groups' slabs and atomically add
        #     foreign partial sums there.
        # The correct bound is group*kpg + kpg, which is <= K by construction.
        # The N axis needs no adjustment because the group rides on M only.
        wg_M_v = b.add(b.mul(group, c_kpg), c_kpg)
    else:
        eff_grid = grid
        wg_M_v = params["p_wg_M"]

    _cshuffle_epilogue(op, atom, eff_grid, _cshuffle_kwargs).atomic_store(
        b,
        accs=accs,
        dw_ptr=dW,
        wg_N=wg_N_v,
        bounds=(wg_M_v, wg_N_v),
    )


def _emit_wgrad_direct_epilogue(
    b: IRBuilder,
    spec: WgradConvSpec,
    accs: Sequence[Value],
    grid: WarpGrid,
    dw_rsrc: Value,
    params: Dict[str, Value],
    group: Optional[Value] = None,
) -> None:
    """Per-lane scalar store to dW via the weight-gradient descriptor.

    Delegates to :class:`rocke.helpers.epilogues.DirectEpilogue`.
    The address function maps ``(m_val=k_out, n_val=n_wg)`` to the KYXC
    linear byte offset via :func:`make_dw_descriptor`.

    ``group`` (grouped wgrad only): the M-tile row ``m_val`` is per-group
    (``[0, kpg)``); fold ``group*kpg`` into ``k_out`` for the group's output-
    channel slab and pass ``group`` for the channel embed ``c = group*cpg + …``.
    """
    p = spec.problem
    if p.is_pointwise:
        _c_N = params["p_wg_N"]

        def dw_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            return b_.add(b_.mul(m_val, _c_N), n_val), b.const_i32(1)

    elif group is not None and spec.group_merge > 1:
        # Group-merged: the tile covers Gm groups per side. Rebuild the true dW
        # address from the merged coords and drop off-diagonal group pairs.
        dW_desc = make_dw_descriptor_dynamic(b, params, is_3d=p.is_3d)
        dw_addr = _gm_dw_addr_fn(b, spec, dW_desc, group)

    elif group is not None:
        # Grouped: dW packed [K,Y,X,cpg]; the group rides on the global k_out
        # only (m_val is the per-group [0,kpg) row).
        dW_desc = make_dw_descriptor_dynamic(b, params, is_3d=p.is_3d)
        _c_kpg = params["p_kpg"]

        def dw_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            m_g = b_.add(m_val, b_.mul(group, _c_kpg))
            return dW_desc.offset(b_, k_out=m_g, n_wg=n_val)

    else:
        dW_desc = make_dw_descriptor_dynamic(b, params, is_3d=p.is_3d)

        def dw_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            return dW_desc.offset(b_, k_out=m_val, n_wg=n_val)

    DirectEpilogue(atom=spec.atom, grid=grid, out_dtype=spec.data.dtype_d).store(
        b,
        accs=accs,
        addr_fn=dw_addr,
        d_rsrc=dw_rsrc,
        # Merged tiles are bounded by what the TILE covers; the address above
        # maps back to the true per-group dW position.
        bounds=_grid_mn_runtime(b, spec, params),
    )


def _emit_wgrad_direct_epilogue_wmma(
    b: IRBuilder,
    spec: WgradConvSpec,
    op,
    accs: Sequence[Value],
    warp_m_idx: Value,
    warp_n_idx: Value,
    lane: Value,
    block_m_off: Value,
    block_n_off: Value,
    dw_rsrc: Value,
    c0: Value,
    params: Dict[str, Value],
    group: Optional[Value] = None,
) -> None:
    """Per-lane store for the WMMA (gfx1151/gfx1250) accumulator layout into dW.

    ``group`` (grouped wgrad only): fold ``group*kpg`` into the per-group M row
    and pass ``group`` for the dW channel-slab embed.
    """
    p = spec.problem
    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n

    warp_m_off = b.mul(warp_m_idx, b.const_i32(mfmas_m * spec.warp_tile_m))
    warp_n_off = b.mul(warp_n_idx, b.const_i32(mfmas_n * spec.warp_tile_n))

    c_M = params["p_wg_M"]
    c_N = params["p_wg_N"]
    _c_wgN_wmma = params["p_wg_N"] if p.is_pointwise else None
    _c_kpg = params["p_kpg"] if group is not None else None
    dW_desc = (
        None if p.is_pointwise else make_dw_descriptor_dynamic(b, params, is_3d=p.is_3d)
    )
    c_map = op.dst_layout()
    _fp32_out = spec.data.dtype_d == "fp32"
    _bf16_out = spec.data.dtype_d == "bf16"
    _elem_bytes = 4 if _fp32_out else 2

    flat = 0
    for mi in range(mfmas_m):
        for ni in range(mfmas_n):
            acc = accs[flat]
            flat += 1
            atom_m_off = b.add(
                b.add(block_m_off, warp_m_off),
                b.const_i32(mi * spec.warp_tile_m),
            )
            atom_n_off = b.add(
                b.add(block_n_off, warp_n_off),
                b.const_i32(ni * spec.warp_tile_n),
            )
            for i in range(op.dst.frag_len):
                row_off, col_off = c_map.coord(b, lane, i)
                m_val = b.add(atom_m_off, row_off)
                n_val = b.add(atom_n_off, col_off)
                m_ok = b.cmp_lt(m_val, c_M)
                n_ok = b.cmp_lt(n_val, c_N)
                ok = b.land(m_ok, n_ok)

                v_f32 = b.vec_extract(acc, i)
                if p.is_pointwise:
                    dw_off_elems = b.add(b.mul(m_val, _c_wgN_wmma), n_val)
                elif group is not None:
                    m_g = b.add(m_val, b.mul(group, _c_kpg))
                    dw_off_elems, _ = dW_desc.offset(b, k_out=m_g, n_wg=n_val)
                else:
                    dw_off_elems, _ = dW_desc.offset(b, k_out=m_val, n_wg=n_val)
                dw_off_bytes = b.mul(dw_off_elems, b.const_i32(_elem_bytes))
                safe_off = b.select(ok, dw_off_bytes, b.const_i32((1 << 31) - 1))
                if _fp32_out:
                    b.buffer_store_f32(dw_rsrc, safe_off, c0, v_f32)
                elif _bf16_out:
                    b.buffer_store_bf16(
                        dw_rsrc, safe_off, c0, b.trunc_f32_to_bf16(v_f32)
                    )
                else:
                    b.buffer_store_f16(dw_rsrc, safe_off, c0, b.trunc_f32_to_f16(v_f32))


def _emit_wgrad_cshuffle_epilogue(
    b: IRBuilder,
    spec: WgradConvSpec,
    op,
    accs: Sequence[Value],
    grid: WarpGrid,
    dw_rsrc: Value,
    params: Dict[str, Value],
    group: Optional[Value] = None,
) -> None:
    """LDS-staged cshuffle epilogue writing to dW (KYXC layout).

    Delegates to :class:`rocke.helpers.epilogues.CShuffleEpilogue`.
    The address function maps ``(m_val=k_out, n_val=n_wg)`` to KYXC offset
    via :func:`make_dw_descriptor`.

    ``group`` (grouped wgrad only): the M row ``m_val`` is per-group ([0, kpg));
    fold ``group*kpg`` into ``k_out`` so the staged store lands in the group's
    dW output-channel slab, and derive the store vector width from cpg/kpg (the
    packed dW inner dim), not the full C/K.
    """
    p = spec.problem
    if p.is_pointwise:
        _c_N = params["p_wg_N"]

        def dw_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            return b_.add(b_.mul(m_val, _c_N), n_val), b.const_i32(1)

    elif group is not None and spec.group_merge > 1:
        # Group-merged: rebuild the true dW address from merged coords and mask
        # the off-diagonal group pairs. Safe to do per element here because the
        # store stays scalar -- cpg == 1 under the group-merge gate, so the
        # vector width derived below is 1.
        dW_desc = make_dw_descriptor_dynamic(b, params, is_3d=p.is_3d)
        dw_addr = _gm_dw_addr_fn(b, spec, dW_desc, group)

    elif group is not None:
        dW_desc = make_dw_descriptor_dynamic(b, params, is_3d=p.is_3d)
        _c_kpg = params["p_kpg"]

        def dw_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            m_g = b_.add(m_val, b_.mul(group, _c_kpg))
            return dW_desc.offset(b_, k_out=m_g, n_wg=n_val)

    else:
        dW_desc = make_dw_descriptor_dynamic(b, params, is_3d=p.is_3d)

        def dw_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            return dW_desc.offset(b_, k_out=m_val, n_wg=n_val)

    _cshuffle_kwargs: dict = {"out_dtype": spec.data.dtype_d}
    if spec.vector_size_c is not None:
        _cshuffle_kwargs["max_store_vec"] = spec.vector_size_c
    else:
        # Grouped: the packed dW inner (store) dim is cpg, so bound the store
        # vector width by cpg/kpg rather than the full C/K.
        _vc_C = p.cpg if group is not None else spec.problem.C
        _vc_K = p.kpg if group is not None else spec.problem.K
        _, __, vec_c = WgradConvSpec.default_vector_sizes(
            _vc_C, _vc_K, spec.data.dtype_d, split_k=spec.split_k
        )
        _cshuffle_kwargs["max_store_vec"] = vec_c
    _cshuffle_epilogue(op, spec.atom, grid, _cshuffle_kwargs).store(
        b,
        accs=accs,
        addr_fn=dw_addr,
        d_rsrc=dw_rsrc,
        # Merged tiles are bounded by what the TILE covers; the address fn maps
        # back to the true per-group dW position.
        bounds=_grid_mn_runtime(b, spec, params),
    )


def _emit_wgrad_workspace_store_epilogue(
    b: IRBuilder,
    spec: WgradConvSpec,
    atom: MfmaAtom,
    accs: Sequence[Value],
    warp_m_idx: Value,
    warp_n_idx: Value,
    lane: Value,
    block_m_off: Value,
    block_n_off: Value,
    ws_ptr: Value,
    c_per_lane: int,
    params: Dict[str, Value],
    gm_group: Optional[Value] = None,
    replica_sel: Optional[Value] = None,
    op=None,
) -> None:
    """Two-stage Stage 1 epilogue: f32 atomic-add into the scratch accumulator.

    ``op`` (WMMA only): the MMA result fragment is decoded through
    ``op.dst_layout()`` as :func:`_emit_wgrad_split_k_epilogue_wmma` does; the MFMA
    path decodes it through ``atom``.

    Identical coordinate computation to :func:`_emit_wgrad_split_k_epilogue`,
    but the add lands in an f32 scratch buffer instead of in ``dW``:

        ws_ptr + group * wg_M * wg_N + c_m * wg_N + c_n

    The scratch has **one slab per conv group**, not one per K-slice: every
    slice atomic-adds on top of the same slab, so the reduction over ``split_k``
    is done by the hardware and Stage 2 is a pure dtype cast.

    This exists because the 16-bit packed atomic that writes ``dW`` directly
    needs an even ``wg_N`` (its ``<2 x dtype>`` pair straddles two dW columns),
    while ``atomicrmw fadd f32`` has no such constraint -- a scalar f32 is
    dword-aligned by construction.  So an odd ``wg_N`` reaches split-K through
    f32 atomics plus a cast rather than through 16-bit atomics.  It is also the
    more accurate of the two: partials accumulate in f32 and round once, where
    the 16-bit atomic rounds every partial.

    **The caller must zero the scratch before every launch.** These are adds,
    not stores, so stale content is added to the result.

    Out-of-bounds elements are guarded by ``scf_if`` -- an atomic to a sentinel
    offset would compute a real address and fault on AMD GPUs.

    Under group merging the tile covers a ``Gm x Gm`` block of group pairs and
    only the diagonal is real work, so the predicate gains an equality test.
    The scratch does NOT merge -- it keeps its true ``[groups * R, wg_M, wg_N]``
    shape -- which means the address is rebuilt from true coordinates while the
    accumulator *bounds* come from the merged dims. Getting that backwards
    writes ``(1 - 1/Gm) * K`` silently-zero dW rows, which is what the
    row-coverage guard in the correctness suite exists to catch.
    """
    p = spec.problem
    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n
    wg_M_v = params["p_wg_M"]
    wg_N_v = params["p_wg_N"]
    slab_v = b.mul(wg_M_v, wg_N_v)

    # Scratch slab index = group * R + (blockIdx.z % R): every K-slice of a
    # group accumulates into one of that group's R replica slabs, chosen by a
    # cheap hash of z. Any function of z works -- correctness only needs Stage 2
    # to fold all R of a group's slabs -- and z % R spreads slices evenly
    # whether or not the launch is grouped.
    #
    # Ungrouped with R == 1 has exactly one slab at offset 0, so the term is
    # elided rather than multiplied by a constant zero -- IRBuilder.const_i32
    # does no folding, so an unconditional constant would renumber every
    # downstream SSA value and break byte-identity on the default path.
    # Scratch total size = groups * R * wg_M * wg_N (f32 elements); R is a
    # build-time knob, the slab size is the runtime wg_M * wg_N.
    #
    # ``replica_sel`` replaces blockIdx.z as the hash input: a stream-K launch
    # is one-dimensional, so it passes its linear CTA index instead.
    reps = spec.ws_replicas
    _slab_idx = None

    def _replica_src() -> Value:
        return replica_sel if replica_sel is not None else b.block_id_z()

    if gm_group is not None and reps > 1:
        _slab_idx = b.add(
            b.mul(gm_group, b.const_i32(reps)),
            b.mod(_replica_src(), b.const_i32(reps)),
        )
    elif gm_group is not None:
        _slab_idx = gm_group
    elif reps > 1:
        _slab_idx = b.mod(_replica_src(), b.const_i32(reps))
    slab_off = b.mul(_slab_idx, slab_v) if _slab_idx is not None else None

    # Merged-path setup. Only materialised when gm > 1, for the same
    # SSA-renumbering reason.
    gm = spec.group_merge
    bound_m_v, bound_n_v = wg_M_v, wg_N_v
    if gm > 1:
        if gm_group is None:
            raise ValueError(
                "group_merge > 1 needs the merged group index; "
                "the caller must pass gm_group"
            )
        _gm_split, c_zero_v = _gm_coord_splitter(b, p, gm)
        c_gm_v = b.const_i32(gm)
        c_cpg_v = params["p_cpg"]
        c_slab_v = slab_v
        c_reps_v = b.const_i32(reps) if reps > 1 else None
        bound_m_v, bound_n_v = _grid_mn_runtime(b, spec, params)

    # Per-warp M/N offsets (same as the atomic epilogue).
    warp_m_off = b.mul(warp_m_idx, b.const_i32(mfmas_m * spec.warp_tile_m))
    warp_n_off = b.mul(warp_n_idx, b.const_i32(mfmas_n * spec.warp_tile_n))
    block_warp_m_off = b.add(block_m_off, warp_m_off)
    block_warp_n_off = b.add(block_n_off, warp_n_off)

    # Decode C-fragment layout (same as atomic epilogue).
    rows: List[Value] = []
    cols: List[Value] = []
    if op is not None and op.family == "wmma":
        dst_map = op.dst_layout()
        for i in range(c_per_lane):
            x_row, x_col = dst_map.coord(b, lane, i)
            rows.append(x_row)
            cols.append(x_col)
    else:
        from rocke.helpers.atoms import c_warp_params, make_c_warp_dstr_encoding
        from rocke.helpers.distribution import make_static_tile_distribution

        _, __, kc_m1, kc_nlane = c_warp_params(atom)
        c_dist = make_static_tile_distribution(make_c_warp_dstr_encoding(atom))
        c_nlane = b.const_i32(kc_nlane)
        n_in_atom = b.mod(lane, c_nlane)
        m_blk = b.div(lane, c_nlane)
        p_lane = [m_blk, n_in_atom]
        for i in range(c_per_lane):
            ys = [b.const_i32(i // kc_m1), b.const_i32(i % kc_m1)]
            x_row, x_col = c_dist.calculate_x(b, ys=ys, ps=[p_lane])
            rows.append(x_row)
            cols.append(x_col)

    flat = 0
    for mi in range(mfmas_m):
        atom_m_base = b.add(block_warp_m_off, b.const_i32(mi * spec.warp_tile_m))
        for ni in range(mfmas_n):
            acc = accs[flat]
            flat += 1
            atom_n_base = b.add(block_warp_n_off, b.const_i32(ni * spec.warp_tile_n))
            for i in range(c_per_lane):
                c_m = b.add(atom_m_base, rows[i])
                c_n = b.add(atom_n_base, cols[i])
                val_f32 = b.vec_extract(acc, i)
                # OOB guard via conditional — an atomic to a sentinel offset
                # would compute a real address and fault; use scf_if instead.
                if gm == 1:
                    in_bounds = b.land(b.cmp_lt(c_m, wg_M_v), b.cmp_lt(c_n, wg_N_v))
                    with b.scf_if(in_bounds):
                        ws_off = b.add(b.mul(c_m, wg_N_v), c_n)
                        if slab_off is not None:
                            ws_off = b.add(slab_off, ws_off)
                        b.global_atomic_add(ws_ptr, ws_off, val_f32)
                else:
                    gm_m, km, gm_n, yx, cc = _gm_split(b, c_m, c_n)
                    in_bounds = b.land(
                        b.land(b.cmp_lt(c_m, bound_m_v), b.cmp_lt(c_n, bound_n_v)),
                        b.cmp_eq(b.xor(gm_m, gm_n), c_zero_v),
                    )
                    with b.scf_if(in_bounds):
                        # True conv group, then its (kpg, Z*Y*X*cpg) slab.
                        group_true = b.add(b.mul(gm_group, c_gm_v), gm_m)
                        if reps > 1:
                            group_true = b.add(
                                b.mul(group_true, c_reps_v),
                                b.mod(_replica_src(), c_reps_v),
                            )
                        n_true = b.mul(yx, c_cpg_v) if p.cpg > 1 else yx
                        if p.cpg > 1:
                            n_true = b.add(n_true, cc)
                        ws_off = b.add(
                            b.mul(group_true, c_slab_v),
                            b.add(b.mul(km, wg_N_v), n_true),
                        )
                        b.global_atomic_add(ws_ptr, ws_off, val_f32)
