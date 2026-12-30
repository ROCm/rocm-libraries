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
from typing import Dict, List, Optional, Sequence, Tuple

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
from kernels.conv3d_wan.epilogues import CShuffleEpilogue, DirectEpilogue
from rocke.helpers.geometry import WarpGrid
from rocke.helpers.layouts import LdsLayout
from kernels.conv3d_wan.loads import AsyncTileLoader, CoalescedTileLoader, xor8_key
from rocke.helpers.mfma_gemm_inner import decode_mfma_lanes
from rocke.helpers.pipeline import SoftwarePipeline
from rocke.helpers.schedule import MFMA as _SG_MFMA, VMEM_READ as _SG_VMEM_READ
from rocke.helpers.schedule import SALU as _SG_SALU, VALU as _SG_VALU
from rocke.helpers.schedule import SchedulePolicy
from rocke.helpers.spec import kernel_name_join
from rocke.helpers.tensor_view import make_buffer_resource
from rocke.helpers.transforms import (
    TensorDescriptor,
    DynamicTensorDescriptor,
    pad,
    unmerge_magic,
)
from kernels.conv3d_wan.conv_abi import conv_arg_names
from kernels.common._conv_layouts import ConvKOuterFragmentReader
from kernels.conv3d_wan._conv_implicit_gemm_common import (
    ConvAccumulatorEpilogue,
    ConvDataSpec,
    ConvProblem,
    _apply_accumulator_epilogue,
    _emit_frag_smem_load,
    _emit_mfma,
    _emit_smem_load,
    _ir_dtype,
    _smem_dtype_for,
    _TF32_LDS_LOAD_MAX,
    _load_mma_operand,
    _mfma_issues_per_mma,
    _tf32_conv_spec_reason,
    emit_param_block,
    make_a_descriptor,
    make_a_descriptor_dynamic,
    make_b_descriptor_dynamic,
    spatial_unmerge_dynamic,
    vector_width_reason,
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
    # Register-prefetch the next K tile ("pfr").
    #
    # The plain synchronous K loop loads a tile, waits for it, writes it to
    # LDS and only then runs the MFMAs: every iteration pays the full global
    # latency, which only other resident workgroups can hide. With this flag
    # the loop carries the *next* tile's global reads in registers: an
    # iteration writes the carried tile to LDS, issues the reads for the tile
    # after it, and runs the MFMAs while those reads are in flight, so a
    # single workgroup overlaps its own loads with its own math (the CK
    # "compute v3" register prefetch). Costs the A+B tile's per-thread
    # elements in VGPRs and one extra (discarded) tile read per slice.
    # prefetch_global_regs ("pgr") is the same idea in its basic form; this
    # loop peels the slice's last tile (1 and 2 read nothing past the slice)
    # and adds carried addresses, two LDS buffers, two tiles in flight, xwin
    # and the ping-pong variants, so the two keep separate loops (exclusive
    # knobs).
    #
    # Default False: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name.
    # 2 = the same loop over two LDS buffers (rows doubled, the buffer index
    # carried): the tile written in one iteration is never the one any wave
    # still reads from the previous one, so the trailing barrier goes and
    # each K step has a single barrier.
    # 3 = one LDS tile, two K tiles in flight: the loop carries the next two
    # tiles' reads and issues the reads two tiles ahead, so each read has two
    # iterations of MFMAs to land in (costs a second tile of VGPRs).
    prefetch_regs: int = 0

    # Transpose-on-store packing ("kp<N>", M-outer tile only): each thread
    # loads N adjacent K steps of its free-axis vector and writes the tile
    # with N-element LDS stores (CoalescedTileLoader.row_kpack) instead of
    # single-element ones. This is the gfx942 counterpart of lds_k_outer,
    # which needs a transpose read gfx942 does not have. Applied per operand
    # where the tile admits it, else that operand keeps N = 1.
    #
    # Default 1: strictly additive, byte-identical IR and kernel name.
    lds_kpack: int = 1
    # An operand whose tile rows do not split into whole ``lds_kpack`` units per
    # thread (tile sides 192, 288, 384 on 512 threads) otherwise falls back to
    # single-element stores that collide on the LDS banks. 1 = such an operand
    # keeps the packed store at the full load width: every thread takes the
    # rounded-up unit count, the surplus units read nothing and store into eight
    # spare rows (CoalescedTileLoader.kp_pad). Needs sep_addr 2 (its descriptors
    # reject the spare rows). Tags ``kpr``. Default 0: byte-identical.
    lds_kp_pad: int = 0

    # XCD-aware remap of the whole (N tile, M tile, z) grid ("xcd<N>", N =
    # the device's XCD count). Workgroups are dealt to the XCDs round-robin
    # by flat id, so the CTAs that share a K slice -- every output tile of
    # one split, which read the same dY rows and overlapping X windows --
    # land on all N dies and each die's L2 fetches the slice again. The remap
    # gives each XCD a contiguous run of the flat (x fastest, then y, then z)
    # order instead, so one die works through one K slice's tiles together.
    # A bijection for any grid size. Unlike chiplet_swizzle it covers z,
    # which is where a split-K wgrad's parallelism lives.
    #
    # Default 0 (off): byte-identical IR and kernel name.
    xcd_remap: int = 0
    # Output-plane band order of the split-K slices (with xcd_remap): slice s
    # covers output pixels [s*ks, (s+1)*ks); the slices are walked in bands of
    # ``m_band`` slice positions of one output plane through every plane
    # (kernels/conv/conv_m_band.py), so the X rows of a slice's z taps are
    # still in the XCD's L2 from the slices of the planes before. Each slice
    # is still computed once (a bijection). 0 = off. Tags ``mb<n>``.
    m_band: int = 0

    # Separable operand addressing ("sepa"). The generic descriptors turn
    # every (row, col) chunk into an address through the whole transform DAG,
    # so each chunk pays its own stride multiplies (n*s_n + di*s_di + ...).
    # But a wgrad address is a sum of a part that depends only on the
    # reduction index k_wg (the output position: n, do, ho, wo) and a part
    # that depends only on the free-axis row (the filter tap and channel):
    #     X  = [n*s_n + (do*sD-pD)*s_di + (ho*sH-pH)*s_hi + (wo*sW-pW)*s_wi]
    #        + [z*dD*s_di + y*dH*s_hi + x*dW*s_wi + c]
    #     dY = [n*t_n + do*t_do + ho*t_ho + wo*t_wo] + k_out
    # The row part is loop-invariant (hoisted out of the K loop), the k part
    # is shared by every chunk of the same column, and the per-chunk work
    # drops to adds and the bounds compares (di = di0 + z*dD, ...). Same
    # addresses and the same zero-fill predicate as the descriptors.
    #
    # 2 = additionally carry the k part across the register-prefetch K loop
    # (prefetch_regs) and advance it by one K tile with a mixed-radix carry
    # instead of re-deriving it: no magic division and no stride multiply in
    # the loop at all. Needs the packed store (lds_kpack) on both operands,
    # which pins each thread to lds_kpack fixed columns; where the tile does
    # not give that, the loop falls back to 1.
    #
    # Default 0: byte-identical IR and kernel name.
    sep_addr: int = 0

    # Issue schedule of the next tile's global reads in the register-prefetch
    # K loop (prefetch_regs 1/3). Left to itself the machine scheduler sinks
    # the buffer_loads (they wait on their address VALU) to the middle of the
    # MFMA phase, so the reads only get half of it to land and the next LDS
    # store waits for them (vmcnt) at the loop top.
    #   1    = "pfe": early issue -- a sched_barrier right after the reads
    #          pins them ahead of the MFMA phase.
    #   N>=2 = "ilv<N>": interleave -- one read, then N MFMAs, ... (a
    #          sched_group_barrier chain): spreads the reads over the phase so
    #          a wave with no co-resident wave does not stall on TA
    #          back-pressure issuing them as one block. Plain "mem" pipeline
    #          only (compv3/compv4 emit their own DS_READ/MFMA group hints).
    #
    # Default 0: byte-identical IR and kernel name.
    pfr_sched: int = 0

    # Pad-free, XOR-swizzled LDS for the B (X) tile: rows of exactly tile_k
    # elements, the 8-byte unit of each element XORed by a per-row key and the
    # rows permuted inside their bank line (loads.xor8_swizzle_rc); the B
    # stores (kp2/kp4 transpose-on-store) and the B fragment reads use the
    # same map. Drops the lds_k_pad row pad of B -- at t64x256x32 23040 ->
    # 20992 B, i.e. 3 instead of 2 workgroups per CU -- and keeps the reads
    # and stores bank-conflict free. Register-prefetch loops (pfr 1/3) only.
    # Default 0: byte-identical IR and kernel name.
    lds_bswz: int = 0

    # Lane decode of the k-packed (lds_kpack > 1) global reads: 0 (default)
    # column-group fastest -- one wave-wide 16-byte read touches 16 free-axis
    # lines of 128 bytes, half of each; 8 = line-major
    # (CoalescedTileLoader.kp_line): 8 lanes read the 8 chunks of one 128-byte
    # line, so a read touches 8 whole lines. Same LDS image.
    # Default 0: byte-identical.
    kp_line: int = 0

    # X-window reuse across the filter's x taps ("xw<X>", X = the baked filter
    # width). The X (B) operand of tap x at one (z, y) is the same input row
    # shifted by x voxels along the reduction axis. With this flag a B tile is
    # one (z, y) filter row x Cb = tile_n / X channels x the X taps, and the K
    # loop stages only the window of tile_k + X - 1 voxels x Cb channels in
    # LDS (transposed, W[c][j]) -- ~X times fewer X global reads and LDS
    # stores. Every tap is then read from the same window: per (channel,
    # k-group) one ds_read_b64 (dwords d0, d1) plus ds_read_b32 (d2) serve
    # all taps (x even: (d[x/2], d[x/2+1]); x odd: v_alignbyte of
    # neighbouring dwords), since a shifted 8-byte read at a 2-byte offset is
    # serialised by the LDS. The waves own (tap, channel sub-block) columns;
    # the epilogue maps them back to dW columns. Serves stride-1,
    # dilation-1 problems with filter width X, groups == 1, cpg % Cb == 0
    # and Wo % tile_k == 0 (kernel_identity.identity_supports_problem).
    # prefetch_regs=1 two-stage split-K loop only. Default 0: byte-identical.
    xwin: int = 0
    # With xwin: filter rows per B tile ("xwr<R>"): tile_n = R * X * Cb, the
    # waves split evenly over the R rows, each row its own window. Shares the
    # dY (A) tile over R x more columns. Default 1.
    xwin_rows: int = 1
    # With xwin: independent sub-tiles per workgroup ("xg<G>"). The workgroup
    # is G groups of warp_m * warp_n waves; group g runs the xwin K loop of
    # split-K slice z * G + g of the workgroup's (M, N) tile out of its own
    # LDS tiles, so the launch's z extent is ks_count / G (the host requires
    # G | ks_count). On its own this only packs G small CTAs into one; it is
    # what lets xwin_pp pair the waves of two groups on one SIMD.
    # Default 1: byte-identical.
    xwin_groups: int = 1
    # With xwin: output rows per K tile ("xmr<n>"). A K tile is n whole
    # output rows of Wo = tile_k / n voxels (the problem's Wo must be exactly
    # that, and Ho % n == 0), each with its own window of Wo + X - 1 voxels
    # in LDS (pitch rounded to 4 elements): admits Wo < tile_k problems
    # (Wo 16 / 8 at tile_k 32). Default 1: byte-identical.
    xwin_mrow: int = 1
    # With xwin_groups > 1: the workgroup's G groups take G consecutive tiles
    # of the flat (N tile fastest, M tile, K slice) order ("xgn") instead of
    # G consecutive K slices of one (M, N) tile -- mostly G filter rows of
    # one slice, which read the same dY tile together (L1 reuse). 2 (with
    # xwin_pp) = those groups share one dY tile in LDS: two slots (the G
    # tiles span at most two K slices; the host requires >= G N tiles), each
    # loaded and stored by its leader group, the others' dY reads sent to the
    # OOB sentinel and their stores to a trash slot. Default 0: byte-identical.
    xwin_gn: int = 0
    # With 8 waves in all (one 8-wave tile, or xwin_groups groups): the xwin
    # K loop as a block ping-pong ("xpp8"; 8 is the only value -- the number
    # of the chosen placement variant). Per K tile four phases, each closed
    # by lgkmcnt(0) + a workgroup barrier: [mem A] every LDS fragment read of
    # the tile, then the read offsets of the tile two ahead; [compute A] the
    # first half of the k atoms' MFMAs with the next tile's packs and the
    # global reads interleaved; [mem B] the next tile's LDS stores; [compute B]
    # the other half with the scalar decode of the tile three ahead. The upper
    # half (groups G/2.. or waves 4-7) runs one barrier behind, so the two
    # waves of a SIMD alternate memory and MFMA phases; s_setprio 1 on the
    # memory phases. LDS rows are permuted r ^ ((r >> 2) & 4) (conflict-free
    # transposed stores). Default 0.
    xwin_pp: int = 0
    # two_stage with ws_replicas 1, one tile per workgroup: the Stage 1
    # epilogue does the whole reduction -- no scratch clear, no Stage 2. The
    # scratch slab is zero between launches (cleared once at allocation, left
    # zero by every launch); so is the one i32 arrival counter per (M, N)
    # tile at ``sk_flags[4 * tile]`` (16 bytes per tile). Every slice
    # atomic-adds its partial into the slab, drains its atomics and takes a
    # ticket; the slice drawing ticket split_k - 1 reads the slab back with
    # device-coherent (sc1) loads, stores dW, zeroes the slab elements of its
    # tile and resets the counter. Only atomics and sc1 loads / stores touch
    # the slab (no L2 write-back / invalidate), and nothing waits. Appends
    # the ``sk_flags`` kernarg. Tags ``wsf1``. Default 0: byte-identical.
    ws_fuse: int = 0
    # two_stage: Stage 1 stores its partial plainly into slab z % ws_replicas
    # instead of atomic-adding it -- a launch needs split_k <= ws_replicas
    # (one slab per slice) and groups == 1 (host rules). No atomics, no
    # scratch clear (every element of the min(R, split_k) slabs Stage 2 folds
    # is written). For small split degrees, where the f32 atomics bound
    # Stage 1. Tags ``wss1``. 2 = 1 with the slice partials rounded to
    # bf16 in the slabs (half the slab bytes Stage 1 writes and Stage 2
    # reads; Stage 2 folds them in f32 -- the rounding of each partial is
    # that of a bf16 split-K atomic). Tags ``wss2``. Default 0:
    # byte-identical.
    ws_store: int = 0
    # ws_store 1, one group per workgroup: a commutative pairwise
    # reduction tree of ``ws_tree`` levels in the Stage 1 epilogue. Slices
    # (2j, 2j+1) of a tile form a pair: each device-coherently (sc1) stores
    # its partial into its level-0 slab and takes a ticket from a per-(level,
    # pair, tile) counter in ``sk_flags``; the second to arrive loads its
    # partner's partial, adds it (a + b == b + a: the sum's bits do not depend
    # on who arrived second), resets the counter and goes on to level 1 with
    # pair j; the first leaves. An unpaired last item goes up alone. The
    # last level's values land in ceil(S / 2^L) slabs that Stage 2 folds in
    # order. Nothing waits; every association is fixed: bitwise
    # deterministic. Slab regions per level follow each other in the scratch
    # (wgrad_ws_tree_slabs). Appends the ``sk_flags`` kernarg. Tags
    # ``wst<L>``. Default 0: byte-identical. Trades the Stage 2 slab reads
    # for sc1 element stores/loads and epilogue handshakes; opt-in.
    ws_tree: int = 0
    # Unsplit default epilogue on 16x16x16 atoms, 16-bit dW: each lane quad
    # transposes its 4x4 accumulator block (two DPP exchanges + v_perm_b32,
    # as fwd's epi_quad_xpose 1), so a lane holds 4 consecutive dW columns
    # of one row and writes them with one 8-byte buffer_store instead of four
    # 2-byte ones. Needs cpg % 4 == 0 (host rule). Tags ``eqx1``. Default 0.
    epi_quad_xpose: int = 0
    # Unsplit default epilogue on 16x16x16 atoms, 16-bit dW: a tile that
    # lies wholly inside dW stores through a lane-constant voffset and a
    # scalar soffset per (atom row, slot) -- no per-element bounds checks or
    # dW address decode (the generic path runs the KZYXC descriptor and two
    # compares per element) -- when the launch's dW is dense KZYXC
    # (checked at run time, uniform); any other tile / layout takes the
    # default store. Tags ``esf``. Default False: byte-identical.
    epi_store_fast: bool = False
    # xwin, 3-D, N == 1 (host rule, with Ho % xwin_kband == 0): the reduction
    # (output voxel) order of the K loop is (band of xwin_kband output rows,
    # depth, row in band, column) instead of (depth, row, column), so a
    # split-K slice covers one band through many depth planes and the X
    # planes a slice's z taps share are re-read while still in L2 (the plain
    # order re-reads them one whole plane later). Power of 2. Tags ``xkb<n>``.
    # Default 0: byte-identical.
    xwin_kband: int = 0
    # Plain (non-xwin) register-prefetch loop (prefetch_regs 1) of an 8-wave
    # tile as a block ping-pong ("ppp1"): per K tile four phases, each closed
    # by an LDS barrier -- [mem A] every fragment read of the tile into
    # registers, [compute A] the first half of the k atoms' MFMAs, [mem B]
    # the next tile's LDS stores and the global reads of the tile two ahead,
    # [compute B] the other half. Waves 4-7 (the second wave of each SIMD)
    # run one barrier behind, so the two waves of a SIMD alternate memory
    # and MFMA phases; s_setprio 1 on the memory phases. 2 / 3: the same with
    # the VALU work (kpack packing, next-read offsets) interleaved into the
    # MFMA phases (_ppp2_loop). Default 0.
    plain_pp: int = 0
    # (2: channel chunk fastest across lanes -- 8 lanes per 128-byte voxel
    # line -- with 2-way conflicted b64 stores.)
    # xwin_pp only: the X window is staged in quads -- a load unit is
    # 8 channels x 4 consecutive window voxels (four 16-byte reads), stored
    # transposed with one ds_write_b64 per channel instead of a b32 per voxel
    # pair: one pass of units instead of two (the second pass of the pair
    # form is mostly idle units writing the trash rows), half the LDS write
    # instructions, quad index fastest across lanes (conflict-free b64
    # stores under the pp row permutation). Default 0: byte-identical.
    xwin_bq: int = 0
    # xwin_pp with xwin_gn 2: the groups that are not their dY slot's
    # leader skip the dY LDS stores (a wave-uniform branch) instead of
    # storing into the trash slot. Default 0: byte-identical.
    xwin_aq: int = 0
    # xwin_pp schedule variants: 1 = [mem A]'s offset ALU interleaved
    # with the fragment reads (sched_group_barrier DS read 1 / ALU k)
    # instead of issued after all of them; 2 = that schedule without the
    # phase priorities; 3 = 1 with the priorities inverted (compute phases
    # at s_setprio 1, memory at 0). Default 0: byte-identical.
    xwin_pps: int = 0
    # xwin_pp under split-K: each slice runs its K tiles rotated to
    # start at the first output-plane boundary inside it (wrapping to its
    # start), so the concurrent slices of an XCD process the same output
    # rows in lockstep and the z taps' re-reads of X hit in L2. Default 0.
    xwin_rot: int = 0
    # xwin: K tiles of a plane in row-fastest order (column segment
    # outer, output row inner): the y taps' X windows recur one K tile
    # apart, so they hit in L1/L2 instead of four tiles apart. Default 0.
    xwin_kord: int = 0
    # xwin_pp: schedule of the [compute B] scalar decode of tile t+3
    # ("xsd<n>"). Default: ~3-op steps over 16 of the 24 MFMA slots, with the
    # clamp / rotation before the first MFMA and a long SALU run behind the
    # last ones (an MFMA's issue shadow holds three instructions; the
    # compute phases are the ping-pong's critical path). 1 = the clamp,
    # rotation and decode as single-op steps, two after every MFMA. 3 = 1
    # with every step's result pinned by an empty SGPR asm, so the DAG cannot
    # sink the steps into one run behind the last MFMAs. With xwin_kband
    # the steps follow the (band, depth, row) decode. Default 0:
    # byte-identical.
    xwin_sdec: int = 0
    # xwin_pp instruction diet ("xdt<n>", bits). 1: the per-lane load bounds
    # leave the loop -- each lane's byte offset (window column, channel,
    # out-channel validity, idle unit, dY leader) is a loop-invariant VGPR and
    # a tile adds one scalar byte base, sent past the buffer end when the
    # tile lies past wg_K (host rule: unpadded problem whose windows stay
    # inside X). 2 (needs 1, N == 1): the [compute B] decode of tile t+3 as
    # incremental tile counters with wrap deltas (+ the xwin_rot wrap)
    # instead of magic divisions. 4: [compute A] issues the dY reads
    # staggered (the first after the dY packs, the others among the first X
    # unit's packs) instead of back to back. 8 (with 2): each counter level
    # runs through its whole block (no carry chain). Default 0: byte-identical.
    xwin_diet: int = 0
    # xwin_pp with xwin_diet 1 + 2: tile t+2's global reads leave [compute A]
    # ("xpf<n>"): 1 = all of them interleaved with [mem A]'s fragment reads,
    # 2 = the dY reads there and the X reads among [mem B]'s LDS stores. They
    # land in a second raw register set (tile t+1's set is still live until
    # its packs in [compute A]); the K loop is unrolled x2 so the two sets
    # alternate without back-edge copies, an odd last tile peeled behind it.
    # Default 0: byte-identical.
    xwin_pf: int = 0
    # xwin_pp: LDS store addressing of the 8 rows of a packed load unit
    # ("xst<n>"). 1 = rows 4-7 from one permuted base (_pi(row + 4) + i)
    # instead of _pi(row + i) each, so the compiler pairs them into
    # ds_write2 like rows 0-3 (same LDS image, ~1/3 fewer store
    # instructions; rows start at multiples of 8). Default 0: byte-identical.
    xwin_st: int = 0
    # xwin_groups > 1 with xwin_gn and xcd_remap > 1: a one-dimensional
    # launch grid ("xfl<n>", 1 is the only value). The host launches
    # (num_pid_n * num_pid_m * groups * ks_count / G, 1, 1) workgroups and
    # the kernel takes the flat workgroup id from blockIdx.x alone; the
    # virtual (N tile, M tile, K slice) decode is unchanged. So the split
    # degree only needs G | (tiles * ks_count) instead of G | ks_count:
    # e.g. 18 N tiles at split_k 25 = 225 workgroups (one round of 228 CUs)
    # where the 3-D grid allows only 24 (216) or 26 (234). Default 0:
    # byte-identical.
    xwin_flat: int = 0
    # plain_pp >= 2 instruction diet ("pdt<n>"). 1: the reduction
    # addressing of a K tile is one scalar byte base per operand (output
    # plane / row counters, OOB past wg_K) plus a loop-invariant per-lane
    # offset (host rule: N == 1, unpadded, Wo | tile_k and tile_k | Ho*Wo, so
    # a tile is whole output rows of one plane) -- no per-lane odometer and
    # no per-chunk bounds in the loop. Default 0: byte-identical.
    ppp_diet: int = 0
    # plain_pp 3/4 with ppp_diet 1: 2-deep register prefetch ("pdp<n>").
    # Tile t+3's global reads are issued in tile t's compute phases (the dY
    # reads spread over the first half of [compute A], the X reads over
    # [compute B]) into a second raw register set, instead of all of tile
    # t+2's reads in [mem B] (the 4-wave VMEM burst that stalls the other
    # group's issue); [mem B] only writes LDS, fenced by sched_barrier on
    # both sides (no MFMA hoisted into it). 2 = 1 with the dY reads spread
    # over [mem A] (between the fragment reads) instead. Default 0:
    # byte-identical.
    ppp_pf: int = 0
    # two_stage xwin: lane-contiguous Stage 1 atomics. Each wave stages
    # one (16-row atom, tap) block of its accumulators through a wave-private
    # LDS tile and reads it back row-major, so one f32 atomic instruction
    # covers 64 / W whole rows of W contiguous columns (W = the wave's
    # channel run, 32: two full 128-byte lines) instead of 4 rows x 16
    # columns (four half lines). Default 0: byte-identical.
    ws_lc: int = 0
    # two_stage xwin_groups 2 with xwin_gn 0: the two groups of a
    # workgroup accumulate two K slices of the SAME (M, N) tile; before the
    # Stage 1 atomics they exchange half of their accumulator fragments through
    # LDS (in chunks, two barriers each) and each atomically adds the sum of
    # the half it owns: half the atomics in all and per wave. Default 0.
    ws_gred: int = 0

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
        return self.warp_m * self.warp_n * self.wave_size * max(1, self.xwin_groups)

    @property
    def group_block_size(self) -> int:
        """Threads of one xwin group (the whole workgroup when xwin_groups is 1)."""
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
                "pfr": self.prefetch_regs == 1,
                "pfr2": self.prefetch_regs == 2,
                "pfr3": self.prefetch_regs == 3,
                f"kp{self.lds_kpack}": self.lds_kpack > 1,
                "kpr": self.lds_kp_pad == 1,
                f"xcd{self.xcd_remap}": self.xcd_remap > 1,
                f"mb{self.m_band}": self.m_band > 0,
                "sepa": self.sep_addr == 1,
                "sepa2": self.sep_addr == 2,
                "pfe": self.pfr_sched == 1,
                f"ilv{self.pfr_sched}": self.pfr_sched > 1,
                "bswz": self.lds_bswz == 1,
                f"kpl{self.kp_line}": self.kp_line > 0,
                f"xw{self.xwin}": self.xwin > 0,
                f"xwr{self.xwin_rows}": self.xwin_rows > 1,
                f"xg{self.xwin_groups}": self.xwin_groups > 1,
                f"xmr{self.xwin_mrow}": self.xwin_mrow > 1,
                f"xgn{self.xwin_gn}": self.xwin_gn > 0,
                f"xpp{self.xwin_pp}": self.xwin_pp > 0,
                f"wsf{self.ws_fuse}": self.ws_fuse > 0,
                f"wss{self.ws_store}": self.ws_store > 0,
                f"wst{self.ws_tree}": self.ws_tree > 0,
                f"eqx{self.epi_quad_xpose}": self.epi_quad_xpose > 0,
                "esf": self.epi_store_fast,
                f"xkb{self.xwin_kband}": self.xwin_kband > 0,
                f"ppp{self.plain_pp}": self.plain_pp > 0,
                f"xbq{self.xwin_bq}": self.xwin_bq > 0,
                f"xaq{self.xwin_aq}": self.xwin_aq > 0,
                f"xps{self.xwin_pps}": self.xwin_pps > 0,
                f"xrot{self.xwin_rot}": self.xwin_rot > 0,
                f"xko{self.xwin_kord}": self.xwin_kord > 0,
                f"xsd{self.xwin_sdec}": self.xwin_sdec > 0,
                f"xdt{self.xwin_diet}": self.xwin_diet > 0,
                f"xpf{self.xwin_pf}": self.xwin_pf > 0,
                f"xst{self.xwin_st}": self.xwin_st > 0,
                f"xfl{self.xwin_flat}": self.xwin_flat > 0,
                f"pdt{self.ppp_diet}": self.ppp_diet > 0,
                f"pdp{self.ppp_pf}": self.ppp_pf > 0,
                f"wlc{self.ws_lc}": self.ws_lc > 0,
                f"wgr{self.ws_gred}": self.ws_gred > 0,
                # Stream-K changes the grid decode, the K ranges and the
                # epilogue, and the launch mode and the reduction both change
                # the emitted body. The CTA pool does not: like the split-K
                # degree it is a launch parameter, so it is not in the name.
                "sk": self.streamk != "off",
                "skpers": self.streamk == "persistent",
                f"skr{self.streamk_reduction}": self.streamk != "off"
                and self.streamk_reduction != "linear",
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
        if self.lds_k_outer:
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
        (``spec.data.dtype_a``), not the MMA dtype. A TF32 spec stores fp32,
        so it gets ``False`` -- which is also the only layout it can build.
        """
        # Mirrors the validate() gate: a 16-bit wave64 transpose read over a
        # 16- or 32-wide atom edge, which today is gfx950 only.
        if arch not in _LDS_K_OUTER_ARCH_WAVE:
            return False
        if wave_size != _LDS_K_OUTER_ARCH_WAVE[arch]:
            return False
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
    return _tf32_conv_spec_reason(spec, arch, async_needs_k_outer=True)


def xwin_window_pitch(tile_k: int, xwin: int, mrow: int = 1) -> int:
    """Columns per output row's window (xwin_mrow > 1): Wo + X - 1 rounded
    up to 4 elements, so every row window starts 8-byte aligned."""
    w = tile_k // mrow + xwin - 1
    return (w + 3) // 4 * 4


def xwin_window_stride(tile_k: int, xwin: int, mrow: int = 1) -> int:
    if mrow > 1:
        s = mrow * xwin_window_pitch(tile_k, xwin, mrow)
        while s % 4 or (s // 2) % 4 != 2:
            s += 1
        return s
    return _xwin_window_stride1(tile_k, xwin)


def _xwin_window_stride1(tile_k: int, xwin: int) -> int:
    """Row stride (elements) of the ``xwin`` LDS window ``W[c][j]``.

    At least the window (tile_k + X - 1 voxels); a multiple of 4 elements so
    the per-lane ds_read_b64 stays 8-byte aligned; and S/2 = 2 (mod 4) dwords,
    which spreads 16 consecutive channel rows over 16 distinct even banks --
    each lane's 8-byte read then takes a bank pair and one 16-lane fragment
    read is conflict-free.
    """
    s = tile_k + xwin - 1
    while s % 4 or (s // 2) % 4 != 2:
        s += 1
    return s


def _xwin_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.xwin`` cannot be honoured, or ``""``."""
    X = spec.xwin
    p = spec.problem
    if X < 2:
        return f"xwin is the baked filter width (>= 2), got {X}"
    if spec.prefetch_regs not in (1, 2, 3):
        return (
            "xwin rewrites the prefetch_regs=1 K loop (2: two LDS buffers, "
            "3: two tiles in flight)"
        )
    if not (spec.split_k > 1 and spec.two_stage):
        return "xwin stores through the two-stage split-K workspace epilogue"
    if (
        spec.lds_k_outer
        or spec.async_dma
        or spec.unroll_k
        or spec.lds_bswz
        or spec.sep_addr
        or spec.streamk != "off"
        or spec.group_merge > 1
        or spec.chiplet_swizzle
    ):
        return (
            "xwin owns the B tile and the K-loop addressing: no lds_k_outer, "
            "async_dma, unroll_k, lds_bswz, sep_addr, stream-K, group_merge or "
            "chiplet_swizzle"
        )
    if p.is_pointwise or p.X != X:
        return f"xwin={X} bakes the filter width (problem X={p.X})"
    if p.sW != 1 or p.dW != 1:
        return "xwin serves stride-1, dilation-1 W only"
    R = spec.xwin_rows
    if R < 1 or spec.warp_n % R:
        return f"xwin_rows={R} must divide warp_n={spec.warp_n}"
    if spec.tile_n % (X * R):
        return f"xwin tile_n={spec.tile_n} must be R={R} rows x X={X} channel blocks"
    cb = spec.tile_n // (X * R)
    wpr = spec.warp_n // R
    if cb % 8 or cb % wpr or (cb // wpr) % spec.warp_tile_n:
        return (
            f"xwin channel block {cb} must split into 8-wide loads and into "
            f"{wpr} waves x warp_tile_n={spec.warp_tile_n} sub-blocks"
        )
    if (spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k) not in (
        (16, 16, 16),
        (32, 32, 8),
    ):
        return "xwin needs a 4-element-per-lane atom (16x16x16 / 32x32x8)"
    if spec.tile_k % 2 or spec.tile_k % spec.warp_tile_k:
        return "xwin needs an even tile_k made of whole atoms"
    if (
        spec.data.dtype_b not in ("bf16", "fp16")
        or spec.data.dtype_a != spec.data.dtype_b
    ):
        return "xwin needs 16-bit A/B"
    if spec.wave_size != 64:
        return "xwin needs wave64"
    n_mr = spec.xwin_mrow
    if n_mr < 1 or spec.tile_k % n_mr or (spec.tile_k // n_mr) % 4:
        return f"xwin_mrow={n_mr} must split tile_k into rows of a multiple of 4 voxels"
    if n_mr > 1 and (R != 1 or spec.prefetch_regs != 1):
        return "xwin_mrow needs xwin_rows=1 and prefetch_regs=1"
    G = spec.xwin_groups
    if spec.xwin_gn and G < 2:
        return "xwin_gn needs xwin_groups > 1"
    if spec.xwin_gn not in (0, 1, 2) or (spec.xwin_gn == 2 and not spec.xwin_pp):
        return "xwin_gn is 0, 1 or 2 (2 = shared dY tile, ping-pong only)"
    if G < 1:
        return f"xwin_groups must be >= 1 (got {G})"
    if G > 1 and (spec.prefetch_regs != 1 or R != 1):
        return "xwin_groups needs prefetch_regs=1 and xwin_rows=1"
    if spec.xwin_pp not in (0, 8):
        return f"xwin_pp must be 0 or 8 (got {spec.xwin_pp})"
    if spec.xwin_bq:
        _nq = -(-(spec.tile_k + X - 1) // 4)
        if (
            spec.xwin_bq not in (1, 2)
            or not spec.xwin_pp
            or n_mr != 1
            or R != 1
            or cb % 32
        ):
            return (
                "xwin_bq is 0, 1 or 2 and needs xwin_pp (one filter row, xwin_mrow 1)"
            )
        if 4 * _nq > xwin_window_stride(spec.tile_k, X, 1):
            return "xwin_bq: the quads overrun the window stride"
    if spec.xwin_aq and (spec.xwin_aq not in (1, 2) or spec.xwin_gn != 2):
        return "xwin_aq is 0, 1 or 2 and needs xwin_gn 2"
    if spec.xwin_pps and (spec.xwin_pps not in (1, 2, 3) or not spec.xwin_pp):
        return "xwin_pps is 0..3 and needs xwin_pp"
    if spec.ws_gred and (
        spec.ws_gred != 1
        or G != 2
        or spec.xwin_gn
        or spec.ws_store
        or spec.ws_fuse
        or spec.group_merge > 1
        or spec.ws_lc
        or (spec.mfmas_per_warp_m * spec.mfmas_per_warp_n) % 4
    ):
        return "ws_gred is 0 or 1: xwin_groups 2, xwin_gn 0, no ws_store/ws_fuse/ws_lc, frags % 4 == 0"
    if spec.ws_lc:
        _w = spec.warp_tile_n * (spec.mfmas_per_warp_n // X)
        if (
            spec.ws_lc != 1
            or spec.ws_store
            or spec.ws_fuse
            or spec.group_merge > 1
            or (spec.warp_tile_m, spec.warp_tile_n) != (16, 16)
            or 64 % _w
            or _w < 16
        ):
            return "ws_lc is 0 or 1: 16x16 atoms, a wave channel run of 16/32/64, no ws_store/ws_fuse/group_merge"
    if spec.xwin_kord and (
        spec.xwin_kord != 1
        or n_mr != 1
        or spec.xwin_kband
        or spec.tile_k & (spec.tile_k - 1)
    ):
        return "xwin_kord is 0 or 1 (xwin_mrow 1, no xwin_kband, power-of-two tile_k)"
    if spec.xwin_sdec and (
        spec.xwin_sdec not in (1, 3) or not spec.xwin_pp or n_mr != 1
    ):
        return "xwin_sdec is 0, 1 or 3 and needs xwin_pp (xwin_mrow 1)"
    if spec.xwin_diet and (
        spec.xwin_diet not in (1, 3, 4, 5, 7, 11, 15)
        or not spec.xwin_pp
        or n_mr != 1
        or spec.xwin_rows != 1
        or spec.xwin_bq
        or spec.xwin_aq
    ):
        return (
            "xwin_diet is 0, 1, 3, 4, 5, 7, 11 or 15 and needs xwin_pp (xwin_mrow 1, xwin_rows 1, "
            "no xwin_bq / xwin_aq)"
        )
    if spec.xwin_pf and (
        spec.xwin_pf not in (1, 2)
        or spec.xwin_diet & 3 != 3
        or spec.tile_k & (spec.tile_k - 1)
    ):
        return "xwin_pf is 0, 1 or 2 and needs xwin_diet 1 + 2 (power-of-two tile_k)"
    if spec.xwin_flat and (
        spec.xwin_flat != 1
        or G < 2
        or not spec.xwin_gn
        or spec.xcd_remap <= 1
        or spec.ws_store
        or spec.ws_fuse
        or spec.ws_tree
        or spec.m_band
        or spec.chiplet_swizzle
    ):
        return (
            "xwin_flat is 0 or 1 and needs xwin_groups > 1, xwin_gn, xcd_remap > 1 "
            "(no ws_store / ws_fuse / ws_tree / m_band / chiplet_swizzle)"
        )
    if spec.xwin_st and (
        spec.xwin_st != 1 or not spec.xwin_pp or spec.xwin_aq or spec.xwin_bq
    ):
        return "xwin_st is 0 or 1 and needs xwin_pp (no xwin_aq / xwin_bq)"
    if spec.xwin_rot and (
        spec.xwin_rot != 1 or n_mr != 1 or spec.xwin_kband or spec.m_band
    ):
        return "xwin_rot is 0 or 1 (xwin_mrow 1, no xwin_kband / m_band)"
    if spec.xwin_pp and (
        (G % 2 and G != 1)
        or G * spec.warp_m * spec.warp_n != 8
        or spec.k_atoms_per_tile_k % 2
    ):
        return (
            "xwin_pp needs 8 waves in all (one 8-wave tile or an even xwin_groups) "
            "and an even k-atom count"
        )
    return ""


def _prefetch_addr_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.prefetch_addr`` cannot be honoured, or ``""`` if it can.

    The flag rewrites the single-buffer synchronous K loop. The async_dma
    ping-pong and the unroll_k double-buffered loop are separate bodies that
    never reach it, so accepting the flag there would only rename a kernel
    whose code it does not change. Shared by ``validate`` and
    ``is_valid_wgrad_spec`` so the hard and soft gates cannot drift apart.
    """
    if spec.xcd_remap not in (0, 1) and (
        spec.xcd_remap < 0
        or spec.streamk != "off"
        or spec.chiplet_swizzle
        or spec.group_merge > 1
    ):
        return "xcd_remap needs the grid-per-tile kernel (no stream-K, chiplet_swizzle or group_merge)"
    if spec.m_band < 0 or (
        spec.m_band and (spec.xcd_remap in (0, 1) or spec.streamk != "off")
    ):
        return "m_band (split-K slice band order) needs xcd_remap and the grid-per-tile kernel"
    if spec.ws_fuse not in (0, 1) or (
        spec.ws_fuse
        and (
            not spec.two_stage
            or spec.ws_replicas != 1
            or spec.xwin_groups != 1
            or spec.streamk != "off"
            or spec.group_merge > 1
            or spec.data.dtype_d not in ("bf16", "fp16", "fp32")
        )
    ):
        # (ungrouped launches only: the host refuses groups > 1)
        return "ws_fuse is 0 or 1 and needs two_stage, ws_replicas 1, one tile per workgroup"
    if spec.ws_store not in (0, 1, 2) or (
        spec.ws_store
        and (
            not spec.two_stage
            or spec.streamk != "off"
            or spec.group_merge > 1
            or spec.ws_fuse
        )
    ):
        return "ws_store is 0..2 and needs the two_stage grid-per-tile kernel (no group_merge / ws_fuse)"
    if spec.ws_tree not in (0, 1, 2, 3) or (
        spec.ws_tree
        and (
            spec.ws_store != 1
            or max(1, spec.xwin_groups) != 1
            or spec.ws_lc
            or spec.ws_gred
        )
    ):
        return "ws_tree is 0..3 and needs ws_store 1 and one group per workgroup (no ws_lc / ws_gred)"
    if spec.epi_quad_xpose not in (0, 1) or (
        spec.epi_quad_xpose
        and (
            spec.split_k > 1
            or spec.two_stage
            or spec.streamk != "off"
            or spec.epilogue != "default"
            or spec.xwin
            or spec.group_merge > 1
            or spec.wave_size != 64
            or (spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k) != (16, 16, 16)
            or spec.data.dtype_d not in ("bf16", "fp16")
        )
    ):
        return "epi_quad_xpose (wgrad) is 0 or 1: unsplit default epilogue, 16x16x16 wave64 MFMA atoms, 16-bit dW"
    if spec.epi_store_fast and (
        spec.split_k > 1
        or spec.two_stage
        or spec.streamk != "off"
        or spec.epilogue != "default"
        or spec.xwin
        or spec.group_merge > 1
        or spec.epi_quad_xpose
        or spec.wave_size != 64
        or (spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k) != (16, 16, 16)
        or spec.data.dtype_d not in ("bf16", "fp16")
    ):
        return "epi_store_fast (wgrad): unsplit default epilogue, 16x16x16 MFMA atoms, 16-bit dW, no epi_quad_xpose"
    if spec.plain_pp not in (0, 1, 2, 3, 4) or (
        spec.plain_pp
        and (
            spec.xwin
            or spec.prefetch_regs != 1
            or spec.warp_m * spec.warp_n != 8
            or spec.k_atoms_per_tile_k % 2
            or spec.lds_k_outer
            or spec.lds_bswz
            or spec.async_dma
            or spec.unroll_k
            or spec.streamk != "off"
            or spec.pfr_sched
            or spec.wave_size != 64
        )
    ):
        return (
            "plain_pp is 0..4: the plain prefetch_regs=1 loop of an 8-wave tile with an even "
            "k-atom count (no lds_k_outer / lds_bswz / pfr_sched)"
        )
    if spec.ppp_diet and (
        spec.ppp_diet != 1 or spec.plain_pp < 2 or spec.xwin
    ):
        return "ppp_diet is 0 or 1 and needs plain_pp >= 2 (not xwin)"
    if spec.ppp_pf and (
        spec.ppp_pf not in (1, 2) or spec.ppp_diet != 1 or spec.plain_pp not in (3, 4)
    ):
        return "ppp_pf is 0, 1 or 2 and needs ppp_diet 1 with plain_pp 3 or 4"
    if spec.xwin_kband and (
        spec.xwin_kband < 2
        or spec.xwin_kband & (spec.xwin_kband - 1)
        or not spec.xwin
        or spec.xwin_mrow != 1
        or not spec.problem.is_3d
    ):
        return "xwin_kband is a power of 2 >= 2 on the 3-D xwin loop (xwin_mrow 1)"
    if spec.xwin:
        _why = _xwin_conflict(spec)
        if _why:
            return _why
    elif (
        spec.xwin_rows != 1
        or spec.xwin_groups != 1
        or spec.xwin_pp
        or spec.xwin_mrow != 1
        or spec.xwin_gn
        or spec.xwin_bq
        or spec.xwin_aq
        or spec.xwin_pps
        or spec.xwin_rot
        or spec.xwin_kord
        or spec.xwin_sdec
        or spec.xwin_diet
    ):
        # Every xwin sub-knob is a no-op without xwin: refused rather than
        # renaming the plain kernel.
        return (
            "xwin_rows / xwin_groups / xwin_pp / xwin_mrow / xwin_gn / xwin_bq / "
            "xwin_aq / xwin_pps / xwin_rot / xwin_kord / xwin_sdec need xwin"
        )
    elif spec.ws_lc or spec.ws_gred:
        # The ws_lc / ws_gred epilogues are written for the xwin atoms (their
        # gates run in _xwin_conflict); without xwin they only rename.
        return "ws_lc / ws_gred need xwin"
    if spec.sep_addr not in (0, 1, 2):
        return f"sep_addr must be 0, 1 or 2 (got {spec.sep_addr})"
    if spec.sep_addr and (spec.group_merge > 1 or spec.problem.is_pointwise):
        return "sep_addr covers the general (non-pointwise, unmerged) descriptors only"
    if spec.sep_addr == 2 and not (spec.prefetch_regs and spec.lds_kpack > 1):
        return "sep_addr=2 carries the address across the prefetch_regs loop with lds_kpack > 1"
    if spec.lds_kp_pad and (
        spec.lds_kp_pad != 1
        or spec.sep_addr != 2
        or spec.prefetch_regs != 1
        or spec.xwin
        or spec.kp_line
        or spec.lds_bswz
        or spec.ppp_diet
        or not any(_kp_pad_vecs(spec))
    ):
        return (
            "lds_kp_pad is 0 or 1 and needs sep_addr 2, prefetch_regs 1, no xwin / "
            "kp_line / lds_bswz / ppp_diet and an operand that does not k-pack"
        )
    if spec.kp_line:
        if spec.kp_line != 8 or spec.lds_kpack < 2 or not spec.prefetch_regs:
            return "kp_line=8 re-decodes the k-packed reads of the prefetch_regs loops"
        _why = _kp_line_conflict(spec)
        if _why:
            return _why
    if spec.lds_bswz:
        if spec.lds_bswz != 1 or spec.prefetch_regs not in (1, 3):
            return "lds_bswz=1 swizzles the B tile of the prefetch_regs=1/3 loop"
        if spec.lds_k_outer or spec.async_dma or spec.unroll_k:
            return "lds_bswz needs the M-outer synchronous tile"
        if spec.tile_k not in (16, 32, 64) or spec.lds_kpack not in (2, 4):
            return "lds_bswz needs tile_k 16/32/64 and lds_kpack 2/4"
        _ops = _sync_kpack_operands(spec)
        if _ops is not None and _ops[1][4] not in (2, 4):
            return (
                "lds_bswz needs the k-packed row-mode B store (the B tile must "
                "split into whole lds_kpack chunks per thread)"
            )
    if spec.pfr_sched:
        if spec.pfr_sched < 0 or spec.prefetch_regs not in (1, 3):
            return "pfr_sched schedules the prefetch_regs=1/3 loop's reads (>= 0)"
        if spec.xwin_pp:
            return (
                "pfr_sched schedules the plain prefetch_regs loop's reads, not the "
                "xwin_pp ping-pong"
            )
        if spec.pfr_sched > 1 and spec.pipeline != "mem":
            return "pfr_sched interleave (>1) needs the plain mem pipeline"
    if spec.lds_kpack != 1:
        if spec.lds_kpack not in (2, 4, 8) or spec.tile_k % spec.lds_kpack:
            return f"lds_kpack={spec.lds_kpack} must be 2/4/8 and divide tile_k"
        if spec.lds_k_outer or spec.async_dma:
            return "lds_kpack packs the M-outer transpose-on-store; not with lds_k_outer/async_dma"
    if spec.prefetch_regs not in (0, 1, 2, 3):
        return f"prefetch_regs must be 0..3 (got {spec.prefetch_regs})"
    if spec.prefetch_regs == 2 and spec.lds_k_outer:
        return "prefetch_regs=2 doubles the M-outer tile rows; not with lds_k_outer"
    if spec.prefetch_regs:
        if spec.async_dma or spec.unroll_k or spec.prefetch_addr:
            return (
                "prefetch_regs rewrites the single-buffer synchronous K loop; it "
                "cannot combine with async_dma, unroll_k or prefetch_addr"
            )
        # The prefetch_regs loops carry the next tile's global loads as loop
        # values, like prefetch_global_regs.
        _why = _staged_chunks_conflict(spec, "prefetch_regs")
        if _why:
            return _why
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


def emit_wgrad_xcd_order(
    b: IRBuilder, flat: Value, total: Value, num_xcds: int
) -> Value:
    """Logical id of hardware workgroup ``flat`` under the wgrad ``xcd_remap``.

    The dispatcher hands ``flat`` to XCD ``i = flat % num_xcds``; XCD ``i``
    gets the contiguous run starting at ``i * q + min(i, r)`` (``q, r =
    divmod(total, num_xcds)``). This is the same bijection as
    ``rocke.helpers.grid.xcd_remap(mode="contiguous")`` (the tests check it
    against ``python_xcd_remap``), written as ``q``/``min`` instead of that
    helper's ``ceil``/``max`` form; the shipped wgrad kernels keep this
    instruction sequence.
    """
    cx = b.const_i32(num_xcds)
    q = b.div(total, cx)
    r = b.mod(total, cx)
    xi = b.mod(flat, cx)
    return b.add(
        b.add(b.mul(xi, q), b.select(b.cmp_lt(xi, r), xi, r)),
        b.div(flat, cx),
    )


def _prefetch_global_regs_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.prefetch_global_regs`` cannot be honoured, or ``""`` if it can.

    The flag rewrites the plain single-buffer synchronous K loop. The
    async_dma ping-pong, the unroll_k double-buffered loop and the
    prefetch_addr carried-offset loop are separate bodies that never reach
    it, so accepting the flag there would only rename a kernel whose code it
    does not change. Shared by ``validate`` and ``is_valid_wgrad_spec`` so the
    hard and soft gates cannot drift apart.
    """
    if not spec.prefetch_global_regs:
        return ""
    if spec.prefetch_regs:
        return (
            "prefetch_global_regs is not supported with prefetch_regs: they are "
            "two different register-prefetch K loops; set one"
        )
    if spec.async_dma:
        return (
            "prefetch_global_regs is not supported with async_dma: the direct "
            "global->LDS ping-pong has its own K loop"
        )
    if spec.unroll_k:
        return (
            "prefetch_global_regs is not supported with unroll_k: the double-buffered "
            "K loop has its own prefetch"
        )
    if spec.prefetch_addr:
        return (
            "prefetch_global_regs is not supported with prefetch_addr: the "
            "carried-offset K loop has its own schedule"
        )
    return _staged_chunks_conflict(spec, "prefetch_global_regs")


# The register-prefetch loops carry every global load of the next tile as a
# loop value. The C++ engine stages them in ROCKE_CTL_MAX_VECS_PER_THREAD slots
# per operand (helper_rocke.helpers.loads.h); both engines refuse more.
_PGR_MAX_STAGED_CHUNKS = 32


def _staged_chunks_conflict(spec: "WgradConvSpec", label: str) -> str:
    """Why the ``label`` loop cannot stage the tile's global loads, or ``""``."""
    chunks = _sync_staged_chunks(spec)
    if chunks is not None:
        for operand, n in zip("AB", chunks):
            # The xwin loop loads B (the X window) in its own fixed-width
            # units, and A too when xwin_rows > 1; only the A tile of
            # xwin_rows 1 goes through the synchronous loader.
            if spec.xwin and (operand == "B" or spec.xwin_rows > 1):
                continue
            if n > _PGR_MAX_STAGED_CHUNKS:
                return (
                    f"{label} carries at most {_PGR_MAX_STAGED_CHUNKS} "
                    f"global loads per thread per operand; the {operand} tile "
                    f"needs {n} (use a wider vector or a smaller tile)"
                )
    return ""


def _kp_pad_vecs(spec: "WgradConvSpec") -> Tuple[int, int]:
    """The load widths lds_kp_pad gives the A and the B loader (0: not padded)."""
    if not spec.lds_kp_pad or spec.lds_kpack <= 1:
        return 0, 0
    p = spec.merged_problem
    out = []
    for rows, chan, dtype, cap in (
        (spec.tile_m, p.kpg, spec.data.dtype_a, spec.vector_size_a),
        (spec.tile_n, p.cpg, spec.data.dtype_b, spec.vector_size_b),
    ):
        vec = _wgrad_free_axis_vec(chan, dtype, cap)
        packs = CoalescedTileLoader.kpack_ok(
            tile_rows=rows,
            tile_cols=spec.tile_k,
            block_size=spec.group_block_size,
            load_vec=vec,
            kpack=spec.lds_kpack,
        )
        out.append(0 if packs or vec <= 1 or rows % vec else vec)
    return out[0], out[1]


def _sync_kpack_operands(spec: "WgradConvSpec"):
    """The synchronous M-outer tile loaders as the builder makes them.

    ``((rows, cols, threads, load_vec, row_kpack), ...)`` for A then B:
    the row-mode width ``choose_vec`` picks (1 = the scalar column path) and
    the ``row_kpack`` the builder gives the store (``lds_kpack`` where
    ``CoalescedTileLoader.kpack_ok`` admits it, else 1). ``None`` when the
    builder makes no such loaders (async_dma, lds_k_outer, xwin_rows > 1) or
    the tile admits no width at all (the builder reports that itself).
    """
    if spec.async_dma or spec.lds_k_outer or (spec.xwin and spec.xwin_rows > 1):
        return None
    p = spec.merged_problem
    threads = spec.group_block_size
    ops = []
    for rows, chan, dtype, cap in (
        (spec.tile_m, p.kpg, spec.data.dtype_a, spec.vector_size_a),
        (spec.tile_n, p.cpg, spec.data.dtype_b, spec.vector_size_b),
    ):
        try:
            vec = CoalescedTileLoader.choose_vec(
                tile_rows=rows,
                tile_cols=spec.tile_k,
                block_size=threads,
                max_vec=_wgrad_free_axis_vec(chan, dtype, cap),
                vector_axis="row",
            )
        except ValueError:
            return None
        kp = 1
        if (
            vec > 1
            and spec.lds_kpack > 1
            and CoalescedTileLoader.kpack_ok(
                tile_rows=rows,
                tile_cols=spec.tile_k,
                block_size=threads,
                load_vec=vec,
                kpack=spec.lds_kpack,
            )
        ):
            kp = spec.lds_kpack
        ops.append((rows, spec.tile_k, threads, vec, kp))
    return tuple(ops)


def _kp_line_conflict(spec: "WgradConvSpec") -> str:
    """Why ``spec.kp_line`` cannot take the tile's k-packed loaders, or ``""``.

    The builder gives the line decode to every operand it k-packs; the loader
    (``CoalescedTileLoader``) then needs whole 64-lane groups and a line of
    row chunks dividing the rows. With no k-packed operand the knob would only
    rename the kernel.
    """
    ops = _sync_kpack_operands(spec)
    if ops is None:
        return ""
    packed = [op for op in ops if op[4] > 1]
    if not packed:
        return (
            "kp_line=8 needs an operand the tile k-packs (lds_kpack chunks per thread)"
        )
    cgl = 64 // spec.kp_line
    for rows, cols, threads, vec, kp in packed:
        ncg = cols // kp
        if (
            ncg % cgl
            or (rows // vec) % spec.kp_line
            or threads % 64
            or (threads // 64) % (ncg // cgl)
        ):
            return (
                "kp_line=8 needs whole 64-lane groups and a line of row chunks "
                "dividing the rows of every k-packed operand"
            )
    return ""


def _sync_staged_chunks(spec: "WgradConvSpec") -> Optional[Tuple[int, int]]:
    """The (A, B) global loads per thread of the synchronous tile loaders.

    The same widths the builder picks for ``a_sync_loader`` / ``b_sync_loader``
    when async_dma is off: the free-axis width along the row on an M-outer
    tile (scalar when no width above 1 fits), along the column on a K-outer
    one. ``None`` when the tile admits no width at all; the builder reports
    that itself.
    """
    p = spec.merged_problem
    # The loaders split one group's tile over its threads (xwin_groups > 1
    # gives every group its own loaders).
    threads = spec.group_block_size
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
    """Row pad (elements) of the K-outer LDS tile.

    8 spreads the transpose read's row groups across banks (see the builder).
    The gfx9 direct load (``buffer_load_lds``) deposits lane-contiguous packed
    bytes and cannot skip a pad, so its async path uses 0. The gfx1250 async
    copy writes a per-lane LDS address and keeps the bank-friendly pad.
    """
    return 0 if spec.async_dma and spec.wave_size == 64 else 8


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
    if spec.prefetch_addr or spec.prefetch_regs:
        return False, (
            "streamk runs its own K loop per work item; prefetch_addr/regs rewrites "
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
    from kernels.conv3d_wan.conv_args import StreamKLaunch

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
    from kernels.conv3d_wan.conv_args import ConvArgs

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
    from kernels.conv3d_wan.conv_abi import conv_args_signature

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
        _KOUTER_PAD = _kouter_pad(spec)
        _a_shape = (spec.tile_k, spec.tile_m + _KOUTER_PAD)
        _b_shape = (spec.tile_k, spec.tile_n + _KOUTER_PAD)
    else:
        _a_shape = _lds_layout.storage_shape(spec.tile_m)
        _b_shape = _lds_layout.storage_shape(spec.tile_n)
        if spec.lds_bswz:
            _b_shape = (spec.tile_n, spec.tile_k)  # pad-free swizzled B
        _pad_a, _pad_b = _kp_pad_vecs(spec)
        _a_shape = (_a_shape[0] + _pad_a, _a_shape[1])  # spare rows of kp_pad
        _b_shape = (_b_shape[0] + _pad_b, _b_shape[1])
    _ab_bytes = (
        _a_shape[0] * _a_shape[1] + _b_shape[0] * _b_shape[1]
    ) * _ab_dtype_bytes
    if spec.xwin and (spec.xwin_groups > 1 or spec.xwin_mrow > 1):
        # The builder's xwin tiles (the window, not a tile_n-row B tile), one
        # pair per group; xwin_gn 2 shares the dY (A) tile over three slots
        # (two slots and a trash slot) instead of one per group.
        _b_shape = (
            spec.tile_n // spec.xwin + 8,
            xwin_window_stride(spec.tile_k, spec.xwin, spec.xwin_mrow),
        )
        _a_slots = 3 if spec.xwin_gn == 2 else spec.xwin_groups
        _ab_bytes = (
            _a_slots * _a_shape[0] * _a_shape[1]
            + spec.xwin_groups * _b_shape[0] * _b_shape[1]
        ) * _ab_dtype_bytes
    # Only async_dma and unroll_k reach a K-loop that actually alternates between
    # the two LDS buffers: async_dma takes the SoftwarePipeline branch and
    # unroll_k hand-rolls a ping-pong. "compv4" on its own shares the plain
    # single-buffer scf.for_iter body with "mem"/"compv3" -- it differs only in
    # scheduling hints -- so charging it for a second A/B tile rejected specs for
    # LDS the kernel never allocates. (compv3 with register_prefetch stages the
    # next tile in registers, not in a second LDS tile.)
    _double = spec.async_dma or spec.unroll_k or spec.prefetch_regs == 2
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
    # The Stage 1 epilogue tiles of ws_lc / ws_gred alias the A/B pool too
    # (allocated after the K loop), so they only have to fit on their own.
    _epi_lds = _wgrad_epilogue_lds_bytes(spec)
    if not target.fits_lds(_epi_lds):
        return False, (
            f"LDS budget {_epi_lds} bytes (the ws_lc / ws_gred epilogue tile) "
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
            (spec.prefetch_regs, "prefetch_regs"),
        ):
            if flag:
                return False, f"WMMA wgrad does not support {label} on {arch}"
        # async_dma is the gfx1250 global_load_async_to_lds K loop.
        if spec.async_dma:
            _async_ok, _async_why = _wmma_async_available(spec, arch)
            if not _async_ok:
                return False, _async_why

    return True, "ok"


def _wgrad_epilogue_lds_bytes(spec: WgradConvSpec) -> int:
    """LDS bytes of the ws_lc / ws_gred epilogue tile (0 when neither is on).

    The shapes :func:`_emit_ws_lc_atomics` / :func:`_emit_ws_gred_atomics`
    allocate (f32): ws_lc one (16, W + 4) tile per wave of the workgroup, W
    the wave's channel run; ws_gred two pairs of 64-lane accumulator rows per
    wave of both groups (xwin's atoms hold 4 accumulators per lane).
    """
    n = 0
    if spec.ws_lc and spec.xwin:
        w = 16 * (spec.mfmas_per_warp_n // spec.xwin)
        n = max(n, (spec.block_size // spec.wave_size) * 16 * (w + 4) * 4)
    if spec.ws_gred and spec.xwin:
        n = max(n, 2 * (spec.warp_m * spec.warp_n) * 2 * 64 * 4 * 4)
    return n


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
        from kernels.conv3d_wan.conv_split_k import resolve_conv_split_k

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
            **({"split_flags": True} if (spec.ws_fuse or spec.ws_tree) else {}),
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
    if spec.lds_k_outer:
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
    _xg = spec.xwin_groups if spec.xwin else 1
    _xg_idx = None
    if _xg > 1:
        # xwin_groups: G independent groups of warp_m * warp_n waves. Every
        # thread/wave id below is group-local; the group index is uniform per
        # wave (an SGPR).
        b.kernel.attrs["max_workgroup_size"] = spec.block_size
        _gw = spec.warp_m * spec.warp_n
        _wave_full = b.div(grid.tid, b.const_i32(spec.wave_size))
        _xg_idx = b.to_sgpr_u32(b.div(_wave_full, b.const_i32(_gw)))
        _wl = b.mod(_wave_full, b.const_i32(_gw))
        grid = dc_replace(
            grid,
            tid=b.mod(grid.tid, b.const_i32(spec.group_block_size)),
            warp_id=_wl,
            warp_m_idx=b.div(_wl, b.const_i32(spec.warp_n)),
            warp_n_idx=b.mod(_wl, b.const_i32(spec.warp_n)),
        )
    _lc_wave_v = None
    if spec.ws_lc:
        # ws_lc: the wave's index in the whole workgroup (its LDS tile)
        _lc_wave_v = (
            b.to_sgpr_u32(_wave_full) if _xg > 1 else b.to_sgpr_u32(grid.warp_id)
        )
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
    _xcd_tile = None
    if spec.xcd_remap > 1 and not _is_streamk:
        # flat = (z*gy + y)*gx + x is dealt to XCD flat % X; give XCD i the
        # contiguous run [i*q + min(i, r), +count) of the flat order instead.
        _gx = p_num_pid_n
        _gy = p_num_pid_m
        _gz = b.mul(p_groups, _ks_count_param)
        if _xg > 1:
            _gz = b.div(_gz, b.const_i32(_xg))  # G | ks_count (host-checked)
        if spec.xwin_flat:
            # xwin_flat: a 1-D grid of tiles * ks_count / G workgroups
            _flat = b.block_id_x()
            _total = b.div(
                b.mul(b.mul(_gx, _gy), b.mul(p_groups, _ks_count_param)),
                b.const_i32(_xg),
            )
        else:
            _flat = b.add(
                b.mul(b.add(b.mul(b.block_id_z(), _gy), b.block_id_y()), _gx),
                b.block_id_x(),
            )
            _total = b.mul(b.mul(_gx, _gy), _gz)
        _new = emit_wgrad_xcd_order(b, _flat, _total, spec.xcd_remap)
        _nx = b.mod(_new, _gx)
        _t = b.div(_new, _gx)
        _ny = b.to_sgpr_u32(b.mod(_t, _gy))
        _nz = b.to_sgpr_u32(b.div(_t, _gy))
        _xcd_tile = (b.to_sgpr_u32(_nx), _ny)
    _z_virtual = None
    _gn_vx = None
    if not _is_streamk and _xg > 1 and spec.xwin_gn:
        # Flat workgroup id over the launch grid (x fastest), times G plus the
        # group: the group's flat tile id over the virtual (gx, gy, z) grid.
        if _xcd_tile is None:
            _wx, _wy, _wz = b.block_id_x(), b.block_id_y(), b.block_id_z()
        else:
            _wx, _wy, _wz = _xcd_tile[0], _xcd_tile[1], _nz
        _gxv, _gyv = p_num_pid_n, p_num_pid_m
        _wf = b.add(b.mul(b.add(b.mul(_wz, _gyv), _wy), _gxv), _wx)
        _vf = b.add(b.mul(_wf, b.const_i32(_xg)), _xg_idx)
        _vx = b.mod(_vf, _gxv)
        _gn_vx = _vx
        _vt = b.div(_vf, _gxv)
        _vy = b.mod(_vt, _gyv)
        _vz = b.div(_vt, _gyv)
        _xcd_tile = (b.to_sgpr_u32(_vx), b.to_sgpr_u32(_vy))
        _nz = b.to_sgpr_u32(_vz)
    if not _is_streamk:
        z_id = b.block_id_z() if _xcd_tile is None else _nz
        if _xg > 1 and spec.xwin_gn:
            _z_virtual = z_id
        elif _xg > 1:
            # Group g of workgroup z runs slice z * G + g.
            z_id = b.to_sgpr_u32(b.add(b.mul(z_id, b.const_i32(_xg)), _xg_idx))
            _z_virtual = z_id
        if grouped:
            group_v = b.to_sgpr_u32(b.div(z_id, _ks_count_param))
            slice_id = b.mod(z_id, _ks_count_param)
            if spec.group_merge > 1:
                slice_v = slice_id
        else:
            slice_id = b.mod(z_id, _ks_count_param)
        if spec.m_band:
            from kernels.conv3d_wan.conv_m_band import emit_m_band_order

            slice_id = emit_m_band_order(
                b,
                slice_id,
                num_m_tiles=_ks_count_param,
                plane=b.mul(p_Ho, p_Wo),
                tile_m=c_ks,
                m_band=spec.m_band,
            )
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
    elif _xcd_tile is not None:
        block_m_off_v = b.mul(_xcd_tile[1], b.const_i32(block_m))
        block_n_off_v = b.mul(_xcd_tile[0], b.const_i32(block_n))
        grid = dc_replace(grid, block_m_off=block_m_off_v, block_n_off=block_n_off_v)
    else:
        block_m_off_v = grid.block_m_off
        block_n_off_v = grid.block_n_off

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
        _KOUTER_PAD = _kouter_pad(spec)
        a_kouter_stride = block_m + _KOUTER_PAD
        b_kouter_stride = block_n + _KOUTER_PAD
        _a_shape = (block_k, a_kouter_stride)
        _b_shape = (block_k, b_kouter_stride)
    else:
        a_kouter_stride = b_kouter_stride = 0
        _a_shape = lds_layout.storage_shape(block_m)
        _b_shape = lds_layout.storage_shape(block_n)
        if spec.lds_bswz:
            _b_shape = (block_n, block_k)  # pad-free swizzled B
        if spec.lds_kp_pad:
            _a_shape = (_a_shape[0] + _kp_pad_vecs(spec)[0], _a_shape[1])
            _b_shape = (_b_shape[0] + _kp_pad_vecs(spec)[1], _b_shape[1])
        if spec.xwin:
            # The X window W[c][j] of one channel block, plus 8 trash rows
            # the idle load units of a partial pass write to.
            _b_shape = (
                block_n // spec.xwin + 8,
                xwin_window_stride(block_k, spec.xwin, spec.xwin_mrow),
            )

    if spec.xwin and spec.xwin_rows > 1:
        _a_shape = (_a_shape[0] + 8, _a_shape[1])  # trash rows of idle units
    _a_buf_rows, _b_buf_rows = _a_shape[0], _b_shape[0]
    if spec.prefetch_regs == 2:
        # Two M-outer tiles stacked along the rows; the K loop picks one with
        # a carried row offset.
        _a_shape = (2 * _a_shape[0], _a_shape[1])
        _b_shape = (2 * _b_shape[0], _b_shape[1])
    if _xg > 1:
        # One A/B tile pair per group, stacked along the rows. xwin_gn 2: the
        # dY (A) tile is shared by the groups of one K slice -- two slots (the
        # G consecutive tiles span at most two slices when N tiles >= G) and
        # a trash slot the non-leader groups store into.
        _a_shape = ((3 if spec.xwin_gn == 2 else _xg) * _a_shape[0], _a_shape[1])
        _b_shape = (_xg * _b_shape[0], _b_shape[1])
    A_smem = b.smem_alloc(ir_dtype_a, _a_shape, name_hint="A_smem")
    B_smem = b.smem_alloc(ir_dtype_b, _b_shape, name_hint="B_smem")
    # ws_fuse: the slice's arrival order, broadcast to the workgroup.
    wsf_smem = (
        b.smem_alloc(I32, (4,), name_hint="wsf_role")
        if (spec.ws_fuse or spec.ws_tree)
        else None
    )
    # See the LDS budget note in is_valid_*_spec: "compv4" alone does not reach a
    # buffer-alternating K-loop, so allocating a second tile for it produced a
    # dead allocation that the LDS pool then stripped anyway.
    double_buffer = spec.async_dma or spec.unroll_k
    if double_buffer:
        A_smem2 = b.smem_alloc(ir_dtype_a, _a_shape, name_hint="A_smem2")
        B_smem2 = b.smem_alloc(ir_dtype_b, _b_shape, name_hint="B_smem2")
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

    threads = spec.group_block_size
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
    # xwin with several filter rows loads both operands itself (its waves come
    # in multiples of the row count, which the even-split loader may not take).
    _xw_own_loads = bool(spec.xwin) and spec.xwin_rows > 1
    if not spec.async_dma and not _xw_own_loads:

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
        if spec.lds_kp_pad:
            va = _kp_pad_vecs(spec)[0] or va
            vb = _kp_pad_vecs(spec)[1] or vb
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
        if grouped:
            # X (NHWC, full C): the grouped make_a_descriptor selects the group's
            # channel slab via the ``group`` embed (c = group*cpg + c_in_group).
            return X_desc.offset(b_, m=m_val, k=k_val, group=group_v)
        return X_desc.offset(b_, m=m_val, k=k_val)

    if spec.sep_addr and not p.is_pointwise:
        from rocke.helpers.magic_division import do_magic_division_dynamic

        def _divmod(b_, v, name, dim):
            q = do_magic_division_dynamic(
                b_,
                v,
                params[f"p_magic_{name}_mult"],
                params[f"p_magic_{name}_shift"],
            )
            return q, b_.sub(v, b_.mul(q, dim))

        def _k_decode(b_, k):
            """k_wg -> (n, do, ho, wo); do is None for 2-D."""
            q, wo = _divmod(b_, k, "k_Wo", p_Wo)
            q, ho = _divmod(b_, q, "k_Ho", p_Ho)
            if p.is_3d:
                q, do_ = _divmod(b_, q, "k_Do", params["p_Do"])
            else:
                do_ = None
            return q, do_, ho, wo

        _c_wgK_sep = p_wg_K
        _c_wgN_sep = p_wg_N

        def dy_descriptor(b_: IRBuilder, row: Value, col: Value):  # noqa: F811
            k_out = b_.add(block_m_off_v, row)
            if grouped:
                k_out = b_.add(k_out, b_.mul(group_v, c_kpg))
            k = b_.add(k_off_capture[0], col)
            n_, do_, ho, wo = _k_decode(b_, k)
            kpart = b_.add(
                b_.mul(n_, params["p_dY_stride_n"]),
                b_.add(
                    b_.mul(ho, params["p_dY_stride_ho"]),
                    b_.mul(wo, params["p_dY_stride_wo"]),
                ),
            )
            if do_ is not None:
                kpart = b_.add(kpart, b_.mul(do_, params["p_dY_stride_do"]))
            return b_.add(kpart, k_out), b_.cmp_lt(k, _c_wgK_sep)

        def x_descriptor(b_: IRBuilder, row: Value, col: Value):  # noqa: F811
            nwg = b_.add(block_n_off_v, row)
            # Row part: n_wg -> ([z,] y, x, c), loop-invariant.
            q, c_ = _divmod(b_, nwg, "n_cpg", p_cpg)
            if p.is_3d:
                q, x_ = _divmod(b_, q, "n_X", p_X)
                z_, y_ = _divmod(b_, q, "n_Y", p_Y)
            else:
                y_, x_ = _divmod(b_, q, "n_X", p_X)
                z_ = None
            yr = b_.mul(y_, params["p_dH"])
            xr = b_.mul(x_, params["p_dW"])
            if grouped:
                c_ = b_.add(c_, b_.mul(group_v, p_cpg))
            rpart = b_.add(
                b_.add(
                    b_.mul(yr, params["p_X_stride_hi"]),
                    b_.mul(xr, params["p_X_stride_wi"]),
                ),
                c_,
            )
            if z_ is not None:
                zr = b_.mul(z_, params["p_dD"])
                rpart = b_.add(rpart, b_.mul(zr, params["p_X_stride_di"]))
            # k part: k_wg -> (n, [do,] ho, wo), shared by a column's chunks.
            k = b_.add(k_off_capture[0], col)
            n_, do_, ho, wo = _k_decode(b_, k)
            hi0 = b_.sub(b_.mul(ho, params["p_sH"]), params["p_pH"])
            wi0 = b_.sub(b_.mul(wo, params["p_sW"]), params["p_pW"])
            kpart = b_.add(
                b_.mul(n_, params["p_X_stride_n"]),
                b_.add(
                    b_.mul(hi0, params["p_X_stride_hi"]),
                    b_.mul(wi0, params["p_X_stride_wi"]),
                ),
            )
            hi = b_.add(hi0, yr)
            wi = b_.add(wi0, xr)
            valid = b_.land(
                b_.land(b_.cmp_ult(hi, p_Hi), b_.cmp_ult(wi, p_Wi)),
                b_.land(b_.cmp_lt(k, _c_wgK_sep), b_.cmp_lt(nwg, _c_wgN_sep)),
            )
            if do_ is not None:
                di0 = b_.sub(b_.mul(do_, params["p_sD"]), params["p_pD"])
                kpart = b_.add(kpart, b_.mul(di0, params["p_X_stride_di"]))
                valid = b_.land(valid, b_.cmp_ult(b_.add(di0, zr), params["p_Di"]))
            return b_.add(kpart, rpart), valid

    def _make_inc_addr():
        """The sep_addr=2 machinery, or None where it does not apply.

        Each thread of a packed (lds_kpack = kp) row-mode loader reads the
        columns ``kp*(tid % (block_k/kp)) + j``, j < kp, in every chunk group
        (when block_k/kp divides the block), on both operands. So it has kp
        distinct reduction indices per K tile. For each, carry
        ``(k, wo, ho, [do,] wi0, hi0, [di0,] offX, offY)`` -- the decoded
        output position, the input base coordinates (o*s - p) and the k parts
        of the X and dY offsets -- and advance it by block_k per K tile with a
        mixed-radix carry against the uniform decomposition of block_k.
        """
        if spec.sep_addr != 2 or p.is_pointwise or spec.lds_k_outer:
            return None
        kp = spec.lds_kpack
        if not (
            kp > 1
            and a_sync_loader.row_kpack == kp
            and b_sync_loader.row_kpack == kp
            and threads % (block_k // kp) == 0
        ):
            return None
        is3 = p.is_3d
        P = params
        c_one = b.const_i32(1)
        cz = b.const_i32(0)
        col0 = b_sync_loader.kp_col0(b, tid)
        # Uniform mixed-radix decomposition of the K step (prologue only).
        _bk = c_block_k
        sw = b.mod(_bk, p_Wo)
        t = b.div(_bk, p_Wo)
        sh = b.mod(t, p_Ho)
        t = b.div(t, p_Ho)
        if is3:
            sd = b.mod(t, P["p_Do"])
            sn = b.div(t, P["p_Do"])
        else:
            sd = None
            sn = t
        XsW = b.mul(P["p_sW"], P["p_X_stride_wi"])
        XsH = b.mul(P["p_sH"], P["p_X_stride_hi"])
        Xn = P["p_X_stride_n"]
        Yw, Yh, Yn = P["p_dY_stride_wo"], P["p_dY_stride_ho"], P["p_dY_stride_n"]
        WsW = b.mul(p_Wo, P["p_sW"])
        HsH = b.mul(p_Ho, P["p_sH"])
        A0x = b.add(b.add(b.mul(sw, XsW), b.mul(sh, XsH)), b.mul(sn, Xn))
        A0y = b.add(b.add(b.mul(sw, Yw), b.mul(sh, Yh)), b.mul(sn, Yn))
        A1x = b.sub(XsH, b.mul(p_Wo, XsW))
        A1y = b.sub(Yh, b.mul(p_Wo, Yw))
        swW = b.mul(sw, P["p_sW"])
        shH = b.mul(sh, P["p_sH"])
        if is3:
            XsD = b.mul(P["p_sD"], P["p_X_stride_di"])
            Yd = P["p_dY_stride_do"]
            A0x = b.add(A0x, b.mul(sd, XsD))
            A0y = b.add(A0y, b.mul(sd, Yd))
            A2x = b.sub(XsD, b.mul(p_Ho, XsH))
            A2y = b.sub(Yd, b.mul(p_Ho, Yh))
            A3x = b.sub(Xn, b.mul(P["p_Do"], XsD))
            A3y = b.sub(Yn, b.mul(P["p_Do"], Yd))
            DsD = b.mul(P["p_Do"], P["p_sD"])
            sdD = b.mul(sd, P["p_sD"])
        else:
            A2x = b.sub(Xn, b.mul(p_Ho, XsH))
            A2y = b.sub(Yn, b.mul(p_Ho, Yh))
        n_f = 9 if is3 else 7

        def _init(k_base):
            st = []
            for j in range(kp):
                k = (
                    b.add(b.add(k_base, col0), b.const_i32(j))
                    if j
                    else b.add(k_base, col0)
                )
                n_, do_, ho, wo = _k_decode(b, k)
                wi0 = b.sub(b.mul(wo, P["p_sW"]), P["p_pW"])
                hi0 = b.sub(b.mul(ho, P["p_sH"]), P["p_pH"])
                offx = b.add(
                    b.mul(n_, Xn),
                    b.add(
                        b.mul(hi0, P["p_X_stride_hi"]), b.mul(wi0, P["p_X_stride_wi"])
                    ),
                )
                offy = b.add(b.mul(n_, Yn), b.add(b.mul(ho, Yh), b.mul(wo, Yw)))
                if is3:
                    di0 = b.sub(b.mul(do_, P["p_sD"]), P["p_pD"])
                    offx = b.add(offx, b.mul(di0, P["p_X_stride_di"]))
                    offy = b.add(offy, b.mul(do_, Yd))
                    st += [k, wo, ho, do_, wi0, hi0, di0, offx, offy]
                else:
                    st += [k, wo, ho, wi0, hi0, offx, offy]
            return st

        def _sel(c, v):
            return b.select(c, v, cz)

        def _step(st):
            out = []
            for j in range(kp):
                f = st[j * n_f : (j + 1) * n_f]
                if is3:
                    k, wo, ho, do_, wi0, hi0, di0, offx, offy = f
                else:
                    k, wo, ho, wi0, hi0, offx, offy = f
                k = b.add(k, c_block_k)
                wo = b.add(wo, sw)
                c1 = b.cmp_ge(wo, p_Wo)
                wo = b.sub(wo, _sel(c1, p_Wo))
                wi0 = b.sub(b.add(wi0, swW), _sel(c1, WsW))
                ho = b.add(b.add(ho, sh), b.select(c1, c_one, cz))
                c2 = b.cmp_ge(ho, p_Ho)
                ho = b.sub(ho, _sel(c2, p_Ho))
                hi0 = b.sub(b.add(b.add(hi0, shH), _sel(c1, P["p_sH"])), _sel(c2, HsH))
                offx = b.add(b.add(offx, A0x), b.add(_sel(c1, A1x), _sel(c2, A2x)))
                offy = b.add(b.add(offy, A0y), b.add(_sel(c1, A1y), _sel(c2, A2y)))
                if is3:
                    do_ = b.add(b.add(do_, sd), b.select(c2, c_one, cz))
                    c3 = b.cmp_ge(do_, P["p_Do"])
                    do_ = b.sub(do_, _sel(c3, P["p_Do"]))
                    di0 = b.sub(
                        b.add(b.add(di0, sdD), _sel(c2, P["p_sD"])), _sel(c3, DsD)
                    )
                    offx = b.add(offx, _sel(c3, A3x))
                    offy = b.add(offy, _sel(c3, A3y))
                    out += [k, wo, ho, do_, wi0, hi0, di0, offx, offy]
                else:
                    out += [k, wo, ho, wi0, hi0, offx, offy]
            return out

        state = {"st": None, "e": 0}

        def _cur():
            j = state["e"] % kp
            state["e"] += 1
            return state["st"][j * n_f : (j + 1) * n_f]

        def a_fn(b_, row, col):
            f = _cur()
            k_out = b_.add(block_m_off_v, row)
            if grouped:
                k_out = b_.add(k_out, b_.mul(group_v, c_kpg))
            in_k = b_.cmp_lt(f[0], p_wg_K)
            if a_sync_loader.kp_pad:
                in_k = b_.land(in_k, b_.cmp_lt(row, b_.const_i32(block_m)))
            return b_.add(f[-1], k_out), in_k

        def b_fn(b_, row, col):
            f = _cur()
            nwg = b_.add(block_n_off_v, row)
            q, c_ = _divmod(b_, nwg, "n_cpg", p_cpg)
            if is3:
                q, x_ = _divmod(b_, q, "n_X", p_X)
                z_, y_ = _divmod(b_, q, "n_Y", p_Y)
            else:
                y_, x_ = _divmod(b_, q, "n_X", p_X)
            yr = b_.mul(y_, P["p_dH"])
            xr = b_.mul(x_, P["p_dW"])
            if grouped:
                c_ = b_.add(c_, b_.mul(group_v, p_cpg))
            rpart = b_.add(
                b_.add(b_.mul(yr, P["p_X_stride_hi"]), b_.mul(xr, P["p_X_stride_wi"])),
                c_,
            )
            wi0, hi0 = (f[4], f[5]) if is3 else (f[3], f[4])
            valid = b_.land(
                b_.land(
                    b_.cmp_ult(b_.add(hi0, yr), p_Hi), b_.cmp_ult(b_.add(wi0, xr), p_Wi)
                ),
                b_.land(b_.cmp_lt(f[0], p_wg_K), b_.cmp_lt(nwg, p_wg_N)),
            )
            if is3:
                zr = b_.mul(z_, P["p_dD"])
                rpart = b_.add(rpart, b_.mul(zr, P["p_X_stride_di"]))
                valid = b_.land(valid, b_.cmp_ult(b_.add(f[6], zr), P["p_Di"]))
            if b_sync_loader.kp_pad:
                valid = b_.land(valid, b_.cmp_lt(row, b_.const_i32(block_n)))
            return b_.add(f[-2], rpart), valid

        def _set(st):
            state["st"] = list(st)

        def _reset():
            state["e"] = 0

        return {
            "init": _init,
            "step": _step,
            "set": _set,
            "get": lambda: state["st"],
            "reset": _reset,
            "a_fn": a_fn,
            "b_fn": b_fn,
        }

    if _xw_own_loads:
        a_loader = b_loader = a_sync_loader = b_sync_loader = None
    elif spec.async_dma and not _wmma_async:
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

        _kp_extra_a: dict = {}
        _kp_extra_b: dict = {}
        if spec.lds_kpack > 1:
            for _ax, _vec, _rows, _cols, _extra in (
                (a_axis, a_vec, a_tile_rows, a_tile_cols, _kp_extra_a),
                (b_axis, b_vec, b_tile_rows, b_tile_cols, _kp_extra_b),
            ):
                if _ax == "row" and CoalescedTileLoader.kpack_ok(
                    tile_rows=_rows,
                    tile_cols=_cols,
                    block_size=threads,
                    load_vec=_vec,
                    kpack=spec.lds_kpack,
                ):
                    _extra["row_kpack"] = spec.lds_kpack
                    if spec.kp_line:
                        _extra["kp_line"] = spec.kp_line
            if spec.lds_kp_pad:
                for _pv, _extra in zip(_kp_pad_vecs(spec), (_kp_extra_a, _kp_extra_b)):
                    if _pv:
                        _extra.update(row_kpack=spec.lds_kpack, kp_pad=True)
        a_sync_loader = CoalescedTileLoader(
            tile_rows=a_tile_rows,
            tile_cols=a_tile_cols,
            block_size=threads,
            load_vec=a_vec,
            elem_dtype=ir_dtype_a,
            vector_axis=a_axis,
            **_kp_extra_a,
        )
        if spec.lds_bswz:
            if b_axis != "row" or _kp_extra_b.get("row_kpack", 1) not in (2, 4):
                raise ValueError(
                    "lds_bswz needs the k-packed row-mode B store "
                    f"(axis {b_axis!r}, row_kpack {_kp_extra_b.get('row_kpack', 1)})"
                )
            _kp_extra_b["lds_xor8"] = True
        b_sync_loader = CoalescedTileLoader(
            tile_rows=b_tile_rows,
            tile_cols=b_tile_cols,
            block_size=threads,
            load_vec=b_vec,
            elem_dtype=ir_dtype_b,
            vector_axis=b_axis,
            **_kp_extra_b,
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
    if spec.lds_k_outer:
        _tr_reader = ConvKOuterFragmentReader(wave_size=spec.wave_size, arch=arch).bind(
            b, lane
        )

    def _tr_frag(smem: Value, mn_base: Value, k_base: Value, mn_atom: int, n: int):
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
            dtype=_smem_dtype if _smem_dtype is not None else F16,
        )

    def emit_mfma_phase(
        A_src: Value,
        B_src: Value,
        iter_vars: Sequence[Value],
        a_row_off: Optional[Value] = None,
        b_row_off: Optional[Value] = None,
    ) -> List[Value]:
        if op.family == "wmma":
            return emit_wmma_phase(A_src, B_src, iter_vars)

        decoded = decode_mfma_lanes(b, atom, lane)
        m_in_atom = decoded.m_in_atom
        n_in_atom = decoded.n_in_atom
        k_blk = decoded.k_blk

        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        if a_row_off is not None:
            warp_m_off = b.add(warp_m_off, a_row_off)
        if b_row_off is not None:
            warp_n_off = b.add(warp_n_off, b_row_off)
        new_accs: List[Value] = list(iter_vars)
        _bswz_key = None
        if spec.lds_bswz:
            _bswz_key = xor8_key(b, b.add(warp_n_off, n_in_atom), tile_cols=block_k)

        for kk in range(k_atoms):
            col_base = b.add(
                b.mul(k_blk, b.const_i32(a_per_lane)),
                b.const_i32(kk * spec.warp_tile_k),
            )
            a_rows = []
            for mi in range(mfmas_m):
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
                # The swizzle key is periodic in 16 rows and ni steps whole
                # 16/32-row atoms: one per-lane key serves every ni.
                b_col = b.xor(col_base, _bswz_key) if spec.lds_bswz else col_base
                b_cols.append(
                    _load_mma_operand(
                        b,
                        B_src,
                        b_row,
                        b_col,
                        b_per_lane,
                        smem_dtype=_smem_dtype,
                        data=spec.data,
                    )
                )

            flat = 0
            for mi in range(mfmas_m):
                for ni in range(mfmas_n):
                    acc = _emit_mfma(b, atom, a_rows[mi], b_cols[ni], new_accs[flat])
                    new_accs[flat] = acc
                    flat += 1

            schedule.emit_after_mfma_step(
                b,
                ds_read_count=(mfmas_m + mfmas_n) * _ds_reads_per_frag,
                mfma_count=mfmas_m * mfmas_n * _mfma_issues_per_atom,
            )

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
    _xw_n_base = None

    def _emit_xwin_kloop():
        """The ``xwin`` register-prefetch K loop (see WgradConvSpec.xwin).

        Same shape as the prefetch_regs=1 loop below -- store the carried tile,
        LDS barrier, issue the next tile's reads, MFMAs, LDS barrier; the last
        tile peeled -- with the B tile replaced by the X window of one filter
        row and the addressing decoded once per K tile from the (uniform) tile
        start: a K tile lies inside one output row (Wo % tile_k == 0), so its
        voxels are consecutive along W and every address is a base plus a
        per-lane constant. Returns ``(final_accs, n_base_fn)``.
        """
        from rocke.core.ir import VectorType
        from rocke.helpers.magic_division import do_magic_division_dynamic

        P = params
        X_ = spec.xwin
        R_ = spec.xwin_rows
        Cb = block_n // (X_ * R_)
        ncq = Cb // 8
        n_mr = spec.xwin_mrow
        if n_mr > 1:
            wo_t = block_k // n_mr
            pairs_r = (wo_t + X_) // 2  # ceil((Wo + X - 1) / 2) per output row
            pitch = xwin_window_pitch(block_k, X_, n_mr)
            n_pairs = n_mr * pairs_r
        else:
            n_pairs = (block_k + X_) // 2  # ceil((tile_k + X - 1) / 2)
        _bq = spec.xwin_bq
        # voxels per B load unit (xwin_bq: quads)
        _bE = 4 if _bq else 2
        if _bq:
            n_pairs = -(-(block_k + X_ - 1) // 4)  # quads per window
        n_row_units = n_pairs * ncq
        n_units = R_ * n_row_units
        threads = spec.group_block_size
        is3 = p.is_3d
        wtm, wtn, wtk = spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k
        wpr = spec.warp_n // R_  # waves per filter row
        cpw = Cb // wpr
        n_sub = cpw // wtn
        c_cb = b.const_i32(Cb)
        c_oob = b.const_i32((1 << 31) - 1)
        c2 = b.const_i32(2)
        Xw, Xh, Xn = P["p_X_stride_wi"], P["p_X_stride_hi"], P["p_X_stride_n"]
        Yw, Yh, Yn = P["p_dY_stride_wo"], P["p_dY_stride_ho"], P["p_dY_stride_n"]

        def _dm(v, name, dim):
            q = do_magic_division_dynamic(
                b, v, P[f"p_magic_{name}_mult"], P[f"p_magic_{name}_shift"]
            )
            return q, b.sub(v, b.mul(q, dim))

        # CTA tile -> (first filter row r0 = rgroup * R, channel block cb);
        # row rr of the tile is filter row r0 + rr = (z, y).
        tn = b.div(block_n_off_v, b.const_i32(block_n))
        ncb = b.div(p_cpg, c_cb)
        rg_ = b.div(tn, ncb)
        cb_ = b.sub(tn, b.mul(rg_, ncb))
        r0_ = b.mul(rg_, b.const_i32(R_)) if R_ > 1 else rg_

        def _row_dzy(r):
            if is3:
                z = b.div(r, p_Y)
                y = b.sub(r, b.mul(z, p_Y))
                return b.mul(z, P["p_dD"]), b.mul(y, P["p_dH"])
            return None, b.mul(r, P["p_dH"])

        _rows = [
            _row_dzy(b.add(r0_, b.const_i32(rr)) if rr else r0_) for rr in range(R_)
        ]
        c_blk = b.mul(cb_, c_cb)
        c_base = b.add(c_blk, b.mul(group_v, p_cpg)) if grouped else c_blk
        # The filter row enters per load unit (its row of the tile): the
        # uniform tile base below holds the channel base only.
        rpart = c_base
        k_out0 = block_m_off_v
        if grouped:
            k_out0 = b.add(k_out0, b.mul(group_v, c_kpg))

        st = {}

        _kb = spec.xwin_kband
        if _kb:
            _c_kbm = b.const_i32(_kb - 1)
            _c_kbs = b.const_i32(_kb.bit_length() - 1)

        _kord = spec.xwin_kord
        if _kord:
            _c_tks = b.const_i32(block_k.bit_length() - 1)

        def _kord_map(ho_v, wo_v):
            """xwin_kord: the plane's K tiles row-fastest -- tile j of the plane
            (j = ho_v * Wo/tile_k + wo_v/tile_k) is (column segment j / Ho,
            output row j % Ho), so consecutive tiles are consecutive rows and
            the y taps re-read a window one tile apart."""
            j = b.add(b.mul(ho_v, b.lshr(p_Wo, _c_tks)), b.lshr(wo_v, _c_tks))
            seg, h = _dm(j, "k_Ho", p_Ho)
            return h, b.shl(seg, _c_tks)

        def _tile(k):
            """Uniform per-tile bases: X window start, dY row start, validity."""
            q, wo = _dm(k, "k_Wo", p_Wo)
            if _kb:
                # (band, depth, row in band) order, N == 1 (host rule).
                h_in = b.land(q, _c_kbm)
                band, do_ = _dm(b.lshr(q, _c_kbs), "k_Do", P["p_Do"])
                ho = b.add(b.mul(band, b.const_i32(_kb)), h_in)
                n_ = c0
            else:
                q, ho = _dm(q, "k_Ho", p_Ho)
            if _kord:
                ho, wo = _kord_map(ho, wo)
            if _kb:
                pass
            elif is3:
                n_, do_ = _dm(q, "k_Do", P["p_Do"])
            else:
                n_, do_ = q, None
            hi = b.sub(b.mul(ho, P["p_sH"]), P["p_pH"])  # tap y = 0
            wib = b.sub(wo, P["p_pW"])
            xb = b.add(
                b.add(b.mul(n_, Xn), b.mul(hi, Xh)), b.add(b.mul(wib, Xw), rpart)
            )
            yb = b.add(b.mul(n_, Yn), b.add(b.mul(ho, Yh), b.mul(wo, Yw)))
            ok = b.cmp_lt(k, p_wg_K)
            di = None
            if is3:
                di = b.sub(b.mul(do_, P["p_sD"]), P["p_pD"])  # tap z = 0
                xb = b.add(xb, b.mul(di, P["p_X_stride_di"]))
                yb = b.add(yb, b.mul(do_, P["p_dY_stride_do"]))
            st.update(xb=xb, yb=yb, wib=wib, ok=ok, hi=hi, di=di)
            # xwin_diet 2 reads the tile coordinates (no IR of its own)
            st["co"] = dict(wo=wo, ho=ho, do=do_, h_in=h_in if _kb else None)

        def _tile_steps(k):
            """_tile(k) in small pieces (a generator, <= 3 scalar ops each)."""

            def _dm_steps(v, name, dim, out):
                t_ = b.umul_hi_i32(v, P[f"p_magic_{name}_mult"])
                t_ = b.add_nuw(t_, v)
                q_ = b.lshr(t_, P[f"p_magic_{name}_shift"])
                yield
                out.extend([q_, b.sub(v, b.mul(q_, dim))])
                yield

            o = []
            yield from _dm_steps(k, "k_Wo", p_Wo, o)
            q, wo = o
            if _kb:
                h_in = b.land(q, _c_kbm)
                qb = b.lshr(q, _c_kbs)
                yield
                o = []
                yield from _dm_steps(qb, "k_Do", P["p_Do"], o)
                band, do_ = o
                ho = b.add(b.mul(band, b.const_i32(_kb)), h_in)
                n_ = c0
                yield
            else:
                o = []
                yield from _dm_steps(q, "k_Ho", p_Ho, o)
                q, ho = o
            if _kord:
                j = b.add(b.mul(ho, b.lshr(p_Wo, _c_tks)), b.lshr(wo, _c_tks))
                yield
                o = []
                yield from _dm_steps(j, "k_Ho", p_Ho, o)
                seg, ho = o
                wo = b.shl(seg, _c_tks)
            if _kb:
                pass
            elif is3:
                o = []
                yield from _dm_steps(q, "k_Do", P["p_Do"], o)
                n_, do_ = o
            else:
                n_, do_ = q, None
            hi = b.sub(b.mul(ho, P["p_sH"]), P["p_pH"])
            wib = b.sub(wo, P["p_pW"])
            yield
            xb = b.add(b.mul(n_, Xn), b.mul(hi, Xh))
            yield
            xb = b.add(xb, b.add(b.mul(wib, Xw), rpart))
            yield
            yb = b.add(b.mul(n_, Yn), b.mul(ho, Yh))
            yield
            yb = b.add(yb, b.mul(wo, Yw))
            ok = b.cmp_lt(k, p_wg_K)
            yield
            di = None
            if is3:
                di = b.sub(b.mul(do_, P["p_sD"]), P["p_pD"])
                xb = b.add(xb, b.mul(di, P["p_X_stride_di"]))
                yb = b.add(yb, b.mul(do_, P["p_dY_stride_do"]))
            st.update(xb=xb, yb=yb, wib=wib, ok=ok, hi=hi, di=di)

        _rot_v = []
        if spec.xwin_rot and k_hi is not None:
            # xwin_rot: the slice's K tiles in rotated order, starting at
            # the first output-plane boundary inside the slice, so the
            # concurrent slices of an XCD walk the same output rows at the
            # same time and the z taps' X rows hit in L2.
            _q1, _wo = _dm(k_lo, "k_Wo", p_Wo)
            _q2, _ho = _dm(_q1, "k_Ho", p_Ho)
            _pl = b.mul(p_Ho, p_Wo)
            _m = b.add(b.mul(_ho, p_Wo), _wo)
            _tb = b.select(b.cmp_eq(_m, c0), c0, b.sub(_pl, _m))
            _rot_v.append(
                b.to_sgpr_u32(b.select(b.cmp_lt(b.add(k_lo, _tb), _k_upper), _tb, c0))
            )
            _rot_v.append(b.sub(_k_upper, k_lo))

        def _rk(k):
            if not _rot_v:
                return k
            kr = b.add(k, _rot_v[0])
            return b.select(b.cmp_lt(kr, _k_upper), kr, b.sub(kr, _rot_v[1]))

        def a_fn(b_, row, col):
            k_out = b_.add(k_out0, row)
            off = b_.add(b_.add(st["yb"], b_.mul(col, Yw)), k_out)
            return off, b_.land(st["ok"], b_.cmp_lt(k_out, p_wg_M))

        # Load units: (channel chunk q, voxel pair j0), channel chunk fastest
        # across lanes so 8 lanes read one 128-byte run of a voxel.
        units = []
        for i in range(-(-n_units // threads)):
            u = b.add(tid, b.const_i32(i * threads)) if i else tid
            if R_ > 1:
                rr = b.div(u, b.const_i32(n_row_units))
                ur = b.sub(u, b.mul(rr, b.const_i32(n_row_units)))
            else:
                rr, ur = None, u
            q = b.mod(ur, b.const_i32(ncq))
            if _bq == 2:
                # xwin_bq 2: channel chunk fastest (8 lanes read one 128-byte
                # voxel line), then the quad; trash rows for idle units
                jq_t = b.div(ur, b.const_i32(ncq))
            elif _bq:
                # runs of 8 quads: 4 consecutive channel chunks (64 contiguous
                # bytes of a voxel) fastest, then the quad, then the chunk
                # group -- 16 lanes = 4 chunks x 4 quads, whose b64 stores
                # cover all 32 banks once under the pp row permutation; the
                # quads past the last whole run of 8 channel-chunk fastest
                _nq8 = (n_pairs // 8) * 8
                _main = _nq8 * ncq
                jq_t = b.add(
                    b.const_i32(_nq8),
                    b.div(b.sub(ur, b.const_i32(_main)), b.const_i32(ncq)),
                )
                q_t = b.mod(b.sub(ur, b.const_i32(_main)), b.const_i32(ncq))
                if _main:
                    _blk = b.div(ur, b.const_i32(8 * ncq))
                    _r8 = b.mod(ur, b.const_i32(8 * ncq))
                    _t4 = b.div(_r8, b.const_i32(4))
                    jq_m = b.add(
                        b.mul(_blk, b.const_i32(8)), b.mod(_t4, b.const_i32(8))
                    )
                    q_m = b.add(
                        b.mod(_r8, b.const_i32(4)),
                        b.mul(b.div(_t4, b.const_i32(8)), b.const_i32(4)),
                    )
                    if _main < n_row_units:
                        _im = b.cmp_lt(ur, b.const_i32(_main))
                        jq_m = b.select(_im, jq_m, jq_t)
                        q_m = b.select(_im, q_m, q_t)
                    jq_t, q_t = jq_m, q_m
                q = q_t
            if _bq:
                mr = None
                j0 = b.mul(jq_t, b.const_i32(4))
                jw = j0
            elif n_mr > 1:
                # pair index -> (output row of the tile, pair in its window)
                pr = b.div(ur, b.const_i32(ncq))
                mr = b.div(pr, b.const_i32(pairs_r))
                jw = b.mul(b.sub(pr, b.mul(mr, b.const_i32(pairs_r))), c2)
                j0 = b.add(b.mul(mr, b.const_i32(pitch)), jw)  # LDS column
            else:
                mr = None
                j0 = b.mul(b.div(ur, b.const_i32(ncq)), c2)
                jw = j0
            inr = (
                b.cmp_lt(u, b.const_i32(n_units))
                if (i + 1) * threads > n_units
                else None
            )
            # The unit's filter row: (dz, dy) offsets and its X offset.
            dz, dy = _rows[0]
            for k_ in range(1, R_):
                sel = b.cmp_eq(rr, b.const_i32(k_))
                dy = b.select(sel, _rows[k_][1], dy)
                if is3:
                    dz = b.select(sel, _rows[k_][0], dz)
            if mr is not None:
                dy = b.add(dy, mr)  # the tile's output row mr reads input row +mr
            roff = b.add(b.mul(jw, Xw), b.mul(dy, Xh))
            if is3:
                roff = b.add(roff, b.mul(dz, P["p_X_stride_di"]))
            c8 = b.mul(q, b.const_i32(8))
            lrow = c8 if rr is None else b.add(b.mul(rr, c_cb), c8)
            units.append((lrow, j0, inr, b.add(roff, c8), dz, dy, jw))

        # Own A (dY) loads (xwin_rows > 1): units of (8 output channels,
        # voxel pair), channel chunk fastest; each writes 8 packed b32 pairs.
        a_units = []
        if _xw_own_loads:
            nqa = block_m // 8
            n_a_units = nqa * (block_k // 2)
            for i in range(-(-n_a_units // threads)):
                u = b.add(tid, b.const_i32(i * threads)) if i else tid
                m8 = b.mul(b.mod(u, b.const_i32(nqa)), b.const_i32(8))
                j0 = b.mul(b.div(u, b.const_i32(nqa)), c2)
                inr = (
                    b.cmp_lt(u, b.const_i32(n_a_units))
                    if (i + 1) * threads > n_a_units
                    else None
                )
                a_units.append((m8, j0, inr, b.add(b.mul(j0, Yw), m8)))

        def _a_load():
            if not _xw_own_loads:
                staged = a_sync_loader.load_global(
                    b, tid=tid, descriptor=a_fn, rsrc=dy_rsrc
                )
                # The prologue's (row, col) slots dominate every store.
                st.setdefault("a0", staged)
                return [v for _r, _c, v in staged]
            vals = []
            for m8, _j0, inr, aoff in a_units:
                k_out = b.add(k_out0, m8)
                v_ok = b.land(st["ok"], b.cmp_lt(k_out, p_wg_M))
                if inr is not None:
                    v_ok = b.land(v_ok, inr)
                off = b.add(b.add(st["yb"], aoff), k_out0)
                for e in range(2):
                    o = off if e == 0 else b.add(off, Yw)
                    safe = b.select(v_ok, b.mul(o, c2), c_oob)
                    vals.append(b.buffer_load_vN(dy_rsrc, safe, c0, ir_dtype_a, 8))
            return vals

        def _a_store(vals, aoff=None):
            def _sh(r):
                return r if aoff is None else b.add(r, aoff)

            if not _xw_own_loads:
                a_sync_loader.store_lds(
                    b,
                    smem_dst=A_smem,
                    staged=[(_sh(r), c, v) for (r, c, _), v in zip(st["a0"], vals)],
                )
                return
            for idx, (m8, j0, inr, _ao) in enumerate(a_units):
                v0, v1 = vals[2 * idx], vals[2 * idx + 1]
                row, col = m8, j0
                if inr is not None:
                    row = b.select(inr, row, b.const_i32(block_m))
                    col = b.select(inr, col, c0)
                row = _sh(row)
                for ci in range(8):
                    rr_ = b.add(row, b.const_i32(ci)) if ci else row
                    pair = b.vec_pack(
                        [b.vec_extract(v0, ci), b.vec_extract(v1, ci)], ir_dtype_a
                    )
                    b.smem_store_vN(A_smem, [rr_, col], pair, 2)

        def _b_load():
            vals = []
            for _lrow, j0, inr, roff, dz, dy, jw in units:
                base = b.add(st["xb"], roff)
                wi0 = b.add(st["wib"], jw)
                r_ok = b.land(st["ok"], b.cmp_ult(b.add(st["hi"], dy), p_Hi))
                if is3:
                    r_ok = b.land(r_ok, b.cmp_ult(b.add(st["di"], dz), P["p_Di"]))
                for e in range(_bE):
                    off = (
                        base
                        if e == 0
                        else (
                            b.add(base, Xw)
                            if e == 1
                            else b.add(base, b.mul(Xw, b.const_i32(e)))
                        )
                    )
                    wi = wi0 if e == 0 else b.add(wi0, b.const_i32(e))
                    v_ok = b.land(r_ok, b.cmp_ult(wi, p_Wi))
                    if inr is not None:
                        v_ok = b.land(v_ok, inr)
                    safe = b.select(v_ok, b.mul(off, c2), c_oob)
                    vals.append(b.buffer_load_vN(x_rsrc, safe, c0, ir_dtype_b, 8))
            return vals

        def _b_store(vals, boff=None):
            for idx, (lrow, j0, inr, _ro, _dz, _dy, _jw) in enumerate(units):
                v0, v1 = vals[2 * idx], vals[2 * idx + 1]
                row, col = lrow, j0
                if inr is not None:
                    row = b.select(inr, row, b.const_i32(R_ * Cb))
                    col = b.select(inr, col, c0)
                if boff is not None:
                    row = b.add(row, boff)
                for ci in range(8):
                    rr = b.add(row, b.const_i32(ci)) if ci else row
                    pair = b.vec_pack(
                        [b.vec_extract(v0, ci), b.vec_extract(v1, ci)], ir_dtype_b
                    )
                    b.smem_store_vN(B_smem, [rr, col], pair, 2)

        decoded = decode_mfma_lanes(b, atom, lane)
        m_in_atom, n_in_atom, k_blk = (
            decoded.m_in_atom,
            decoded.n_in_atom,
            decoded.k_blk,
        )
        if R_ > 1:
            w_rr = b.div(warp_n_idx, b.const_i32(wpr))
            w_cw = b.sub(warp_n_idx, b.mul(w_rr, b.const_i32(wpr)))
            wn_c = b.add(b.mul(w_rr, c_cb), b.mul(w_cw, b.const_i32(cpw)))
        else:
            w_rr = None
            w_cw = warp_n_idx
            wn_c = b.mul(warp_n_idx, b.const_i32(cpw))
        _i32x2 = VectorType(I32, 2)
        _i32x1 = VectorType(I32, 1)
        _bfx4 = VectorType(ir_dtype_b, 4)
        _hmax = (X_ + 1) // 2  # highest window dword a tap reads
        c_shift2 = b.const_i32(2)

        def _xw_col(kk):
            """A lane's first k of k atom kk (the A tile column)."""
            return b.add(b.mul(k_blk, b.const_i32(a_per_lane)), b.const_i32(kk * wtk))

        def _xw_bcol(k):
            """The B window column of tile column k (xwin_mrow: row windows)."""
            if n_mr == 1:
                return k
            r = b.div(k, b.const_i32(wo_t))
            w = b.sub(k, b.mul(r, b.const_i32(wo_t)))
            return b.add(b.mul(r, b.const_i32(pitch)), w)

        def _read_kk(kk, warp_m_off, boff):
            """The A rows and the per-(tap, sub-block) B fragments of k atom kk."""
            col_base = _xw_col(kk)
            bcol = _xw_bcol(col_base)
            a_rows = [
                _load_mma_operand(
                    b,
                    A_smem,
                    b.add(warp_m_off, b.add(b.const_i32(mi * wtm), m_in_atom)),
                    col_base,
                    a_per_lane,
                    smem_dtype=_smem_dtype,
                    data=spec.data,
                )
                for mi in range(mfmas_m)
            ]
            frags = {}
            for s_ in range(n_sub):
                c_row = b.add(wn_c, b.add(b.const_i32(s_ * wtn), n_in_atom))
                if boff is not None:
                    c_row = b.add(c_row, boff)
                d01 = b.smem_load_vN(B_smem, c_row, bcol, dtype=ir_dtype_b, n=4)
                dw = b.vec_bitcast(d01, _i32x2)
                d = [b.vec_extract(dw, 0), b.vec_extract(dw, 1)]
                for t in range(2, _hmax + 1):
                    e2 = b.smem_load_vN(
                        B_smem,
                        c_row,
                        b.add(bcol, b.const_i32(2 * t)),
                        dtype=ir_dtype_b,
                        n=2,
                    )
                    d.append(b.vec_extract(b.vec_bitcast(e2, _i32x1), 0))
                for x in range(X_):
                    if x == 0:
                        frags[(x, s_)] = d01
                        continue
                    h = x // 2
                    if x % 2 == 0:
                        lo, hi_ = d[h], d[h + 1]
                    else:
                        lo = b.alignbyte(d[h + 1], d[h], c_shift2)
                        hi_ = b.alignbyte(d[h + 2], d[h + 1], c_shift2)
                    frags[(x, s_)] = b.vec_bitcast(b.vec_pack([lo, hi_], I32), _bfx4)
            return a_rows, frags

        def _mma_kk(new, a_rows, frags):
            for mi in range(mfmas_m):
                for x in range(X_):
                    for s_ in range(n_sub):
                        flat = mi * mfmas_n + x * n_sub + s_
                        new[flat] = _emit_mfma(
                            b, atom, a_rows[mi], frags[(x, s_)], new[flat]
                        )

        def _warp_m_off(aoff):
            warp_m_off = grid.warp_m_off(b)
            if aoff is not None:
                warp_m_off = b.add(warp_m_off, aoff)
            return warp_m_off

        def _mfma(acc_vals, aoff=None, boff=None):
            warp_m_off = _warp_m_off(aoff)
            new = list(acc_vals)
            for kk in range(k_atoms):
                a_rows, frags = _read_kk(kk, warp_m_off, boff)
                _mma_kk(new, a_rows, frags)
                schedule.emit_after_mfma_step(
                    b,
                    ds_read_count=mfmas_m + n_sub * (_hmax),
                    mfma_count=mfmas_m * mfmas_n,
                )
            return new

        def _build_kk(a_rows, raw):
            """_read_kk's tap fragments (v_alignbyte) from a lane's raw window dwords."""
            frags = {}
            for s_, (d01, ext) in enumerate(raw):
                dw = b.vec_bitcast(d01, _i32x2)
                d = [b.vec_extract(dw, 0), b.vec_extract(dw, 1)]
                for e2 in ext:
                    d.append(b.vec_extract(b.vec_bitcast(e2, _i32x1), 0))
                for x in range(X_):
                    if x == 0:
                        frags[(x, s_)] = d01
                        continue
                    h = x // 2
                    if x % 2 == 0:
                        lo, hi_ = d[h], d[h + 1]
                    else:
                        lo = b.alignbyte(d[h + 1], d[h], c_shift2)
                        hi_ = b.alignbyte(d[h + 2], d[h + 1], c_shift2)
                    frags[(x, s_)] = b.vec_bitcast(b.vec_pack([lo, hi_], I32), _bfx4)
            return a_rows, frags

        _c4 = []

        def _pi(r):
            """pp 3/4 LDS row permutation: rows 16-31 (mod 32) XOR 4, so the
            transposed stores of rows 8 apart spread over all banks (2-way, the
            minimum) while a fragment read's 16 rows stay one 16-row group."""
            if not _c4:  # emitted lazily: the default path stays byte-identical
                _c4.append(b.const_i32(4))
            return b.xor(r, b.land(b.lshr(r, c_shift2), _c4[0]))

        def _b_addr_unit(unit):
            """The two byte offsets (OOB-redirected) of a B load unit, no reads."""
            _lrow, j0, inr, roff, dz, dy, jw = unit
            out = []
            base = b.add(st["xb"], roff)
            wi0 = b.add(st["wib"], jw)
            r_ok = b.land(st["ok"], b.cmp_ult(b.add(st["hi"], dy), p_Hi))
            if is3:
                r_ok = b.land(r_ok, b.cmp_ult(b.add(st["di"], dz), P["p_Di"]))
            for e in range(_bE):
                off = (
                    base
                    if e == 0
                    else (
                        b.add(base, Xw)
                        if e == 1
                        else b.add(base, b.mul(Xw, b.const_i32(e)))
                    )
                )
                wi = wi0 if e == 0 else b.add(wi0, b.const_i32(e))
                v_ok = b.land(r_ok, b.cmp_ult(wi, p_Wi))
                if inr is not None:
                    v_ok = b.land(v_ok, inr)
                out.append(b.select(v_ok, b.mul(off, c2), c_oob))
            return out

        def _xwin_pp_loop():
            """xwin_pp: the K loop as a block ping-pong (WgradConvSpec.xwin_pp).

            Per K tile: [mem A] every fragment read of tile t, then tile t+2's
            read offsets (from the decode carried from [compute B]) while they
            fly; [compute A] the first half of the MFMAs, each followed by a
            slice of the register work (tile t+1's packs, each group's
            replacement reads right after the packs that free its registers),
            fenced by sched_barrier; [mem B] tile t+1's LDS stores; [compute B]
            the second half with tile t+3's scalar decode. Two tiles in flight;
            reads past the slice end go to wg_K (zero-fill)."""
            aoff, boff = _xg_off
            upper = _pp_half[0]
            _pps_k = 3  # ALU instructions per fragment read

            def _prio(kind):
                """Phase priorities: compute 0 / memory 1 (default); xwin_pps 2:
                none; xwin_pps 3: compute 1 / memory 0."""
                if spec.xwin_pps == 2:
                    return
                if spec.xwin_pps == 3:
                    b.s_setprio(1 if kind == "c" else 0)
                    return
                b.s_setprio(0 if kind == "c" else 1)

            # xwin_aq 1 (gn2): only a slot's leader group stores the dY tile
            # (wave-uniform branch) -- no trash-slot stores
            _aq_lead = _ash[1] if (spec.xwin_aq and _ash is not None) else None
            k_end = _k_upper
            zf = _k_zero_fill if _k_zero_fill is not None else c_wg_K

            def _clamped(k):
                return b.select(b.cmp_lt(k, k_end), _rk(k), zf)

            def _pin(v):
                """xwin_aq 2: route a packed store value through an empty
                side-effecting asm where it is computed, so the compiler cannot
                sink its packing into the conditional store block."""
                nb = v.type.count * (2 if v.type.elem.name in ("bf16", "f16") else 4)
                iv = b.vec_bitcast(v, VectorType(I32, nb // 4))
                outs = []
                for k in range(nb // 4):
                    e = b.vec_extract(iv, k)
                    outs.append(b.inline_asm("; xaq pin $0", "=v,0", [e], I32))
                return b.vec_bitcast(b.vec_pack(outs, I32), v.type)

            def _pi8(row, i):
                """xwin_st 1: _pi(row + i) for a row that is a multiple of 8,
                as _pi(row) + i (i < 4) / _pi(row + 4) + (i - 4): one
                permuted base per half, constant row offsets (ds_write2)."""
                h = 4 if i >= 4 else 0
                base = _pi(b.add(row, b.const_i32(4)) if h else row)
                return b.add(base, b.const_i32(i - h)) if i - h else base

            def _pack_items(vals, n_a):
                """Thunks, one per LDS store value; results in ``out``."""
                out = []
                thunks = []
                ld = a_sync_loader
                kp = ld.row_kpack
                if ld.lds_xor8 or (
                    kp == 1 and not (ld.vector_axis == "row" and ld.load_vec > 1)
                ):
                    raise ValueError("xwin_pp needs the plain row-mode A store")
                staged = [(r, c, v) for (r, c, _), v in zip(st["a0"], vals[:n_a])]
                if kp == 1:
                    # transpose-on-store, one element per LDS row (b16)
                    for row, col, v in staged:
                        for i in range(ld.load_vec):

                            def _t(row=row, col=col, v=v, i=i):
                                r = b.add(row, b.const_i32(i)) if i else row
                                r = b.add(_pi(r), aoff if _ash is None else _ash[0])
                                out.append((A_smem, r, col, b.vec_extract(v, i), 1))

                            thunks.append(_t)
                for g in range(0, len(staged) if kp > 1 else 0, kp):
                    grp = staged[g : g + kp]
                    row, col, _ = grp[0]
                    for i in range(ld.load_vec):

                        def _t(row=row, col=col, grp=grp, i=i):
                            if spec.xwin_st:
                                r = _pi8(row, i)
                            else:
                                r = b.add(row, b.const_i32(i)) if i else row
                                r = _pi(r)
                            r = b.add(r, aoff if _ash is None else _ash[0])
                            parts = [b.vec_extract(v, i) for _r, _c, v in grp]
                            if _aq_lead is not None:
                                pk = b.vec_pack(parts, ld.elem_dtype)
                                if spec.xwin_aq == 2:
                                    pk = _pin(pk)
                                out.append((A_smem, r, col, pk, kp, _aq_lead))
                            else:
                                out.append(
                                    (
                                        A_smem,
                                        r,
                                        col,
                                        b.vec_pack(parts, ld.elem_dtype),
                                        kp,
                                    )
                                )

                        thunks.append(_t)
                bv = vals[n_a:]
                for idx, (lrow, j0, inr, _ro, _dz, _dy, _jw) in enumerate(units):
                    vs = bv[_bE * idx : _bE * (idx + 1)]
                    for ci in range(8):

                        def _t(lrow=lrow, j0=j0, inr=inr, vs=vs, ci=ci):
                            row, col = lrow, j0
                            pred = None
                            if inr is not None and spec.xwin_aq == 2:
                                pred = inr  # idle units: exec-masked (pinned packs)
                            elif inr is not None:
                                row = b.select(inr, row, b.const_i32(R_ * Cb))
                                col = b.select(inr, col, c0)
                            if spec.xwin_st:
                                rr = b.add(_pi8(row, ci), boff)
                            else:
                                rr = b.add(row, b.const_i32(ci)) if ci else row
                                rr = b.add(_pi(rr), boff)
                            pair = b.vec_pack(
                                [b.vec_extract(v, ci) for v in vs], ir_dtype_b
                            )
                            if pred is not None:
                                pair = _pin(pair)
                            out.append(
                                (B_smem, rr, col, pair, _bE)
                                if pred is None
                                else (B_smem, rr, col, pair, _bE, pred)
                            )

                        thunks.append(_t)
                return out, thunks

            def _sp(v):
                """xwin_sdec 3: pin a decode step where it is emitted (an empty
                side-effecting SGPR asm)."""
                if spec.xwin_sdec != 3:
                    return v
                return b.inline_asm("; xsd $0", "=s,0", [v], I32)

            def _tile_steps_fine(k0_):
                """xwin_sdec: _clamped(k0_ + 3 tiles) and _tile() of it, one
                scalar op (or a mul and its sub) per step; st complete at the
                end. Same values as _tile_steps (integer adds reassociated)."""
                k = _sp(b.add(k0_, b.const_i32(3 * block_k)))
                yield
                kk_ = k
                if _rot_v:
                    kr = _sp(b.add(k, _rot_v[0]))
                    yield
                    kr2 = _sp(b.sub(kr, _rot_v[1]))
                    yield
                    kk_ = _sp(b.select(b.cmp_lt(kr, _k_upper), kr, kr2))
                    yield
                k = _sp(b.select(b.cmp_lt(k, k_end), kk_, zf))
                yield

                def _dmf(v, name, dim):
                    t_ = _sp(b.umul_hi_i32(v, P[f"p_magic_{name}_mult"]))
                    yield
                    t_ = _sp(b.add_nuw(t_, v))
                    yield
                    q_ = _sp(b.lshr(t_, P[f"p_magic_{name}_shift"]))
                    yield
                    r_ = _sp(b.sub(v, b.mul(q_, dim)))
                    yield
                    return q_, r_

                q, wo = yield from _dmf(k, "k_Wo", p_Wo)
                if _kb:
                    # xwin_kband: (band, depth, row in band), N == 1.
                    h_in = _sp(b.land(q, _c_kbm))
                    yield
                    qb = _sp(b.lshr(q, _c_kbs))
                    yield
                    band, do_ = yield from _dmf(qb, "k_Do", P["p_Do"])
                    ho = _sp(b.add(b.mul(band, b.const_i32(_kb)), h_in))
                    yield
                    n_ = c0
                else:
                    q, ho = yield from _dmf(q, "k_Ho", p_Ho)
                if _kord:
                    j = _sp(b.mul(ho, b.lshr(p_Wo, _c_tks)))
                    yield
                    j = _sp(b.add(j, b.lshr(wo, _c_tks)))
                    yield
                    seg, ho = yield from _dmf(j, "k_Ho", p_Ho)
                    wo = _sp(b.shl(seg, _c_tks))
                    yield
                if _kb:
                    pass
                elif is3:
                    n_, do_ = yield from _dmf(q, "k_Do", P["p_Do"])
                else:
                    n_, do_ = q, None
                hi = _sp(b.sub(b.mul(ho, P["p_sH"]), P["p_pH"]))
                yield
                wib = _sp(b.sub(wo, P["p_pW"]))
                yield
                xb = _sp(b.add(b.mul(n_, Xn), rpart))
                yield
                xb = _sp(b.add(xb, b.mul(hi, Xh)))
                yield
                xb = _sp(b.add(xb, b.mul(wib, Xw)))
                yield
                yb = _sp(b.mul(n_, Yn))
                yield
                yb = _sp(b.add(yb, b.mul(ho, Yh)))
                yield
                yb = _sp(b.add(yb, b.mul(wo, Yw)))
                yield
                ok = b.cmp_lt(k, p_wg_K)
                yield
                di = None
                if is3:
                    di = _sp(b.sub(b.mul(do_, P["p_sD"]), P["p_pD"]))
                    yield
                    xb = _sp(b.add(xb, b.mul(di, P["p_X_stride_di"])))
                    yield
                    yb = b.add(yb, b.mul(do_, P["p_dY_stride_do"]))
                st.update(xb=xb, yb=yb, wib=wib, ok=ok, hi=hi, di=di)

            def _put(items):
                pend = []

                def _flush():
                    if pend:
                        with b.scf_if(pend[0][5]):
                            for smem, r, c, v, n, _p in pend:
                                b.smem_store_vN(smem, [r, c], v, n)
                        pend.clear()

                for it_ in items:
                    if len(it_) == 6:
                        if pend and pend[0][5] is not it_[5]:
                            _flush()
                        pend.append(it_)
                        continue
                    _flush()
                    smem, r, c, v, n = it_
                    b.smem_store_vN(smem, [r, c], v, n)
                _flush()

            wmo = grid.warp_m_off(b)
            a_rows_idx = [
                b.add(_pi(b.add(wmo, b.add(b.const_i32(mi * wtm), m_in_atom))), aoff)
                for mi in range(mfmas_m)
            ]
            b_rows_idx = [
                b.add(_pi(b.add(wn_c, b.add(b.const_i32(s_ * wtn), n_in_atom))), boff)
                for s_ in range(n_sub)
            ]

            def _raw_pi(kk):
                col_base = _xw_col(kk)
                bcol = _xw_bcol(col_base)
                a_rows = [
                    _emit_smem_load(
                        b, A_smem, r, col_base, a_per_lane, smem_dtype=_smem_dtype
                    )
                    for r in a_rows_idx
                ]
                raw = []
                for c_row in b_rows_idx:
                    d01 = b.smem_load_vN(B_smem, c_row, bcol, dtype=ir_dtype_b, n=4)
                    ext = [
                        b.smem_load_vN(
                            B_smem,
                            c_row,
                            b.add(bcol, b.const_i32(2 * t)),
                            dtype=ir_dtype_b,
                            n=2,
                        )
                        for t in range(2, _hmax + 1)
                    ]
                    raw.append((d01, ext))
                return a_rows, raw

            def _mma_thunks(acc, a_rows, frags):
                th = []
                for mi in range(mfmas_m):
                    for x in range(X_):
                        for s_ in range(n_sub):
                            flat = mi * mfmas_n + x * n_sub + s_

                            def _t(flat=flat, mi=mi, x=x, s_=s_):
                                acc[flat] = _emit_mfma(
                                    b, atom, a_rows[mi], frags[(x, s_)], acc[flat]
                                )

                            th.append(_t)
                return th

            def _mix(mf, work):
                """MFMA i, then its share of ``work`` ((weight, thunk) pairs,
                spread by cumulative weight), each fenced by sched_barrier."""
                n = len(mf)
                tot = sum(w for w, _ in work) or 1
                per = [[] for _ in range(n)]
                acc_w = 0
                for w, t in work:
                    per[min(n - 1, (acc_w * n) // tot)].append(t)
                    acc_w += w
                for i in range(n):
                    mf[i]()
                    b.sched_barrier(0)
                    for t in per[i]:
                        t()
                    b.sched_barrier(0)

            _tile(_rk(k_lo))
            t0 = _a_load() + _b_load()
            n_a = len(t0) - len(units) * _bE
            items, th = _pack_items(t0, n_a)
            for t_ in th:
                t_()
            _put(items)
            _tile(_clamped(b.add(k_lo, c_block_k)))
            carried = _a_load() + _b_load()
            n_t = len(t0)
            st_keys = [
                k
                for k in ("xb", "yb", "wib", "ok", "hi", "di")
                if st.get(k) is not None
            ]
            _tile(_clamped(b.add(k_lo, b.const_i32(2 * block_k))))
            a_slots = a_sync_loader.plan_slots(b, tid=tid)

            def _diet_setup(slots):
                """xwin_diet: loop-invariant per-lane byte offsets, the scalar
                byte bases of a tile (OOB past wg_K) and, with bit 2, the
                incremental decode of tile t+3. Returns the hooks."""
                c_loob = b.const_i32((1 << 31) - 1)
                c_boob = b.const_i32(-(1 << 31))
                lane = []
                for row, col in slots:
                    k_out = b.add(k_out0, row)
                    v = b.cmp_lt(k_out, p_wg_M)
                    if _ash is not None:
                        v = b.land(v, _ash[1])
                    ob = b.mul(b.add(b.mul(col, Yw), k_out), c2)
                    lane.append(b.select(v, ob, c_loob))
                n_la = len(lane)
                for _lrow, _j0, inr, roff, _dz, _dy, _jw in units:
                    for e in range(_bE):
                        off = roff
                        if e == 1:
                            off = b.add(roff, Xw)
                        elif e:
                            off = b.add(roff, b.mul(Xw, b.const_i32(e)))
                        ob = b.mul(off, c2)
                        lane.append(ob if inr is None else b.select(inr, ob, c_loob))

                def _bases2(ok, xb2, yb2):
                    return [b.select(ok, xb2, c_boob), b.select(ok, yb2, c_boob)]

                def _bases(ok, xb, yb):
                    return _bases2(ok, b.mul(xb, c2), b.mul(yb, c2))

                def _offs(dst):
                    sxb, syb = dst[0], dst[1]
                    return [b.add(syb, x) for x in lane[:n_la]] + [
                        b.add(sxb, x) for x in lane[n_la:]
                    ]

                hk = dict(bases=_bases, offsets=_offs)
                if not _diet & 2:
                    hk["init"] = _bases(st["ok"], st["xb"], st["yb"])
                    return hk
                if not is3:
                    raise ValueError("xwin_diet 2 needs a 3-D problem")
                # Counter levels, innermost first: (coordinate, step, limit,
                # X / Y element offset per unit step); the outermost level has
                # no counter (N == 1: it never wraps inside wg_K).
                tkc = b.const_i32(block_k)
                one = b.const_i32(1)
                u_w = (Xw, Yw)
                u_h = (b.mul(P["p_sH"], Xh), Yh)
                u_d = (b.mul(P["p_sD"], P["p_X_stride_di"]), P["p_dY_stride_do"])
                if _kb:
                    ckb = b.const_i32(_kb)
                    lv = [("wo", tkc, p_Wo, u_w), ("h_in", one, ckb, u_h),
                          ("do", one, P["p_Do"], u_d)]
                    u_out = (b.mul(u_h[0], ckb), b.mul(u_h[1], ckb))
                elif _kord:
                    lv = [("ho", one, p_Ho, u_h), ("wo", tkc, p_Wo, u_w)]
                    u_out = u_d
                else:
                    lv = [("wo", tkc, p_Wo, u_w), ("ho", one, p_Ho, u_h)]
                    u_out = u_d
                L_ = len(lv)
                # D[j] (bytes): the address step when level j advances and the
                # levels below it wrap to 0; D[L_] = the outer level's step.
                ex = [b.mul(st_, u[0]) if st_ is not one else u[0]
                      for _n, st_, _l, u in lv] + [u_out[0]]
                ey = [b.mul(st_, u[1]) if st_ is not one else u[1]
                      for _n, st_, _l, u in lv] + [u_out[1]]
                Dx, Dy = [], []
                bx = by = None
                for j in range(L_ + 1):
                    dx_, dy_ = ex[j], ey[j]
                    if bx is not None:
                        dx_, dy_ = b.sub(dx_, bx), b.sub(dy_, by)
                    Dx.append(b.to_sgpr_u32(b.mul(dx_, c2)))
                    Dy.append(b.to_sgpr_u32(b.mul(dy_, c2)))
                    if j < L_:
                        _n, st_, lim, u = lv[j]
                        span = b.sub(lim, st_)  # (lim - step) * unit
                        sx, sy = b.mul(span, u[0]), b.mul(span, u[1])
                        bx = sx if bx is None else b.add(bx, sx)
                        by = sy if by is None else b.add(by, sy)

                _flat = bool(_diet & 8)
                if _flat:
                    # xwin_diet 8: level i counts level-0 steps through its
                    # whole block (limit lim0 * n1 * .. * ni), so every level
                    # advances unconditionally -- no carry chain.
                    _lc = [lv[0][2]]
                    for _n, st_, lim, _u in lv[1:]:
                        nn = lim if st_ is one else b.div(lim, st_)
                        _lc.append(b.to_sgpr_u32(b.mul(_lc[-1], nn)))

                def _state(kr):
                    _tile(kr)
                    co = st["co"]
                    cs_ = [co[nm] for nm, *_r in lv]
                    if _flat:
                        acc_ = cs_[0]
                        fl = [acc_]
                        for i in range(1, L_):
                            st_ = lv[i][1]
                            ci = cs_[i] if st_ is one else b.div(cs_[i], st_)
                            acc_ = b.add(acc_, b.mul(ci, _lc[i - 1]))
                            fl.append(acc_)
                        cs_ = fl
                    return [kr] + cs_ + [b.mul(st["xb"], c2), b.mul(st["yb"], c2)]

                lo = _state(k_lo) if _rot_v else None
                s2 = _state(_rk(b.add(k_lo, b.const_i32(2 * block_k))))
                hk["init"] = _bases2(b.cmp_lt(s2[0], p_wg_K), s2[-2], s2[-1]) + s2

                def _steps(dst, out):
                    kr, cs = dst[2], list(dst[3 : 3 + L_])
                    xb2, yb2 = dst[3 + L_], dst[4 + L_]
                    dx, dy = Dx[0], Dy[0]
                    w = None
                    for i, (_n, st_, lim, _u) in enumerate(lv):
                        if _flat:
                            cn = b.add(cs[i], lv[0][1])
                            lim = _lc[i]
                        elif i == 0:
                            cn = b.add(cs[i], st_)
                        else:
                            cn = b.select(w, b.add(cs[i], one), cs[i])
                        yield
                        w = b.cmp_eq(cn, lim)
                        cs[i] = b.select(w, c0, cn)
                        yield
                        dx = b.select(w, Dx[i + 1], dx)
                        yield
                        dy = b.select(w, Dy[i + 1], dy)
                        yield
                    xb2 = b.add(xb2, dx)
                    yield
                    yb2 = b.add(yb2, dy)
                    yield
                    kr = b.add(kr, tkc)
                    yield
                    if lo is not None:
                        # xwin_rot: past the slice end the order wraps to k_lo
                        wr = b.cmp_ge(kr, _k_upper)
                        new = [kr] + cs + [xb2, yb2]
                        for i, v in enumerate(new):
                            new[i] = b.select(wr, lo[i], v)
                            yield
                        kr, cs, xb2, yb2 = new[0], new[1 : 1 + L_], new[-2], new[-1]
                    ok = b.cmp_lt(kr, p_wg_K)
                    sxb = b.select(ok, xb2, c_boob)
                    yield
                    syb = b.select(ok, yb2, c_boob)
                    out.extend([sxb, syb, kr] + cs + [xb2, yb2])

                hk["steps"] = _steps
                hk["n_steps"] = 4 * L_ + 3 + ((L_ + 3) if lo is not None else 0) + 1
                return hk

            def _offsets():
                o = a_sync_loader.slot_offsets(b, slots=a_slots, descriptor=a_fn)
                if _ash is not None:
                    o = [b.select(_ash[1], x, b.const_i32((1 << 31) - 1)) for x in o]
                for u in units:
                    o += _b_addr_unit(u)
                return o

            _diet = spec.xwin_diet
            _pf = spec.xwin_pf
            if _diet & 1:
                _dt = _diet_setup(a_slots)
                st_carry = _dt["init"]
            else:
                st_carry = [st[k] for k in st_keys]
            b.sync_lds_only()
            with b.scf_if(upper):
                b.sync_lds_only()
            n_acc = len(accs)
            it = list(accs) + [(f"xpp_r{i}", v) for i, v in enumerate(carried)]
            it += [(f"xpp_s{i}", v) for i, v in enumerate(st_carry)]
            half = k_atoms // 2

            def _pp_body(k0, acc, cur, sc):
                """One K tile of the ping-pong; returns (acc, next raw, carry).
                xwin_pf (needs xwin_diet 1 + 2): tile t+2's global reads leave
                [compute A] -- 1: all of them interleaved with [mem A]'s
                fragment reads; 2: the dY reads there, the X reads among
                [mem B]'s stores. Their results land in fresh registers while
                tile t+1's raw set is still live (two raw sets; the caller
                unrolls the loop x2 so the sets alternate by name)."""
                acc = list(acc)
                # [mem A]
                raws = [_raw_pi(kk) for kk in range(k_atoms)]
                dst = sc
                n_as = len(a_slots)
                pre = []
                if _pf:
                    # offsets of tile t+2 (one v_add each) and the reads that
                    # go to [mem A], interleaved with the fragment reads
                    sc = _dt["offsets"](dst)
                    n_pre = len(sc) if _pf == 1 else n_as
                    for li in range(n_pre):
                        if li < n_as:
                            pre.extend(
                                x
                                for _r, _c, x in a_sync_loader.issue_slots(
                                    b,
                                    rsrc=dy_rsrc,
                                    slots=[a_slots[li]],
                                    offsets=[sc[li]],
                                )
                            )
                        else:
                            pre.append(
                                b.buffer_load_vN(x_rsrc, sc[li], c0, ir_dtype_b, 8)
                            )
                    n_rd = k_atoms * (mfmas_m + n_sub * _hmax)
                    per = max(1, n_rd // max(1, n_pre))
                    for i in range(n_pre):
                        b.sched_group_barrier(0x100, per, 0)
                        b.sched_group_barrier(0x2, 1, 0)
                        b.sched_group_barrier(0x20, 1, 0)
                    b.sched_barrier(0)
                elif spec.xwin_pps in (1, 2, 3):
                    # xwin_pps 1: tile t+2's offset ALU interleaved with the
                    # fragment reads (fills their LDS back-pressure stalls)
                    if _diet & 1:
                        sc = _dt["offsets"](dst)
                    else:
                        st.update(dict(zip(st_keys, sc)))
                        sc = _offsets()
                    for _ in range(16):
                        b.sched_group_barrier(0x100, 1, 0)
                        b.sched_group_barrier(0x6, _pps_k, 0)
                    b.sched_barrier(0)
                else:
                    # the reads issue first; tile t+2's offsets fill their latency
                    b.sched_barrier(0)
                    if _diet & 1:
                        sc = _dt["offsets"](dst)
                    else:
                        st.update(dict(zip(st_keys, sc)))
                        sc = _offsets()
                fr = [_build_kk(*raws[kk]) for kk in range(k_atoms)]
                b.sched_barrier(0)
                b.sync_lds_only()
                # [compute A]: + tile t+1's packs and tile t+2's reads.
                # Priority to the memory phases (the longer ones): the MFMA
                # phases run at 0, the LDS phases at 1.
                _prio("c")
                nxt_a = []
                nxt_b = []
                loads = []
                for li in range(len(sc)):

                    def _ld(li=li):
                        if li < n_as:
                            nxt_a.extend(
                                x
                                for _r, _c, x in a_sync_loader.issue_slots(
                                    b,
                                    rsrc=dy_rsrc,
                                    slots=[a_slots[li]],
                                    offsets=[sc[li]],
                                )
                            )
                        else:
                            nxt_b.append(
                                b.buffer_load_vN(x_rsrc, sc[li], c0, ir_dtype_b, 8)
                            )

                    loads.append((1, _ld))
                packed, pth = _pack_items(cur, n_a)
                packs = [(1, t_) for t_ in pth]
                # per load group: its packs, then its replacement reads (each
                # read reuses the registers its packs freed -- no back-edge
                # copies -- and the reads spread over the phase)
                n_ap = len(pth) - 8 * len(units)
                if _pf:
                    # xwin_pf: the packs alone
                    work = packs
                elif _diet & 4 and n_as > 1 and units:
                    # xwin_diet 4: the dY reads staggered -- the first right
                    # after the dY packs, the others spread over the first X
                    # unit's packs (same registers, no back-edge copies)
                    xp = packs[n_ap : n_ap + 8]
                    cuts = [(8 * i) // n_as for i in range(n_as)]
                    work = packs[:n_ap] + loads[:1]
                    for i in range(1, n_as):
                        work += xp[cuts[i - 1] : cuts[i]] + loads[i : i + 1]
                    work += xp[cuts[-1] :] + loads[n_as : n_as + _bE]
                    _u0 = 1
                else:
                    work = packs[:n_ap] + loads[:n_as]
                    _u0 = 0
                if not _pf:
                    for ui in range(_u0, len(units)):
                        work += packs[n_ap + 8 * ui : n_ap + 8 * (ui + 1)]
                        work += loads[n_as + _bE * ui : n_as + _bE * (ui + 1)]
                mf = []
                for kk in range(half):
                    mf += _mma_thunks(acc, *fr[kk])
                _mix(mf, work)
                nxt = nxt_a + nxt_b
                _prio("m")
                b.sync_lds_only()
                # [mem B]
                _put(packed)
                if _pf == 2:
                    # xwin_pf 2: the X reads among the LDS stores
                    nl = len(sc) - n_as
                    for li in range(n_as, len(sc)):
                        pre.append(b.buffer_load_vN(x_rsrc, sc[li], c0, ir_dtype_b, 8))
                    n_wr = len(packed)
                    per = max(1, n_wr // max(1, nl))
                    for i in range(nl):
                        b.sched_group_barrier(0x200, per, 0)
                        b.sched_group_barrier(0x20, 1, 0)
                if _pf:
                    nxt = pre
                b.sched_barrier(0)
                b.sync_lds_only()
                # [compute B]: tile t+3's decode
                _prio("c")
                mf = []
                for kk in range(half, k_atoms):
                    mf += _mma_thunks(acc, *fr[kk])
                if _diet & 2:
                    # xwin_diet 2: tile t+3 by incremental counters, its
                    # single-op steps spread evenly over the MFMAs
                    out_ = []
                    gen = _dt["steps"](dst, out_)
                    work = [
                        (1, lambda g=gen: next(g, None)) for _ in range(_dt["n_steps"])
                    ]
                    _mix(mf, work)
                elif spec.xwin_sdec:
                    # xwin_sdec: two single-op steps after each MFMA
                    gen = _tile_steps_fine(k0)
                    for m_ in mf:
                        m_()
                        b.sched_barrier(0)
                        next(gen, None)
                        next(gen, None)
                        b.sched_barrier(0)
                else:
                    gen = _tile_steps(_clamped(b.add(k0, b.const_i32(3 * block_k))))
                    work = [(1, lambda g=gen: next(g, None)) for _ in range(16)]
                    _mix(mf, work)
                for _ in gen:  # drain: st complete
                    pass
                if _diet & 2:
                    sc = out_
                elif _diet & 1:
                    sc = _dt["bases"](st["ok"], st["xb"], st["yb"])
                else:
                    sc = [st[k] for k in st_keys]
                _prio("m")
                b.sync_lds_only()
                return acc, nxt, sc

            if not _pf:
                loop = b.scf_for_iter(k_lo, k_end, c_block_k, it, iv_name="k0")
                with loop as (k0, iv):
                    acc, nxt, sc = _pp_body(
                        k0,
                        iv[:n_acc],
                        list(iv[n_acc : n_acc + n_t]),
                        list(iv[n_acc + n_t :]),
                    )
                    b.scf_yield(*acc, *nxt, *sc)
                with b.scf_if(_pp_half[1]):
                    b.sync_lds_only()
                return list(loop.results)[:n_acc], n_base_fn
            # xwin_pf: the loop unrolled x2 (the two raw register sets
            # alternate by name), an odd last tile peeled behind it
            c_2bk = b.const_i32(2 * block_k)
            span = b.sub(k_end, k_lo)
            k_mid = b.to_sgpr_u32(
                b.add(k_lo, b.land(span, b.const_i32(-(2 * block_k))))
            )
            loop = b.scf_for_iter(k_lo, k_mid, c_2bk, it, iv_name="k0")
            with loop as (k0, iv):
                acc, nxt, sc = _pp_body(
                    k0,
                    iv[:n_acc],
                    list(iv[n_acc : n_acc + n_t]),
                    list(iv[n_acc + n_t :]),
                )
                acc, nxt, sc = _pp_body(b.add(k0, c_block_k), acc, nxt, sc)
                b.scf_yield(*acc, *nxt, *sc)
            res = list(loop.results)
            tail = b.scf_if_else(
                b.cmp_lt(k_mid, k_end), result_types=[v.type for v in res[:n_acc]]
            )
            with tail as (then_ctx, else_ctx):
                with then_ctx:
                    acc_t, _n, _s = _pp_body(
                        k_mid, res[:n_acc], res[n_acc : n_acc + n_t], res[n_acc + n_t :]
                    )
                    b.scf_yield(*acc_t)
                with else_ctx:
                    b.scf_yield(*res[:n_acc])
            with b.scf_if(_pp_half[1]):
                b.sync_lds_only()
            return list(tail.results), n_base_fn

        w_row = r0_ if w_rr is None else b.add(r0_, w_rr)
        nb0 = b.add(
            b.add(b.mul(w_row, b.mul(b.const_i32(X_), p_cpg)), c_blk),
            b.mul(w_cw, b.const_i32(cpw)),
        )

        def n_base_fn(ni):
            x, s_ = divmod(ni, n_sub)
            v = nb0
            if x:
                v = b.add(v, b.mul(b.const_i32(x), p_cpg))
            if s_:
                v = b.add(v, b.const_i32(s_ * wtn))
            return v

        _xg_off = None
        if _xg > 1:
            _xg_off = (
                b.mul(_xg_idx, b.const_i32(_a_buf_rows)),
                b.mul(_xg_idx, b.const_i32(_b_buf_rows)),
            )
        _ash = None
        if _xg > 1 and spec.xwin_gn == 2:
            # Group g's tile is the flat tile v0 + g; it is in the next K
            # slice (slot 1) iff its N index wrapped: n_g < g. The leader of a
            # slot (g == 0, or the first wrapped group: n_g == 0) loads and
            # stores that slot's dY tile; the others read it and store into
            # the trash slot, their dY reads sent to the OOB sentinel.
            _slot = b.to_sgpr_u32(
                b.select(b.cmp_lt(_gn_vx, _xg_idx), b.const_i32(1), c0)
            )
            _lead = b.lor(
                b.cmp_eq(_xg_idx, c0),
                b.land(b.cmp_eq(_slot, b.const_i32(1)), b.cmp_eq(_gn_vx, c0)),
            )
            _a_read = b.mul(_slot, b.const_i32(_a_buf_rows))
            _a_store = b.to_sgpr_u32(
                b.select(_lead, _a_read, b.const_i32(2 * _a_buf_rows))
            )
            _xg_off = (_a_read, _xg_off[1])
            _ash = (_a_store, _lead)
        _pp_half = None
        if spec.xwin_pp:
            if _xg > 1:
                # the upper half of the groups runs one barrier behind
                _hg = b.const_i32(_xg // 2)
                _pp_half = (b.cmp_ge(_xg_idx, _hg), b.cmp_lt(_xg_idx, _hg))
            else:
                # one 8-wave tile: waves 4-7 (the second wave of each SIMD)
                # are the upper half; both halves store their share of the
                # next tile, each in its own [mem B]
                _wv = b.to_sgpr_u32(warp_id)
                _hw = b.const_i32(spec.warp_m * spec.warp_n // 2)
                _pp_half = (b.cmp_ge(_wv, _hw), b.cmp_lt(_wv, _hw))
                _xg_off = (c0, c0)
        if spec.xwin_pp:
            return _xwin_pp_loop()
        _tile(_rk(k_lo))
        _a0 = _a_load()
        _b0 = _b_load()
        _n_acc = len(accs)
        _n_a = len(_a0)
        # prefetch_regs=3: the second tile is read in the prologue too and
        # the loop reads two tiles ahead (the last two reads are discarded).
        _deep = spec.prefetch_regs == 3
        _q0 = []
        if _deep:
            _tile(_rk(b.add(k_lo, c_block_k)))
            _q0 = _a_load() + _b_load()
        _c_dist = b.const_i32(2 * block_k) if _deep else c_block_k

        _dbuf = spec.prefetch_regs == 2

        def _body(k0, acc_vals, cur, prefetch, buf=None):
            aoff = boff = None
            if buf is not None:
                aoff = b.mul(buf, b.const_i32(_a_buf_rows))
                boff = b.mul(buf, b.const_i32(_b_buf_rows))
            elif _xg_off is not None:
                aoff, boff = _xg_off
            _a_store(cur[:_n_a], aoff)
            _b_store(cur[_n_a:], boff)
            b.sync_lds_only()
            nxt = []
            n_reads = 0
            if prefetch:
                _tile(_rk(b.add(k0, _c_dist)))
                _an = _a_load()
                _bn = _b_load()
                nxt = _an + _bn
                n_reads = len(nxt)
                if spec.pfr_sched == 1:
                    b.sched_barrier(0)
            new = _mfma(acc_vals, aoff, boff)
            if prefetch and spec.pfr_sched > 1:
                _n_mfma = k_atoms * mfmas_m * mfmas_n
                _used = 0
                for _i in range(n_reads):
                    b.sched_group_barrier(_SG_VMEM_READ, 1, 0)
                    _k = min(spec.pfr_sched, _n_mfma - _used)
                    if _k > 0:
                        b.sched_group_barrier(_SG_MFMA, _k, 0)
                        _used += _k
                if _used < _n_mfma:
                    b.sched_group_barrier(_SG_MFMA, _n_mfma - _used, 0)
                b.sched_barrier(0)
            if buf is None:
                # Single LDS tile: the next store must wait for every wave's
                # reads. Two buffers: the next store goes to the other one,
                # last read before this step's barrier.
                b.sync_lds_only()
            return new, nxt

        _iter = (
            list(accs)
            + [(f"xw_a{i}", v) for i, v in enumerate(_a0)]
            + [(f"xw_b{i}", v) for i, v in enumerate(_b0)]
        )
        _n_t = _n_a + len(_b0)
        _iter += [(f"xw_q{i}", v) for i, v in enumerate(_q0)]
        _n_q = len(_q0)
        if _dbuf:
            _iter.append(("xw_buf", b.const_i32(0)))
        _k_last = b.sub(_k_upper, c_block_k)
        for_op = b.scf_for_iter(k_lo, _k_last, c_block_k, _iter, iv_name="k0")
        _o_buf = _n_acc + _n_t + _n_q
        with for_op as (k0, iter_vars):
            _buf = iter_vars[_o_buf] if _dbuf else None
            new_accs, _nxt = _body(
                k0,
                iter_vars[:_n_acc],
                list(iter_vars[_n_acc : _n_acc + _n_t]),
                True,
                _buf,
            )
            _tail = [b.sub(b.const_i32(1), _buf)] if _dbuf else []
            _q = list(iter_vars[_n_acc + _n_t : _o_buf])
            b.scf_yield(*new_accs, *_q, *_nxt, *_tail)
        _res = list(for_op.results)
        fin, _ = _body(
            _k_last,
            _res[:_n_acc],
            _res[_n_acc : _n_acc + _n_t],
            False,
            _res[_o_buf] if _dbuf else None,
        )
        return fin, n_base_fn

    if spec.unroll_k:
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
    elif spec.prefetch_regs and spec.xwin:
        final_accs, _xw_n_base = _emit_xwin_kloop()
    elif spec.prefetch_regs:
        # Register prefetch: the loop carries the next tile's global reads.
        # Each iteration stores the carried tile to LDS, issues the reads of
        # the following tile, and runs the MFMAs while they are in flight; the
        # wait for them lands at the next iteration's LDS store. The last tile
        # of the slice is peeled off the loop so it issues no read past the
        # slice (the epilogue would otherwise wait for a discarded read).
        #
        # Barriers are LDS-only: b.sync() would also drain VMEM, i.e. wait for
        # the prefetch this loop exists to keep in flight. The LDS store waits
        # for its own data through the compiler's waitcnt.
        _dbuf = spec.prefetch_regs == 2
        _ppp = bool(spec.plain_pp)
        _a_fn, _b_fn = _split_desc_fns()
        _inc = _make_inc_addr()
        if _inc is not None:
            _a_fn, _b_fn = _inc["a_fn"], _inc["b_fn"]
            _inc["set"](_inc["init"](k_lo))
        k_off_capture[0] = k_lo
        _inc_reset = _inc["reset"] if _inc is not None else (lambda: None)
        _inc_reset()
        _a0 = a_sync_loader.load_global(b, tid=tid, descriptor=_a_fn, rsrc=dy_rsrc)
        _inc_reset()
        _b0 = b_sync_loader.load_global(b, tid=tid, descriptor=_b_fn, rsrc=x_rsrc)
        _n_acc = len(accs)
        _n_a = len(_a0)
        _n_b = len(_b0)
        _n_st = 0 if _inc is None else len(_inc["get"]())

        _c_dist = b.const_i32(2 * block_k) if spec.prefetch_regs == 3 else c_block_k

        def _pfr_body(k0, acc_vals, cur, buf, prefetch):
            """One K step: store ``cur`` to LDS, prefetch the next tile, MMA.

            Returns ``(accs, next_tile_values)``.
            """
            _a_off = _b_off = None
            if buf is not None:
                _a_off = b.mul(buf, b.const_i32(block_m))
                _b_off = b.mul(buf, b.const_i32(block_n))

            def _shift(r, off):
                return r if off is None else b.add(r, off)

            a_sync_loader.store_lds(
                b,
                smem_dst=A_smem,
                staged=[
                    (_shift(r, _a_off), c, v) for (r, c, _), v in zip(_a0, cur[:_n_a])
                ],
            )
            b_sync_loader.store_lds(
                b,
                smem_dst=B_smem,
                staged=[
                    (_shift(r, _b_off), c, v) for (r, c, _), v in zip(_b0, cur[_n_a:])
                ],
            )
            b.sync_lds_only()
            nxt = []
            if prefetch:
                k_off_capture[0] = b.add(k0, _c_dist)
                if _inc is not None:
                    _inc["set"](_inc["step"](_inc["get"]()))
                _inc_reset()
                _an = a_sync_loader.load_global(
                    b, tid=tid, descriptor=_a_fn, rsrc=dy_rsrc
                )
                _inc_reset()
                _bn = b_sync_loader.load_global(
                    b, tid=tid, descriptor=_b_fn, rsrc=x_rsrc
                )
                nxt = [v for _r, _c, v in _an] + [v for _r, _c, v in _bn]
                if _inc is not None:
                    nxt += list(_inc["get"]())
                if spec.pfr_sched == 1:
                    b.sched_barrier(0)
            k_off_capture[0] = k0
            new = emit_mfma_phase(
                A_smem, B_smem, list(acc_vals), a_row_off=_a_off, b_row_off=_b_off
            )
            if prefetch and spec.pfr_sched > 1:
                _n_mfma = k_atoms * mfmas_m * mfmas_n
                _used = 0
                for _i in range(len(_an) + len(_bn)):
                    b.sched_group_barrier(_SG_VMEM_READ, 1, 0)
                    _k = min(spec.pfr_sched, _n_mfma - _used)
                    if _k > 0:
                        b.sched_group_barrier(_SG_MFMA, _k, 0)
                        _used += _k
                if _used < _n_mfma:
                    b.sched_group_barrier(_SG_MFMA, _n_mfma - _used, 0)
                b.sched_barrier(0)
            if buf is None:
                b.sync_lds_only()
            return new, nxt

        def _ppp2_loop(upper, lower, _frags, _mfmas):
            """plain_pp=2: the plain_pp phases with the VALU work moved into the
            MFMA phases. compute A also packs the carried tile t+1 for its LDS
            store (kpack v_perm), compute B derives the byte offsets of tile
            t+3's reads (descriptor + bounds); both interleaved one MFMA at a
            time (sched_group_barrier), so mem B only issues the reads of tile
            t+2 from carried offsets and writes LDS. plain_pp=3: the packing
            sits in the second half of compute A (the reads of tile t+1 get
            ~half a phase more to land; no spills). plain_pp=4: 3 without the
            s_setprio phase priorities."""
            _a_slots = a_sync_loader.plan_slots(b, tid=tid)
            _b_slots = b_sync_loader.plan_slots(b, tid=tid)
            _n_o = len(_a_slots) + len(_b_slots)

            def _prio(v):
                # plain_pp=4: ppp3 without the phase priorities
                if spec.plain_pp != 4:
                    b.s_setprio(v)

            def _pack(ld, coords, vals):
                # ld._store_staged split in two: values to write (VALU) ...
                out = []
                if ld.row_kpack == 1:
                    for (row, col, _), v in zip(coords, vals):
                        if ld.vector_axis == "row" and ld.load_vec > 1:
                            for i in range(ld.load_vec):
                                r = b.add(row, b.const_i32(i)) if i else row
                                out.append((r, col, b.vec_extract(v, i), 1))
                        else:
                            out.append((row, col, v, ld.load_vec))
                    return out
                kp = ld.row_kpack
                for g in range(0, len(vals), kp):
                    row, col, _ = coords[g]
                    grp = vals[g : g + kp]
                    for i in range(ld.load_vec):
                        r = b.add(row, b.const_i32(i)) if i else row
                        parts = [b.vec_extract(v, i) for v in grp]
                        out.append((r, col, b.vec_pack(parts, ld.elem_dtype), kp))
                return out

            def _write(smem, packed):
                # ... and the LDS writes.
                for r, c, v, w in packed:
                    b.smem_store_vN(smem, [r, c], v, w)

            def _ppp_diet_setup(a_slots_, b_slots_):
                """ppp_diet 1: loop-invariant per-lane byte offsets + scalar
                tile bases (see WgradConvSpec.ppp_diet). State per tile:
                (k, position in the output plane, X base, dY base) in bytes."""
                if not p.is_3d or p.is_pointwise:
                    raise ValueError("ppp_diet needs a 3-D non-pointwise problem")
                P = params
                c2_ = b.const_i32(2)
                c0_ = b.const_i32(0)
                l_oob = b.const_i32((1 << 31) - 1)
                s_oob = b.const_i32(-(1 << 31))
                XsW = b.mul(P["p_sW"], P["p_X_stride_wi"])
                XsH = b.mul(P["p_sH"], P["p_X_stride_hi"])
                XsD = b.mul(P["p_sD"], P["p_X_stride_di"])
                Yw, Yh, Yd = P["p_dY_stride_wo"], P["p_dY_stride_ho"], P["p_dY_stride_do"]
                lane = []
                for row, col in a_slots_:
                    k_out = b.add(block_m_off_v, row)
                    if grouped:
                        k_out = b.add(k_out, b.mul(group_v, c_kpg))
                    r_, w_ = b.div(col, p_Wo), b.mod(col, p_Wo)
                    o = b.add(b.add(b.mul(r_, Yh), b.mul(w_, Yw)), k_out)
                    lane.append(b.select(b.cmp_lt(k_out, p_wg_M), b.mul(o, c2_), l_oob))
                for row, col in b_slots_:
                    nwg = b.add(block_n_off_v, row)
                    q, c_ = b.div(nwg, p_cpg), b.mod(nwg, p_cpg)
                    q, x_ = b.div(q, p_X), b.mod(q, p_X)
                    z_, y_ = b.div(q, p_Y), b.mod(q, p_Y)
                    if grouped:
                        c_ = b.add(c_, b.mul(group_v, p_cpg))
                    rp = b.add(
                        b.add(b.mul(b.mul(y_, P["p_dH"]), P["p_X_stride_hi"]),
                              b.mul(b.mul(x_, P["p_dW"]), P["p_X_stride_wi"])),
                        b.add(b.mul(b.mul(z_, P["p_dD"]), P["p_X_stride_di"]), c_))
                    r_, w_ = b.div(col, p_Wo), b.mod(col, p_Wo)
                    o = b.add(b.add(b.mul(r_, XsH), b.mul(w_, XsW)), rp)
                    lane.append(b.select(b.cmp_lt(nwg, p_wg_N), b.mul(o, c2_), l_oob))
                na_ = len(a_slots_)
                plane = b.to_sgpr_u32(b.mul(p_Ho, p_Wo))
                R_ = b.div(c_block_k, p_Wo)  # output rows per K tile
                dxn = b.to_sgpr_u32(b.mul(b.mul(R_, XsH), c2_))
                dyn = b.to_sgpr_u32(b.mul(b.mul(R_, Yh), c2_))
                hr = b.sub(p_Ho, R_)
                dxw = b.to_sgpr_u32(b.mul(b.sub(XsD, b.mul(hr, XsH)), c2_))
                dyw = b.to_sgpr_u32(b.mul(b.sub(Yd, b.mul(hr, Yh)), c2_))

                def _init(k):
                    do_, pos = b.div(k, plane), b.mod(k, plane)
                    row = b.div(pos, p_Wo)
                    sx = b.mul(b.add(b.mul(do_, XsD), b.mul(row, XsH)), c2_)
                    sy = b.mul(b.add(b.mul(do_, Yd), b.mul(row, Yh)), c2_)
                    return [k, pos, sx, sy]

                def _step(stv):
                    k, pos, sx, sy = stv
                    k = b.add(k, c_block_k)
                    pos = b.add(pos, c_block_k)
                    w = b.cmp_eq(pos, plane)
                    pos = b.select(w, c0_, pos)
                    sx = b.add(sx, b.select(w, dxw, dxn))
                    sy = b.add(sy, b.select(w, dyw, dyn))
                    return [k, pos, sx, sy]

                def _offs(stv):
                    ok = b.cmp_lt(stv[0], p_wg_K)
                    bx = b.select(ok, stv[2], s_oob)
                    by = b.select(ok, stv[3], s_oob)
                    return [b.add(by, x) for x in lane[:na_]] + [
                        b.add(bx, x) for x in lane[na_:]]

                return dict(init=_init, step=_step, offs=_offs)

            def _offsets():
                if _inc is not None:
                    _inc["set"](_inc["step"](_inc["get"]()))
                _inc_reset()
                oa = a_sync_loader.slot_offsets(b, slots=_a_slots, descriptor=_a_fn)
                _inc_reset()
                ob = b_sync_loader.slot_offsets(b, slots=_b_slots, descriptor=_b_fn)
                return oa + ob

            def _issue(offs):
                an = a_sync_loader.issue_slots(
                    b, rsrc=dy_rsrc, slots=_a_slots, offsets=offs[: len(_a_slots)]
                )
                bn = b_sync_loader.issue_slots(
                    b, rsrc=x_rsrc, slots=_b_slots, offsets=offs[len(_a_slots) :]
                )
                return [v for _r, _c, v in an] + [v for _r, _c, v in bn]

            def _interleave(n_mfma, valu_per):
                for _ in range(n_mfma):
                    b.sched_group_barrier(_SG_MFMA, 1, 0)
                    b.sched_group_barrier(_SG_VALU, valu_per, 0)
                b.sched_barrier(0)

            _pd = spec.ppp_diet
            _pdv = None
            _ppf = spec.ppp_pf
            _na_s = len(_a_slots)

            def _issue_part(offs, part):
                """ppp_pf: the dY (part 0) or X (part 1) reads of a tile."""
                if part == 0:
                    an = a_sync_loader.issue_slots(
                        b, rsrc=dy_rsrc, slots=_a_slots, offsets=offs[:_na_s]
                    )
                    return [v for _r, _c, v in an]
                bn = b_sync_loader.issue_slots(
                    b, rsrc=x_rsrc, slots=_b_slots, offsets=offs[_na_s:]
                )
                return [v for _r, _c, v in bn]

            def _spread(n_mfma, n_vm, valu_per, first=0, span=None):
                """MFMA i (+ VALU) with the n_vm reads spread evenly over MFMAs
                [first, first + span); then sched_barrier."""
                span = n_mfma - first if span is None else span
                pos = {first + (j * span) // max(n_vm, 1) for j in range(n_vm)}
                assert len(pos) == n_vm
                for i in range(n_mfma):
                    b.sched_group_barrier(_SG_MFMA, 1, 0)
                    if valu_per:
                        b.sched_group_barrier(_SG_VALU, valu_per, 0)
                    if i in pos:
                        b.sched_group_barrier(_SG_VMEM_READ, 1, 0)
                b.sched_barrier(0)
            if _pd & 1:
                _pdv = _ppp_diet_setup(_a_slots, _b_slots)
            # prologue: tile 0 to LDS, tile 1 in registers, tile 2's offsets.
            _write(A_smem, _pack(a_sync_loader, _a0, [v for _r, _c, v in _a0]))
            _write(B_smem, _pack(b_sync_loader, _b0, [v for _r, _c, v in _b0]))
            if _pdv is not None:
                _pst = _pdv["init"](b.add(k_lo, c_block_k))
                o1 = _pdv["offs"](_pst)
                cur1 = _issue(o1)
                _pst = _pdv["step"](_pst)
                o2 = _pdv["offs"](_pst)
                if _ppf:
                    # ppp_pf: tile 2 in registers too, tile 3's offsets
                    cur2 = _issue(o2)
                    _pst = _pdv["step"](_pst)
                    o2 = _pdv["offs"](_pst)
            else:
                k_off_capture[0] = b.add(k_lo, c_block_k)
                o1 = _offsets()
                cur1 = _issue(o1)
                k_off_capture[0] = b.add(k_lo, b.const_i32(2 * block_k))
                o2 = _offsets()
            b.sync_lds_only()
            with b.scf_if(upper):
                b.sync_lds_only()
            it = (
                list(accs)
                + [(f"ppp_r{i}", v) for i, v in enumerate(cur1)]
                + ([(f"ppp_q{i}", v) for i, v in enumerate(cur2)] if _ppf else [])
                + [(f"ppp_o{i}", v) for i, v in enumerate(o2)]
            )
            if _pdv is not None:
                it += [(f"ppp_st{i}", v) for i, v in enumerate(_pst)]
            elif _inc is not None:
                it += [(f"ppp_st{i}", v) for i, v in enumerate(_inc["get"]())]
            half = k_atoms // 2
            n_half = half * mfmas_m * mfmas_n

            def _body(k0, iv):
                acc = list(iv[:_n_acc])
                cur = list(iv[_n_acc : _n_acc + _n_t])
                if _ppf:
                    # ppp_pf: tile t+2's raw set follows tile t+1's
                    nx2 = list(iv[_n_acc + _n_t : _n_acc + 2 * _n_t])
                    iv = list(iv[: _n_acc + _n_t]) + list(iv[_n_acc + 2 * _n_t :])
                offs = list(iv[_n_acc + _n_t : _n_acc + _n_t + _n_o])
                if _pdv is not None:
                    _pst = list(iv[_n_acc + _n_t + _n_o :])
                elif _inc is not None:
                    _inc["set"](list(iv[_n_acc + _n_t + _n_o :]))
                # [mem A]
                fr = [_frags(kk) for kk in range(k_atoms)]
                if _ppf == 2:
                    # ppp_pf 2: tile t+3's dY reads among the fragment reads
                    nva = _issue_part(offs, 0)
                b.sched_barrier(0)
                b.sync_lds_only()
                # [compute A] + the packing of tile t+1
                _prio(0)
                if _ppf:
                    b.sched_barrier(0)
                    for kk in range(half):
                        _mfmas(acc, fr[kk])
                    pa = _pack(a_sync_loader, _a0, cur[:_n_a])
                    pb = _pack(b_sync_loader, _b0, cur[_n_a:])
                    if _ppf == 1:
                        nva = _issue_part(offs, 0)
                        _h2 = n_half // 2
                        _spread(_h2, len(nva), 0, first=1, span=_h2 - 1)
                        _interleave(n_half - _h2, 1)
                    else:
                        b.sched_group_barrier(_SG_MFMA, n_half // 2, 0)
                        _interleave(n_half - n_half // 2, 1)
                elif spec.plain_pp in (3, 4):
                    for kk in range(half):
                        _mfmas(acc, fr[kk])
                    pa = _pack(a_sync_loader, _a0, cur[:_n_a])
                    pb = _pack(b_sync_loader, _b0, cur[_n_a:])
                    b.sched_group_barrier(_SG_MFMA, n_half // 2, 0)
                    _interleave(n_half - n_half // 2, 1)
                else:
                    pa = _pack(a_sync_loader, _a0, cur[:_n_a])
                    pb = _pack(b_sync_loader, _b0, cur[_n_a:])
                    for kk in range(half):
                        _mfmas(acc, fr[kk])
                    _interleave(n_half, 1)
                _prio(1)
                b.sync_lds_only()
                # [mem B] tile t+1 to LDS, the reads of tile t+2
                if _ppf:
                    b.sched_barrier(0)
                else:
                    nxt = _issue(offs)
                _write(A_smem, pa)
                _write(B_smem, pb)
                b.sched_barrier(0)
                b.sync_lds_only()
                if _ppf:
                    b.sched_barrier(0)
                # [compute B] + the offsets of tile t+3
                _prio(0)
                if _ppf:
                    # ppp_pf: tile t+3's X reads (old offsets), then t+4's
                    nvb = _issue_part(offs, 1)
                    nxt = nx2
                if _pdv is not None:
                    _pst = _pdv["step"](_pst)
                    onx = _pdv["offs"](_pst)
                else:
                    k_off_capture[0] = b.add(k0, b.const_i32(3 * block_k))
                    onx = _offsets()
                for kk in range(half, k_atoms):
                    _mfmas(acc, fr[kk])
                if _ppf:
                    _spread(n_half, len(nvb), 3, first=1, span=n_half // 2)
                else:
                    _interleave(n_half, 3)
                _prio(1)
                b.sync_lds_only()
                if _pdv is not None:
                    st_ = list(_pst)
                else:
                    st_ = list(_inc["get"]()) if _inc is not None else []
                if _ppf:
                    nxt = list(nxt) + nva + nvb
                return [*acc, *nxt, *onx, *st_]

            if not _ppf:
                loop = b.scf_for_iter(k_lo, _k_upper, c_block_k, it, iv_name="k0")
                with loop as (k0, iv):
                    b.scf_yield(*_body(k0, iv))
                res = list(loop.results)[:_n_acc]
            else:
                # ppp_pf: the loop unrolled x2 (the two raw register sets
                # alternate by name), an odd last tile peeled behind it
                c_2bk = b.const_i32(2 * block_k)
                k_mid = b.to_sgpr_u32(
                    b.add(
                        k_lo,
                        b.land(b.sub(_k_upper, k_lo), b.const_i32(-(2 * block_k))),
                    )
                )
                loop = b.scf_for_iter(k_lo, k_mid, c_2bk, it, iv_name="k0")
                with loop as (k0, iv):
                    y = _body(k0, list(iv))
                    b.scf_yield(*_body(b.add(k0, c_block_k), y))
                r = list(loop.results)
                tail = b.scf_if_else(
                    b.cmp_lt(k_mid, _k_upper), result_types=[v.type for v in r[:_n_acc]]
                )
                with tail as (then_ctx, else_ctx):
                    with then_ctx:
                        b.scf_yield(*_body(k_mid, r)[:_n_acc])
                    with else_ctx:
                        b.scf_yield(*r[:_n_acc])
                res = list(tail.results)
            with b.scf_if(lower):
                b.sync_lds_only()
            _prio(0)
            return res

        def _ppp_loop():
            """plain_pp: the block ping-pong form of this loop (see the field)."""
            dec = decode_mfma_lanes(b, atom, lane)
            wmo = grid.warp_m_off(b)
            wno = grid.warp_n_off(b)
            a_rows_i = [
                b.add(wmo, b.add(b.const_i32(mi * spec.warp_tile_m), dec.m_in_atom))
                for mi in range(mfmas_m)
            ]
            b_rows_i = [
                b.add(wno, b.add(b.const_i32(ni * spec.warp_tile_n), dec.n_in_atom))
                for ni in range(mfmas_n)
            ]
            kcol = b.mul(dec.k_blk, b.const_i32(a_per_lane))
            _wv = b.to_sgpr_u32(warp_id)
            _hw = b.const_i32(spec.warp_m * spec.warp_n // 2)
            upper = b.cmp_ge(_wv, _hw)
            lower = b.cmp_lt(_wv, _hw)

            def _store(vals):
                a_sync_loader.store_lds(
                    b,
                    smem_dst=A_smem,
                    staged=[(r, c, v) for (r, c, _), v in zip(_a0, vals[:_n_a])],
                )
                b_sync_loader.store_lds(
                    b,
                    smem_dst=B_smem,
                    staged=[(r, c, v) for (r, c, _), v in zip(_b0, vals[_n_a:])],
                )

            def _loads(k_next):
                k_off_capture[0] = k_next
                if _inc is not None:
                    _inc["set"](_inc["step"](_inc["get"]()))
                _inc_reset()
                an = a_sync_loader.load_global(
                    b, tid=tid, descriptor=_a_fn, rsrc=dy_rsrc
                )
                _inc_reset()
                bn = b_sync_loader.load_global(
                    b, tid=tid, descriptor=_b_fn, rsrc=x_rsrc
                )
                return [v for _r, _c, v in an] + [v for _r, _c, v in bn]

            def _frags(kk):
                cb = b.add(kcol, b.const_i32(kk * spec.warp_tile_k))
                ar = [
                    _emit_smem_load(
                        b, A_smem, r, cb, a_per_lane, smem_dtype=_smem_dtype
                    )
                    for r in a_rows_i
                ]
                bc = [
                    _emit_smem_load(
                        b, B_smem, r, cb, b_per_lane, smem_dtype=_smem_dtype
                    )
                    for r in b_rows_i
                ]
                return ar, bc

            def _mfmas(acc, fr):
                ar, bc = fr
                flat = 0
                for mi in range(mfmas_m):
                    for ni in range(mfmas_n):
                        acc[flat] = _emit_mfma(b, atom, ar[mi], bc[ni], acc[flat])
                        flat += 1

            if spec.plain_pp >= 2:
                return _ppp2_loop(upper, lower, _frags, _mfmas)
            # prologue: tile 0 to LDS, tile 1 in registers; the upper half
            # takes one barrier more so it runs one phase behind.
            _store([v for _r, _c, v in _a0] + [v for _r, _c, v in _b0])
            cur1 = _loads(b.add(k_lo, c_block_k))
            b.sync_lds_only()
            with b.scf_if(upper):
                b.sync_lds_only()
            it = list(accs) + [(f"ppp_r{i}", v) for i, v in enumerate(cur1)]
            if _inc is not None:
                it += [(f"ppp_st{i}", v) for i, v in enumerate(_inc["get"]())]
            loop = b.scf_for_iter(k_lo, _k_upper, c_block_k, it, iv_name="k0")
            half = k_atoms // 2
            with loop as (k0, iv):
                acc = list(iv[:_n_acc])
                cur = list(iv[_n_acc : _n_acc + _n_t])
                if _inc is not None:
                    _inc["set"](list(iv[_n_acc + _n_t :]))
                # [mem A]
                fr = [_frags(kk) for kk in range(k_atoms)]
                b.sched_barrier(0)
                b.sync_lds_only()
                # [compute A]
                b.s_setprio(0)
                for kk in range(half):
                    _mfmas(acc, fr[kk])
                b.sched_barrier(0)
                b.s_setprio(1)
                b.sync_lds_only()
                # [mem B] tile t+1 to LDS (its registers are then reused by
                # the reads of tile t+2, one iteration ahead like pfr1)
                _store(cur)
                nxt = _loads(b.add(k0, b.const_i32(2 * block_k)))
                b.sched_barrier(0)
                b.sync_lds_only()
                # [compute B]
                b.s_setprio(0)
                for kk in range(half, k_atoms):
                    _mfmas(acc, fr[kk])
                b.sched_barrier(0)
                b.s_setprio(1)
                b.sync_lds_only()
                st_ = list(_inc["get"]()) if _inc is not None else []
                b.scf_yield(*acc, *nxt, *st_)
            with b.scf_if(lower):
                b.sync_lds_only()
            b.s_setprio(0)
            return list(loop.results)[:_n_acc]

        # prefetch_regs=3: two tiles in flight. The prologue also reads the
        # second tile, the loop carries both and reads two tiles ahead; the
        # reads issued by the last two iterations land past the slice (the
        # next slice's tiles inside the tensor, zero past wg_K) and are
        # discarded.
        _deep = spec.prefetch_regs == 3
        _n_t = _n_a + _n_b
        _tile1 = []
        if _deep:
            k_off_capture[0] = b.add(k_lo, c_block_k)
            if _inc is not None:
                _inc["set"](_inc["step"](_inc["get"]()))
            _inc_reset()
            _a1 = a_sync_loader.load_global(b, tid=tid, descriptor=_a_fn, rsrc=dy_rsrc)
            _inc_reset()
            _b1 = b_sync_loader.load_global(b, tid=tid, descriptor=_b_fn, rsrc=x_rsrc)
            _tile1 = [v for _r, _c, v in _a1] + [v for _r, _c, v in _b1]
        _iter = (
            list(accs)
            + [(f"pfr_a{i}", v) for i, (_r, _c, v) in enumerate(_a0)]
            + [(f"pfr_b{i}", v) for i, (_r, _c, v) in enumerate(_b0)]
            + [(f"pfr_q{i}", v) for i, v in enumerate(_tile1)]
        )
        _n_q = len(_tile1)
        if _inc is not None:
            _iter += [(f"pfr_st{i}", v) for i, v in enumerate(_inc["get"]())]
        if _dbuf:
            _iter.append(("pfr_buf", b.const_i32(0)))
        _o_st = _n_acc + _n_t + _n_q
        _k_last = b.sub(_k_upper, c_block_k)
        if _ppp:
            final_accs = _ppp_loop()
        else:
            for_op = b.scf_for_iter(k_lo, _k_last, c_block_k, _iter, iv_name="k0")
            with for_op as (k0, iter_vars):
                _buf = iter_vars[_o_st + _n_st] if _dbuf else None
                if _inc is not None:
                    _inc["set"](list(iter_vars[_o_st : _o_st + _n_st]))
                new_accs, _nxt = _pfr_body(
                    k0,
                    iter_vars[:_n_acc],
                    list(iter_vars[_n_acc : _n_acc + _n_t]),
                    _buf,
                    True,
                )
                _tail = [b.sub(b.const_i32(1), _buf)] if _dbuf else []
                if _deep:
                    # Queue: the carried second tile moves up, the new read joins.
                    _q = list(iter_vars[_n_acc + _n_t : _n_acc + _n_t + _n_q])
                    b.scf_yield(*new_accs, *_q, *_nxt[:_n_t], *_nxt[_n_t:], *_tail)
                else:
                    b.scf_yield(*new_accs, *_nxt, *_tail)
            _res = list(for_op.results)
            final_accs, _ = _pfr_body(
                _k_last,
                _res[:_n_acc],
                _res[_n_acc : _n_acc + _n_t],
                _res[_o_st + _n_st] if _dbuf else None,
                False,
            )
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
            n_base_fn=_xw_n_base,
            **({"lc_wave": _lc_wave_v} if spec.ws_lc else {}),
            **({"gred": (_xg_idx, b.to_sgpr_u32(warp_id))} if spec.ws_gred else {}),
            **({"replica_sel": _z_virtual} if _z_virtual is not None else {}),
            # ws_store: one slab per (logical) slice, whatever the grid remap.
            **(
                {"replica_sel": slice_id}
                if spec.ws_store and _z_virtual is None
                else {}
            ),
            **(
                {
                    "fused": dict(
                        flags=sk_flags,
                        tile=b.to_sgpr_u32(
                            b.add(
                                b.mul(
                                    b.div(block_m_off_v, b.const_i32(block_m)),
                                    p_num_pid_n,
                                ),
                                b.div(block_n_off_v, b.const_i32(block_n)),
                            )
                        ),
                        ks_count=_ks_count_param,
                        tid=tid,
                        smem=wsf_smem,
                        dw_rsrc=dw_rsrc,
                    )
                }
                if spec.ws_fuse
                else {}
            ),
            **(
                {
                    "tree": dict(
                        flags=sk_flags,
                        tile=b.to_sgpr_u32(
                            b.add(
                                b.mul(
                                    b.div(block_m_off_v, b.const_i32(block_m)),
                                    p_num_pid_n,
                                ),
                                b.div(block_n_off_v, b.const_i32(block_n)),
                            )
                        ),
                        tiles=b.to_sgpr_u32(b.mul(p_num_pid_m, p_num_pid_n)),
                        ks_count=_ks_count_param,
                        item=b.to_sgpr_u32(slice_id),
                        tid=tid,
                        smem=wsf_smem,
                    )
                }
                if spec.ws_tree
                else {}
            ),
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
            b,
            spec,
            final_accs,
            grid,
            dw_rsrc,
            params,
            group=group_v,
            **(
                {"quad_xpose": (lane, block_m_off_v, block_n_off_v)}
                if spec.epi_quad_xpose
                else {}
            ),
            **(
                {"fast_store": (lane, block_m_off_v, block_n_off_v)}
                if spec.epi_store_fast
                else {}
            ),
        )

    return b.kernel


# ---------------------------------------------------------------------
# Epilogues
# ---------------------------------------------------------------------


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
    quad_xpose=None,
    fast_store=None,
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

    if quad_xpose is not None:
        _emit_wgrad_quad_xpose_store(
            b, spec, accs, grid, dw_rsrc, params, dw_addr, *quad_xpose
        )
        return

    def _generic():
        DirectEpilogue(atom=spec.atom, grid=grid, out_dtype=spec.data.dtype_d).store(
            b,
            accs=accs,
            addr_fn=dw_addr,
            d_rsrc=dw_rsrc,
            bounds=_grid_mn_runtime(b, spec, params),
        )

    if fast_store is not None:
        _emit_wgrad_fast_store(
            b, spec, accs, grid, dw_rsrc, params, *fast_store, _generic
        )
        return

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
    n_base_fn=None,
    fused: Optional[dict] = None,
    lc_wave: Optional[Value] = None,
    gred: Optional[Tuple[Value, Value]] = None,
    tree: Optional[dict] = None,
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

    if fused is not None:

        def _elems(opaque_lane=False):
            # Emitted where it is consumed. ``opaque_lane``: the lane id goes
            # through a v_mov the compiler cannot see through, so the second
            # pass recomputes its coordinates instead of keeping the first
            # pass's live across the handshake.
            if opaque_lane:
                ln = b.inline_asm("v_mov_b32 $0, $1", "=v,v", [lane], I32)
                p2 = [b.div(ln, c_nlane), b.mod(ln, c_nlane)]
                rows, cols = [], []
                for i in range(c_per_lane):
                    ys = [b.const_i32(i // kc_m1), b.const_i32(i % kc_m1)]
                    x_row, x_col = c_dist.calculate_x(b, ys=ys, ps=[p2])
                    rows.append(x_row)
                    cols.append(x_col)
            else:
                rows, cols = rows_, cols_
            flat = 0
            for mi in range(mfmas_m):
                atom_m_base = b.add(
                    block_warp_m_off, b.const_i32(mi * spec.warp_tile_m)
                )
                for ni in range(mfmas_n):
                    acc = accs[flat]
                    flat += 1
                    if n_base_fn is not None:
                        atom_n_base = n_base_fn(ni)
                    else:
                        atom_n_base = b.add(
                            block_warp_n_off, b.const_i32(ni * spec.warp_tile_n)
                        )
                    for i in range(c_per_lane):
                        yield (
                            b.add(atom_m_base, rows[i]),
                            b.add(atom_n_base, cols[i]),
                            b.vec_extract(acc, i),
                        )

        rows_, cols_ = rows, cols
        _emit_ws_fused_reduction(b, spec, _elems, wg_M_v, wg_N_v, ws_ptr, fused)
        return

    if spec.ws_tree and tree is not None and gm == 1:
        els = []
        flat = 0
        for mi in range(mfmas_m):
            atom_m_base = b.add(block_warp_m_off, b.const_i32(mi * spec.warp_tile_m))
            for ni in range(mfmas_n):
                acc = accs[flat]
                flat += 1
                if n_base_fn is not None:
                    atom_n_base = n_base_fn(ni)
                else:
                    atom_n_base = b.add(
                        block_warp_n_off, b.const_i32(ni * spec.warp_tile_n)
                    )
                for i in range(c_per_lane):
                    els.append(
                        (
                            b.add(atom_m_base, rows[i]),
                            b.add(atom_n_base, cols[i]),
                            b.vec_extract(acc, i),
                        )
                    )
        _emit_ws_tree_reduction(b, spec, els, wg_M_v, wg_N_v, ws_ptr, tree)
        return

    if spec.ws_gred and gred is not None and gm == 1:
        _emit_ws_gred_atomics(
            b,
            spec,
            accs,
            rows,
            cols,
            gred,
            block_warp_m_off,
            block_warp_n_off,
            n_base_fn,
            wg_M_v,
            wg_N_v,
            ws_ptr,
            slab_off,
            c_per_lane,
        )
        return
    if spec.ws_lc and lc_wave is not None and n_base_fn is not None and gm == 1:
        _emit_ws_lc_atomics(
            b,
            spec,
            accs,
            rows,
            cols,
            lane,
            lc_wave,
            block_warp_m_off,
            n_base_fn,
            wg_M_v,
            wg_N_v,
            ws_ptr,
            slab_off,
        )
        return

    flat = 0
    for mi in range(mfmas_m):
        atom_m_base = b.add(block_warp_m_off, b.const_i32(mi * spec.warp_tile_m))
        for ni in range(mfmas_n):
            acc = accs[flat]
            flat += 1
            if n_base_fn is not None:
                # xwin: the wave's columns are (tap, channel sub-block) atoms.
                atom_n_base = n_base_fn(ni)
            else:
                atom_n_base = b.add(
                    block_warp_n_off, b.const_i32(ni * spec.warp_tile_n)
                )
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
                        if spec.ws_store == 2:
                            b.global_store(
                                ws_ptr, ws_off, b.trunc_f32_to_bf16(val_f32), align=2
                            )
                        elif spec.ws_store:
                            b.global_store(ws_ptr, ws_off, val_f32, align=4)
                        else:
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


def _emit_ws_gred_atomics(
    b: IRBuilder,
    spec: "WgradConvSpec",
    accs,
    rows,
    cols,
    gred,
    block_warp_m_off: Value,
    block_warp_n_off: Value,
    n_base_fn,
    wg_M_v: Value,
    wg_N_v: Value,
    ws_ptr: Value,
    slab_off: Optional[Value],
    c_per_lane: int,
) -> None:
    """WgradConvSpec.ws_gred: pairwise fragment exchange of the two groups.

    Fragments come in pairs (2k, 2k+1); group g keeps 2k+g and sends the
    other to its twin wave (same group-local wave index) of the other group
    through LDS, receives the partner's copy of the one it keeps, adds and
    atomically stores only that one. ``gred`` = (group index, group-local wave
    index), both wave-uniform. Two pairs per chunk; every wave runs every
    barrier."""
    from rocke.core.ir import VectorType

    g_idx, w_loc = gred
    mfmas_n = spec.mfmas_per_warp_n
    n_frag = spec.mfmas_per_warp_m * mfmas_n
    n_w = spec.warp_m * spec.warp_n  # waves per group
    PAIRS = 2  # pairs per chunk
    lds = b.smem_alloc(F32, (2 * n_w * PAIRS * 64, c_per_lane), name_hint="ws_gred")
    lane = None
    is0 = b.cmp_eq(g_idx, b.const_i32(0))
    # flat LDS row of (group, wave, slot, lane)
    lane_v = b.mod(b.thread_id_x(), b.const_i32(64))
    my_row0 = b.mul(
        b.add(b.mul(g_idx, b.const_i32(n_w)), w_loc), b.const_i32(PAIRS * 64)
    )
    pg = b.sub(b.const_i32(1), g_idx)
    pt_row0 = b.mul(b.add(b.mul(pg, b.const_i32(n_w)), w_loc), b.const_i32(PAIRS * 64))

    def _coords(f):
        mi, ni = divmod(f, mfmas_n)
        m0 = b.add(block_warp_m_off, b.const_i32(mi * spec.warp_tile_m))
        if n_base_fn is not None:
            n0 = n_base_fn(ni)
        else:
            n0 = b.add(block_warp_n_off, b.const_i32(ni * spec.warp_tile_n))
        return m0, n0

    for c0 in range(0, n_frag, 2 * PAIRS):
        pairs = [
            (c0 + 2 * j, c0 + 2 * j + 1)
            for j in range(PAIRS)
            if c0 + 2 * j + 1 < n_frag
        ]
        b.sync_lds_only()
        for j, (fa, fb) in enumerate(pairs):
            send = b.select(is0, accs[fb], accs[fa])
            r = b.add(my_row0, b.add(b.const_i32(j * 64), lane_v))
            b.smem_store_vN_f32(lds, [r, b.const_i32(0)], send, c_per_lane)
        b.sync_lds_only()
        for j, (fa, fb) in enumerate(pairs):
            keep = b.select(is0, accs[fa], accs[fb])
            r = b.add(pt_row0, b.add(b.const_i32(j * 64), lane_v))
            recv = b.smem_load_vN_f32(lds, r, b.const_i32(0), n=c_per_lane)
            ma, na = _coords(fa)
            mb, nb = _coords(fb)
            m0 = b.select(is0, ma, mb)
            n0 = b.select(is0, na, nb)
            for i in range(c_per_lane):
                c_m = b.add(m0, rows[i])
                c_n = b.add(n0, cols[i])
                val = b.fadd(b.vec_extract(keep, i), b.vec_extract(recv, i))
                in_bounds = b.land(b.cmp_lt(c_m, wg_M_v), b.cmp_lt(c_n, wg_N_v))
                with b.scf_if(in_bounds):
                    ws_off = b.add(b.mul(c_m, wg_N_v), c_n)
                    if slab_off is not None:
                        ws_off = b.add(slab_off, ws_off)
                    b.global_atomic_add(ws_ptr, ws_off, val)


def _emit_ws_lc_atomics(
    b: IRBuilder,
    spec: "WgradConvSpec",
    accs,
    rows,
    cols,
    lane: Value,
    lc_wave: Value,
    block_warp_m_off: Value,
    n_base_fn,
    wg_M_v: Value,
    wg_N_v: Value,
    ws_ptr: Value,
    slab_off: Optional[Value],
) -> None:
    """WgradConvSpec.ws_lc: lane-contiguous two-stage atomics (xwin).

    Per (16-row atom mi, tap x) the wave's ``n_sub`` 16x16 accumulator tiles
    form a 16 x W block of contiguous dW columns (W = n_sub * 16). It is
    written to a wave-private LDS tile (row stride W + 4) and read back with
    lane l on column l % W of rows l // W + R k (R = 64 / W), so every atomic
    instruction lands on R whole rows of W contiguous floats. The wave's own
    LDS ops are in order, so its private tile needs no barrier between the
    store and the read-back. The tile is a pool allocation that may share
    bytes with the K loop's A/B tiles, though: prefetch_regs=2's loop ends on
    its last MFMA reads without a barrier, so it gets one here, before any wave
    writes the tile (prefetch_regs 1/3 end theirs with one already)."""
    X = spec.xwin
    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n
    n_sub = mfmas_n // X
    W = 16 * n_sub
    R = 64 // W
    S = W + 4
    n_waves = spec.block_size // spec.wave_size
    if spec.prefetch_regs == 2:
        b.sync_lds_only()
    lds = b.smem_alloc(F32, (n_waves * 16, S), name_hint="ws_lc")
    row0 = b.mul(lc_wave, b.const_i32(16))
    rd_col = b.mod(lane, b.const_i32(W))
    rd_row = b.div(lane, b.const_i32(W))
    for mi in range(mfmas_m):
        atom_m_base = b.add(block_warp_m_off, b.const_i32(mi * spec.warp_tile_m))
        for x in range(X):
            for s_ in range(n_sub):
                acc = accs[mi * mfmas_n + x * n_sub + s_]
                for i in range(len(rows)):
                    r = b.add(row0, rows[i])
                    c = b.add(cols[i], b.const_i32(16 * s_)) if s_ else cols[i]
                    b.smem_store_vN(lds, [r, c], b.vec_extract(acc, i), 1)
            c_n = b.add(n_base_fn(x * n_sub), rd_col)
            for k in range(16 // R):
                rr = b.add(rd_row, b.const_i32(R * k)) if k else rd_row
                val = b.vec_extract(
                    b.smem_load_vN_f32(lds, b.add(row0, rr), rd_col, n=1), 0
                )
                c_m = b.add(atom_m_base, rr)
                in_bounds = b.land(b.cmp_lt(c_m, wg_M_v), b.cmp_lt(c_n, wg_N_v))
                with b.scf_if(in_bounds):
                    ws_off = b.add(b.mul(c_m, wg_N_v), c_n)
                    if slab_off is not None:
                        ws_off = b.add(slab_off, ws_off)
                    b.global_atomic_add(ws_ptr, ws_off, val)


def _emit_ws_fused_reduction(
    b: IRBuilder,
    spec: WgradConvSpec,
    elems,
    wg_M_v: Value,
    wg_N_v: Value,
    ws_ptr: Value,
    fz: dict,
) -> None:
    """``WgradConvSpec.ws_fuse``: the split-K reduction in the Stage 1 epilogue.

    ``elems()`` yields the lane's accumulator elements as ``(c_m, c_n, value)``.
    The scratch slab is all zero between launches (cleared once at
    allocation; every launch leaves it zero), and so is the per-(M, N)-tile
    arrival counter ``sk_flags[4 * tile]``. Every slice atomic-adds its
    partial into the slab, drains its atomics (vmcnt 0, barrier) and then
    takes a ticket; the one that draws ticket S-1 knows every partial is in,
    reads the tile back with device-coherent (sc1) loads (chunks of 32, its
    accumulators are dead by then), stores dW, writes the slab back to zero
    with sc1 stores and resets the counter. The slab is only ever touched by
    device-scope atomics and sc1 loads / stores (no L2 write-back /
    invalidate fence), and nothing waits.
    """
    flags = fz["flags"]
    tid = fz["tid"]
    smem = fz["smem"]
    dw_rsrc = fz["dw_rsrc"]
    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    f_zero = b.const_f32(0.0)
    oob = b.const_i32((1 << 31) - 1)
    c_eb = b.const_i32(4 if spec.data.dtype_d == "fp32" else 2)

    # Branch-free per element: an out-of-bounds element adds 0.0 at slot 0
    # (harmless) and its dW store goes to the buffer's OOB sentinel. Slot 0 is
    # tile (0, 0)'s first element, which that tile may still be accumulating,
    # so the final reader's zeroing store is predicated on the element being
    # in bounds.
    def _el(opaque=False):
        for c_m, c_n, v in elems(opaque):
            ok = b.land(b.cmp_lt(c_m, wg_M_v), b.cmp_lt(c_n, wg_N_v))
            off = b.add(b.mul(c_m, wg_N_v), c_n)
            yield ok, b.select(ok, off, c0), off, v

    for ok, soff, _, v in _el():
        b.global_atomic_add(ws_ptr, soff, b.select(ok, v, f_zero))
    b.s_waitcnt(vmcnt=0)
    b.sync()
    i_cnt = b.to_sgpr_u32(b.mul(fz["tile"], b.const_i32(4)))
    with b.scf_if(b.cmp_eq(tid, c0)):
        tk = b.global_atomic_add(flags, i_cnt, c1)
        b.smem_store_vN(smem, [c0], tk, 1)
    b.sync()
    ticket = b.to_sgpr_u32(b.vec_extract(b.smem_load_vN(smem, c0, dtype=I32, n=1), 0))

    def _store_dw(safe, tot):
        if spec.data.dtype_d == "fp32":
            b.buffer_store_f32(dw_rsrc, safe, c0, tot)
        elif spec.data.dtype_d == "bf16":
            b.buffer_store_bf16(dw_rsrc, safe, c0, b.trunc_f32_to_bf16(tot))
        else:
            b.buffer_store_f16(dw_rsrc, safe, c0, b.trunc_f32_to_f16(tot))

    c4 = b.const_i32(4)

    def _fold_chunk(chunk):
        # Device-coherent (sc1) loads, which the slab's atomics are visible
        # to without an L2 invalidate. Inline asm, so the counter wait is
        # explicit: one asm drains vmcnt and re-defines every loaded value.
        ptrs = [b.global_ptr_add(ws_ptr, b.mul(soff, c4)) for soff, _, _ in chunk]
        raw = [
            b.inline_asm("global_load_dword $0, $1, off sc1", "=v,v", [pt], F32)
            for pt in ptrs
        ]
        n = len(raw)
        parts = b.inline_asm_multi(
            "s_waitcnt vmcnt(0)",
            ",".join(["=v"] * n + [str(k) for k in range(n)]),
            raw,
            result_types=[F32] * n,
        )
        for (soff, safe, ok), pt, part in zip(chunk, ptrs, parts):
            _store_dw(safe, part)
            with b.scf_if(ok):
                b.inline_asm(
                    "global_store_dword $0, $1, off sc1", "v,v", [pt, f_zero], None
                )

    with b.scf_if(b.cmp_eq(ticket, b.sub(fz["ks_count"], c1))):
        chunk = []
        for ok, soff, off, _ in _el(True):
            chunk.append((soff, b.select(ok, b.mul(off, c_eb), oob), ok))
            if len(chunk) == _WS_FUSE_CHUNK:
                _fold_chunk(chunk)
                chunk = []
        if chunk:
            _fold_chunk(chunk)
        with b.scf_if(b.cmp_eq(tid, c0)):
            b.global_flag_store(flags, i_cnt, c0, ordering="monotonic")


_WS_FUSE_CHUNK = 32


def wgrad_ws_tree_slabs(split_k: int, levels: int) -> Tuple[int, int]:
    """``(scratch slabs, Stage 2 slabs)`` of a ws_tree launch at ``split_k``:
    level l's region holds ceil(S / 2^l) slabs (l = 0..L), the last one the
    slabs Stage 2 folds; they follow each other in the scratch."""
    n, total = int(split_k), 0
    for _ in range(levels):
        total += n
        n = -(-n // 2)
    return total + n, n


def wgrad_ws_tree_flags(split_k: int, levels: int, tiles: int) -> int:
    """i32 counters a ws_tree launch needs (zeroed once; they reset themselves)."""
    return max(1, levels) * max(1, -(-int(split_k) // 2)) * max(1, tiles)


def _emit_ws_tree_reduction(b, spec, els, wg_M_v, wg_N_v, ws_ptr, tz) -> None:
    """``WgradConvSpec.ws_tree``: see the field. ``els`` = (c_m, c_n, value)."""
    flags, tid, smem = tz["flags"], tz["tid"], tz["smem"]
    c0, c1, c4 = b.const_i32(0), b.const_i32(1), b.const_i32(4)
    slab = b.mul(wg_M_v, wg_N_v)
    oks, offs, safes = [], [], []
    for c_m, c_n, _ in els:
        ok = b.land(b.cmp_lt(c_m, wg_M_v), b.cmp_lt(c_n, wg_N_v))
        off = b.add(b.mul(c_m, wg_N_v), c_n)
        oks.append(ok)
        offs.append(off)
        safes.append(b.select(ok, off, c0))
    L = spec.ws_tree
    n_pairs_max = b.div(b.add(tz["ks_count"], c1), b.const_i32(2))

    def _store_sc1(base, vals):
        for ok, off, v in zip(oks, offs, vals):
            with b.scf_if(ok):
                pt = b.global_ptr_add(ws_ptr, b.mul(b.add(base, off), c4))
                b.inline_asm("global_store_dword $0, $1, off sc1", "v,v", [pt, v], None)

    def _load_sc1(base):
        out = []
        for k in range(0, len(safes), _WS_FUSE_CHUNK):
            ptrs = [
                b.global_ptr_add(ws_ptr, b.mul(b.add(base, sf), c4))
                for sf in safes[k : k + _WS_FUSE_CHUNK]
            ]
            raw = [
                b.inline_asm("global_load_dword $0, $1, off sc1", "=v,v", [pt], F32)
                for pt in ptrs
            ]
            n = len(raw)
            out += b.inline_asm_multi(
                "s_waitcnt vmcnt(0)",
                ",".join(["=v"] * n + [str(q) for q in range(n)]),
                raw,
                result_types=[F32] * n,
            )
        return out

    def _level(lv, item, vals, base, n):
        if lv == L:
            for ok, off, v in zip(oks, offs, vals):
                with b.scf_if(ok):
                    b.global_store(
                        ws_ptr, b.add(b.add(base, b.mul(item, slab)), off), v, align=4
                    )
            return
        partner = b.xor(item, c1)
        alone = b.cmp_ge(partner, n)
        _store_sc1(b.add(base, b.mul(item, slab)), vals)
        b.s_waitcnt(vmcnt=0)
        b.sync()
        node = b.div(item, b.const_i32(2))
        cidx = b.to_sgpr_u32(
            b.add(
                b.mul(b.add(b.mul(b.const_i32(lv), n_pairs_max), node), tz["tiles"]),
                tz["tile"],
            )
        )
        with b.scf_if(b.land(b.cmp_eq(tid, c0), b.lnot(alone))):
            tk = b.global_atomic_add(flags, cidx, c1)
            b.smem_store_vN(smem, [c0], tk, 1)
        b.sync()
        ticket = b.to_sgpr_u32(
            b.vec_extract(b.smem_load_vN(smem, c0, dtype=I32, n=1), 0)
        )
        go = b.lor(alone, b.cmp_eq(ticket, c1))
        with b.scf_if(go):
            with b.scf_if(b.land(b.cmp_eq(tid, c0), b.cmp_lt(partner, n))):
                b.global_flag_store(flags, cidx, c0, ordering="monotonic")
            # alone: read our own slot back (valid memory), keep our value
            pv = _load_sc1(b.add(base, b.mul(b.select(alone, item, partner), slab)))
            new = [b.select(alone, v, b.fadd(v, q)) for v, q in zip(vals, pv)]
            _level(
                lv + 1,
                b.div(item, b.const_i32(2)),
                new,
                b.add(base, b.mul(n, slab)),
                b.div(b.add(n, c1), b.const_i32(2)),
            )

    _level(0, tz["item"], [v for _, _, v in els], c0, tz["ks_count"])


def _emit_wgrad_quad_xpose_store(
    b: IRBuilder,
    spec: WgradConvSpec,
    accs: Sequence[Value],
    grid: WarpGrid,
    dw_rsrc: Value,
    params: Dict[str, Value],
    dw_addr,
    lane: Value,
    block_m_off: Value,
    block_n_off: Value,
) -> None:
    """``WgradConvSpec.epi_quad_xpose``: 8-byte dW stores after a quad transpose.

    Atom layout: lane l, slot i holds C[4*(l/16) + i][l % 16]. Within a quad
    (q = l % 4) the lanes hold four consecutive columns of the same four rows;
    after the transpose lane q holds row 4*(l/16) + q, columns (l % 16) & ~3
    .. +3 (the cast to 16 bits happens first, so two dwords move per lane).
    """
    from rocke.core.ir import VectorType

    c0 = b.const_i32(0)
    _dt = BF16 if spec.data.dtype_d == "bf16" else F16
    q_hi = b.cmp_ne(b.land(lane, b.const_i32(2)), c0)
    q_odd = b.cmp_ne(b.land(lane, b.const_i32(1)), c0)
    sel_s = b.select(q_odd, b.const_i32(0x05040100), b.const_i32(0x07060302))
    sel_o0 = b.select(q_odd, b.const_i32(0x03020504), b.const_i32(0x05040100))
    sel_o1 = b.select(q_odd, b.const_i32(0x03020706), b.const_i32(0x07060100))
    row_in = b.add(
        b.mul(b.div(lane, b.const_i32(16)), b.const_i32(4)),
        b.land(lane, b.const_i32(3)),
    )
    col_in = b.land(lane, b.const_i32(12))
    m_base = b.add(b.add(block_m_off, grid.warp_m_off(b)), row_in)
    n_base = b.add(b.add(block_n_off, grid.warp_n_off(b)), col_in)
    bound_m, bound_n = _grid_mn_runtime(b, spec, params)
    c_eb = b.const_i32(2)
    oob = b.const_i32((1 << 31) - 1)
    wt2 = VectorType(I32, 2)
    mfmas_m, mfmas_n = spec.mfmas_per_warp_m, spec.mfmas_per_warp_n
    for mi in range(mfmas_m):
        m_val = b.add(m_base, b.const_i32(mi * 16))
        m_ok = b.cmp_lt(m_val, bound_m)
        for ni in range(mfmas_n):
            acc = accs[mi * mfmas_n + ni]
            w = b.vec_bitcast(b.vec_cast_f32_to(acc, _dt), wt2)
            w0 = b.vec_extract(w, 0)  # rows 0, 1
            w1 = b.vec_extract(w, 1)  # rows 2, 3
            snd = b.select(q_hi, w0, w1)
            rcv = b.dpp_xor(snd, 2)
            a_ = b.select(q_hi, rcv, w0)
            bv = b.select(q_hi, w1, rcv)
            t_ = b.dpp_xor(b.perm_b32(bv, a_, sel_s), 1)
            o0 = b.perm_b32(t_, a_, sel_o0)
            o1 = b.perm_b32(t_, bv, sel_o1)
            n_val = b.add(n_base, b.const_i32(16 * ni))
            off, valid = dw_addr(b, m_val, n_val)
            ok = b.land(m_ok, b.cmp_le(b.add(n_val, b.const_i32(4)), bound_n))
            if valid is not None:
                ok = b.land(ok, valid)
            safe = b.select(ok, b.mul(off, c_eb), oob)
            v = b.vec_bitcast(b.vec_pack([o0, o1], I32), VectorType(_dt, 4))
            if _dt == BF16:
                b.buffer_store_vN_bf16(dw_rsrc, safe, c0, v, 2)
            else:
                b.buffer_store_vN_f16(dw_rsrc, safe, c0, v, 2)


def _emit_wgrad_fast_store(
    b: IRBuilder,
    spec: WgradConvSpec,
    accs: Sequence[Value],
    grid: WarpGrid,
    dw_rsrc: Value,
    params: Dict[str, Value],
    lane: Value,
    block_m_off: Value,
    block_n_off: Value,
    generic,
) -> None:
    """``WgradConvSpec.epi_store_fast``: the in-bounds dense-dW store.

    16x16x16 atom layout: lane l, slot i holds C[4 (l / 16) + i][l % 16].
    With dW dense KZYXC the element (m, n) sits at m * wg_N + n, so a lane's
    stores are one lane-constant voffset (its row-in-atom / column) plus a
    uniform soffset per (atom row, slot) and a constant per atom column --
    no per-element compares or descriptor decode. Taken when the whole tile
    is in bounds and the strides are the dense ones (both uniform); every
    other tile runs ``generic``."""
    p = spec.problem
    c0 = b.const_i32(0)
    wg_M, wg_N = params["p_wg_M"], params["p_wg_N"]
    p_C, p_X = params["p_C"], params["p_X"]
    s_x, s_y, s_k = (
        params["p_dW_stride_x"],
        params["p_dW_stride_y"],
        params["p_dW_stride_k"],
    )
    dense = b.land(b.cmp_eq(s_x, p_C), b.cmp_eq(s_y, b.mul(p_X, p_C)))
    if p.is_3d:
        dense = b.land(
            dense, b.cmp_eq(params["p_dW_stride_z"], b.mul(params["p_Y"], s_y))
        )
    dense = b.land(dense, b.cmp_eq(s_k, wg_N))
    dense = b.land(dense, b.cmp_eq(params["p_groups"], b.const_i32(1)))
    inb = b.land(
        b.cmp_le(b.add(block_m_off, b.const_i32(spec.tile_m)), wg_M),
        b.cmp_le(b.add(block_n_off, b.const_i32(spec.tile_n)), wg_N),
    )
    c_eb = b.const_i32(2)
    with b.scf_if_else(b.land(dense, inb)) as (f_ctx, g_ctx):
        with f_ctx:
            m_lane = b.add(
                grid.warp_m_off(b), b.mul(b.div(lane, b.const_i32(16)), b.const_i32(4))
            )
            n_lane = b.add(grid.warp_n_off(b), b.land(lane, b.const_i32(15)))
            v_off = b.mul(b.add(b.mul(m_lane, wg_N), n_lane), c_eb)
            row_b = b.mul(wg_N, c_eb)
            s_base = b.mul(b.add(b.mul(block_m_off, wg_N), block_n_off), c_eb)
            mfmas_m, mfmas_n = spec.mfmas_per_warp_m, spec.mfmas_per_warp_n
            for mi in range(mfmas_m):
                for i in range(4):
                    s_row = b.add(s_base, b.mul(row_b, b.const_i32(mi * 16 + i)))
                    for ni in range(mfmas_n):
                        v = b.vec_extract(accs[mi * mfmas_n + ni], i)
                        s_off = b.add(s_row, b.const_i32(ni * 16 * 2))
                        if spec.data.dtype_d == "bf16":
                            b.buffer_store_bf16(
                                dw_rsrc, v_off, s_off, b.trunc_f32_to_bf16(v)
                            )
                        else:
                            b.buffer_store_f16(
                                dw_rsrc, v_off, s_off, b.trunc_f32_to_f16(v)
                            )
        with g_ctx:
            generic()
