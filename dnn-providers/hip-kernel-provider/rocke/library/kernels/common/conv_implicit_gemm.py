# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Implicit-GEMM convolution kernel instance (NHWC × KYXC -> NHWK).

This is the standard implicit-GEMM convolution problem authored entirely
through the rocke IR + coordinate-transform DAG. It mirrors how CK
Tile expresses convolution (`tensor_descriptor` with
`unmerge_transform` for `(m -> n, ho, wo)`, `embed_transform` for
`(ho, y -> hi)`, and `pad_transform` for boundary checks), and the
GEMM body is the same compv4-style pipeline we use for square GEMM
in `gemm_universal.py`. The only kernel-authoring change vs GEMM is
how the A tile's address is computed.

Authoring style (this is what the kernel writer types):

    spec = ImplicitGemmConvSpec(
        problem=ConvProblem(N=8, Hi=56, Wi=56, C=64,
                            K=64, Y=3, X=3,
                            sH=1, sW=1, pH=1, pW=1, dH=1, dW=1),
        tile_m=64, tile_n=64, tile_k=64,
        warp_m=2, warp_n=2,
        warp_tile_m=32, warp_tile_n=32, warp_tile_k=16,
    )
    kernel = build_implicit_gemm_conv(spec)

Internally, A's per-element address is computed via a transform DAG:

    A_desc = TensorDescriptor.naive('A', [N, Hi, Wi, C], coord_names=
        ['n', 'hi', 'wi', 'c'])
        .transform(unmerge('m', into=['n','ho','wo'], dims=[N,Ho,Wo]))
        .transform(embed(['ho','y'], 'hi', strides=(sH,dH), offset=-pH,
                          lo=0, hi=Hi))
        .transform(embed(['wo','x'], 'wi', strides=(sW,dW), offset=-pW,
                          lo=0, hi=Wi))
        .transform(unmerge('k', into=['y','x','c'], dims=[Y,X,C]))

At every per-thread A-tile load we call `A_desc.offset(b, m=m_val,
k=k_val)` which emits the bounds-checked NHWC offset for that
implicit-GEMM (m, k) point — the same SSA dataflow a hand-written
implicit-GEMM kernel would compute.

B (KYXC weight) and D (NHWK output) use naive descriptors with extra
`unmerge` transforms for the output store (so the epilogue can write
NHWK from MFMA's (m_in_tile, n_in_tile) layout).

Target: CK Tile's `cktile_fixed_lean` reference for this shape
(`N=8, Hi=Wi=56, C=K=64, Y=X=3`) reaches ~250 TFLOPS in CUDA-graph
mode. We aim to beat that on the same shape.

Shared dataclasses and low-level helpers live in
:mod:`._conv_implicit_gemm_common` (underscore-prefixed, internal).
This module re-exports the shared helpers to keep existing callers stable.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace as dc_replace
from typing import Callable, List, Optional, Sequence, Tuple

from rocke.core.ir import (
    F32,
    I32,
    IRBuilder,
    KernelDef,
    PtrType,
    Type,
    Value,
)
from rocke.helpers.atoms import MfmaAtom, mfma_atom
from rocke.helpers.asm import lds_barrier_keep_vmem
from rocke.helpers.epilogues import CShuffleEpilogue, DirectEpilogue
from rocke.helpers.geometry import WarpGrid
from rocke.helpers.layouts import LdsLayout
from rocke.helpers.loads import (
    AsyncTileLoader,
    CoalescedTileLoader,
    lds_col_xor_params,
)
from rocke.helpers.mfma_gemm_inner import decode_mfma_lanes
from rocke.helpers.pipeline import SoftwarePipeline
from rocke.helpers.schedule import SchedulePolicy
from rocke.helpers.spec import require_annotated_bool_fields, require_int_fields
from rocke.helpers.tensor_view import (
    make_buffer_resource,
)
from rocke.helpers.transforms import (
    TensorDescriptor,
    pad,
    unmerge_magic,
)
from kernels.common.conv_abi import conv_fwd_problem_block
from kernels.common.conv_fwd_split_k_reduce import FwdSplitKReduceSpec
from kernels.common.launch_limits import HIP_GRID_YZ_MAX
from kernels.common._conv_implicit_gemm_common import (  # noqa: F401 — re-exported for callers
    ConvAccumulatorEpilogue,
    ConvDataSpec,
    ConvProblem,
    _apply_accumulator_epilogue,
    _choose_load_vec_for,
    coalesced_load_reason,
    vector_width_reason,
    _emit_frag_smem_load,
    _emit_mfma,
    _emit_smem_load,
    _ir_dtype,
    _smem_dtype_for,
    _TF32_LDS_LOAD_MAX,
    _load_mma_operand,
    _mfma_issues_per_mma,
    _tf32_mfma_reason,
    _build_wavelet_loaders,
    compute_wavelet_epi_barriers,
    PGR_MAX_STAGED_CHUNKS,
    dtl_arch_reason,
    emit_param_block,
    emit_direct_epilogue_wmma,
    emit_prefetch_global_regs_kloop,
    emit_wavelet_kloop_dynamic,
    make_a_descriptor,
    make_a_descriptor_dynamic,
    make_b_descriptor_dynamic,
    make_d_descriptor_dynamic,
    magic_divmod,
    mul_u24,
)


def _choose_load_vec(spec: ImplicitGemmConvSpec) -> int:
    """Thin shim keeping the forward-conv call sites unchanged."""
    return _choose_load_vec_for(
        spec.tile_m, spec.tile_n, spec.tile_k, spec.block_size, spec.data.dtype_a
    )


def _sync_load_vecs(spec: "ImplicitGemmConvSpec") -> Tuple[int, int]:
    """``(load_vec_a, load_vec_b)`` of the sync (CoalescedTileLoader) path.

    An explicit ``vector_size_a`` / ``vector_size_b`` is used verbatim;
    otherwise the per-group channel default, clamped by the tile-geometry
    maximum so the loader's ``(tile_rows * tile_cols / vec) % block_size == 0``
    invariant holds (e.g. when tile_n is small relative to block_size). Shared
    by the builder and :func:`is_valid_spec`, which rejects an explicit width
    that breaks that invariant.

    Under ``group_merge`` the defaults come from the *merged* problem: on
    depthwise that reads (Gm, Gm) instead of (1, 1), so A's default goes from 1
    to min(Gm, 8) -- the merged A tile really does address Gm consecutive NHWC
    channels, because the merged group's ``c_in_group`` axis *is* the group
    index and NHWC stores groups contiguously. B is the exception, see below.
    """
    p = spec.merged_problem
    _def_vec_a, _def_vec_b, _ = ImplicitGemmConvSpec.default_vector_sizes(
        p.cpg, p.kpg, spec.data.dtype_a
    )
    _tile_vec = _choose_load_vec(spec)
    _def_vec_a = min(_def_vec_a, _tile_vec)
    _def_vec_b = min(_def_vec_b, _tile_vec)
    if spec.group_merge > 1:
        # B does NOT widen under merge, and taking the (Gm, Gm) default above
        # would be actively wrong. The merged B tile is only 1/Gm dense: along
        # the reduction axis consecutive ``k_gemm`` differ in the merged group
        # ``g_k``, and all but the diagonal one are masked off. A vector load
        # would fetch a whole run under a single predicate, so it cannot express
        # a per-element mask -- it would either drop the one valid element or
        # keep Gm-1 invalid ones. Weights are negligible for depthwise (K*Y*X
        # elements against N*H*W*C of activations), so scalar B costs nothing.
        _def_vec_b = 1
    load_vec_a = spec.vector_size_a if spec.vector_size_a is not None else _def_vec_a
    load_vec_b = spec.vector_size_b if spec.vector_size_b is not None else _def_vec_b
    return load_vec_a, load_vec_b


def is_fwd_patch_problem(p: ConvProblem) -> bool:
    """Can a ``patch`` forward kernel run ``p`` (the launched, width-folded problem)?

    A patch embedding folded to a one-column filter: 2-D, ungrouped, no
    padding or dilation, ``X == 1`` and ``sH >= Y``. Every tap of every output
    pixel is then inside the image and a filter row is ``C`` contiguous input
    elements. A pointwise problem (1x1, stride 1) has its own flat path.
    """
    return (
        not p.is_3d
        and p.groups == 1
        and not p.is_pointwise
        and p.X == 1
        and p.pH == 0
        and p.pW == 0
        and p.dH == 1
        and p.dW == 1
        and p.sH >= p.Y
    )


def _fwd_patch_conflict(spec: "ImplicitGemmConvSpec") -> str:
    """Why ``spec.patch`` cannot be honoured, or ``""`` if it can."""
    if not spec.patch:
        return ""
    if spec.group_merge > 1:
        return "patch serves ungrouped problems only (group_merge > 1)"
    if spec.split_k > 1 or spec.split_k_cluster:
        return "patch is not built with split-K"
    if spec.pipeline == "wavelet":
        return "patch is not supported with pipeline='wavelet'"
    if not is_fwd_patch_problem(spec.problem):
        return (
            "patch serves width-folded patch embeddings only (2-D, ungrouped, "
            "X == 1, no padding or dilation, sH >= Y)"
        )
    return ""


def _fwd_dtl_conflict(spec: "ImplicitGemmConvSpec", arch: Optional[str] = None) -> str:
    """Why ``spec.dtl`` cannot be honoured (on ``arch``, if given), or ``""``."""
    if not spec.dtl:
        return ""
    if not spec.patch:
        return "dtl is built on the patch GEMM only"
    if spec.async_dma or spec.unroll_k or spec.prefetch_global_regs:
        return "dtl has its own K loop (no async_dma / unroll_k / pgr)"
    if spec.split_k > 1 or spec.pipeline == "wavelet" or spec.wave_size != 64:
        return "dtl: no split-K, no wavelet, wave64 only"
    if spec.data.dtype_a not in ("fp16", "bf16") or spec.lds_k_pad not in (None, 0):
        return "dtl: 16-bit operands, packed LDS tiles"
    if spec.lds_layout is not None:
        return "dtl: the DMA writes packed rows, so an explicit lds_layout is refused"
    if spec.problem.C % 8:
        return (
            "dtl: C must be divisible by 8 (a 16-byte chunk may not cross a filter row)"
        )
    # Any power-of-two chunks per row works: the swizzle XORs the chunk with
    # r & (min(cpr, 8) - 1), so with cpr < 8 a slot still stays in its row.
    cpr = spec.tile_k // 8
    if spec.tile_k % 8 or cpr & (cpr - 1):
        return "dtl: tile_k / 8 must be a power of two"
    for rows in (spec.tile_m, spec.tile_n):
        if (rows * cpr) % spec.block_size:
            return "dtl: a tile must be whole passes of 16-byte chunks"
    return dtl_arch_reason(arch)


def _fwd_prefetch_global_regs_conflict(spec: "ImplicitGemmConvSpec") -> str:
    """Why ``spec.prefetch_global_regs`` cannot be honoured, or ``""`` if it can.

    The flag rewrites the plain single-buffer synchronous K loop. The
    async_dma ping-pong, the unroll_k double-buffered loop and the wavelet
    load/math split are separate bodies that never reach it, so accepting the
    flag there would only rename a kernel whose code it does not change.
    Shared by ``validate`` and ``is_valid_spec`` so the hard and soft gates
    cannot drift apart; the wgrad twin is
    ``conv_implicit_gemm_wgrad._prefetch_global_regs_conflict``.
    """
    if not spec.prefetch_global_regs:
        return ""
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
    if spec.pipeline == "wavelet":
        return (
            "prefetch_global_regs is not supported with pipeline='wavelet': the "
            "load waves have their own K loop"
        )
    try:
        vecs = _sync_load_vecs(spec)
    except ValueError:
        # No usable load width at all; is_valid_spec reports that itself.
        return ""
    threads = spec.block_size
    for operand, rows, vec in zip("AB", (spec.tile_m, spec.tile_n), vecs):
        if vec < 1:
            continue
        n = rows * spec.tile_k // (vec * threads)
        if n > PGR_MAX_STAGED_CHUNKS:
            return (
                f"prefetch_global_regs carries at most {PGR_MAX_STAGED_CHUNKS} "
                f"global loads per thread per operand; the {operand} tile "
                f"needs {n} (use a wider vector or a smaller tile)"
            )
    return ""


@dataclass(frozen=True)
class ImplicitGemmConvSpec:
    """One concrete implicit-GEMM convolution kernel configuration.

    The geometry conventions match `gemm_universal.UniversalGemmSpec`:
      - `tile_m x tile_n x tile_k` is the per-block tile.
      - `warp_m x warp_n` is the warp grid.
      - `warp_tile_m x warp_tile_n x warp_tile_k` is the MFMA atom.

    Pipeline options (mirror CK's compv4 family):
      - `pipeline="mem"`      : single-buffer LDS, no scheduler hints
      - `pipeline="compv3"`   : single-buffer LDS + sched_group_barrier
                                interleave hints (overlap MFMA/DS_read)
      - `pipeline="compv4"`   : double-buffer LDS (ping-pong A_smem/B_smem)
                                + sched hints + s_setprio to push the K-loop
                                into compute steady state
      - `pipeline="wavelet"`  : load/math wave specialization (CK Tile PR
                                #8009). **gfx1250/WMMA only** — rejected by
                                ``is_valid_spec`` on MFMA/CDNA targets.
                                Appends ``num_load_waves`` extra waves to
                                the workgroup; those waves handle all
                                DRAM→LDS transfers while the standard
                                warp_m × warp_n waves run WMMA exclusively.
                                Single-buffer LDS shared by both roles.
                                Uses scf_if_else (LLVM br i1); separate
                                VMEM/WMMA issue slots provide hardware
                                concurrency without exec-masking.
    Epilogue options:
      - `epilogue="default"`  : per-lane scalar dtype_d stores via the D
                                descriptor; correctness-first.
      - `epilogue="cshuffle"` : LDS-stage the accumulators in MFMA layout,
                                then re-read in coalesced (row-major)
                                layout for wide-vector global stores
                                (runbook §9.3 — the single largest perf
                                lever once the K loop is bandwidth-bound).

    Memory-pipeline options:
      - `async_dma=False`     : (default) classic
                                `buffer_load_vN_f16 -> register ->
                                smem_store_vN_f16` path. Adds K-padded
                                LDS (`K_pad = block_k + 8`) to avoid
                                ds_read bank conflicts.
      - `async_dma=True`      : direct DRAM->LDS via
                                `raw_ptr_buffer_load_lds` (runbook §6.3).
                                The intrinsic writes lane-contiguous LDS,
                                so the LDS layout must be plain
                                `[block_m, block_k]` (no K-pad). Consumers
                                still emit standard 2D ds_reads; LDS
                                bank-conflict avoidance moves into the
                                consumer's address arithmetic (XOR
                                swizzle) if it becomes the next
                                bottleneck. Place `s_waitcnt(vmcnt=0)`
                                before the MFMA phase.
      - `lds_k_pad=None`      : default LDS K-stride policy. Sync path
                                uses `+8` when `block_k >= 16`; async
                                path uses `+0` because
                                `raw_ptr_buffer_load_lds` writes a
                                lane-contiguous packed tile. Set this
                                explicitly to tune or isolate LDS bank
                                conflict effects in sweeps.
    """

    problem: ConvProblem
    name: str = "conv_igemm"
    data: ConvDataSpec = field(default_factory=ConvDataSpec)

    tile_m: int = 64
    tile_n: int = 64
    # tile_k=64 + the 32x32x16 atom is the measured-best default on gfx950:
    # for the bake-off shape (N8 C64 K64) it ties the old tk128/16x16x32
    # default, and for compute-bound shapes (e.g. N16 C256 K256) it is ~1.4x
    # faster (619 vs 445 TFLOPS, gfx950). All shipped callers (bake_off,
    # tests, probes, hip_lowering_parity, verify_dsl_docs) already override to
    # this config; the stale tk128/16x16x32 default only penalised callers who
    # relied on the dataclass defaults.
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
    unroll_k: bool = False  # NEW: Clean Python-level K-loop unrolling
    lds_k_pad: Optional[int] = None
    # Per-operand vector widths (elements). ``None`` means auto-select via the
    # shared ``choose_load_vec`` / ``CShuffleEpilogue.from_grid`` heuristics.
    vector_size_a: Optional[int] = None
    vector_size_b: Optional[int] = None
    vector_size_c: Optional[int] = None
    lds_layout: Optional[LdsLayout] = None
    # Chiplet-aware grid swizzle (multi-XCD L2 locality). When True,
    # the kernel flattens its 2D blockIdx into a linear WGID, runs it
    # through ``chiplet_aware_super_tile`` (compile-time variant — conv
    # tile counts are derived from the problem shape so they are known
    # statically), and uses the remapped (pid_m, pid_n) for tile offsets.
    chiplet_swizzle: bool = False
    chiplet_wgm: int = 8
    chiplet_num_xcds: int = 8
    chiplet_chunk_size: int = 64
    # AMDGPU occupancy hint: emits ``amdgpu-waves-per-eu`` on the
    # kernel attribute list. ``None`` keeps the backend's default.
    waves_per_eu: Optional[int] = None
    # P87: K0/K1 split for implicit-GEMM conv. Set ``k0_k1_split=True``
    # to drive :class:`rocke.helpers.loads.CoalescedTileLoader`'s
    # ``inner_dim`` parameter (P33) so the loader processes whole C
    # rows contiguously and the MFMA loop iterates ``kk`` over K1
    # only. ``None`` (default) keeps the legacy flat-K behaviour.
    k0_k1_split: bool = False
    # P86: grouped convolution. ``groups > 1`` uses the descriptor
    # DAG's ``unmerge('group', into=...)`` to recover the per-group
    # `(C/groups, K/groups)` slabs so each group's GEMM stays
    # within its own slab. The implementation mirrors CK Tile's
    # ``GroupedConvolutionForward`` shape; for ``groups == 1`` (the
    # default) the descriptor reduces to the flat-conv form and the
    # kernel emits the same code as before.
    groups: int = 1
    # Static accumulator epilogue used by the gfx950 deep-fusion prototype.
    # It composes simple fp32 VALU transforms directly on MFMA accumulator
    # fragments before the existing direct/cshuffle store path.
    acc_epilogue: ConvAccumulatorEpilogue = ConvAccumulatorEpilogue()
    # cshuffle epilogue LDS aliasing (same knob as UniversalGemmSpec.trait).
    # False (default): the smem-pool packer aliases the cshuffle C tile onto the
    # A/B staging bytes (pool = max(ab, c)) with a step-0 reuse barrier. True:
    # C gets its own LDS bytes (pool = ab + c) and the barrier is elided ->
    # lower small-tile latency, more LDS. Only affects epilogue == "cshuffle".
    cshuffle_no_alias: bool = False
    # Number of extra load waves appended to the workgroup for pipeline="wavelet".
    # Load waves handle all DRAM→LDS transfers; math waves (warp_m × warp_n) handle
    # LDS reads + MFMA only. The launch block size becomes
    # block_size + num_load_waves * wave_size. Ignored for all other pipelines.
    num_load_waves: int = 4

    # Number of conv groups a single workgroup computes ("Gm"; CK calls it
    # NumGroupsToMerge). 1 is grid-per-group, the historical behaviour.
    #
    # A depthwise group has cpg == kpg == 1, so its per-group forward GEMM is
    # (N*Ho*Wo) x 1 x (Y*X) over single channels of an NHWC tensor. The free
    # axis (GEMM-N = kpg) is one element wide and the stride-1 axis (c) sits
    # *inside* the reduction, so both the A load and the D store degenerate to
    # one element and every MFMA wastes all but one of its N lanes.
    #
    # Merging Gm adjacent groups makes the group index the fastest-varying
    # factor of GEMM-N and GEMM-K:
    #
    #     M      = N*Ho*Wo          (unchanged -- the group does NOT go on M)
    #     N_gemm = Gm               (the GEMM-N index *is* the merged group g_n)
    #     K_gemm = Y*X*Gm           (decodes to (y, x, g_k), g_k innermost)
    #
    # A then reads ``in[n][hi][wi][gm_grp*Gm + k % Gm]`` -- a run of Gm
    # consecutive NHWC channels -- and D writes ``out[n][ho][wo][gm_grp*Gm +
    # g_n]``, likewise contiguous. Only the diagonal ``g_k == g_n`` is real
    # work; the mask rides on the **B (weight) load**, where an invalid element
    # becomes the loader's OOB sentinel and the buffer resource returns a
    # hardware zero. So the off-diagonal costs no memory traffic and the store
    # needs no mask at all -- unlike wgrad (and CK), whose merged output is a
    # diagonal gather. This is why fwd puts Gm on N and K rather than copying
    # wgrad's "Gm on M and N".
    #
    # Total MFMA issue is unchanged vs Gm == 1: grid.z shrinks by Gm exactly as
    # K_gemm grows by Gm. The redundant MACs land in the previously idle N lanes.
    #
    # Default 1 emits no merge-specific IR and keeps the kernel name. (The
    # cshuffle store width derived from kpg is a separate Gm=1 change.)
    group_merge: int = 1

    # Split-K (WMMA; MFMA ``mem`` / ``compv3`` / ``compv4``). ``split_k > 1``
    # builds the split-K binary, not a fixed degree: the degree and the slice
    # width arrive as the ``ks_count`` / ``ks`` kernargs (as in wgrad), so one
    # binary serves every degree and the AOT cache records it as 2. ``-1``
    # (auto) is resolved by the builder through the conv split-K resolver
    # (:func:`resolve_fwd_split_k_spec`) before validation, as for wgrad and
    # dgrad. Every CTA reduces one slice
    # of the [Z*]Y*X*cpg reduction and stores its fp32 partial tile into slab
    # ``slice`` of the ``ws_ptr`` workspace, laid out ``[ks_count][M][K]``;
    # Stage 2 (:mod:`kernels.common.conv_fwd_split_k_reduce`) sums the slabs and
    # casts into D. Every slab element is written by exactly one CTA (a slice
    # past the reduction stores zeros), so the workspace needs no clearing and
    # the result is deterministic. 1 (the default) emits none of this.
    split_k: int = 1
    # Single-launch split-K through a gfx1250 workgroup cluster (0 = off).
    # The ``split_k_cluster`` slices of one output tile form one (1, 1, S)
    # cluster: each stores its fp32 partial tile into its workspace slab as
    # above, then the cluster barrier (cluster-scope release / acquire, no L2
    # writeback) makes the slabs visible and each slice folds 1/S of the
    # tile's rows across the S slabs and stores them cast into D. No Stage 2
    # launch. Bakes the degree: the launch passes ks_count == S.
    split_k_cluster: int = 0
    # Register prefetch in the single-buffer synchronous K loop of the
    # mem / compv3 / compv4 / basic pipelines: tile k+1's global reads are
    # issued right after the barrier that publishes tile k, stay in VGPRs
    # under tile k's MFMAs, and are written to LDS at the top of the next
    # iteration. Both barriers of that loop are LDS-only: a full barrier would
    # also drain the outstanding global reads and serialise them with the
    # MFMAs again. The read issued in the last iteration is never stored.
    # async_dma, unroll_k and the wavelet pipeline have their own K loops and
    # reject it, as does WMMA. The same loop as
    # ``WgradConvSpec.prefetch_global_regs`` (both builders emit it through
    # ``emit_prefetch_global_regs_kloop``); tagged ``pgr``.
    #
    # Default False: strictly additive, so every existing config emits
    # byte-identical IR and keeps its kernel name.
    prefetch_global_regs: bool = False
    # Patch embedding (stride >= filter, no padding or dilation, ungrouped),
    # launched width-folded so the filter is one column (X == 1, see
    # ``conv_implicit_gemm_dgrad.fold_width``): the GEMM's K is (y, c) with
    # every filter row a contiguous run of C input elements, and W (KYXC) is a
    # plain row-major [K, Y*C] matrix. A's k part is then one channel divide and
    # no bounds test (every tap of a patch is inside the image), and B's
    # offset is ``k_out * Y*C + k`` with no decode at all. Same kernargs as the
    # plain kernel; tagged ``patch``. Default False: every existing config
    # keeps its IR and name.
    patch: bool = False
    # gfx950, patch only: the patch GEMM's K loop as two LDS stages filled
    # by 16-byte DRAM->LDS DMAs (inline asm, so the explicit waits are the only
    # ones), one barrier per K tile (wait for the tile, barrier, refill the
    # other stage, MFMAs) and an XOR-swizzled packed tile (16-byte chunk c of
    # row r at slot c ^ (r & (min(cpr, 8) - 1)), cpr = tile_k / 8 chunks per
    # row, so a slot never leaves its row): the swizzle moves to the global
    # address on the load side, the fragment reads apply it. Tagged ``dtl``.
    dtl: bool = False
    # NCHW output (0 = off): the cshuffle epilogue stages the C tile
    # transposed and stores ``out_nchw`` consecutive GEMM-M elements (along
    # (n, ho, wo)) of one output channel per thread, so Y lands NCHW instead
    # of NHWC. Same kernargs; serves problems whose Ho*Wo is a multiple of
    # ``out_nchw`` (a vector never crosses an image). Tagged ``onchw<v>``.
    # Default 0: every existing config keeps its IR and name.
    out_nchw: int = 0
    # Uniform per-tile reduction decode ("ukd"; the forward twin of
    # DgradConvSpec.uniform_k_decode). When cpg is a multiple of tile_k every
    # K tile lies inside one filter tap, so the tile's (c0, x, y) is uniform:
    # this K loop carries it as scalar iteration arguments (advanced with a
    # compare-and-wrap per tile) and splits each load offset into the hoisted
    # row part plus a uniform per-tile part; the (hi, wi) bounds compare the
    # row's invariant pixel against uniform per-tap limits. No magic division
    # per load. Problems whose cpg is not a multiple of tile_k run the plain
    # loop, which the binary also carries, so it serves the same problems.
    # WMMA mem pipeline, 2-D, not group-merged. Default False: byte-identical.
    uniform_k_decode: bool = False
    # Register-prefetch K loop ("rtp<mode>"; gfx11 / gfx12 RDNA, WMMA ``mem``
    # pipeline, the sync coalesced loaders). Each K step issues the NEXT
    # tile's global loads into registers (the loaders' load_global) and runs
    # the current tile's MMAs out of LDS while they are in flight; only then
    # is the prefetched tile stored (store_lds), so the global latency hides
    # behind the MMAs instead of stalling every tile.
    #   0 -- off (the plain load / barrier / MMA / barrier loop).
    #   1 -- single LDS buffer: MMA, barrier, store, barrier.
    # A tile at or past the reduction (or split-K slice) end -- the prefetch
    # issued on the last step -- is masked to the buffer resource's
    # out-of-range sentinel and reads zero.
    # Default 0: every existing config emits byte-identical IR and keeps its
    # kernel name.
    regt_prefetch: int = 0
    # XOR-swizzled, unpadded A/B LDS tiles ("lxs"; WMMA ``mem`` pipeline, sync
    # loaders). The default layout pads every K row by 8 elements so the
    # 16-byte fragment reads of 16 consecutive rows hit distinct banks; that
    # pad is 25% of the A/B LDS at tile_k 32 (12.5% at 64) and caps how many
    # workgroups a WGP holds. Here the rows are packed and each row's 8-element
    # chunks are permuted by a row-dependent XOR
    # (rocke.helpers.loads.lds_col_xor_params), which keeps both the
    # fragment reads and the row-major tile stores conflict-free.
    # Default False: byte-identical, same kernel names.
    lds_swizzle: bool = False
    # Group-fast launch raster ("gfr"; grouped problems): the group index
    # rides on blockIdx.y and the M tile on blockIdx.z, so the workgroups
    # dispatched one after another are the groups of one pixel tile. They read
    # adjacent channel slices of the same input pixels (and write adjacent
    # slices of the same output pixels) while those cache lines and DRAM pages
    # are open, instead of every group sweeping all pixels on its own: with
    # the default (M tiles, groups) order a group's slices are a strided
    # pattern of 2 * cpg-byte pieces, re-fetched once per group when the
    # input does not stay in the caches. The launch grid becomes
    # (N tiles, groups, M tiles). Default False: byte-identical.
    group_fast_raster: bool = False

    def __post_init__(self) -> None:
        # Every flag changes the emitted kernel or its name, so a non-bool
        # ("false", 1, numpy.bool_) is refused rather than read by truthiness.
        # The C++ binding refuses the same values with the same text
        # (dict_spec_flag).
        require_annotated_bool_fields(self)
        # out_nchw names the kernel (onchw<v>): True would build onchw1 as
        # "onchwTrue".
        require_int_fields(self, "out_nchw")
        # regt_prefetch names it too (rtp<mode>).
        require_int_fields(self, "regt_prefetch")

    @property
    def block_size(self) -> int:
        return self.warp_m * self.warp_n * self.wave_size

    @property
    def launch_block_size(self) -> int:
        """Total threads launched per workgroup.

        For ``pipeline="wavelet"`` this is ``block_size + num_load_waves * wave_size``;
        for all other pipelines it equals ``block_size``.
        """
        if self.pipeline == "wavelet":
            return self.block_size + self.num_load_waves * self.wave_size
        return self.block_size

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
        # Keyed on the MMA dtype: a TF32 spec stores fp32 but issues an XF32
        # atom, whose fragment lengths differ from the fp32 atom's.
        return mfma_atom(
            self.data.mma_a, self.warp_tile_m, self.warp_tile_n, self.warp_tile_k
        )

    # ---- group merging (Gm) ----
    #
    # ``problem.M`` / ``problem.N_gemm`` / ``problem.K_gemm`` stay the TRUE
    # per-group dims: they size the tensors, which do not merge. The ``grid_*``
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
        # GEMM-M the tile covers: N*Ho*Wo, unchanged by merging.
        return self.merged_problem.M

    @property
    def grid_N_gemm(self) -> int:
        # GEMM-N the tile covers: kpg*Gm (== Gm on depthwise).
        return self.merged_problem.N_gemm

    @property
    def grid_K_gemm(self) -> int:
        # GEMM-K the tile reduces over: [Z*]Y*X*cpg*Gm.
        return self.merged_problem.K_gemm

    @property
    def grid_groups(self) -> int:
        # Conv groups actually launched; gridDim.z is grid_groups.
        return self.problem.groups // max(1, self.group_merge)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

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
                "noalc": self.cshuffle_no_alias,
                # unroll_k hand-rolls a double-buffered K-loop: a different body
                # that would otherwise share the plain kernel's name. Only
                # tagged when set, so every other kernel keeps its name.
                "unroll": self.unroll_k,
                # A different K-loop body; only tagged when set.
                "pgr": self.prefetch_global_regs,
                "patch": self.patch,
                "dtl": self.dtl,
                # Gm changes the emitted body, so it must reach the symbol:
                # without it two degrees collide on one name and the compile
                # cache hands the second the first's binary.
                f"gm{self.group_merge}": self.group_merge > 1,
                # The split-K binary has its own ABI and epilogue; the degree is
                # a kernarg, so only the variant reaches the name.
                "splitk": self.split_k > 1,
                f"skc{self.split_k_cluster}": self.split_k_cluster > 0,
                "ukd": self.uniform_k_decode,
                f"rtp{self.regt_prefetch}": self.regt_prefetch > 0,
                "lxs": self.lds_swizzle,
                "gfr": self.group_fast_raster,
                # TF32 compute keeps fp32 storage, so nothing else in the name
                # tells it from an fp32 kernel with the same atom shape. Last,
                # and only when set, so every existing name is unchanged.
                "tf32": self.data.is_tf32,
                f"onchw{self.out_nchw}": self.out_nchw > 0,
            },
        )

    def validate(self) -> None:
        # ``ImplicitGemmConvSpec.groups`` (the legacy P86 field) must not
        # contradict the authoritative ``problem.groups``. The kernel body reads
        # the problem's grouping; the spec field is kept for back-compat and, if
        # set, must agree.
        if self.groups != 1 and self.groups != self.problem.groups:
            raise ValueError(
                f"spec.groups={self.groups} contradicts problem.groups="
                f"{self.problem.groups}; set them consistently (problem.groups "
                f"is authoritative)"
            )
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
        _tf32_why = _fwd_tf32_reason(self)
        if _tf32_why:
            raise ValueError(_tf32_why)
        _pgr_why = _fwd_prefetch_global_regs_conflict(self)
        if _pgr_why:
            raise ValueError(_pgr_why)
        _patch_why = _fwd_patch_conflict(self)
        if _patch_why:
            raise ValueError(_patch_why)
        _dtl_why = _fwd_dtl_conflict(self)
        if _dtl_why:
            raise ValueError(_dtl_why)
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
        _gm_ok, _gm_why = fwd_group_merge_available(self)
        if not _gm_ok:
            raise ValueError(_gm_why)

    def effective_lds_layout(self) -> LdsLayout:
        if self.lds_layout is not None:
            layout = self.lds_layout
        elif self.lds_k_pad is not None:
            layout = LdsLayout.padded_k(self.tile_k, self.lds_k_pad)
        elif self.lds_swizzle:
            # Packed rows; the XOR swizzle replaces the bank-conflict pad.
            layout = LdsLayout.padded_k(self.tile_k, 0)
        elif self.async_dma or self.dtl:
            layout = LdsLayout.packed_async(self.tile_k)
        else:
            layout = LdsLayout.padded_k(self.tile_k, 8 if self.tile_k >= 16 else 0)
        layout.validate()
        return layout

    @staticmethod
    def default_vector_sizes(C: int, K: int, dtype: str) -> "Tuple[int, int, int]":
        """Return ``(vec_a, vec_b, vec_c)`` for a forward-pass problem.

        Forward pass memory layout:
          A (input):  NHWC → last dim C → vec_a
          B (filter): KYXC → last dim C → vec_b
          D (output): NHWK → last dim K → vec_c
        """
        sizes = [8, 4, 2, 1] if dtype != "fp32" else [4, 2, 1]

        def _vec(n: int) -> int:
            return next(v for v in sizes if n % v == 0)

        vec_c = _vec(C)
        return vec_c, vec_c, _vec(K)


# ---------------------------------------------------------------------
# Group merging (Gm)
# ---------------------------------------------------------------------

# Group-merge degrees the merged-tile index math is written for. Powers of two
# keep the group split (``kg & (Gm-1)``, ``kg >> log2(Gm)``) and the diagonal
# test to a mask, a shift and a compare; CK constrains its own Gm to the same
# set (its xor transform runs with ApplyModulo=false, which requires it).
_GROUP_MERGE_DEGREES = (2, 4, 8, 16, 32, 64)


def fwd_group_merge_available(
    spec: ImplicitGemmConvSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for ``spec.group_merge``.

    Single source of truth for :meth:`ImplicitGemmConvSpec.validate` and
    :func:`is_valid_spec`. Two copies of a wgrad gate is exactly how the
    dispatcher came to hand the builder a spec the builder then rejected (see
    :func:`~.conv_implicit_gemm_wgrad.wgrad_group_merge_available`), so both
    delegate here rather than re-deriving.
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
            f"got cpg={p.cpg} kpg={p.kpg}. Wider groups need the merged group "
            f"index to ride alongside a real channel index on both N and K, "
            f"which is not covered, so it is gated off."
        )
    # No wave-size term: the merge lives in the A/B addressing, the diagonal
    # mask on the B load and the epilogue's N bound, none of which depend on
    # the MMA family, so MFMA (wave64) and WMMA (wave32) build it alike.
    if spec.async_dma:
        return False, (
            "group_merge is incompatible with async_dma=True: AsyncTileLoader "
            "takes no load_vec and its predicate is chunk-granular (>= 1 dword), "
            "so it cannot express the per-element diagonal mask the merged B "
            "load needs"
        )
    if spec.vector_size_b not in (None, 1):
        # The builder forces B scalar under merge (the merged B tile is 1/Gm
        # dense and the mask is per-element). Rejecting here rather than
        # silently overriding keeps the spec an honest description of the
        # emitted kernel -- a spec that says vec_b=8 and emits vec_b=1 makes
        # every sweep row and every ISA review a lie.
        return False, (
            f"group_merge forces a scalar B load; got vector_size_b="
            f"{spec.vector_size_b}. Leave it None (or 1)."
        )
    # The merged A load and D store both run over exactly Gm consecutive NHWC
    # channels -- a build-time extent, so an explicit width can be checked
    # here rather than per problem. A width that does not divide Gm straddles
    # the merged run: the A load crosses into the next filter tap and the
    # store fails the epilogue's whole-vector bound and is dropped.
    for _name, _vec in (("a", spec.vector_size_a), ("c", spec.vector_size_c)):
        if _vec is not None and gm % _vec != 0:
            return False, (
                f"vector_size_{_name}={_vec} does not divide group_merge {gm}: "
                f"the merged channel run is Gm wide"
            )
    if p.is_pointwise:
        return False, (
            "group_merge is not implemented for the pointwise (1x1) fast path: "
            "it builds its bounds predicate from scratch and has no slot for "
            "the diagonal term"
        )
    if p.is_3d:
        return False, (
            "group_merge is not implemented for 3-D convolution: the merged "
            "addressing lives in the 2-D split address form, and the 3-D "
            "descriptor path has no slot for the merged channel decode or the "
            "diagonal mask"
        )
    # The merged GEMM-N must fit one tile, or a tile would straddle group pairs
    # the diagonal mask cannot separate. Mirrors CK's GemmN <= NPerBlock gate.
    if spec.grid_N_gemm > spec.tile_n:
        return False, (
            f"merged GEMM-N {spec.grid_N_gemm} (kpg*{gm}) exceeds tile_n "
            f"{spec.tile_n}"
        )
    return True, "ok"


# ---------------------------------------------------------------------
# Arch-aware spec validation
# ---------------------------------------------------------------------


def fwd_split_k_cluster_problem_reason(problem: ConvProblem) -> Optional[str]:
    """Why the cluster split-K forward cannot run ``problem``, or ``None``.

    The cluster fold walks 4-channel quads of the packed ``[M][K]`` output and
    workspace, bounded only by the quad's first channel, so every quad has to
    lie inside one group's channels: ``K`` and the per-group ``kpg`` must be
    multiples of 4. The binary is shape-generic (K and kpg are kernargs), so
    this is checked both on the build problem and on every launched problem.
    """
    kpg = problem.K // max(1, problem.groups)
    if problem.K % 4 or kpg % 4:
        return (
            f"split_k_cluster folds 4-channel quads: K ({problem.K}) and the "
            f"per-group channels ({kpg}) must be multiples of 4"
        )
    return None


# MFMA pipelines whose K loop is the single scf.for the split-K slice bounds
# (``k_lo`` / ``k_hi``) drive; the wavelet and async-DMA loops are not wired.
_FWD_SPLIT_K_MFMA_PIPELINES = ("mem", "compv3", "compv4")


def fwd_split_k_reduce_reason(
    dtype_d: Optional[str], cluster: bool = False
) -> Optional[str]:
    """Why the split-K slabs cannot be folded into ``dtype_d``, or ``None``.

    The two-stage split-K forward hands its fp32 slabs to
    ``conv_fwd_split_k_reduce`` on every family, so its admission asks Stage
    2's own validator rather than repeating its dtype list. The cluster form
    (``cluster``) folds in Stage 1 with the same fp32-to-output cast, so it
    takes the same outputs.
    """
    try:
        FwdSplitKReduceSpec(dtype_d=dtype_d).validate()
    except ValueError as exc:
        if cluster:
            return f"split-K forward folds through the cluster: {exc}"
        return f"split-K forward reduces through Stage 2: {exc}"
    return None


def fwd_split_k_reason(
    spec: ImplicitGemmConvSpec, family: str, target=None
) -> Optional[str]:
    """Why ``spec``'s split-K forward cannot be built, or ``None``.

    The split-K body is the plain K loop (WMMA ``mem`` / ``wavelet``; MFMA
    ``mem`` / ``compv3`` / ``compv4``) run over one slice, with an fp32 store
    into the workspace slab. The paths that drive the K loop differently
    (async DMA, ``unroll_k``, the MFMA wavelet split), remap the grid
    (``chiplet_swizzle``), merge groups, or take the pointwise fast path are
    not wired for it. Stage 1 stores raw partial sums and the reduction (Stage 2
    or the cluster fold) only adds and casts them, so the accumulator
    epilogue (bias / scale / ReLU / clamp) must be the identity. Both the
    two-stage form and the cluster fold take only an output Stage 2 can fold
    into, on every family (:func:`fwd_split_k_reduce_reason`): fp16 / bf16, so
    fp32 storage (and TF32 compute over it) stays unsplit. ``target`` (an
    ``ArchTarget``) gates the cluster form on workgroup-cluster launch.
    """
    if spec.split_k < 1:
        return f"split_k must be >= 1 (got {spec.split_k})"
    if family != "wmma" and spec.pipeline not in _FWD_SPLIT_K_MFMA_PIPELINES:
        return (
            f"split-K forward on MFMA runs the plain K loop only "
            f"({', '.join(_FWD_SPLIT_K_MFMA_PIPELINES)}; got {spec.pipeline})"
        )
    if spec.split_k > 1:
        _why = fwd_split_k_reduce_reason(
            spec.data.dtype_d, cluster=bool(spec.split_k_cluster)
        )
        if _why is not None:
            return _why
    if not spec.acc_epilogue.is_identity():
        return (
            "split-K forward supports only the identity acc_epilogue: the "
            "partial sums are reduced after the per-slice accumulation"
        )
    for flag, label in (
        (spec.async_dma, "async_dma"),
        (spec.unroll_k, "unroll_k"),
        (spec.chiplet_swizzle, "chiplet_swizzle"),
        (spec.group_merge > 1, "group_merge"),
        (spec.problem.is_pointwise, "the pointwise fast path"),
        (spec.problem.is_3d, "3-D convolution"),
    ):
        if flag:
            return f"split-K forward does not support {label}"
    if spec.epilogue == "default" and (spec.vector_size_c or 1) > 1:
        return "split-K forward with the default epilogue stores scalars (vector_size_c must be 1)"
    if spec.split_k_cluster:
        if spec.split_k < 2:
            return "split_k_cluster needs the split-K binary (split_k > 1)"
        if not 2 <= spec.split_k_cluster <= 15:
            return f"split_k_cluster must be 2..15 (got {spec.split_k_cluster})"
        if spec.pipeline != "mem":
            return "split_k_cluster is wired for the mem pipeline only"
        if spec.tile_n % 4:
            return "split_k_cluster folds 4-channel quads (tile_n % 4 == 0)"
        if target is not None and not target.memory.has_cluster_launch:
            return f"split_k_cluster needs workgroup-cluster launch, which {target.gfx} lacks"
        _why = fwd_split_k_cluster_problem_reason(spec.problem)
        if _why is not None:
            return _why
    return None


def resolve_fwd_split_k_spec(
    spec: ImplicitGemmConvSpec, arch: str
) -> ImplicitGemmConvSpec:
    """``spec`` with an auto (``-1``) ``split_k`` resolved; any other spec is
    returned unchanged.

    A spec the split form cannot take (:func:`fwd_split_k_reason`: a fused
    accumulator epilogue, async DMA, ``unroll_k`` and the like) resolves to 1,
    as the problems that form cannot take do, so an auto request still builds
    the plain kernel. The cluster settings are the caller's and stay out of
    that check: their own errors still come from validation.

    The degree comes from the shared conv split-K resolver
    (:func:`kernels.common.conv_split_k.resolve_conv_split_k`), so a builder
    and the benchmark agree on it. It may resolve to 1 (the plain kernel):
    where the split does not pay, or where this spec's arch cannot build it.
    A resolved degree > 1 only selects the split-K binary -- the launch passes
    the degree as ``ks_count`` -- so the caller launches with
    ``resolve_conv_split_k`` 's answer, which this spec now records. The C++
    engine, like its wgrad port, takes explicit degrees only.
    """
    if spec.split_k != -1:
        return spec
    from kernels.common.conv_split_k import resolve_conv_split_k

    resolved = resolve_conv_split_k(
        "fwd",
        spec.problem,
        arch=arch,
        dtype=spec.data.dtype_d,
        tile_m=spec.tile_m,
        tile_n=spec.tile_n,
        tile_k=spec.tile_k,
        block_size=spec.block_size,
    )
    degree = resolved.split_k
    if degree > 1:
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(arch)
        family = "wmma" if target.wave_size == 32 else "mma"
        probe = dc_replace(spec, split_k=degree, split_k_cluster=0)
        if fwd_split_k_reason(probe, family, target) is not None:
            degree = 1
    return dc_replace(spec, split_k=degree)


def is_valid_spec_for_problem(
    spec: ImplicitGemmConvSpec, problem: ConvProblem, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for ``spec`` paired with a specific ``problem`` on ``arch``.

    Extends :func:`is_valid_spec` with problem-aware checks — e.g. tile
    divisibility against the actual M / N_gemm / K_gemm dimensions,
    minimum occupancy constraints, or problem-specific LDS pressure.
    """
    ok, reason = is_valid_spec(spec, arch)
    if not ok:
        return False, reason
    if spec.split_k_cluster:
        # The cluster binary takes K and kpg as kernargs: the launched problem
        # has to satisfy the fold's quad rule, not only the build problem.
        _why = fwd_split_k_cluster_problem_reason(problem)
        if _why is not None:
            return False, _why

    # caps gridDim.y (and .x/.z) at 65535. The M-tile axis maps
    # to gridDim.y (gridDim.z under group_fast_raster) so reject specs whose
    # grid would silently truncate and leave output tiles unwritten.
    _MAX_GRID_DIM = HIP_GRID_YZ_MAX  # the y/z cap, applied to x too
    _grid_m = (problem.M + spec.tile_m - 1) // spec.tile_m
    _grid_n = (problem.N_gemm + spec.tile_n - 1) // spec.tile_n
    if _grid_m > _MAX_GRID_DIM:
        return False, (
            f"grid_m {_grid_m} > {_MAX_GRID_DIM} (hardware gridDim."
            f"{'z' if spec.group_fast_raster else 'y'} cap): "
            f"M={problem.M} tile_m={spec.tile_m}"
        )
    if _grid_n > _MAX_GRID_DIM:
        return False, (
            f"grid_n {_grid_n} > {_MAX_GRID_DIM} (hardware gridDim.x cap): "
            f"N_gemm={problem.N_gemm} tile_n={spec.tile_n}"
        )

    return True, "ok"


def fwd_regt_prefetch_reason(spec: ImplicitGemmConvSpec) -> Optional[str]:
    """Why ``spec.regt_prefetch`` cannot be built, or ``None``.

    The register-prefetch K loop replaces the plain ``mem`` loop of the sync
    coalesced loaders. It is written for (and only built on) the gfx11 and
    gfx12 RDNA targets, whose in-loop LDS-only barrier keeps the prefetch in
    flight; the arch restriction is :func:`fwd_rdna_knob_reason`'s.
    """
    if not spec.regt_prefetch:
        return None
    if spec.regt_prefetch != 1:
        return f"regt_prefetch (fwd) must be 0 or 1 (got {spec.regt_prefetch})"
    if spec.pipeline != "mem":
        return f"regt_prefetch is the 'mem' pipeline's K loop (got {spec.pipeline!r})"
    if spec.split_k_cluster:
        return "regt_prefetch does not combine with split_k_cluster"
    return None


# Target families the forward RDNA knobs are built for: the gfx11 and gfx12
# RDNA wave32 / WMMA targets (``facts_of`` maps gfx1100 / gfx1151 to the gfx11
# family and gfx1200 / gfx1201 to the gfx12 one).
FWD_RDNA_KNOB_FAMILIES = ("gfx11_rdna", "gfx12_rdna")


def fwd_rdna_knob_reason(spec: ImplicitGemmConvSpec, target=None) -> Optional[str]:
    """Why an RDNA-only forward knob cannot be built on ``target``, or ``None``.

    ``uniform_k_decode``, ``regt_prefetch``, ``lds_swizzle`` and
    ``group_fast_raster`` are written for, and only checked on, the gfx11 and
    gfx12 RDNA targets (gfx1100 / gfx1151 / gfx11-generic and gfx1200 /
    gfx1201 / gfx12-generic). Other WMMA targets (gfx1250) and the MFMA
    targets are refused. ``target`` is an ``ArchTarget``; without one (an
    unresolved arch) a knob that is on is refused too, since nothing then shows
    that its paths are the ones being built.
    """
    family = None if target is None else target.target_family
    if family in FWD_RDNA_KNOB_FAMILIES:
        return None
    for flag, label in (
        (spec.uniform_k_decode, "uniform_k_decode"),
        (spec.regt_prefetch, "regt_prefetch (fwd)"),
        (spec.lds_swizzle, "lds_swizzle"),
        (spec.group_fast_raster, "group_fast_raster"),
    ):
        if flag:
            return (
                f"{label} is enabled only on the gfx11 and gfx12 RDNA targets "
                f"(got {family})"
            )
    return None


def fwd_lds_swizzle_reason(spec: ImplicitGemmConvSpec, family: str) -> Optional[str]:
    """Why ``spec.lds_swizzle`` cannot be built, or ``None``."""
    if not spec.lds_swizzle:
        return None
    if family != "wmma" or spec.pipeline != "mem":
        return "lds_swizzle is wired for the WMMA mem pipeline only"
    if spec.lds_layout is not None or spec.lds_k_pad is not None:
        return "lds_swizzle sets the LDS layout itself (no lds_layout / lds_k_pad)"
    if spec.tile_k not in (16, 32, 64, 128):
        return f"lds_swizzle needs tile_k in 16/32/64/128 (got {spec.tile_k})"
    return None


def fwd_group_fast_raster_reason(spec: ImplicitGemmConvSpec) -> Optional[str]:
    """Why ``spec.group_fast_raster`` cannot be built, or ``None``. (Its M
    tiles ride on gridDim.z, under the same 65535 cap
    :func:`is_valid_spec_for_problem` and the cache's ``_grid_fits`` apply to
    every grid axis. An ungrouped, unmerged problem has no group axis to move:
    the binary would only swap grid axes, and ``identity_supports_problem``
    never serves it.)"""
    if not spec.group_fast_raster:
        return None
    for flag, label in (
        (spec.split_k > 1 or spec.split_k_cluster > 0, "split-K (z carries the slice)"),
        (spec.pipeline == "wavelet", "the wavelet pipeline"),
    ):
        if flag:
            return f"group_fast_raster does not support {label}"
    if spec.problem.groups == 1 and spec.group_merge == 1:
        return "group_fast_raster serves grouped or group-merged problems only"
    return None


def implicit_gemm_lds_bytes(spec: ImplicitGemmConvSpec) -> Tuple[int, int, int, bool]:
    """LDS a forward spec allocates: ``(total, a_b_bytes, c_bytes, double)``.

    ``a_b_bytes`` is one A/B staging copy, doubled in ``total`` when
    ``double``; ``c_bytes`` is the cshuffle C tile. Shared by
    :func:`is_valid_spec` and the AOT grid's per-arch LDS budget.
    """
    # LDS budget: A/B staging (×2 for double-buffer) + optional cshuffle C.
    _ab_dtype_bytes = 4 if spec.data.dtype_a in ("fp32",) else 2
    _lds_layout = spec.effective_lds_layout()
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
    # LDS the kernel never allocates.
    _double = spec.async_dma or spec.unroll_k or spec.dtl
    _ab_lds = _ab_bytes * (2 if _double else 1)
    # cshuffle stages tile_m×tile_n elements at dtype_d (fp16/bf16 = 2B, fp32 = 4B).
    # The split-K binary stages its fp32 partial tile, whatever dtype_d is.
    _c_dtype_bytes = 4 if spec.data.dtype_d == "fp32" or spec.split_k > 1 else 2
    _c_lds = (
        spec.tile_m * spec.tile_n * _c_dtype_bytes if spec.epilogue == "cshuffle" else 0
    )
    if spec.out_nchw and spec.epilogue == "cshuffle":
        # The transposed staging tile: tile_n rows of tile_m + pad elements.
        from rocke.helpers.epilogues import CShuffleEpilogue

        _c_lds = (
            spec.tile_n
            * (spec.tile_m + CShuffleEpilogue.M_MAJOR_LDS_PAD)
            * _c_dtype_bytes
        )
    # cshuffle_no_alias decides whether the cshuffle C tile shares the A/B pool
    # bytes, so the LDS budget must be computed per case:
    #   OFF (default, aliased): C reuses the A/B bytes   -> pool = max(ab, c)
    #   ON  (exclusive):        C gets its own LDS bytes -> pool = ab + c
    # wavelet also forces additive: A/B stay live across the whole scf_if_else
    # body (both branches reference them), so the liveness packer cannot alias
    # C onto the A/B region even when cshuffle_no_alias=False.
    _no_alias = spec.cshuffle_no_alias or spec.pipeline == "wavelet"
    _total_lds = (_ab_lds + _c_lds) if _no_alias else max(_ab_lds, _c_lds)
    return _total_lds, _ab_bytes, _c_lds, _double


def is_valid_spec(spec: ImplicitGemmConvSpec, arch: str = "gfx950") -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for ``spec`` on ``arch``.

    The MFMA warp-tile atom (``warp_tile_m x warp_tile_n x
    warp_tile_k``) and the per-WG LDS capacity are sourced from
    :class:`rocke.core.arch.ArchTarget`, so this predicate is
    arch-aware: a warp-tile atom that exists on gfx950 but not gfx942
    (e.g. the default wide ``16x16x32`` f16 atom) is rejected for gfx942
    with a structured reason instead of crashing comgr at lower time
    (``LLVM ERROR: Cannot select intrinsic ...``).
    """
    from rocke.core.arch import ArchTarget

    # pipeline / epilogue = None is a malformed spec, not a request for the
    # defaults ("mem" / "default"): refused before any rule reads them.
    if spec.pipeline is None:
        return False, "pipeline must be set (got None)"
    if spec.epilogue is None:
        return False, "epilogue must be set (got None)"

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)

    # The TF32 gate validate() applies arch-free, here on the arch.
    _tf32_why = _fwd_tf32_reason(spec, arch)
    if _tf32_why:
        return False, _tf32_why

    # Geometry divisibility (mirrors ``spec.validate``).
    if spec.tile_m % (spec.warp_m * spec.warp_tile_m):
        return False, "tile_m not divisible by warp_m * warp_tile_m"
    if spec.tile_n % (spec.warp_n * spec.warp_tile_n):
        return False, "tile_n not divisible by warp_n * warp_tile_n"
    if spec.tile_k % spec.warp_tile_k:
        return False, "tile_k not divisible by warp_tile_k"
    _launch_block = spec.launch_block_size
    if _launch_block > target.max_threads_per_block:
        return False, (
            f"launch_block_size {_launch_block} > {target.max_threads_per_block} "
            f"(hardware cap) on {arch}"
        )

    _gm_ok, _gm_why = fwd_group_merge_available(spec, arch)
    if not _gm_ok:
        return False, _gm_why

    # Check global store vector size and disable default epilogue for
    # vec_size_c > 1 — whether set explicitly or auto-derived from kpg.
    #
    # Read the *merged* problem: under group_merge the store runs over kpg*Gm
    # consecutive output channels, so a depthwise spec that looks scalar here
    # (kpg == 1) really stores Gm-wide. Using spec.problem would make this rule
    # never fire on exactly the specs merging exists for, and the validator
    # would then disagree with the emitter about which epilogue is legal.
    _merged = spec.merged_problem
    _eff_vec_c = (
        spec.vector_size_c
        if spec.vector_size_c is not None
        else ImplicitGemmConvSpec.default_vector_sizes(
            _merged.cpg, _merged.kpg, spec.data.dtype_d
        )[2]
    )
    _is_wmma_arch = target.wave_size == 32
    if _eff_vec_c > 1 and spec.epilogue == "default":
        return False, (
            f"default epilogue is not supported with vector size c: {_eff_vec_c}"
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

    # The MMA *family* is selected from the target's wave size: CDNA (wave64)
    # uses MFMA, the RDNA wave32 targets (gfx11xx) use WMMA. The same warp-tile
    # shape thus resolves to an MFMA op_id on gfx942/gfx950 and a WMMA op_id on
    # gfx1151. ``spec.wave_size`` is baked into ``block_size``, so it must match
    # the target's wave size or the lane geometry is wrong on hardware.
    family = "wmma" if _is_wmma_arch else "mma"
    if spec.wave_size != target.wave_size:
        return False, (
            f"spec wave_size {spec.wave_size} != {arch} wave_size {target.wave_size}"
        )

    # MMA atom must be in the target's catalog for the requested dtype. The
    # catalog is asked for the MMA dtype, which differs from the storage dtype
    # only under TF32 compute (whose atom the gate above already checked).
    atom = (spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k)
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

    _total_lds, _ab_bytes, _c_lds, _double = implicit_gemm_lds_bytes(spec)
    if not target.fits_lds(_total_lds):
        return False, (
            f"LDS budget {_total_lds} bytes "
            f"(A/B={'x2 ' if _double else ''}{_ab_bytes}, C={_c_lds}) "
            f"> {target.lds_capacity_bytes} cap on {arch}"
        )

    if spec.pipeline == "wavelet":
        if spec.num_load_waves < 1:
            return False, "pipeline='wavelet' requires num_load_waves >= 1"
        if family != "wmma":
            return False, (
                f"pipeline='wavelet' is WMMA/gfx1250 only: on MFMA targets "
                f"the single-buffer LDS is overwritten each K iteration and load/math "
                f"waves execute sequentially rather than truly concurrently."
            )
        if spec.async_dma:
            return False, (
                "pipeline='wavelet' is incompatible with async_dma=True: "
                "the wavelet loaders are only constructed in the non-async branch "
                "and a_wavelet_loader/b_wavelet_loader would be None at fetch time."
            )
        # Guard against kernel IR so large that comgr takes minutes to compile.
        # The WMMA K-loop is fully unrolled: each iteration emits
        #   mfmas_per_warp_m × mfmas_per_warp_n WMMA calls,
        # and the loop runs K_iters = ceil(K_gemm / tile_k) times.
        # Empirically, cost > 512 causes comgr_relocatable to take excessively
        # long (e.g. t512x512x32 w1x1 with cost=36864 never completes in
        # practice).  The cut-off is conservative so all practical tile shapes
        # pass.
        _mfmas_m = spec.tile_m // (spec.warp_m * spec.warp_tile_m)
        _mfmas_n = spec.tile_n // (spec.warp_n * spec.warp_tile_n)
        # Merged K_gemm is Gm x larger, so reading spec.problem here would
        # under-count by exactly Gm and admit specs over the compile-time limit.
        _k_iters = (spec.grid_K_gemm + spec.tile_k - 1) // spec.tile_k
        _wmma_cost = _k_iters * _mfmas_m * _mfmas_n
        _WMMA_COST_LIMIT = 512
        if _wmma_cost > _WMMA_COST_LIMIT:
            return False, (
                f"pipeline='wavelet' unrolled WMMA count {_wmma_cost} "
                f"(K_iters={_k_iters} × mfmas={_mfmas_m}×{_mfmas_n}) "
                f"exceeds compile-time limit {_WMMA_COST_LIMIT}; "
                f"reduce tile_k, tile_m, or tile_n"
            )
    # basic pipeline uses the split emit_global_read/emit_lds_write path which
    # is only available on the sync (non-async-DMA) CoalescedTileLoader path.
    # async_dma uses raw_ptr_buffer_load_lds which atomically loads directly
    # into LDS with no VGPR staging, making the split impossible.
    if spec.pipeline == "basic" and spec.async_dma:
        return False, "pipeline='basic' is incompatible with async_dma=True"
    _pgr_why = _fwd_prefetch_global_regs_conflict(spec)
    if _pgr_why:
        return False, _pgr_why
    _patch_why = _fwd_patch_conflict(spec)
    if _patch_why:
        return False, _patch_why
    _dtl_why = _fwd_dtl_conflict(spec, arch)
    if _dtl_why:
        return False, _dtl_why

    # WMMA (wave32) coverage: the 16x16x4 / 16x16x16 (gfx11/gfx12) or 16x16x32
    # (gfx1250) atom with the simple ``mem`` pipeline + ``default``/``cshuffle``
    # epilogue and synchronous descriptor-driven loads. The generic catalog check
    # above already rejects an atom the *specific* arch lacks (e.g. 16x16x32 on
    # gfx1151). The richer MFMA-shaped paths (compv3/compv4 scheduler interleave,
    # async DMA, K-unroll, chiplet swizzle) remain gated off on WMMA until ported;
    # grouped conv IS supported (the grid-per-group group index + group-aware
    # epilogue are family-neutral).
    if family == "wmma":
        if atom not in ((16, 16, 4), (16, 16, 16), (16, 16, 32)):
            return (
                False,
                f"WMMA conv supports only 16x16x4, 16x16x16, or 16x16x32 (got {atom}) on {arch}",
            )
        if spec.pipeline not in ("mem", "wavelet"):
            return False, (
                f"WMMA conv supports only 'mem', or 'wavelet' pipeline "
                f"(got {spec.pipeline!r}) on {arch}"
            )
        if spec.epilogue not in ("default", "cshuffle"):
            return False, (
                f"WMMA conv supports only 'default' or 'cshuffle' epilogue "
                f"(got {spec.epilogue!r}) on {arch}"
            )
        for flag, label in (
            (spec.async_dma, "async_dma"),
            (spec.unroll_k, "unroll_k"),
            (spec.chiplet_swizzle, "chiplet_swizzle"),
            (spec.prefetch_global_regs, "prefetch_global_regs"),
        ):
            if flag:
                return False, f"WMMA conv does not support {label} on {arch}"

    _why = fwd_rdna_knob_reason(spec, target)
    if _why is not None:
        return False, _why
    if spec.uniform_k_decode:
        if family != "wmma" or spec.pipeline != "mem":
            return False, "uniform_k_decode is wired for the WMMA mem pipeline only"
        for flag, label in (
            (spec.problem.is_3d, "3-D convolution"),
            (spec.problem.is_pointwise, "the pointwise fast path"),
            (spec.group_merge > 1, "group_merge"),
            # patch has its own A/B addressing, which this loop would bypass.
            (spec.patch, "the patch GEMM"),
        ):
            if flag:
                return False, f"uniform_k_decode does not support {label}"
    _why = fwd_regt_prefetch_reason(spec)
    if _why is not None:
        return False, _why
    if spec.lds_swizzle:
        _why = fwd_lds_swizzle_reason(spec, family)
        if _why is not None:
            return False, _why

    if spec.group_fast_raster:
        _why = fwd_group_fast_raster_reason(spec)
        if _why is not None:
            return False, _why

    if spec.split_k != 1 or spec.split_k_cluster:
        _why = fwd_split_k_reason(spec, family, target)
        if _why is not None:
            return False, _why

    if spec.out_nchw:
        why = _fwd_out_nchw_reason(spec, arch)
        if why:
            return False, why

    # The tile loaders. An explicit vector width (or the async chunk width the
    # tile admits) has to split the tile evenly over the block's threads; the
    # builder would otherwise only find out halfway through a build. The
    # wavelet loaders pick their own width, so they cannot fail this way.
    if spec.async_dma:
        if target.async_lds_max_dwords < 1:
            return False, f"async_dma: {arch} has no DRAM->LDS DMA instruction"
        try:
            async_tile_loaders(spec, arch)
        except ValueError:
            # Includes the arch width cap: on an arch whose buffer_load_lds
            # only moves a dword per lane, a tile that needs a wider chunk to
            # divide evenly over the block has no valid async configuration.
            return False, (
                f"async_dma: no usable chunk width for the A/B tiles with "
                f"block_size {spec.block_size} and at most "
                f"{target.async_lds_max_dwords} dword(s) per lane on {arch}"
            )
    elif spec.pipeline != "wavelet":
        try:
            load_vec_a, load_vec_b = _sync_load_vecs(spec)
        except ValueError:
            return False, (
                f"no usable load width for tile {spec.tile_m}x{spec.tile_n}x"
                f"{spec.tile_k} with block_size {spec.block_size}"
            )
        for operand, rows, vec in (
            ("A", spec.tile_m, load_vec_a),
            ("B", spec.tile_n, load_vec_b),
        ):
            why = coalesced_load_reason(
                operand, rows, spec.tile_k, spec.block_size, vec
            )
            if why is not None:
                return False, why

    return True, "ok"


def _fwd_out_nchw_reason(spec: ImplicitGemmConvSpec, arch: Optional[str] = None) -> str:
    """Why ``spec.out_nchw`` cannot be built ("" when it can)."""
    if spec.out_nchw not in (1, 2, 4, 8):
        return f"out_nchw must be 1, 2, 4 or 8 (got {spec.out_nchw})"
    if spec.epilogue != "cshuffle":
        return "out_nchw needs the cshuffle epilogue"
    if spec.split_k > 1 or spec.split_k_cluster:
        return "out_nchw: the split-K binary stores fp32 slabs"
    if spec.patch or spec.pipeline == "wavelet" or spec.problem.is_pointwise:
        return "out_nchw: patch / wavelet / pointwise kernels are not supported"
    if spec.data.dtype_d not in ("fp16", "bf16"):
        return "out_nchw needs a 16-bit output"
    if arch is not None and _conv_mma_family(arch) != "mma":
        return "out_nchw is MFMA-only"
    if spec.problem.is_3d:
        return "out_nchw: 2-D only"
    return ""


def _fwd_tf32_reason(spec: ImplicitGemmConvSpec, arch: Optional[str] = None) -> str:
    """Why ``spec``'s dtypes cannot build (on ``arch``, if given), or ``""``.

    The forward kernel's TF32 gate, used by both ``validate`` (``arch=None``)
    and :func:`is_valid_spec` (with the arch), as dgrad and wgrad share
    ``_tf32_conv_spec_reason``. Every non-TF32 spec returns ``""`` unless it
    spells TF32 as a storage dtype. The atom, register and LDS-stride rules are
    the ones every direction shares (``_tf32_mfma_reason``); without an arch the
    atom is checked against every arch's catalog, so ``validate`` rejects what
    no arch can build and ``is_valid_spec`` adds the arch's own refusals.
    """
    why = spec.data.mma_dtype_reason()
    if why:
        return why
    if not spec.data.is_tf32:
        return ""
    return _tf32_mfma_reason(spec, arch)


def _conv_mma_family(arch: str) -> str:
    from rocke.core.arch import ArchTarget

    return "wmma" if ArchTarget.from_gfx(arch).wave_size == 32 else "mma"


def _resolve_conv_op(spec: ImplicitGemmConvSpec, arch: str):
    """Resolve the :class:`~rocke.core.arch.MmaOp` for ``spec`` on ``arch``.

    Returns the MFMA op on CDNA and the WMMA op on gfx1151. The op carries the
    backend ``op_id`` (consumed by :meth:`IRBuilder.mma`), the per-lane fragment
    lengths, and the lane/slot -> tile-coordinate layout maps that drive the
    fragment loads and the accumulator scatter — the cross-arch contract that
    lets one conv body emit both ISAs.
    """
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    op = target.mma.op_for_shape(
        family=_conv_mma_family(arch),
        a_dtype=spec.data.mma_a,
        b_dtype=spec.data.mma_b,
        c_dtype="fp32",
        m=spec.warp_tile_m,
        n=spec.warp_tile_n,
        k=spec.warp_tile_k,
    )
    if op is None:
        raise ValueError(
            f"no MMA atom for conv warp_tile "
            f"({spec.warp_tile_m},{spec.warp_tile_n},{spec.warp_tile_k}) on {arch}"
        )
    return op


def implicit_gemm_conv_grid(spec: ImplicitGemmConvSpec) -> Tuple[int, int, int]:
    """Launch grid for one implicit-GEMM conv instance: ``(gn, gm, groups)``.

    ``x`` = N-tiles over the *per-group* GEMM N (``N_gemm = kpg``), ``y`` =
    M-tiles, ``z`` = group (CK-style grid-per-group; the kernel reads the group
    from ``blockIdx.z``). ``groups == 1`` gives the historical 2-D grid with a
    trivial ``z = 1``. When ``tile_n > kpg`` (e.g. cardinality-grouped g32/cpg8)
    ``gn == 1`` and the surplus N lanes are masked by the epilogue bound check.

    Under ``group_merge > 1`` one workgroup owns ``Gm`` conv groups, so ``z``
    shrinks by ``Gm`` and ``x`` is taken over the *merged* GEMM N. Computing
    either from the true problem would launch ``Gm x`` redundant workgroups all
    writing the same output.
    """
    gm = (spec.grid_M + spec.tile_m - 1) // spec.tile_m
    gn = (spec.grid_N_gemm + spec.tile_n - 1) // spec.tile_n
    if spec.group_fast_raster:
        # Group-fast raster: (N tiles, groups, M tiles).
        return (gn, spec.grid_groups, gm)
    return (gn, gm, spec.grid_groups)


# ---------------------------------------------------------------------
# Descriptor builders (the user-visible "transform-DAG" surface)
# ---------------------------------------------------------------------


def make_b_descriptor(p: ConvProblem, dtype: str = "fp16") -> TensorDescriptor:
    """Build the (n_gemm, k_gemm) -> K[Z]YXC linear-offset descriptor for the weight.

    KYXC (2-D) / KZYXC (3-D) is a flat row-major layout, and the
    implicit-GEMM treats ``n_gemm = k_out`` and
    ``k_gemm = y*X*C + x*C + c`` (2-D) or ``k_gemm = z*Y*X*C + y*X*C + x*C + c`` (3-D).
    The descriptor is a renaming + unmerge:

      2-D:
        naive(KYXC)  (k_out, y, x, c)
        + unmerge('k_gemm' -> y, x, c)
        + pad('y' lo=0 hi=Y)   boundary check for partial K-tile
        + pad('x' lo=0 hi=X)   boundary check for partial K-tile

      3-D:
        naive(KZYXC)  (k_out, z, y, x, c)
        + unmerge('k_gemm' -> z, y, x, c)
        + pad('z'), pad('y'), pad('x')

    The ``pad`` transforms catch the ``k_gemm >= K_gemm`` case (when the
    K-loop's last tile is partial): without them, the naive offset computation
    produces a value that's still in-buffer-bounds but indexes into the *next*
    ``k_out``'s weights, contaminating the accumulator.

    A also has ``pad('y')`` / ``pad('x')``, so when A's mask is 0 for the
    partial K-tile the MFMA contribution is 0 regardless of B. Padding B here
    is defense-in-depth so a future A-load change doesn't silently regress.
    """
    # Weight is stored per-group: KYXC / KZYXC with the channel extent equal to
    # ``cpg = C / groups`` (== C when groups == 1, so byte-identical to the
    # pre-groups kernel). The absolute output filter ``k_out = g*kpg + k_in_group``
    # is threaded in by the caller, so the group is folded into the ``k_out`` row
    # index and needs no descriptor coord here (mirrors CK's per-group weight
    # slab GKYXC == KYXC with C = cpg).
    if p.is_3d:
        return TensorDescriptor.naive(
            "B_kzyxc",
            lengths=[p.K, p.Z, p.Y, p.X, p.cpg],
            dtype=_ir_dtype(dtype),
            coord_names=["k_out", "z", "y", "x", "c"],
        ).transform(
            unmerge_magic(
                "k_gemm", into=["z", "y", "x", "c"], dims=[p.Z, p.Y, p.X, p.cpg]
            ),
            pad("z", lo=0, hi=p.Z),
            pad("y", lo=0, hi=p.Y),
            pad("x", lo=0, hi=p.X),
        )
    return TensorDescriptor.naive(
        "B_kyxc",
        lengths=[p.K, p.Y, p.X, p.cpg],
        dtype=_ir_dtype(dtype),
        coord_names=["k_out", "y", "x", "c"],
    ).transform(
        unmerge_magic(upper="k_gemm", into=["y", "x", "c"], dims=[p.Y, p.X, p.cpg]),
        pad("y", lo=0, hi=p.Y),
        pad("x", lo=0, hi=p.X),
    )


def make_d_descriptor(p: ConvProblem, dtype: str = "fp16") -> TensorDescriptor:
    """Build the (m, k_out) -> N[D]HWK linear-offset descriptor for the output.

    2-D:  naive(NHWK):  (n, ho, wo, k_out)
          + unmerge('m' -> n, ho, wo):  user-facing = (m, k_out)

    3-D:  naive(NDHWK): (n, do, ho, wo, k_out)
          + unmerge('m' -> n, do, ho, wo): user-facing = (m, k_out)
    """
    if p.is_3d:
        return TensorDescriptor.naive(
            "D_ndhwk",
            lengths=[p.N, p.Do, p.Ho, p.Wo, p.K],
            dtype=_ir_dtype(dtype),
            coord_names=["n", "do", "ho", "wo", "k_out"],
        ).transform(
            unmerge_magic(
                "m", into=["n", "do", "ho", "wo"], dims=[p.N, p.Do, p.Ho, p.Wo]
            ),
        )
    return TensorDescriptor.naive(
        "D_nhwk",
        lengths=[p.N, p.Ho, p.Wo, p.K],
        dtype=_ir_dtype(dtype),
        coord_names=["n", "ho", "wo", "k_out"],
    ).transform(
        unmerge_magic(upper="m", into=["n", "ho", "wo"], dims=[p.N, p.Ho, p.Wo]),
    )


# ---------------------------------------------------------------------
# Kernel body
# ---------------------------------------------------------------------


def _build_implicit_gemm_conv_impl(
    spec: ImplicitGemmConvSpec,
    *,
    arch: str = "gfx950",
    extra_params: Optional[Callable[[IRBuilder], object]] = None,
    m_index_fn: Optional[Callable[[IRBuilder, Value, WarpGrid], Value]] = None,
    a_mhw_index_fn: Optional[
        Callable[[IRBuilder, Value, WarpGrid], Tuple[Value, Value, Value]]
    ] = None,
    input_cache_setup: Optional[
        Callable[[IRBuilder, ImplicitGemmConvSpec, WarpGrid, Value], object]
    ] = None,
    a_load_override: Optional[
        Callable[
            [IRBuilder, ImplicitGemmConvSpec, Value, Value, WarpGrid, object], None
        ]
    ] = None,
    a_operand_override: Optional[
        Callable[
            [
                IRBuilder,
                ImplicitGemmConvSpec,
                Value,
                Value,
                Value,
                int,
                WarpGrid,
                object,
            ],
            Value,
        ]
    ] = None,
    epilogue_override: Optional[
        Callable[
            [IRBuilder, ImplicitGemmConvSpec, Sequence[Value], WarpGrid, Value, object],
            None,
        ]
    ] = None,
) -> KernelDef:
    """Build the IR for one implicit-GEMM conv instance.

    Shape:
        M = N * Ho * Wo,
        N_gemm = K,
        K_gemm = Y * X * C.
    Block tile: tile_m x tile_n x tile_k MFMA atoms at warp_tile_m x
        warp_tile_n x warp_tile_k.
    Pipeline: single-buffer LDS, sync barriers, direct vector global
    stores. (compv4 + cshuffle is a follow-on.)

    ``arch`` (``"gfx942"`` / ``"gfx950"``) selects the target GPU. The
    warp-tile MFMA atom is validated against the
    :class:`rocke.core.arch.ArchTarget` catalog (via
    :func:`is_valid_spec`) before lowering, so requesting an atom that
    only exists on gfx950 (e.g. the default wide ``16x16x32`` f16 atom)
    for ``gfx942`` fails with a clean structured error instead of an
    ``LLVM ERROR`` from comgr.

    ``spec.split_k == -1`` is resolved first (:func:`resolve_fwd_split_k_spec`).
    """
    spec = resolve_fwd_split_k_spec(spec, arch)
    spec.validate()
    ok, why = is_valid_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid conv_igemm spec for {arch}: {why}")
    if spec.data.is_tf32 and a_operand_override is not None:
        # The override hands the MFMA its A operand directly, bypassing the
        # LDS fragment read where the fp32 -> tf32 reinterpretation happens.
        raise ValueError(
            "mma_dtype='tf32' does not support a_operand_override: the override "
            "supplies the A operand in its own type, not as a TF32 fragment"
        )
    p = spec.problem
    # Group merging (Gm). The kernargs describe the TRUE problem -- the host
    # packs them from the tensors, which do not merge -- so every merged extent
    # the tile covers is derived in-kernel from the build-time degree. Merging
    # is depthwise-only (``fwd_group_merge_available``), so the merged per-group
    # channel run is exactly Gm: ``cpg*Gm`` and ``kpg*Gm`` fold to the constant
    # ``c_gm`` and only the reduction extent (``K_gemm*Gm``) stays a runtime
    # product. At ``group_merge == 1`` none of this is emitted.
    merged = spec.group_merge > 1
    p_load = spec.merged_problem
    if merged and a_mhw_index_fn is not None:
        # The merged A/B addressing lives in the split address form below; the
        # descriptor-DAG path a caller-supplied (n, ho, wo) decode forces has no
        # slot for the merged channel decode or the diagonal mask. (3-D, the
        # other descriptor-DAG path, is rejected by fwd_group_merge_available.)
        raise ValueError(
            "group_merge is not implemented with an a_mhw_index_fn override: "
            "it needs the 2-D split address form"
        )
    ir_dtype_a = _ir_dtype(spec.data.dtype_a)
    ir_dtype_b = _ir_dtype(spec.data.dtype_b)
    ir_dtype_d = _ir_dtype(spec.data.dtype_d)

    b = IRBuilder(spec.kernel_name())
    if spec.waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu

    A = b.param(
        "A", PtrType(ir_dtype_a, "global"), noalias=True, readonly=True, align=16
    )
    Bp = b.param(
        "B", PtrType(ir_dtype_b, "global"), noalias=True, readonly=True, align=16
    )
    D = b.param(
        "D", PtrType(ir_dtype_d, "global"), noalias=True, writeonly=True, align=16
    )
    extra_context = extra_params(b) if extra_params is not None else None
    A_bytes = b.param("A_bytes", I32)
    B_bytes = b.param("B_bytes", I32)
    D_bytes = b.param("D_bytes", I32)

    # ---- Runtime problem-dimension parameters (AOT) -------------------------
    # Every problem dimension that was previously baked as b.const_i32(p.X) is
    # now a kernel argument, so one compiled HSACO serves any shape with the
    # same tile/pipeline configuration. The ConvProblem in spec.problem is
    # still used for validation, grid sizing and vectorisation checks --
    # host-side Python only; it is not emitted as IR.
    #
    # The block is emitted straight from the ordered ABI list so the kernel's
    # parameter order and conv_args_signature() cannot drift apart.
    params = emit_param_block(b, conv_fwd_problem_block(is_3d=p.is_3d))
    p_N = params["p_N"]
    p_Hi = params["p_Hi"]
    p_Wi = params["p_Wi"]
    p_C = params["p_C"]
    p_K = params["p_K"]
    p_Y = params["p_Y"]
    p_X = params["p_X"]
    p_sH = params["p_sH"]
    p_sW = params["p_sW"]
    p_pH = params["p_pH"]
    p_pW = params["p_pW"]
    p_dH = params["p_dH"]
    p_dW = params["p_dW"]
    p_groups = params["p_groups"]
    p_Ho = params["p_Ho"]
    p_Wo = params["p_Wo"]
    p_cpg = params["p_cpg"]
    p_kpg = params["p_kpg"]
    p_K_gemm = params["p_K_gemm"]  # [Z*]Y*X*cpg (reduction)
    p_M = params["p_M"]  # N*[Do*]Ho*Wo (output spatial)
    # 3-D depth axis; absent from the 2-D parameter list entirely.
    p_Z = params.get("p_Z")
    p_Di = params.get("p_Di")
    p_Do = params.get("p_Do")
    p_sD = params.get("p_sD")
    p_pD = params.get("p_pD")
    p_dD = params.get("p_dD")
    # Strides (row-major, in elements).
    p_A_stride_n = params["p_A_stride_n"]
    p_A_stride_di = params.get("p_A_stride_di")
    p_A_stride_hi = params["p_A_stride_hi"]
    p_A_stride_wi = params["p_A_stride_wi"]
    p_B_stride_k = params["p_B_stride_k"]
    p_B_stride_z = params.get("p_B_stride_z")
    p_B_stride_y = params["p_B_stride_y"]
    p_B_stride_x = params["p_B_stride_x"]
    p_D_stride_n = params["p_D_stride_n"]
    p_D_stride_do = params.get("p_D_stride_do")
    p_D_stride_ho = params["p_D_stride_ho"]
    p_D_stride_wo = params["p_D_stride_wo"]
    # Magic-number pairs, one per unmerge divisor (host-precomputed).
    p_num_pid_m = params["p_num_pid_m"]
    p_num_pid_n = params["p_num_pid_n"]
    # Split-K (see ImplicitGemmConvSpec.split_k): the fp32 workspace, then the
    # slice width and degree -- the same trailing pair wgrad takes.
    split = spec.split_k > 1
    if split:
        p_ws = b.param("ws_ptr", PtrType(F32, "global"), noalias=True, align=16)
        p_ws_bytes = b.param("ws_bytes", I32)
        p_ks = b.param("ks", I32)
        p_ks_count = b.param("ks_count", I32)
        if spec.split_k_cluster:
            b.set_cluster_dims(1, 1, spec.split_k_cluster)

    def _magic(prefix: str, name: str):
        """The ``(mult, shift)`` SSA pair for one unmerge divisor."""
        return (
            params[f"p_magic_{prefix}{name}_mult"],
            params[f"p_magic_{prefix}{name}_shift"],
        )

    # -------------------------------------------------------------------------

    # Resolve the MMA atom from the target catalog: an MFMA op on CDNA, a WMMA
    # op on gfx1151. ``op`` carries the per-lane fragment lengths and the
    # lane/slot -> coordinate layout maps that drive both the fragment loads and
    # the accumulator scatter, so the single conv body emits both ISAs. The
    # legacy ``MfmaAtom`` (``spec.atom``) is only used by the MFMA-specific
    # phases; it is ``None`` on the WMMA path.
    op = _resolve_conv_op(spec, arch)
    atom = spec.atom if op.family == "mma" else None
    a_per_lane = op.a_frag_len
    b_per_lane = op.b_frag_len
    # LDS operand element type follows the *storage* dtype the tiles were
    # written in: bf16 → BF16, fp32 → F32; fp16 goes through the default f16
    # path. Equal to the MMA operand type except under TF32 compute, where the
    # fp32 fragment is reinterpreted after the read (``_load_mma_operand``).
    _smem_dtype: Optional[Type] = _smem_dtype_for(spec.data.dtype_a)
    # Instruction-stream shape of one logical MMA step, for the compv3/compv4
    # scheduling hints. 1/1 for every non-TF32 atom so their hints are
    # unchanged; under TF32 an 8-wide fp32 fragment is two ds_read_b128 and a
    # BF16x3-emulated atom issues three physical MFMAs.
    if spec.data.is_tf32:
        _ds_reads_per_frag = -(-a_per_lane // _TF32_LDS_LOAD_MAX)
        _mfmas_per_mma = _mfma_issues_per_mma(op)
    else:
        _ds_reads_per_frag = 1
        _mfmas_per_mma = 1
    c_per_lane = op.dst.frag_len

    block_m, block_n, block_k = spec.tile_m, spec.tile_n, spec.tile_k

    # ---- Tile-level block/warp/lane decomposition (CK Tile ``BlockGemmShape``) ----
    # ``WarpGrid.from_atom(...).bind(b)`` emits ``thread_id_x`` /
    # ``lane`` / ``warp_id`` / ``warp_m_idx`` / ``warp_n_idx`` /
    # ``block_m_off`` / ``block_n_off`` as one named decomposition,
    # along with ``max_workgroup_size`` on the kernel attribute list.
    # Replaces ~8 lines of hand-rolled ``b.div``/``b.mod`` lane arithmetic
    # plus the manual ``block_m_off = block_id_y * block_m`` math.
    grid = WarpGrid.from_atom(
        op,
        tile_m=block_m,
        tile_n=block_n,
        tile_k=block_k,
        warp_m=spec.warp_m,
        warp_n=spec.warp_n,
        wave_size=spec.wave_size,
    ).bind(b, block_m_axis="z" if spec.group_fast_raster else "y", block_n_axis="x")
    tid = grid.tid
    lane = grid.lane
    warp_id = grid.warp_id
    # The mfma cshuffle/direct epilogues consume warp_m_idx/warp_n_idx via the
    # bound ``grid``; the WMMA direct epilogue still takes them explicitly.
    warp_m_idx = grid.warp_m_idx
    warp_n_idx = grid.warp_n_idx

    c0 = b.const_i32(0)
    c_block_k = b.const_i32(block_k)
    if merged:
        # Gm and its power-of-two split constants, materialised once. Gm is a
        # power of two (enforced by the gate), so splitting the merged
        # reduction index into its (filter position, merged group) parts is a
        # shift and a mask rather than a division. Not just cheaper: div/mod
        # lower to *signed* ops, and the compiler cannot see that k >= 0, so
        # it would emit the sign-correction sequence for a quantity that is
        # non-negative by construction.
        c_gm = b.const_i32(spec.group_merge)
        c_gm_mask = b.const_i32(spec.group_merge - 1)
        c_gm_shift = b.const_i32(spec.group_merge.bit_length() - 1)
    # Merged: [Z*]Y*X*Gm. The kernargs describe the TRUE problem (K_gemm is
    # [Z*]Y*X on depthwise), so the merged reduction is scaled in-kernel by the
    # build-time degree. The loop must cover it or Gm-1 of every Gm group pairs
    # never get their diagonal iteration.
    if merged:
        c_K_gemm = b.mul(p_K_gemm, c_gm)
    else:
        c_K_gemm = p_K_gemm  # runtime Value (was b.const_i32(p.K_gemm))

    # Grid: (block_n_idx, block_m_idx, 1). We follow gemm_universal:
    # block.x indexes N tile, block.y indexes M tile.
    #
    # With ``spec.chiplet_swizzle=True`` the (bx, by) is first flattened
    # into a linear WGID and run through the chiplet-aware super-tile
    # remap so consecutive WGs share an XCD (and an L2 slice). Conv
    # tile counts are derived from the problem shape and known at
    # build time, so we use the compile-time variant. We override the
    # ``WarpGrid``'s default block offsets via ``dataclasses.replace``
    # so the downstream helpers (loaders, epilogues) automatically
    # pick up the remapped origins.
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

    # Grouped conv (groups > 1): the group index lives on grid.z (CK Tile puts
    # the group on the grid and offsets per-group). Each block computes one
    # group's per-group GEMM: N_gemm = kpg, K_gemm = [Z]*Y*X*cpg. The group
    # selects A's input-channel slab (via the descriptor's ``group`` coord) and
    # the absolute output-filter base ``k_out = g*kpg + n`` for B and D. For
    # groups == 1 nothing is emitted, keeping the kernel byte-identical.
    #
    # Under merge "group" means *merged* group: grid.z runs 0..groups/Gm and
    # the base advances by kpg*Gm == Gm output channels. The grouped path stays
    # engaged even when Gm == groups (one merged group): an AOT binary serves
    # every group count Gm divides, so the build-time problem's count cannot
    # decide whether block_id_z is needed.
    grouped = p.groups > 1 or merged
    if split:
        # The group and the K slice share z: z = group * ks_count + slice, as
        # in wgrad. Slice ``s`` reduces [s*ks, (s+1)*ks); the host rounds ks
        # to whole K tiles, and the tail past K_gemm reads zero through the
        # descriptor bounds, so every slice runs the same bound computation.
        z_id = b.block_id_z()
        if grouped:
            group_z = b.to_sgpr_u32(b.div(z_id, p_ks_count))
            slice_id = b.sub(z_id, b.mul(group_z, p_ks_count))
        else:
            group_z = None
            slice_id = z_id
        split_k_lo = b.to_sgpr_u32(b.mul(slice_id, p_ks))
        split_k_hi = b.to_sgpr_u32(b.add(split_k_lo, p_ks))
    if grouped:
        if split:
            group_idx = group_z
        else:
            # group_fast_raster: the group rides on y, the M tile on z.
            group_idx = b.block_id_y() if spec.group_fast_raster else b.block_id_z()
        # Merged: the base advances by the merged kpg, which is Gm exactly
        # (depthwise only), so it is the build-time constant, not p_kpg.
        k_out_group_base = b.mul(group_idx, c_gm if merged else p_kpg)
    else:
        group_idx = None
        k_out_group_base = None

    # LDS bank-conflict avoidance for the sync path: pad each K-row
    # by 8 halves so the stride is `block_k + 8` not `block_k`.
    # Adjacent lanes reading `ds_read_b128` (16 bytes = 4 banks each)
    # at the same K offset but different M rows would otherwise hit the
    # same banks; the +8 half pad (=16 bytes) shifts each row by 1
    # bank cycle. The pad-by-8 trick is a standard remedy: e.g. a
    # `K_PAD = 136 = 128 + 8` row stride for a `block_k = 128` tile.
    #
    # Async path (runbook §6.3) writes lane-contiguous LDS via
    # `raw_ptr_buffer_load_lds`, so K-pad would break the layout the
    # intrinsic produces. Use plain `[block_m, block_k]` instead;
    # bank conflicts (if they bind) move into the consumer's
    # ds_read distribution.
    lds_layout = spec.effective_lds_layout()
    if spec.async_dma:
        lds_layout.validate_for_async()
    # lds_swizzle: the XOR parameters (lds_col_xor_params) shared by the tile
    # stores (CoalescedTileLoader.col_xor) and the fragment reads.
    lds_col_xor = lds_col_xor_params(block_k) if spec.lds_swizzle else None
    if lds_col_xor is not None and (
        a_load_override is not None or a_operand_override is not None
    ):
        raise ValueError("lds_swizzle does not support loader / operand overrides")
    if lds_col_xor is not None and (
        op.family != "wmma" or spec.async_dma or spec.pipeline != "mem"
    ):
        # Only the sync tile stores and the WMMA fragment reads apply the XOR;
        # any other path would swizzle one side of the tile alone.
        raise ValueError("lds_swizzle needs the WMMA mem pipeline with sync loaders")
    A_smem = b.smem_alloc(
        ir_dtype_a, lds_layout.storage_shape(block_m), name_hint="A_smem"
    )
    B_smem = b.smem_alloc(
        ir_dtype_b, lds_layout.storage_shape(block_n), name_hint="B_smem"
    )
    # Async DMA only buys overlap when there is a second buffer to
    # write into while the MFMA phase reads from the first. Force
    # double-buffering whenever the pipeline opts into async DMA,
    # regardless of the chosen `compv*` flag.
    # See the LDS budget note in is_valid_*_spec: "compv4" alone does not reach a
    # buffer-alternating K-loop, so allocating a second tile for it produced a
    # dead allocation that the LDS pool then stripped anyway.
    double_buffer = spec.async_dma or spec.unroll_k or spec.dtl
    if double_buffer:
        A_smem2 = b.smem_alloc(
            ir_dtype_a, lds_layout.storage_shape(block_m), name_hint="A_smem2"
        )
        B_smem2 = b.smem_alloc(
            ir_dtype_b, lds_layout.storage_shape(block_n), name_hint="B_smem2"
        )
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
    load_vec_a, load_vec_b = _sync_load_vecs(spec)
    # ``CoalescedTileLoader`` derives ``vecs_per_thread`` /
    # ``cols_per_vec`` internally from ``(tile_rows, tile_cols,
    # block_size, load_vec)`` and re-emits the per-iter constants
    # (``c_threads``, ``c_load_vec``, ``c_cols_per_vec``) once per
    # ``load()`` invocation, which the AMDGPU backend constant-folds.

    # Build the descriptors against the AOT kernarg block instead of folding
    # the problem shape in as constants. The is_pointwise fast path stays a
    # compile-time decision (it is baked into the spec), so it still skips the
    # transform DAG entirely and only its bounds become runtime values.
    if p.is_pointwise:
        A_desc = None
        B_desc = None
        _c_C_ir = p_cpg  # runtime Value (was b.const_i32(p.cpg))
        _c_K_ir = p_kpg  # runtime Value (was b.const_i32(p.kpg))
        _c_M_ir = p_M  # runtime Value (was b.const_i32(p.M))
        _always_valid = b.const_i32(1)
        # Grouped: A's pixel row is all C channels and the group's slab starts
        # at g*cpg. Ungrouped, cpg == C and the base is zero, so nothing is
        # emitted and the flat A offset stays byte-identical.
        _pw_a_chan_base = b.mul(group_idx, p_cpg) if grouped else None
    else:
        A_desc = make_a_descriptor_dynamic(
            b,
            params,
            is_3d=p.is_3d,
            grouped=grouped,
            decompose_m=(a_mhw_index_fn is None),
        )
        B_desc = make_b_descriptor_dynamic(b, params, is_3d=p.is_3d)
        _c_M_ir = _c_C_ir = _c_K_ir = _always_valid = None

    # CK Tile-style buffer views over A / B / D. ``make_buffer_resource``
    # wraps ``b.buffer_rsrc(ptr, num_bytes)`` and pre-binds a zero
    # ``soffset``; the resulting :class:`BufferResource` carries
    # everything ``raw_ptr_buffer_load`` needs. The buffer's DW3 flags
    # silently clamp OOB byte offsets to zero on loads / drop them on
    # stores -- the canonical AMDGPU tail-safe load idiom used for
    # both the conv padding-zone reads and the tail-of-grid epilogue
    # stores.
    a_buf_rsrc = make_buffer_resource(b, A, num_bytes=A_bytes)
    b_buf_rsrc = make_buffer_resource(b, Bp, num_bytes=B_bytes)
    d_buf_rsrc = make_buffer_resource(b, D, num_bytes=D_bytes)
    a_rsrc = a_buf_rsrc.rsrc
    b_rsrc = b_buf_rsrc.rsrc
    d_rsrc = d_buf_rsrc.rsrc
    input_cache_context = (
        input_cache_setup(b, spec, grid, a_rsrc)
        if input_cache_setup is not None
        else None
    )

    # Descriptor callbacks shared by both sync and async paths.
    # `(row, col)` are in the (tile_local M, tile_local K halves)
    # coordinate system. The descriptor returns
    # `(element_offset, valid_predicate)`.
    # Grouped conv threads the group index as A's ``group`` upper coord (selects
    # the input-channel slab) and folds it into B/D's absolute output filter
    # ``k_out``. ``_a_group_kw`` is empty for groups == 1 so the offset call is
    # unchanged (byte-identical).
    _a_group_kw = {"group": group_idx} if grouped else {}

    def a_descriptor(b_: IRBuilder, row: Value, col: Value):
        k_val = b_.add(k_off_capture[0], col)
        if p.is_pointwise:
            # Flat: offset = m * C + c,  valid = (m < M) & (c < C)
            m_val = b_.add(block_m_off_v, row)
            if grouped:
                # offset = m * C + g*cpg + c; c stays bounded by cpg below.
                chan = b_.add(_pw_a_chan_base, k_val)
                off = b_.add(b_.mul(m_val, p_C), chan)
            else:
                off = b_.add(b_.mul(m_val, _c_C_ir), k_val)
            m_ok = b_.cmp_lt(m_val, _c_M_ir)
            c_ok = b_.cmp_lt(k_val, _c_C_ir)
            return off, b_.land(m_ok, c_ok)
        if a_mhw_index_fn is not None:
            n_v, ho_v, wo_v = a_mhw_index_fn(b_, row, grid)
            return A_desc.offset(b_, n=n_v, ho=ho_v, wo=wo_v, k=k_val, **_a_group_kw)
        m_val = (
            m_index_fn(b_, row, grid)
            if m_index_fn is not None
            else b_.add(block_m_off_v, row)
        )
        if spec.patch:
            return a_offset_patch(b_, m_val, k_val)
        if split_ab:
            return a_offset_split(b_, m_val, k_val)
        return A_desc.offset(b_, m=m_val, k=k_val, **_a_group_kw)

    def b_descriptor_merged(b_: IRBuilder, row: Value, col: Value):
        """B load for ``group_merge > 1``: split k_gemm, mask the off-diagonal.

        The merged GEMM indexes ``n`` by the merged group ``g_n`` and ``k`` by
        ``(y, x, g_k)`` with ``g_k`` innermost. Only ``g_k == g_n`` is real
        work; every other (n, k) pair is a redundant MAC that must contribute
        zero.

        Putting that mask *here* -- on the weight load -- rather than on the
        store is the one substantive departure from CK Tile, and it is what
        makes this arrangement cheap. An invalid element is handed to the
        loader as ``valid = False``, which routes it to the buffer descriptor's
        OOB sentinel offset, and the hardware returns a zero without issuing
        any memory traffic. A zero weight makes the redundant MAC a no-op, so
        the accumulator is correct with no masking in the epilogue at all --
        and the store stays a dense contiguous run of Gm real outputs. CK, which
        puts the merged group on M and N, has to gather a diagonal out of its C
        tile instead, which is why its Gm=32 instance ships VectorSizeC = 1.
        """
        # g_n: which merged group this tile column owns. Self-bounding -- for
        # row >= Gm the diagonal is false for every k, so no N-axis clamp is
        # needed here (the epilogue still bounds the store).
        g_n = b_.add(block_n_off_v, row)
        kg = b_.add(k_off_capture[0], col)
        y, x, g_k = k_decode(b_, kg)
        # k_out is the ABSOLUTE output filter index into the physical weight
        # tensor: merged_group * Gm + g_n.
        k_out = b_.add(k_out_group_base, g_n)
        # The weight tensor is physical and does not merge: on depthwise it
        # really is W[K][Y][X][1], so the channel term is always 0 and the
        # offset is the filter row plus the (y, x) tap.
        off = b_.add(
            b_.add(b_.mul(k_out, p_B_stride_k), mul_u24(b_, y, p_B_stride_y)),
            mul_u24(b_, x, p_B_stride_x),
        )
        diag = b_.cmp_eq(g_k, g_n)
        return off, b_.land(b_.cmp_lt(y, p_Y), diag)

    def b_descriptor(b_: IRBuilder, row: Value, col: Value):
        n_val = b_.add(block_n_off_v, row)
        k_out = b_.add(k_out_group_base, n_val) if grouped else n_val
        kg = b_.add(k_off_capture[0], col)
        if p.is_pointwise:
            # Flat: offset = k_out * cpg + c,  valid = (n < kpg) & (c < cpg).
            # The bound is on the within-group filter n, not the absolute
            # k_out: every group past the first would otherwise load zeros.
            off = b_.add(b_.mul(k_out, _c_C_ir), kg)
            k_ok = b_.cmp_lt(n_val, _c_K_ir)
            c_ok = b_.cmp_lt(kg, _c_C_ir)
            return off, b_.land(k_ok, c_ok)
        if spec.patch:
            # W is [K, Y, C] (X == 1): k_gemm = y*C + c, one divide (as A's).
            # The row goes through the runtime filter stride, so a filter
            # whose rows are not packed (stride_y != C) is read as laid out.
            base = b_.mul(k_out, params["p_B_stride_k"])
            y, c = magic_divmod(
                b_,
                kg,
                params["p_magic_k_cpg_mult"],
                params["p_magic_k_cpg_shift"],
                p_cpg,
                u24=True,
            )
            off = b_.add(b_.add(base, mul_u24(b_, y, params["p_B_stride_y"])), c)
            return off, b_.cmp_lt(kg, patch_kgemm)
        if split_ab:
            return b_offset_split(b_, k_out, kg)
        return B_desc.offset(b_, k_out=k_out, k_gemm=kg)

    if spec.group_merge > 1:
        # Swap once, here, rather than at the four consumer sites below: the
        # two closures are interchangeable by signature, and a per-site
        # conditional is how one of them (e.g. the wavelet path at the bottom)
        # quietly keeps the unmerged loader.
        b_descriptor = b_descriptor_merged

    # `k_off_capture` lets the closures pick up the current k0 from
    # the K-loop body without recompiling the loaders per iteration.
    # The list is mutated by `emit_load_phase`.
    k_off_capture: List[Optional[Value]] = [None]

    if spec.async_dma:
        # Async DRAM -> LDS via `raw_ptr_buffer_load_lds`. Each wave
        # writes lane-contiguous LDS at the wave-uniform base computed
        # by AsyncTileLoader. Consumers (the MFMA phase) must place an
        # `s_waitcnt(vmcnt=0)` before the first ds_read. The chunk width is
        # capped by the arch (CDNA3 moves only a dword per lane to LDS).
        a_loader, b_loader = async_tile_loaders(spec, arch)
        a_sync_loader = None
        b_sync_loader = None
    else:
        a_loader = None
        b_loader = None
        # Sync path: ``CoalescedTileLoader`` encapsulates the
        # "pick load_vec, per-thread div/mod into (row, col),
        # buffer_load_vN_f16 -> smem_store_vN_f16" pattern. Same per-iter
        # IR shape as the prior hand-rolled loop, but the per-thread
        # chunk math (``cols_per_vec``, ``vecs_per_thread``, OOB sentinel
        # routing via the descriptor's ``valid`` predicate) is centralised
        # so a future tile-shape sweep picks it up uniformly across
        # GEMM, conv, and attention loads.
        _xor_kw = {"col_xor": lds_col_xor} if lds_col_xor is not None else {}
        a_sync_loader = CoalescedTileLoader(
            tile_rows=block_m,
            tile_cols=block_k,
            block_size=threads,
            load_vec=load_vec_a,
            elem_dtype=ir_dtype_a,
            **_xor_kw,
        )
        b_sync_loader = CoalescedTileLoader(
            tile_rows=block_n,
            tile_cols=block_k,
            block_size=threads,
            load_vec=load_vec_b,
            elem_dtype=ir_dtype_b,
            **_xor_kw,
        )
        # Wavelet pipeline: load waves use a separate loader sized to the
        # number of load threads (num_load_waves * wave_size), not to
        # spec.block_size (math threads only).  Using the math-wave
        # block_size here causes vec_idx = e*math_threads + load_tid to
        # exceed the tile dimensions, writing LDS at wrong addresses and
        # producing NaN outputs.
        if spec.pipeline == "wavelet":
            a_wavelet_loader, b_wavelet_loader = _build_wavelet_loaders(
                num_load_waves=spec.num_load_waves,
                wave_size=spec.wave_size,
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                load_vec_a=load_vec_a,
                load_vec_b=load_vec_b,
                ir_dtype_a=ir_dtype_a,
                ir_dtype_b=ir_dtype_b,
            )
        else:
            a_wavelet_loader = None
            b_wavelet_loader = None

    # ---- A/B addressing, split into a K-invariant and a K-varying part ----
    # The descriptor DAG forms A's offset as n*s_n + hi*s_hi + wi*s_wi + c with
    # hi = ho*sH + y*dH - pH: every stride multiplies a sum of an output-position
    # term (fixed per loader row) and a filter-position term (moving with k), so
    # no product in it is loop-invariant. Distributing the strides separates a
    # row part -- the Ho/Wo magic divisions and the n/hi/wi products, which LLVM
    # hoists out of the K loop -- from a k part of one stride step per filter
    # axis. The k decode's remainder products and B's filter strides (both
    # bounded by the reduction extent) use 24-bit multiplies; the host enforces
    # the bound (conv_args.MUL24_REDUCTION_LIMIT).
    split_ab = not p.is_pointwise and not p.is_3d and a_mhw_index_fn is None
    if split_ab:
        s_hi = params["p_A_stride_hi"]
        s_wi = params["p_A_stride_wi"]
        neg_pH = b.sub(c0, p_pH)
        neg_pW = b.sub(c0, p_pW)
        # One filter row / column step in A's offset.
        a_ystep = b.mul(p_dH, s_hi)
        a_xstep = b.mul(p_dW, s_wi)
        # Merged: the A channel slab is the merged group's, Gm channels wide.
        a_group_base = b.mul(group_idx, c_gm if merged else p_cpg) if grouped else None

    def k_decode(b_: IRBuilder, k_val: Value) -> Tuple[Value, Value, Value]:
        """k -> (y, x, c) through the runtime magic pairs for cpg and X.

        Under ``group_merge`` the innermost field of k is the merged group
        (the merged per-group channel run is Gm wide), split off with a shift
        and a mask; ``c`` is then the in-merge group index, which is both A's
        channel within the merged slab and the diagonal coordinate of B.
        """
        if merged:
            q_c = b_.lshr(k_val, c_gm_shift)
            c = b_.land(k_val, c_gm_mask)
            y, x = magic_divmod(
                b_,
                q_c,
                params["p_magic_k_X_mult"],
                params["p_magic_k_X_shift"],
                p_X,
                u24=True,
            )
            return y, x, c
        q_c, c = magic_divmod(
            b_,
            k_val,
            params["p_magic_k_cpg_mult"],
            params["p_magic_k_cpg_shift"],
            p_cpg,
            u24=True,
        )
        y, x = magic_divmod(
            b_,
            q_c,
            params["p_magic_k_X_mult"],
            params["p_magic_k_X_shift"],
            p_X,
            u24=True,
        )
        return y, x, c

    def a_row_decode(b_: IRBuilder, m_val: Value):
        """The output pixel ``(n, ho, wo)`` of GEMM row ``m`` (divide by Wo,
        then Ho): the row geometry a_offset_split and a_offset_patch share."""
        q_wo, wo = magic_divmod(
            b_,
            m_val,
            params["p_magic_m_Wo_mult"],
            params["p_magic_m_Wo_shift"],
            p_Wo,
        )
        n, ho = magic_divmod(
            b_,
            q_wo,
            params["p_magic_m_Ho_mult"],
            params["p_magic_m_Ho_shift"],
            p_Ho,
        )
        return n, ho, wo

    def a_offset_split(b_: IRBuilder, m_val: Value, k_val: Value):
        # Row part: m -> (n, ho, wo), the (hi, wi) origin and the base offset.
        n, ho, wo = a_row_decode(b_, m_val)
        hi0 = b_.add(b_.mul(ho, p_sH), neg_pH)
        wi0 = b_.add(b_.mul(wo, p_sW), neg_pW)
        base = b_.add(
            b_.add(b_.mul(n, params["p_A_stride_n"]), b_.mul(hi0, s_hi)),
            b_.mul(wi0, s_wi),
        )
        if grouped:
            base = b_.add(base, a_group_base)
        # k part.
        y, x, c = k_decode(b_, k_val)
        # Plain multiplies on purpose: masking these two kept extra values
        # live and pushed large tiles past an occupancy step.
        hi = b_.add(hi0, b_.mul(y, p_dH))
        wi = b_.add(wi0, b_.mul(x, p_dW))
        ok = b_.land(
            b_.cmp_ult(hi, p_Hi),
            b_.cmp_ult(wi, p_Wi),
        )
        ok = b_.land(ok, b_.cmp_lt(y, p_Y))
        off = b_.add(b_.add(b_.add(base, b_.mul(y, a_ystep)), b_.mul(x, a_xstep)), c)
        return off, ok

    if spec.patch:
        if not split_ab or grouped:
            raise ValueError("patch needs the ungrouped 2-D split addressing path")
        # The reduction depth Y*C (X == 1): B's bound, and A's through y < Y.
        patch_kgemm = b.mul(p_Y, p_cpg)

    def a_offset_patch(b_: IRBuilder, m_val: Value, k_val: Value):
        # Row part as a_offset_split's (no padding: hi0 = ho*sH, wi0 = wo*sW).
        n, ho, wo = a_row_decode(b_, m_val)
        base = b_.add(
            b_.add(b_.mul(n, params["p_A_stride_n"]), b_.mul(b_.mul(ho, p_sH), s_hi)),
            b_.mul(b_.mul(wo, p_sW), s_wi),
        )
        # k part: k = y*C + c, one divide; every tap is inside the image.
        y, c = magic_divmod(
            b_,
            k_val,
            params["p_magic_k_cpg_mult"],
            params["p_magic_k_cpg_shift"],
            p_cpg,
            u24=True,
        )
        off = b_.add(b_.add(base, b_.mul(y, s_hi)), c)
        return off, b_.cmp_lt(y, p_Y)

    def b_offset_split(b_: IRBuilder, k_out: Value, kg: Value):
        base = b_.mul(k_out, params["p_B_stride_k"])
        y, x, c = k_decode(b_, kg)
        off = b_.add(
            b_.add(
                b_.add(base, mul_u24(b_, y, params["p_B_stride_y"])),
                mul_u24(b_, x, params["p_B_stride_x"]),
            ),
            c,
        )
        return off, b_.cmp_lt(y, p_Y)

    schedule = SchedulePolicy.for_pipeline(
        "async_dma" if spec.async_dma else spec.pipeline
    )
    schedule.emit_prologue(b)

    def emit_load_phase(k_off: Value, A_dst: Value, B_dst: Value) -> None:
        """Global -> LDS copy for one K tile via the descriptor DAG.

        For A: each (a_row, a_col) inside the block maps to
            m = block_m_off + a_row
            k = k_off + a_col
        and the A descriptor turns (m, k) -> NHWC linear offset with
        the convolution bounds check (pad on y/x, embed for hi/wi).
        The buffer rsrc is created with flag 0x00027000 which encodes
        proper bounds checking; OOB byte offsets silently return 0
        (the runbook §6.1 lever for tail-safe loads).

        For B: same (b_row, b_col) -> (k_out, k_gemm) -> KYXC linear
        offset, also bounds-checked via the pad on y/x (catches the
        partial-last-tile case).

        `spec.async_dma=True` switches the load path to
        ``AsyncTileLoader`` + ``raw_ptr_buffer_load_lds`` (runbook §6.3).
        Otherwise we use ``CoalescedTileLoader`` which emits the
        register-staged ``buffer_load_vN -> smem_store_vN`` pipeline.
        """
        k_off_capture[0] = k_off

        if spec.async_dma:
            # ``CACHE_STREAM`` (SLC=1) is correct here: each K-tile is
            # consumed exactly once by the MFMA phase of the same iter
            # and then overwritten by the next iter's prefetch. Marking
            # the loads as streaming keeps them from evicting useful
            # cache lines (e.g. the B matrix's columns that *will* be
            # re-read across multiple M-tiles within the same XCD).
            from rocke.core.ir import CACHE_STREAM

            a_slot = a_loader.bind(b, smem_dst=A_dst, wave_id=warp_id)
            a_slot.issue(
                b,
                tid=tid,
                rsrc=a_rsrc,
                descriptor=a_descriptor,
                coherency=CACHE_STREAM,
            )
            b_slot = b_loader.bind(b, smem_dst=B_dst, wave_id=warp_id)
            b_slot.issue(
                b,
                tid=tid,
                rsrc=b_rsrc,
                descriptor=b_descriptor,
                coherency=CACHE_STREAM,
            )
            return

        # Sync path: ``CoalescedTileLoader.load`` emits the per-thread
        # ``buffer_load_vN_f16 -> smem_store_vN_f16`` chunks. Each
        # callback gets ``(row, col)`` inside the tile-local frame and
        # returns the global element offset + validity predicate, so
        # the conv-coord-transform DAG drives the address arithmetic
        # while the loader owns the thread distribution.
        if a_load_override is not None:
            a_load_override(b, spec, k_off, A_dst, grid, input_cache_context)
        else:
            a_sync_loader.load(
                b,
                tid=tid,
                smem_dst=A_dst,
                descriptor=a_descriptor,
                rsrc=a_rsrc,
            )
        b_sync_loader.load(
            b,
            tid=tid,
            smem_dst=B_dst,
            descriptor=b_descriptor,
            rsrc=b_rsrc,
        )

    def emit_wmma_phase(
        A_src: Value, B_src: Value, iter_vars: Sequence[Value]
    ) -> List[Value]:
        """One K-tile of WMMA atoms, fully MMA-contract driven (gfx1151).

        Mirrors ``gemm_universal._emit_wmma_phase``: operand fragments come from
        the op's A/B layout maps and the matmul is emitted target-neutrally via
        :meth:`IRBuilder.mma` (the backend selects the WMMA intrinsic). The A
        map yields ``(row, k)`` and the B map ``(k, col)``; both LDS tiles store
        the M/N index as the row and K as the column, so we read the M-coord
        from the A map and the N-coord (= ``col``) from the B map.
        """
        a_map = op.a_layout()
        b_map = op.b_layout()
        _frag_xor_kw = {"col_xor": lds_col_xor} if lds_col_xor is not None else {}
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
                        **_frag_xor_kw,
                    )
                )
            b_cols = []
            for ni in range(mfmas_n):
                atom_row = b.add(warp_n_off, b.const_i32(ni * spec.warp_tile_n))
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
                        **_frag_xor_kw,
                    )
                )
            flat = 0
            for mi in range(mfmas_m):
                for ni in range(mfmas_n):
                    new_accs[flat] = b.mma(op, a_rows[mi], b_cols[ni], new_accs[flat])
                    flat += 1
        return new_accs

    if spec.dtl:
        if op.family == "wmma" or a_per_lane != 8 or b_per_lane != 8:
            raise ValueError("dtl needs MFMA fragments of one 16-byte chunk")
        if a_operand_override is not None or a_load_override is not None:
            raise ValueError("dtl does not take A load / operand overrides")
        _dtl_cpr = block_k // 8
        _dtl_mask = b.const_i32((min(_dtl_cpr, 8) - 1) << 3)

    def dtl_col(row: Value, col: Value) -> Value:
        # dtl: chunk c of row r sits at slot c ^ (r & (min(cpr, 8) - 1)) (col is
        # chunk-aligned; _dtl_mask holds that mask shifted to elements)
        if not spec.dtl:
            return col
        return b.xor(col, b.land(b.shl(row, b.const_i32(3)), _dtl_mask))

    def emit_dtl_load(k_off: Value, A_dst: Value, B_dst: Value) -> None:
        """dtl: one K tile of A and B as 16-byte DRAM->LDS DMAs; lane l of
        wave w in pass p fills packed slot (p * threads + w * 64 + l), whose
        row r and slot s take the global chunk s ^ (r & (min(cpr, 8) - 1)) of
        that row."""
        from kernels.common._conv_implicit_gemm_common import dma_lds_at
        from rocke.core.ir import I32 as _I32, I64 as _I64

        k_off_capture[0] = k_off
        c_oob = b.const_i32((1 << 31) - 1)
        c_eb = b.const_i32(2)
        c_cpr = b.const_i32(_dtl_cpr)
        for dst, rows, desc, rsrc in (
            (A_dst, block_m, a_descriptor, a_rsrc),
            (B_dst, block_n, b_descriptor, b_rsrc),
        ):
            wave_base = b.smem_ptr_add(
                b.smem_addr_of(dst),
                b.zext(b.mul(warp_id, b.const_i32(64 * 16)), _I64),
            )
            sbase = b.readfirstlane(b.trunc(wave_base, _I32))
            for p_ in range(rows * _dtl_cpr // threads):
                chunk = b.add(tid, b.const_i32(p_ * threads))
                row = b.div(chunk, c_cpr)
                slot = b.mod(chunk, c_cpr)
                col = b.shl(
                    b.xor(slot, b.land(row, b.const_i32(min(_dtl_cpr, 8) - 1))),
                    b.const_i32(3),
                )
                off, valid = desc(b, row, col)
                voff = b.mul(off, c_eb)
                if valid is not None:
                    voff = b.select(valid, voff, c_oob)
                dma_lds_at(b, rsrc, sbase, p_ * threads * 16, voff, c0)

    def emit_mfma_phase(
        A_src: Value, B_src: Value, iter_vars: Sequence[Value]
    ) -> List[Value]:
        """One K-tile worth of MFMAs across all per-warp atom positions.

        For the `compv4`/`compv3` pipelines we interleave sched_group_barrier
        hints inside the K-atom loop so the AMDGPU backend overlaps DS_read
        + MFMA + VMEM traffic. The hints don't reorder our SSA — they tell
        the post-RA scheduler what groups to keep together.
        """
        if op.family == "wmma":
            return emit_wmma_phase(A_src, B_src, iter_vars)
        # Tile-level lane decode (CK Tile ``BlockGemmAdaptor`` analogue):
        #   16x16:  m_in_atom = lane % 16,  k_blk = lane / 16,  n_in_atom = lane % 16
        #   32x32:  m_in_atom = lane % 32,  k_blk = lane / 32,  n_in_atom = lane % 32
        # ``decode_mfma_lanes`` returns a frozen :class:`LaneDecode`
        # carrying these as named SSA fields, so the MFMA loop never
        # mis-derives them (a perennial copy-paste hazard).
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
                a_row = b.add(
                    warp_m_off, b.add(b.const_i32(mi * spec.warp_tile_m), m_in_atom)
                )
                if a_operand_override is not None:
                    a_rows.append(
                        a_operand_override(
                            b,
                            spec,
                            a_row,
                            k_off_capture[0],
                            col_base,
                            a_per_lane,
                            grid,
                            input_cache_context,
                        )
                    )
                else:
                    a_rows.append(
                        _load_mma_operand(
                            b,
                            A_src,
                            a_row,
                            dtl_col(a_row, col_base),
                            a_per_lane,
                            smem_dtype=_smem_dtype,
                            data=spec.data,
                        )
                    )

            b_cols = []
            for ni in range(mfmas_n):
                b_row = b.add(
                    warp_n_off, b.add(b.const_i32(ni * spec.warp_tile_n), n_in_atom)
                )
                b_cols.append(
                    _load_mma_operand(
                        b,
                        B_src,
                        b_row,
                        dtl_col(b_row, col_base),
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

            # sched_group_barrier hints for `compv3`/`compv4`. The group
            # masks follow the runbook §7.3 convention:
            #   0x100 = DS_READ, 0x008 = MFMA, 0x020 = DS_WRITE, 0x040 = VMEM
            #
            # We tell the scheduler: one group of (mfmas_m + mfmas_n)
            # DS_READs (one per row of A and one per col of B inside
            # this kk step), then one group of mfmas_m * mfmas_n
            # MFMAs. Forcing DS_READs ahead of MFMAs gives the
            # backend latitude to issue the LDS reads early so the
            # MFMA pipeline doesn't stall waiting for operands.
            #
            # Tried alternative patterns:
            # - 1+1 paired (DS+MFMA+DS+MFMA...): 175 TFLOPS (worse).
            # - none:                            tested below.
            # - 1 DS group + 1 MFMA group:       186 TFLOPS (best).
            schedule.emit_after_mfma_step(
                b,
                ds_read_count=(mfmas_m + mfmas_n) * _ds_reads_per_frag,
                mfma_count=mfmas_m * mfmas_n * _mfmas_per_mma,
            )

        return new_accs

    # ---- the K loop ----
    # Three code paths:
    #
    # 1) Sync path (`async_dma=False`, `unroll_k=False`): emit a
    #    single `scf.for_iter` body (load + barrier + MFMA + barrier).
    #    No software pipelining; each iter waits for its own load.
    # The K-loop *structure* determines the branch — not the pipeline string.
    # "mem", "compv3", and "compv4" all share the same scf.for_iter shape;
    # their differences (scheduling hints, double-buffering) are handled inside
    # emit_mfma_phase and the LDS allocation, not by the K-loop itself.
    # A new branch is only introduced when the loop structure itself changes.
    #
    # 2) unroll_k: double-buffer ping-pong, the scf.for_iter body unrolled
    #    twice. Stage tile t+1 into the alternate buffer while MFMA runs on
    #    tile t.
    #
    # 3) not async_dma (mem/compv3/compv4/basic): single scf.for_iter with
    #    emit_load_phase -> sync -> emit_mfma_phase -> sync per tile.
    #

    # ---- D descriptor + epilogue dispatch (shared by every K-loop driver) ----
    # Built before the K-loop so the wavelet branch, which emits its epilogue
    # from inside the math-wave region, runs exactly the same store code as
    # the straight-line drivers instead of a second compile-time copy.
    if p.is_pointwise:
        D_desc = None

        def d_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            # Pointwise D is a flat [M, K] matrix; no pad guards apply, so the
            # address has no validity predicate (None) beyond the store bounds.
            # Ungrouped, K == kpg. Grouped, the group's columns start at g*kpg
            # (the loaders' k_out_group_base) within a row of all K channels.
            if grouped:
                k_out = b_.add(k_out_group_base, n_val)
                return b_.add(b_.mul(m_val, p_K), k_out), None
            return b_.add(b_.mul(m_val, p_kpg), n_val), None

    else:
        D_desc = make_d_descriptor_dynamic(b, params, is_3d=p.is_3d)
        # Grouped conv: the per-warp N coord is within-group (n_val < kpg);
        # recover the absolute N[D]HWK output filter k_out = g*kpg + n_val.
        # Merged: g is the merged group and the merged kpg is Gm, so the same
        # expression yields k_out = merged_group*Gm + g_n.
        _k_out_grp_base = (
            b.mul(
                group_idx if split or spec.group_fast_raster else b.block_id_z(),
                c_gm if merged else p_kpg,
            )
            if grouped
            else None
        )

        def d_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            k_out = n_val if _k_out_grp_base is None else b_.add(_k_out_grp_base, n_val)
            return D_desc.offset(b_, m=m_val, k_out=k_out)

        if spec.out_nchw:
            # NCHW Y: the same (m -> n, ho, wo) decode, strides (K*Ho*Wo,
            # Wo, 1) and Ho*Wo per output channel.
            from rocke.helpers.transforms import DynamicTensorDescriptor
            from kernels.common._conv_implicit_gemm_common import (
                spatial_unmerge_dynamic,
            )

            if p.is_3d:
                raise ValueError("out_nchw: 2-D only")
            _hw = b.mul(params["p_Ho"], params["p_Wo"])
            D_desc = DynamicTensorDescriptor.create(
                "D_nkhw",
                coord_names=["n", "ho", "wo", "k_out"],
                strides=[params["p_D_stride_n"], params["p_Wo"], b.const_i32(1), _hw],
            ).transform(
                spatial_unmerge_dynamic(params, upper="m", prefix="m_", is_3d=False)
            )

    if split:
        # Stage 1 stores into slab ``slice`` of the [ks_count][M][K] fp32
        # workspace. The slab is a packed N[D]HWK tensor like D, so D's
        # descriptor addresses it; only the slab base is added.
        _slab_base = b.mul(slice_id, b.mul(p_M, p_K))
        _d_addr_out = d_addr

        def d_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            off, valid = _d_addr_out(b_, m_val, n_val)
            return b_.add(_slab_base, off), valid

        d_rsrc = make_buffer_resource(b, p_ws, num_bytes=p_ws_bytes).rsrc
        _epi_spec = dc_replace(spec, data=dc_replace(spec.data, dtype_d="fp32"))
    else:
        _epi_spec = spec

    # The GEMM-N extent the tile covers: kpg, or kpg*Gm == Gm under merge. The
    # true kpg (1 on depthwise) would clamp away Gm-1 of every Gm real outputs
    # -- silently, as a wrong answer rather than a crash.
    c_N_bound = c_gm if merged else p_kpg
    # The cshuffle store width when the spec leaves it open: the widest power of
    # two dividing the per-group output channel run, the same width
    # ``is_valid_spec`` derives (and the C++ engine emits). Under merge that run
    # is the merged kpg, Gm. A fixed width wider than the run would fail the
    # epilogue's whole-vector bound check and drop the outputs it covers.
    if spec.vector_size_c is not None:
        _max_store_vec = spec.vector_size_c
    else:
        _max_store_vec = ImplicitGemmConvSpec.default_vector_sizes(
            p_load.cpg, p_load.kpg, spec.data.dtype_d
        )[2]

    def _emit_fwd_epilogue(final_accs_in):
        """Store the accumulators through ``d_addr`` with runtime bounds."""
        if spec.epilogue == "cshuffle":
            cshuffle_kwargs = {
                "out_dtype": _epi_spec.data.dtype_d,
                "max_store_vec": _max_store_vec,
                "no_alias": spec.cshuffle_no_alias,
            }
            if op.family == "wmma":
                epi = CShuffleEpilogue.from_grid_op(op=op, grid=grid, **cshuffle_kwargs)
            else:
                epi = CShuffleEpilogue.from_grid(
                    atom=spec.atom, grid=grid, **cshuffle_kwargs
                )
            # Wavelet needs two WAR barriers, not one: the load waves overwrite
            # the A/B LDS that the cshuffle store then reuses, so a single
            # barrier before the store leaves the re-read racing them.
            epi = dc_replace(epi, war_barriers=(2 if spec.pipeline == "wavelet" else 1))
            if spec.out_nchw:
                epi = dc_replace(epi, m_major_vec=spec.out_nchw)
            epi.store(
                b,
                accs=final_accs_in,
                addr_fn=d_addr,
                d_rsrc=d_rsrc,
                bounds=(p_M, c_N_bound),
            )
        elif op.family == "wmma":
            # RDNA/WMMA keeps the explicit per-warp/lane decomposition; it
            # predates the helper-based path.
            emit_direct_epilogue_wmma(
                b,
                _epi_spec,
                op,
                final_accs_in,
                warp_m_idx,
                warp_n_idx,
                lane,
                block_m_off_v,
                block_n_off_v,
                d_rsrc,
                c0,
                addr_fn=d_addr,
                p_M=p_M,
                p_kpg=c_N_bound,
            )
        else:
            DirectEpilogue(
                atom=spec.atom, grid=grid, out_dtype=_epi_spec.data.dtype_d
            ).store(
                b,
                accs=final_accs_in,
                addr_fn=d_addr,
                d_rsrc=d_rsrc,
                bounds=(p_M, c_N_bound),
            )

    if spec.pipeline == "wavelet":
        # ----------------------------------------------------------------
        # WAVELET pipeline — load/math wave specialization (CK Tile #8009).
        #
        # Reference: gemm_pipeline_ag_bg_cr_wavelet.hpp
        #
        # The workgroup is split into two roles identified by warp_id:
        #   math waves  [0,          n_math_warps)  — LDS reads + MFMA + epilogue
        #   load waves  [n_math_warps, total_warps)  — DRAM→register fetch + LDS write
        #
        # Both roles share a single LDS buffer (no ping-pong).
        #
        # Barrier protocol (must be bit-identical in both branches):
        #
        #   MATH branch:
        #     barrier_0
        #     for i in 0..K-2:
        #       MFMA(LDS)
        #       barrier_A          ← math done reading LDS
        #       barrier_B          ← wait for load to write next tile
        #     MFMA(LDS)            ← tail, no barriers
        #     [epilogue — emits N_epi barriers]
        #
        #   LOAD branch:
        #     fetch tile 0 → regs
        #     store regs → LDS
        #     barrier_0
        #     for i in 0..K-2:
        #       fetch tile i+1 → regs   ← overlaps math MFMA
        #       barrier_A                ← wait for math to release LDS
        #       store regs → LDS
        #       barrier_B                ← signal LDS ready
        #     [epilogue stub — N_epi bare barriers, no stores]
        #
        # Total barriers per branch: 1 + 2*(K-1) + N_epi
        #
        # N_epi = 3 for cshuffle (step-0 WAR#1 + step-1 WAR#2 + step-2 LDS RAW),
        #         1 for cshuffle_no_alias (step-2 RAW only),
        #         0 for default/wmma direct epilogues.
        # epilogue_override is incompatible with wavelet (unknown N_epi).
        # ----------------------------------------------------------------
        if epilogue_override is not None:
            raise ValueError(
                "pipeline='wavelet' does not support epilogue_override "
                "(barrier count of the override is unknown)"
            )
        if a_operand_override is not None:
            raise ValueError(
                "pipeline='wavelet' does not support a_operand_override on WMMA: "
                "emit_wmma_phase uses fragment loads from LDS directly and does "
                "not consult a_operand_override."
            )

        if op.family == "mma":
            # The exec-mask MFMA wavelet path has an unfixable data race:
            # the math section reads a single-buffer LDS that the load section
            # overwrites every K iteration. True concurrent execution (different
            # SIMD units) is required, but rocke emits flat sequential code with
            # no cross-section barriers, so math reads garbage after iteration 0.
            # is_valid_spec already blocks this via the WMMA-only guard, so this
            # branch is unreachable in normal use. Raise here to make any direct
            # call fail loudly instead of silently producing wrong results.
            raise ValueError(
                "pipeline='wavelet' is not supported for MFMA/CDNA targets: "
                "the exec-mask split path has a data race (single LDS buffer "
                "overwritten each K iteration with no cross-section barriers). "
                "Use is_valid_spec() to reject this combination before building."
            )

        # WMMA path: scf_if_else (gfx1250).
        #
        # gfx1250 has separate VMEM and WMMA issue slots, so load and math
        # waves truly overlap without exec-mask interleaving. The LLVM br i1
        # divergent branch is fine here — the hardware concurrency comes
        # from the distinct issue queues, not from hardware scheduling at
        # s_barrier. Keep scf_if_else to avoid changing the validated path.
        n_math_warps = spec.warp_m * spec.warp_n
        launch_block = spec.launch_block_size
        b.kernel.attrs["max_workgroup_size"] = launch_block

        _epi_barriers = compute_wavelet_epi_barriers(
            spec.epilogue, spec.cshuffle_no_alias
        )

        def _fwd_epilogue_with_acc_transform(accs_in):
            _emit_fwd_epilogue(
                _apply_accumulator_epilogue(b, spec.acc_epilogue, accs_in)
            )

        emit_wavelet_kloop_dynamic(
            b=b,
            warp_id=warp_id,
            tid=tid,
            n_math_warps=n_math_warps,
            math_block_size=spec.block_size,
            k_lo=split_k_lo if split else c0,
            k_hi=split_k_hi if split else c_K_gemm,
            block_k=block_k,
            A_smem=A_smem,
            B_smem=B_smem,
            a_wavelet_loader=a_wavelet_loader,
            b_wavelet_loader=b_wavelet_loader,
            a_descriptor=a_descriptor,
            b_descriptor=b_descriptor,
            a_rsrc=a_rsrc,
            b_rsrc=b_rsrc,
            k_off_capture=k_off_capture,
            accs=accs,
            emit_mfma_phase=emit_mfma_phase,
            emit_epilogue_fn=_fwd_epilogue_with_acc_transform,
            epi_barriers=_epi_barriers,
        )
        return b.kernel

    if spec.unroll_k:
        # Double-buffered K-loop software pipeline.
        #
        # Stage tile it+1 into the alternate LDS buffer while the MFMA for
        # tile it reads the current buffer. The buffers are disjoint, so the
        # next tile's global->LDS writes overlap the current tile's ds_read +
        # MFMA work instead of being serialized behind a barrier.
        #
        # AOT: the trip count is the runtime ``p_K_gemm``, so the buffer for
        # an iteration cannot be picked by ``bufs[it % 2]`` — an LDS
        # allocation is a build-time SSA value. Instead the body is unrolled
        # twice and steps by 2*block_k, which binds each phase to a
        # Python-time buffer while still alternating them.
        #
        # One barrier per tile does double duty, exactly as in the
        # compile-time form: it publishes the tile just prefetched into the
        # other buffer, and it orders the current tile's ds_reads ahead of
        # the prefetch that reuses that buffer two tiles later.
        #
        # An odd tile count needs no guard: the trailing phase addresses
        # k >= K_gemm, whose coords fall outside the descriptor's padded
        # bounds, so the buffer resource returns zero and the MFMA adds
        # nothing. That is the same zero-fill the single-buffer path already
        # relies on for a partial last tile.
        c_2block_k = b.const_i32(2 * block_k)

        # Prologue: stage tile 0 into buf0 and publish it.
        emit_load_phase(c0, A_smem, B_smem)
        b.sync()

        for_op = b.scf_for_iter(c0, c_K_gemm, c_2block_k, accs, iv_name="k_unroll")
        with for_op as (k_unroll, iter_accs):
            k_odd = b.add(k_unroll, c_block_k)
            k_nxt_pair = b.add(k_unroll, c_2block_k)

            # Phase A: prefetch tile k+1 into buf1, MFMA tile k out of buf0.
            emit_load_phase(k_odd, A_smem2, B_smem2)
            k_off_capture[0] = k_unroll
            accs_a = emit_mfma_phase(A_smem, B_smem, list(iter_accs))
            # Publishes buf1 and drains buf0's ds_reads so the next
            # emit_load_phase may overwrite buf0.
            b.sync()

            # Phase B: the buffers swap roles.
            emit_load_phase(k_nxt_pair, A_smem, B_smem)
            k_off_capture[0] = k_odd
            accs_b = emit_mfma_phase(A_smem2, B_smem2, accs_a)
            b.sync()

            b.scf_yield(*accs_b)

        final_accs = for_op.results
    elif spec.prefetch_global_regs:
        # Register-prefetch form of the loop below
        # (emit_prefetch_global_regs_kloop, shared with wgrad). validate() keeps
        # async_dma, unroll_k and wavelet off this branch.
        if a_load_override is not None:
            raise ValueError(
                "prefetch_global_regs does not support an A load override: the "
                "override writes LDS itself instead of returning staged values"
            )
        final_accs = emit_prefetch_global_regs_kloop(
            b,
            tid=tid,
            k_lo=split_k_lo if split else c0,
            k_hi=split_k_hi if split else c_K_gemm,
            c_block_k=c_block_k,
            A_smem=A_smem,
            B_smem=B_smem,
            a_loader=a_sync_loader,
            b_loader=b_sync_loader,
            a_descriptor=a_descriptor,
            b_descriptor=b_descriptor,
            a_rsrc=a_rsrc,
            b_rsrc=b_rsrc,
            k_off_capture=k_off_capture,
            accs=accs,
            emit_mfma_phase=emit_mfma_phase,
        )
    elif spec.dtl:
        # Two LDS stages, unrolled 2x so each phase names its stage: wait for
        # the tile, one barrier (it also retires the other stage's reads of
        # the phase before), refill the other stage, MFMAs on this one. An
        # odd tile count's extra tile reads past K: zeros (descriptor bound).
        emit_dtl_load(c0, A_smem, B_smem)
        c_2bk = b.const_i32(2 * block_k)
        for_op = b.scf_for_iter(c0, c_K_gemm, c_2bk, accs, iv_name="k_dtl")
        with for_op as (k0, iter_vars):
            state = list(iter_vars)
            for ph, (cur, nxt) in enumerate(
                (
                    ((A_smem, B_smem), (A_smem2, B_smem2)),
                    ((A_smem2, B_smem2), (A_smem, B_smem)),
                )
            ):
                k_cur = k0 if ph == 0 else b.add(k0, c_block_k)
                b.s_waitcnt(vmcnt=0)
                b.sync()
                emit_dtl_load(b.add(k_cur, c_block_k), nxt[0], nxt[1])
                k_off_capture[0] = k_cur
                state = emit_mfma_phase(cur[0], cur[1], state)
            b.scf_yield(*state)
        b.s_waitcnt(vmcnt=0)
        b.sync()
        final_accs = for_op.results
    elif spec.uniform_k_decode:
        # Uniform per-tile reduction decode (ImplicitGemmConvSpec.uniform_k_decode).
        # Loop 1 runs when cpg is a multiple of tile_k and carries the tile's
        # (c0, x, y); loop 2 is the plain loop and runs otherwise. Exactly one
        # of the two has a non-empty range, chosen per problem from kernargs.
        if a_load_override is not None or m_index_fn is not None or not split_ab:
            raise ValueError(
                "uniform_k_decode takes the split A/B addressing without loader "
                "overrides"
            )
        _uk_lo = split_k_lo if split else c0
        _uk_hi = split_k_hi if split else c_K_gemm
        c1 = b.const_i32(1)
        uk_ok = b.cmp_eq(b.mod(p_cpg, c_block_k), c0)
        _uk_q = b.div(_uk_lo, p_cpg)
        uk_c0 = b.mod(_uk_lo, p_cpg)
        uk_x0 = b.mod(_uk_q, p_X)
        uk_y0 = b.div(_uk_q, p_X)
        uk_end = b.select(uk_ok, _uk_hi, _uk_lo)
        uk_cap: List[Optional[Tuple[Value, ...]]] = [None]

        def _uk_tile(ct: Value, xd: Value, yd: Value) -> Tuple[Value, ...]:
            hd = b.mul(yd, p_dH)
            wd = b.mul(xd, p_dW)
            a_off = b.add(b.add(b.mul(yd, a_ystep), b.mul(xd, a_xstep)), ct)
            b_off = b.add(b.add(b.mul(yd, p_B_stride_y), b.mul(xd, p_B_stride_x)), ct)
            return (
                b.sub(c0, hd),
                b.sub(p_Hi, hd),
                b.sub(c0, wd),
                b.sub(p_Wi, wd),
                b.cmp_lt(yd, p_Y),
                a_off,
                b_off,
            )

        def _a_uk(b_: IRBuilder, row: Value, col: Value):
            h_lo, h_hi, w_lo, w_hi, y_ok, a_off, _ = uk_cap[0]
            m_val = b_.add(block_m_off_v, row)
            q_wo, wo = magic_divmod(
                b_,
                m_val,
                params["p_magic_m_Wo_mult"],
                params["p_magic_m_Wo_shift"],
                p_Wo,
            )
            n, ho = magic_divmod(
                b_,
                q_wo,
                params["p_magic_m_Ho_mult"],
                params["p_magic_m_Ho_shift"],
                p_Ho,
            )
            hi0 = b_.add(b_.mul(ho, p_sH), neg_pH)
            wi0 = b_.add(b_.mul(wo, p_sW), neg_pW)
            base = b_.add(
                b_.add(b_.mul(n, params["p_A_stride_n"]), b_.mul(hi0, s_hi)),
                b_.mul(wi0, s_wi),
            )
            if grouped:
                base = b_.add(base, a_group_base)
            ok = b_.land(
                b_.land(b_.cmp_ge(hi0, h_lo), b_.cmp_lt(hi0, h_hi)),
                b_.land(b_.cmp_ge(wi0, w_lo), b_.cmp_lt(wi0, w_hi)),
            )
            return b_.add(b_.add(base, a_off), col), b_.land(ok, y_ok)

        def _b_uk(b_: IRBuilder, row: Value, col: Value):
            y_ok, _, b_off = uk_cap[0][4:]
            n_val = b_.add(block_n_off_v, row)
            k_out = b_.add(k_out_group_base, n_val) if grouped else n_val
            off = b_.add(b_.add(b_.mul(k_out, p_B_stride_k), b_off), col)
            return off, y_ok

        def _uk_next(ct: Value, xd: Value, yd: Value) -> Tuple[Value, ...]:
            # Next tile: c0 wraps into the next filter tap.
            nc = b.add(ct, c_block_k)
            wrap_c = b.cmp_ge(nc, p_cpg)
            nc = b.select(wrap_c, c0, nc)
            nx = b.add(xd, b.select(wrap_c, c1, c0))
            wrap_x = b.cmp_ge(nx, p_X)
            nx = b.select(wrap_x, c0, nx)
            ny = b.add(yd, b.select(wrap_x, c1, c0))
            return nc, nx, ny

        n_acc = len(accs)
        uk_iter = list(accs) + [("uk_c", uk_c0), ("uk_x", uk_x0), ("uk_y", uk_y0)]
        if spec.regt_prefetch:
            # Mode-1 register prefetch over the uniform decode (regt_prefetch):
            # the next tile's (c0, x, y) is advanced and its loads issued
            # before the MMAs; a tile at or past uk_end is masked to the
            # out-of-range sentinel and reads zero.
            def _uk_masked(fn, tile_ok):
                def desc(b_, row, col):
                    off, ok = fn(b_, row, col)
                    return off, b_.land(ok, tile_ok)

                return desc

            def _uk_fetch(k_tile: Value, ct: Value, xd: Value, yd: Value):
                uk_cap[0] = _uk_tile(ct, xd, yd)
                k_off_capture[0] = k_tile
                tile_ok = b.cmp_lt(k_tile, uk_end)
                return (
                    a_sync_loader.load_global(
                        b, tid=tid, descriptor=_uk_masked(_a_uk, tile_ok), rsrc=a_rsrc
                    ),
                    b_sync_loader.load_global(
                        b, tid=tid, descriptor=_uk_masked(_b_uk, tile_ok), rsrc=b_rsrc
                    ),
                )

            def _uk_store(staged) -> None:
                a_sync_loader.store_lds(b, smem_dst=A_smem, staged=staged[0])
                b_sync_loader.store_lds(b, smem_dst=B_smem, staged=staged[1])

            _uk_store(_uk_fetch(_uk_lo, uk_c0, uk_x0, uk_y0))
            b.sync()
            for_uk = b.scf_for_iter(
                _uk_lo,
                uk_end,
                c_block_k,
                uk_iter,
                iv_name="k_uk",
                elide_trailing_barrier=False,
            )
            with for_uk as (k_uk, iter_vars):
                nxt = _uk_next(*iter_vars[n_acc:])
                _st = _uk_fetch(b.add(k_uk, c_block_k), *nxt)
                b.sched_barrier(0)
                k_off_capture[0] = k_uk
                new_accs = emit_mfma_phase(A_smem, B_smem, list(iter_vars[:n_acc]))
                lds_barrier_keep_vmem(b, arch)
                _uk_store(_st)
                lds_barrier_keep_vmem(b, arch)
                b.scf_yield(*new_accs, *nxt)
        else:
            for_uk = b.scf_for_iter(_uk_lo, uk_end, c_block_k, uk_iter, iv_name="k_uk")
            with for_uk as (k_uk, iter_vars):
                ct, xd, yd = iter_vars[n_acc:]
                uk_cap[0] = _uk_tile(ct, xd, yd)
                k_off_capture[0] = k_uk
                a_staged = a_sync_loader.load_global(
                    b, tid=tid, descriptor=_a_uk, rsrc=a_rsrc
                )
                b_staged = b_sync_loader.load_global(
                    b, tid=tid, descriptor=_b_uk, rsrc=b_rsrc
                )
                a_sync_loader.store_lds(b, smem_dst=A_smem, staged=a_staged)
                b_sync_loader.store_lds(b, smem_dst=B_smem, staged=b_staged)
                b.sync()
                new_accs = emit_mfma_phase(A_smem, B_smem, list(iter_vars[:n_acc]))
                b.sync()
                b.scf_yield(*new_accs, *_uk_next(ct, xd, yd))
        uk_accs = list(for_uk.results)[:n_acc]

        fb_iter = [(f"fb_{name}", v) for (name, _), v in zip(accs, uk_accs)]
        for_fb = b.scf_for_iter(uk_end, _uk_hi, c_block_k, fb_iter, iv_name="k0")
        with for_fb as (k0, iter_vars):
            emit_load_phase(k0, A_smem, B_smem)
            b.sync()
            new_accs = emit_mfma_phase(A_smem, B_smem, iter_vars)
            b.sync()
            b.scf_yield(*new_accs)
        final_accs = list(for_fb.results)
    elif spec.regt_prefetch:
        # Register-prefetch K loop (regt_prefetch): see the spec field.
        #   prologue: tile k_lo -> buf; barrier
        #   per tile: regs <- tile k+1; MMA(buf); barrier; buf <- regs; barrier
        # The buffer is rewritten only after the barrier that follows the last
        # MMA reading it. Every tile at or past _k_upper is masked to the
        # out-of-range sentinel, so it reads zero and adds nothing.
        if a_load_override is not None:
            raise ValueError("regt_prefetch does not support an a_load_override")
        _k_lo = split_k_lo if split else c0
        _k_upper = split_k_hi if split else c_K_gemm

        def _masked(fn, tile_ok):
            def desc(b_, row, col):
                off, ok = fn(b_, row, col)
                return off, (tile_ok if ok is None else b_.land(ok, tile_ok))

            return desc

        def _fetch(k_tile):
            k_off_capture[0] = k_tile
            tile_ok = b.cmp_lt(k_tile, _k_upper)
            return (
                a_sync_loader.load_global(
                    b, tid=tid, descriptor=_masked(a_descriptor, tile_ok), rsrc=a_rsrc
                ),
                b_sync_loader.load_global(
                    b, tid=tid, descriptor=_masked(b_descriptor, tile_ok), rsrc=b_rsrc
                ),
            )

        def _store(staged):
            a_sync_loader.store_lds(b, smem_dst=A_smem, staged=staged[0])
            b_sync_loader.store_lds(b, smem_dst=B_smem, staged=staged[1])

        _store(_fetch(_k_lo))
        b.sync()
        for_op = b.scf_for_iter(
            _k_lo,
            _k_upper,
            c_block_k,
            accs,
            iv_name="k_rpf",
            elide_trailing_barrier=False,
        )
        with for_op as (k_rp, iter_accs):
            _st = _fetch(b.add(k_rp, c_block_k))
            # Pin the prefetch ahead of the MMAs: the machine scheduler
            # otherwise sinks the loads (and their address math) to the
            # end of the WMMA block, leaving nothing to overlap.
            b.sched_barrier(0)
            k_off_capture[0] = k_rp
            new_accs = emit_mfma_phase(A_smem, B_smem, list(iter_accs))
            # The in-loop barriers order LDS only (lds_barrier_keep_vmem); each
            # ds_store already waits for its own load's data.
            lds_barrier_keep_vmem(b, arch)
            _store(_st)
            lds_barrier_keep_vmem(b, arch)
            b.scf_yield(*new_accs)
        final_accs = list(for_op.results)
    elif not spec.async_dma:
        # mem / compv3 / compv4 / basic: all use scf_for_iter — only bound changes to runtime.
        for_op = (
            b.scf_for_iter(split_k_lo, split_k_hi, c_block_k, accs, iv_name="k0")
            if split
            else b.scf_for_iter(c0, c_K_gemm, c_block_k, accs, iv_name="k0")
        )
        with for_op as (k0, iter_vars):
            emit_load_phase(k0, A_smem, B_smem)
            b.sync()
            new_accs = emit_mfma_phase(A_smem, B_smem, iter_vars)
            b.sync()
            b.scf_yield(*new_accs)
        final_accs = for_op.results
    else:
        # async_dma path: double-buffered ping-pong over the runtime K extent.
        bufs = [(A_smem, B_smem), (A_smem2, B_smem2)]

        pipeline = SoftwarePipeline(
            num_iters=0,  # unused by the dynamic driver; K comes from p_K_gemm
            double_buffer=double_buffer,
            wait_vmcnt=True,
            sync_after_wait=True,
            sync_before_issue=True,
            overlap_vmcnt=True,
        )

        def issue_load_dyn(k_offset_val, buf_pair):
            emit_load_phase(k_offset_val, buf_pair[0], buf_pair[1])

        def compute_dyn(k_offset_val, buf_pair, state):
            k_off_capture[0] = k_offset_val
            return emit_mfma_phase(buf_pair[0], buf_pair[1], state)

        final_accs = pipeline.run_ping_pong_dynamic(
            b,
            k_extent=c_K_gemm,
            block_k=block_k,
            # The kernel's own c0, not the helper's default fresh const 0: the
            # C++ k-loop driver passes ctx->c0, and the builder does not dedupe
            # constants, so the two engines must name the same value.
            k_lo=c0,
            buffers=bufs,
            iter_args=accs,
            issue_load_fn=issue_load_dyn,
            compute_fn=compute_dyn,
            schedule=schedule,
        )

    # ---- epilogue ----
    final_accs = _apply_accumulator_epilogue(b, spec.acc_epilogue, final_accs)
    if epilogue_override is not None:
        epilogue_override(b, spec, final_accs, grid, d_rsrc, extra_context)
    else:
        _emit_fwd_epilogue(final_accs)
        if split and spec.split_k_cluster:
            _emit_cluster_fold(
                b,
                spec,
                tid=tid,
                slice_id=slice_id,
                m0=block_m_off_v,
                n0=block_n_off_v,
                block_m=block_m,
                block_n=block_n,
                p_M=p_M,
                p_K=p_K,
                n_bound=c_N_bound,
                k_base=k_out_group_base,
                ws=p_ws,
                D=D,
            )
    return b.kernel


def _emit_cluster_fold(
    b: IRBuilder,
    spec: "ImplicitGemmConvSpec",
    *,
    tid,
    slice_id,
    m0,
    n0,
    block_m: int,
    block_n: int,
    p_M,
    p_K,
    n_bound,
    k_base,
    ws,
    D,
) -> None:
    """Fold the cluster's S slabs of this tile into D (``split_k_cluster``).

    Slice ``s`` owns rows ``[s*R, (s+1)*R)`` of the tile, R = ceil(TM / S);
    each thread walks 4-channel quads of those rows (D and the slabs are
    packed ``[M][K]``; :func:`fwd_split_k_cluster_problem_reason` requires
    K % 4 == 0 and kpg % 4 == 0 at build and launch admission, so a quad
    whose first channel is in bounds lies wholly in its group).
    """
    from rocke.helpers.io import pack_f32_to

    S = spec.split_k_cluster
    rows = -(-block_m // S)
    quads_per_row = block_n // 4
    n_quads = rows * quads_per_row
    threads = spec.block_size
    b.cluster_barrier()
    row0 = b.add(m0, b.mul(slice_id, b.const_i32(rows)))
    slab = b.mul(p_M, p_K)
    for t in range(-(-n_quads // threads)):
        q = b.add(tid, b.const_i32(t * threads))
        r = b.div(q, b.const_i32(quads_per_row))
        c = b.mul(b.sub(q, b.mul(r, b.const_i32(quads_per_row))), b.const_i32(4))
        m = b.add(row0, r)
        n = b.add(n0, c)
        ok = b.land(
            b.land(b.cmp_lt(q, b.const_i32(n_quads)), b.cmp_lt(m, p_M)),
            b.land(b.cmp_lt(m, b.add(m0, b.const_i32(block_m))), b.cmp_lt(n, n_bound)),
        )
        with b.scf_if(ok):
            k_out = n if k_base is None else b.add(k_base, n)
            off = b.add(b.mul(m, p_K), k_out)
            parts = []
            for s in range(S):
                o = off if s == 0 else b.add(b.mul(b.const_i32(s), slab), off)
                v = b.global_load_vN(ws, o, F32, 4)
                parts.append([b.vec_extract(v, i) for i in range(4)])
            tot = parts[0]
            for pp in parts[1:]:
                tot = [b.fadd(x, y) for x, y in zip(tot, pp)]
            b.global_store_vN(D, off, pack_f32_to(b, tot, dtype=spec.data.dtype_d), 4)


def async_tile_loaders(
    spec: "ImplicitGemmConvSpec", arch: str = "gfx950"
) -> Tuple[AsyncTileLoader, AsyncTileLoader]:
    """The A and B loaders of the ``async_dma`` path, built from ``spec``.

    contig_cols: the tile's col axis is the reduction index (y, x, c) and only
    the inner ``c`` is stride-1, so a chunk wider than cpg -- or one that does
    not divide it -- would straddle a filter position and fetch the wrong
    elements with no diagnostic. The chunk width is therefore chosen from the
    build-time cpg and baked into the ISA: the binary is only correct for a
    cpg its chunk widths divide. That makes them a capability of the binary,
    which is why this is a function the kernel cache can call too rather than
    inline builder code.

    ``arch`` caps the chunk width at what the target's ``buffer_load_lds`` can
    actually move per lane (``ArchTarget.async_lds_max_dwords``): CDNA3 has
    only the dword form, the b96/b128 forms arrived with CDNA4. Passing a
    wider one is not a compile error -- the AMDGPU backend aborts the process
    with ``LLVM ERROR: Do not know how to expand this operator's operand!`` --
    so the cap has to be applied here, where the width is chosen.
    """
    from rocke.core.arch import ArchTarget

    p = spec.problem
    max_dwords = ArchTarget.from_gfx(arch).async_lds_max_dwords
    a_loader = AsyncTileLoader.from_tile(
        tile_rows=spec.tile_m,
        tile_cols=spec.tile_k,
        block_size=spec.block_size,
        wave_size=spec.wave_size,
        elem_dtype=_ir_dtype(spec.data.dtype_a),
        max_dwords=max_dwords,
        contig_cols=p.cpg,
    )
    b_loader = AsyncTileLoader.from_tile(
        tile_rows=spec.tile_n,
        tile_cols=spec.tile_k,
        block_size=spec.block_size,
        wave_size=spec.wave_size,
        elem_dtype=_ir_dtype(spec.data.dtype_b),
        max_dwords=max_dwords,
        contig_cols=p.cpg,
    )
    return a_loader, b_loader


def build_implicit_gemm_conv(
    spec: "ImplicitGemmConvSpec", *, arch: str = "gfx950"
) -> "KernelDef":
    """Build the IR for one implicit-GEMM forward convolution kernel.

    Public API: takes only ``spec`` and ``arch``.  For internal extension via
    descriptor callbacks (``extra_params``, ``m_index_fn``, etc.) call
    :func:`_build_implicit_gemm_conv_impl` directly.
    """
    return _build_implicit_gemm_conv_impl(spec, arch=arch)
