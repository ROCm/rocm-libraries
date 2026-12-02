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
    BF16,
    CACHE_STREAM,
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
from rocke.helpers.layouts import LdsLayout
from rocke.helpers.loads import AsyncTileLoader, CoalescedTileLoader
from rocke.helpers.mfma_gemm_inner import decode_mfma_lanes
from rocke.helpers.pipeline import SoftwarePipeline
from rocke.helpers.schedule import SchedulePolicy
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
    _emit_tf32_presplit_mma,
    _f32_k_pack_applies,
    _f32_k_pack_degree,
    _load_mma_operand,
    _tf32_presplit_applies,
    _tf32_presplit_frag,
    _tf32_presplit_layout,
    _tf32_presplit_store,
    _mfma_issues_per_mma,
    _tf32_mfma_reason,
    _build_wavelet_loaders,
    compute_wavelet_epi_barriers,
    emit_param_block,
    emit_direct_epilogue_wmma,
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
    # Register-prefetch K loop (the wgrad ``prefetch_global_regs`` loop): each
    # iteration stores the tile it carries in VGPRs to LDS, publishes it, and
    # only then issues the next tile's global reads, which stay in flight under
    # this tile's MFMAs. Register-staged loads only (not async_dma, unroll_k or
    # the wavelet pipeline). False (the default) emits none of this.
    prefetch_global_regs: bool = False
    # Non-temporal (streaming) fp32 output stores in the cshuffle epilogue:
    # the output is written once and never re-read by the kernel, so the wide
    # stores bypass cache allocation. Memory-bound layers (large pointwise
    # outputs) gain; compute-bound ones may not, so the AOT grid builds it as a
    # variant. False (the default) emits the plain store.
    nontemporal_store: bool = False
    # Per-tile uniform reduction decode. The plain addressing splits every
    # load chunk's k = k_off + col into (y, x, c) -- (z, y, x, c) in 3-D --
    # with magic divisions and forms the A offset and bounds from
    # runtime-stride products: per chunk, per K tile, in VALU next to the
    # loads. When cpg is a multiple of tile_k a K tile never straddles a filter
    # tap, so the tap is the tile's and c is its first channel plus the
    # column: the decode runs once per tile on the uniform k_off (scalar), and
    # each chunk adds a uniform tap offset to a loop-invariant per-thread one.
    # The overlapped register-prefetch loop carries the taps of its next two
    # tiles as iteration arguments. There is no fallback in the binary: the
    # kernel serves only problems with cpg % tile_k == 0 (checked by
    # is_valid_spec_for_problem and identity_supports_problem). Not with the
    # pointwise or group-merged addressing. False (the default) emits none of
    # this; tags the name ``ukd``.
    uniform_k_decode: bool = False
    # TF32 global pre-split, per GEMM operand (A = input X, B = filter W).
    # When set, the operand's buffer is not the fp32 tensor but its pre-split
    # image (``kernels.common.conv_tf32_presplit``: per chunk of the loader's
    # vector width, the bf16 ``big`` halves then the ``small`` halves, in the
    # fp32 chunk's own bytes), written by the pre-pass ahead of this kernel.
    # The pre-split LDS store then takes the two halves straight from the
    # loaded vector instead of splitting it: same values, same MFMA order, so
    # the result is bit-for-bit the in-kernel split's. Needs the pre-split LDS
    # tiles (TF32 on a BF16x3 atom, register-staged loads). The caller owns the
    # workspace and the pre-pass (``tf32_global_presplit_groups`` gives each
    # image's chunk width). False (the default) emits none of this; tags the
    # name ``gpsa`` / ``gpsb``.
    tf32_global_presplit_a: bool = False
    tf32_global_presplit_b: bool = False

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
                # Gm changes the emitted body, so it must reach the symbol:
                # without it two degrees collide on one name and the compile
                # cache hands the second the first's binary.
                f"gm{self.group_merge}": self.group_merge > 1,
                # The split-K binary has its own ABI and epilogue; the degree is
                # a kernarg, so only the variant reaches the name.
                "splitk": self.split_k > 1,
                f"skc{self.split_k_cluster}": self.split_k_cluster > 0,
                # A different K-loop body; only tagged when set.
                "pgr": self.prefetch_global_regs,
                "nts": self.nontemporal_store,
                "ukd": self.uniform_k_decode,
                "gpsa": self.tf32_global_presplit_a,
                "gpsb": self.tf32_global_presplit_b,
                # TF32 compute keeps fp32 storage, so nothing else in the name
                # tells it from an fp32 kernel with the same atom shape. Last,
                # and only when set, so every existing name is unchanged.
                "tf32": self.data.is_tf32,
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
        _gps_why = _fwd_tf32_global_presplit_reason(self)
        if _gps_why:
            raise ValueError(_gps_why)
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
        elif self.async_dma:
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
    dtype_d: Optional[str],
    cluster: bool = False,
    family: str = "mma",
    gfx: Optional[str] = None,
) -> Optional[str]:
    """Why the split-K slabs cannot be folded into ``dtype_d``, or ``None``.

    The two-stage split-K forward hands its fp32 slabs to
    ``conv_fwd_split_k_reduce`` on every family, so its admission asks Stage
    2's own validator rather than repeating its dtype list. The cluster form
    (``cluster``) folds in Stage 1 with the same fp32-to-output cast, so it
    takes the same outputs. An fp32 output (plain fp32 or TF32 compute over
    fp32 storage) is admitted on the MFMA two-stage form only: the cluster
    fold and the WMMA (``family`` ``"wmma"``) fp32 paths are not validated,
    and neither is an fp32 output on any MFMA target but gfx950 (``gfx``, when
    known): there Stage 2's own fp16 / bf16 output rule stands.
    """
    try:
        FwdSplitKReduceSpec(dtype_d=dtype_d).validate()
        if dtype_d == "fp32" and family != "wmma" and gfx not in (None, "gfx950"):
            raise ValueError(f"dtype_d must be fp16 or bf16 (got {dtype_d})")
    except ValueError as exc:
        if cluster:
            return f"split-K forward folds through the cluster: {exc}"
        return f"split-K forward reduces through Stage 2: {exc}"
    if dtype_d == "fp32" and cluster:
        return "split-K forward folds through the cluster: fp32 output is not wired"
    if dtype_d == "fp32" and family == "wmma":
        return "split-K forward with fp32 output is wired for MFMA only"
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
    into (:func:`fwd_split_k_reduce_reason`): fp16 / bf16 on every family,
    and fp32 (plain or under TF32 compute) on the MFMA two-stage form.
    ``target`` (an ``ArchTarget``) gates the cluster form on workgroup-cluster
    launch.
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
            spec.data.dtype_d,
            cluster=bool(spec.split_k_cluster),
            family=family,
            gfx=None if target is None else target.gfx,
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
    if spec.uniform_k_decode:
        _why = fwd_uniform_k_decode_problem_reason(spec.tile_k, problem)
        if _why is not None:
            return False, _why

    # caps gridDim.y (and .x/.z) at 65535. The M-tile axis maps
    # to gridDim.y so reject specs whose grid would silently truncate and
    # leave output tiles unwritten.
    _MAX_GRID_DIM = 65535
    _grid_m = (problem.M + spec.tile_m - 1) // spec.tile_m
    _grid_n = (problem.N_gemm + spec.tile_n - 1) // spec.tile_n
    if _grid_m > _MAX_GRID_DIM:
        return False, (
            f"grid_m {_grid_m} > {_MAX_GRID_DIM} (hardware gridDim.y cap): "
            f"M={problem.M} tile_m={spec.tile_m}"
        )
    if _grid_n > _MAX_GRID_DIM:
        return False, (
            f"grid_n {_grid_n} > {_MAX_GRID_DIM} (hardware gridDim.x cap): "
            f"N_gemm={problem.N_gemm} tile_n={spec.tile_n}"
        )

    return True, "ok"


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
    _double = spec.async_dma or spec.unroll_k
    _ab_lds = _ab_bytes * (2 if _double else 1)
    # cshuffle stages tile_m×tile_n elements at dtype_d (fp16/bf16 = 2B, fp32 = 4B).
    # The split-K binary stages its fp32 partial tile, whatever dtype_d is.
    _c_dtype_bytes = 4 if spec.data.dtype_d == "fp32" or spec.split_k > 1 else 2
    _c_lds = (
        spec.tile_m * spec.tile_n * _c_dtype_bytes if spec.epilogue == "cshuffle" else 0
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


def _fwd_uniform_k_decode_reason(spec: ImplicitGemmConvSpec) -> str:
    """Why ``spec.uniform_k_decode`` cannot be honoured, or ``""``.

    The per-tile decode replaces the split (y, x, c) addressing of A and B:
    the pointwise and group-merged paths address differently.
    """
    if not spec.uniform_k_decode:
        return ""
    if spec.problem.is_pointwise:
        return "uniform_k_decode is not supported with the pointwise path"
    if spec.group_merge > 1:
        return "uniform_k_decode is not supported with group_merge"
    return ""


def _fwd_tf32_global_presplit_reason(spec: ImplicitGemmConvSpec) -> str:
    """Why ``spec.tf32_global_presplit_{a,b}`` cannot be honoured, or ``""``
    (arch-free; :func:`is_valid_spec` adds the atom check).

    A pre-split operand is consumed by the pre-split LDS store, so the kernel
    must stage pre-split tiles: TF32 compute, register-staged loads (not async
    DMA or the wavelet pipeline) and an unswizzled LDS layout whose row stride
    is a multiple of 8.
    """
    if not (spec.tf32_global_presplit_a or spec.tf32_global_presplit_b):
        return ""
    if not spec.data.is_tf32:
        return "tf32_global_presplit needs TF32 compute"
    if spec.async_dma:
        return "tf32_global_presplit is not supported with async_dma"
    if spec.pipeline == "wavelet":
        return "tf32_global_presplit is not supported with the wavelet pipeline"
    layout = spec.effective_lds_layout()
    if layout.swizzle is not None or layout.row_stride % 8:
        return (
            "tf32_global_presplit needs the pre-split LDS tiles (an unswizzled "
            "layout whose row stride is a multiple of 8)"
        )
    return ""


def tf32_global_presplit_groups(
    spec: ImplicitGemmConvSpec,
) -> Tuple[Optional[int], Optional[int]]:
    """``(group_a, group_b)``: the chunk width of the pre-split image each
    operand of ``spec`` reads (its loader's vector width), ``None`` for an
    operand that is not pre-split. The pre-pass must write the image with this
    group (``conv_tf32_presplit_spec_for(elems, group)``)."""
    load_vec_a, load_vec_b = _sync_load_vecs(spec)
    return (
        load_vec_a if spec.tf32_global_presplit_a else None,
        load_vec_b if spec.tf32_global_presplit_b else None,
    )


def fwd_uniform_k_decode_problem_reason(
    spec_tile_k: int, problem: ConvProblem
) -> Optional[str]:
    """Why a ``uniform_k_decode`` binary cannot run ``problem``, or ``None``.

    Every K tile has to lie inside one filter tap: cpg % tile_k == 0.
    """
    if problem.cpg % max(1, spec_tile_k):
        return (
            f"uniform_k_decode needs cpg % tile_k == 0; cpg={problem.cpg}, "
            f"tile_k={spec_tile_k}"
        )
    return None


def _fwd_prefetch_global_regs_reason(spec: ImplicitGemmConvSpec) -> str:
    """Why ``spec.prefetch_global_regs`` cannot be honoured, or ``""``.

    The register-prefetch loop rewrites the plain register-staged K loop: the
    async DMA and unroll_k loops and the wavelet pipeline do not reach it.
    """
    if not spec.prefetch_global_regs:
        return ""
    for on, what in (
        (spec.async_dma, "async_dma"),
        (spec.unroll_k and spec.split_k > 1, "unroll_k under split-K"),
        (spec.pipeline == "wavelet", "the wavelet pipeline"),
    ):
        if on:
            return f"prefetch_global_regs is not supported with {what}"
    return ""


# W-axis halo K loop of the forward kernel (``_emit_whalo_loop``). At stride
# 1 with an output the size of the input, the A rows a K tile of tap (z, y, x)
# reads are the input pixels m + S(z, y) + x - pW of the tile's output pixels
# m: one contiguous run per (z, y), shifted by one row per x (2-D: z = 0).
# The loop stages that run once per (z, y) tap row and channel chunk and has
# every x tap read it at a row shift, so an A element is loaded and (TF32)
# split once instead of once per x tap. Built next to the plain K loop, which
# serves every problem the halo loop does not (a runtime choice), on the
# arches it was measured on; filters up to _FWD_WHALO_XMAX wide. 3-D for
# every dtype, 2-D for fp32 storage (fp32 and TF32), the dtypes it was
# measured on.
_FWD_WHALO_ARCHES = ("gfx950",)
_FWD_WHALO_XMAX = 3
# The loop pays off where A dominates the K tile: narrow N tiles, and (a
# runtime condition) one N tile covering every output channel of a group;
# 2-D TF32 is the exception (_fwd_whalo_any_n).
_FWD_WHALO_MAX_TILE_N = 64


def _fwd_whalo_any_n(spec: ImplicitGemmConvSpec) -> bool:
    """2-D TF32 without the register-prefetch loop: the halo loop on every N
    tile and every number of N tiles.

    There the BF16x3 split of the A tile is a large part of the K-loop VALU
    even on the wide N tiles of the many-channel layers, and staging it once
    per tap row pays off there too. A kernel that asks for the register
    prefetch keeps its plain loop on those tiles, so the same geometry stays
    available without the halo loop for the layers where the prefetch wins;
    the fp32 wide tiles were faster with the plain loop throughout.
    """
    return (
        not spec.problem.is_3d
        and spec.data.is_tf32
        and not spec.prefetch_global_regs
    )


def fwd_whalo_rows(spec: ImplicitGemmConvSpec) -> int:
    """Rows the halo loop loads: ``tile_m + _FWD_WHALO_XMAX - 1`` rounded up
    to whole A loader passes. The A tile holds them plus one zero row."""
    per_pass = max(1, spec.block_size * _sync_load_vecs(spec)[0] // spec.tile_k)
    need = spec.tile_m + _FWD_WHALO_XMAX - 1
    return -(-need // per_pass) * per_pass


def fwd_whalo_applies(spec: ImplicitGemmConvSpec, arch: str) -> bool:
    """Whether the forward kernel of ``spec`` carries the W-axis halo K loop.

    3-D, or 2-D with fp32 storage; the MFMA register-staged plain K loop (no
    async DMA, unroll_k, wavelet, split-K, group merge or pointwise path) on
    an arch of ``_FWD_WHALO_ARCHES``; a narrow N tile unless
    :func:`_fwd_whalo_any_n`; and only when the taller A tile still fits the
    LDS, so the spec's validity never depends on it. Mirrors
    ``rocke_conv_fwd_whalo_applies`` in the C++ engine.
    """
    from rocke.core.arch import ArchTarget

    p = spec.problem
    if not (
        arch in _FWD_WHALO_ARCHES
        and (p.is_3d or spec.data.dtype_a == "fp32")
        and not p.is_pointwise
        and spec.wave_size == 64
        and not spec.async_dma
        and not spec.unroll_k
        and spec.pipeline in ("mem", "compv3", "compv4")
        and spec.group_merge == 1
        and spec.split_k == 1
        and (_fwd_whalo_any_n(spec) or spec.tile_n <= _FWD_WHALO_MAX_TILE_N)
    ):
        return False
    total, ab_bytes, c_lds, double = implicit_gemm_lds_bytes(spec)
    row_bytes = spec.effective_lds_layout().row_stride * (
        4 if spec.data.dtype_a == "fp32" else 2
    )
    extra = (fwd_whalo_rows(spec) + 1 - spec.tile_m) * row_bytes
    no_alias = spec.cshuffle_no_alias
    halo_total = (
        (ab_bytes + extra + c_lds) if no_alias else max(ab_bytes + extra, c_lds)
    )
    return ArchTarget.from_gfx(arch).fits_lds(halo_total)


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

    _pgr_why = _fwd_prefetch_global_regs_reason(spec)
    if _pgr_why:
        return False, _pgr_why
    _ukd_why = _fwd_uniform_k_decode_reason(spec)
    if _ukd_why:
        return False, _ukd_why
    _gps_why = _fwd_tf32_global_presplit_reason(spec)
    if _gps_why:
        return False, _gps_why
    if spec.tf32_global_presplit_a or spec.tf32_global_presplit_b:
        try:
            _gps_op = _resolve_conv_op(spec, arch)
        except ValueError as e:
            return False, str(e)
        if not _tf32_presplit_applies(
            _gps_op, spec.data, spec.effective_lds_layout()
        ):
            return False, (
                "tf32_global_presplit needs an MFMA atom emulated by BF16x3 "
                f"on {arch}"
            )
    if spec.nontemporal_store and (
        spec.epilogue != "cshuffle" or spec.data.dtype_d != "fp32"
    ):
        return False, ("nontemporal_store needs the cshuffle epilogue with fp32 output")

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
        ):
            if flag:
                return False, f"WMMA conv does not support {label} on {arch}"

    if spec.split_k != 1 or spec.split_k_cluster:
        _why = fwd_split_k_reason(spec, family, target)
        if _why is not None:
            return False, _why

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


def _fwd_f32_k_pack(spec: ImplicitGemmConvSpec, arch: str) -> int:
    """Atoms per packed K step of the forward MFMA phase; 1 is the plain phase.

    Both forward operands (X and W) sit M-outer in LDS, contiguous along the
    reduction, so the fp32 atoms' one-element fragments pack along K exactly as
    in dgrad (``_f32_k_pack_degree``). Mirrors ``_fwd_f32_k_pack`` in the C++
    engine.
    """
    if not _f32_k_pack_applies(
        arch,
        dtype_a=spec.data.dtype_a,
        dtype_b=spec.data.dtype_b,
        mma_dtype=spec.data.mma_dtype,
        lds_k_outer=False,
        wave_size=spec.wave_size,
        pipeline=spec.pipeline,
    ):
        return 1
    return _f32_k_pack_degree(spec.effective_lds_layout(), spec.k_atoms_per_tile_k)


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
    ).bind(b, block_m_axis="y", block_n_axis="x")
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
        group_idx = group_z if split else b.block_id_z()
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
    # Pre-split TF32 tiles (``_tf32_presplit_applies``): each fp32 element is
    # split into its BF16x3 halves once, on the LDS store, instead of in every
    # wave's fragment read. A bf16 tile of the fp32 tile's bytes, ``big`` at
    # columns [0, S) and ``small`` at [S, 2 S). The register-staged loads only:
    # async DMA writes LDS without a register stop, and the A overrides own
    # their tile.
    presplit = (
        _tf32_presplit_applies(op, spec.data, lds_layout)
        and not spec.async_dma
        and spec.pipeline != "wavelet"
        and a_load_override is None
        and a_operand_override is None
    )
    presplit_row, presplit_col = _tf32_presplit_layout(
        spec.warp_tile_m, block_k, lds_layout.row_stride
    )
    # TF32 global pre-split: the operand buffers hold pre-split images, which
    # only the pre-split LDS store consumes.
    gps_a, gps_b = spec.tf32_global_presplit_a, spec.tf32_global_presplit_b
    if (gps_a or gps_b) and not presplit:
        raise ValueError(
            "tf32_global_presplit needs the pre-split LDS tiles of the "
            "register-staged loads"
        )
    if presplit:
        smem_dtype_a = smem_dtype_b = BF16

        def _smem_shape(rows: int):
            return (rows, presplit_row)

    else:
        smem_dtype_a, smem_dtype_b = ir_dtype_a, ir_dtype_b
        _smem_shape = lds_layout.storage_shape
    # The W-axis halo K loop (fwd_whalo_applies) stages a taller A tile: its
    # loaded rows plus one zero row.
    whalo = (
        fwd_whalo_applies(spec, arch)
        and a_load_override is None
        and a_operand_override is None
        and a_mhw_index_fn is None
        and m_index_fn is None
    )
    whalo_rows = fwd_whalo_rows(spec) if whalo else block_m
    A_smem = b.smem_alloc(
        smem_dtype_a,
        _smem_shape(whalo_rows + 1 if whalo else block_m),
        name_hint="A_smem",
    )
    B_smem = b.smem_alloc(smem_dtype_b, _smem_shape(block_n), name_hint="B_smem")
    # Async DMA only buys overlap when there is a second buffer to
    # write into while the MFMA phase reads from the first. Force
    # double-buffering whenever the pipeline opts into async DMA,
    # regardless of the chosen `compv*` flag.
    # See the LDS budget note in is_valid_*_spec: "compv4" alone does not reach a
    # buffer-alternating K-loop, so allocating a second tile for it produced a
    # dead allocation that the LDS pool then stripped anyway.
    double_buffer = spec.async_dma or spec.unroll_k
    if double_buffer:
        A_smem2 = b.smem_alloc(smem_dtype_a, _smem_shape(block_m), name_hint="A_smem2")
        B_smem2 = b.smem_alloc(smem_dtype_b, _smem_shape(block_n), name_hint="B_smem2")
    else:
        A_smem2 = A_smem
        B_smem2 = B_smem

    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n
    k_atoms = spec.k_atoms_per_tile_k
    # Atoms per packed K step of the fp32 MFMA phase (1: one atom per step).
    # An a_operand_override reads A its own way, so it keeps the plain phase.
    k_pack = (
        _fwd_f32_k_pack(spec, arch)
        if op.family == "mma" and a_operand_override is None
        else 1
    )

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
        if ukd:
            return a_offset_ukd(b_, m_val, col)
        if split_ab and p.is_3d:
            return a_offset_split_3d(b_, m_val, k_val)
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
        if ukd:
            return b_offset_ukd(b_, k_out, col)
        if split_ab and p.is_3d:
            return b_offset_split_3d(b_, k_out, kg)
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
        a_sync_loader = CoalescedTileLoader(
            tile_rows=block_m,
            tile_cols=block_k,
            block_size=threads,
            load_vec=load_vec_a,
            elem_dtype=ir_dtype_a,
        )
        b_sync_loader = CoalescedTileLoader(
            tile_rows=block_n,
            tile_cols=block_k,
            block_size=threads,
            load_vec=load_vec_b,
            elem_dtype=ir_dtype_b,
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
    # 3-D takes the same split with a depth term on each side: m -> (n, do,
    # ho, wo) in the row part, and one more magic step (k -> z, y, x, c) and
    # stride step (z) in the k part.
    split_ab = not p.is_pointwise and a_mhw_index_fn is None
    if split_ab:
        s_hi = params["p_A_stride_hi"]
        s_wi = params["p_A_stride_wi"]
        neg_pH = b.sub(c0, p_pH)
        neg_pW = b.sub(c0, p_pW)
        # One filter row / column step in A's offset.
        a_ystep = b.mul(p_dH, s_hi)
        a_xstep = b.mul(p_dW, s_wi)
        if p.is_3d:
            s_di = p_A_stride_di
            neg_pD = b.sub(c0, p_pD)
            a_zstep = b.mul(p_dD, s_di)
        # Merged: the A channel slab is the merged group's, Gm channels wide.
        a_group_base = b.mul(group_idx, c_gm if merged else p_cpg) if grouped else None

    def k_decode_3d(b_: IRBuilder, k_val: Value) -> Tuple[Value, Value, Value, Value]:
        """k -> (z, y, x, c) through the runtime magic pairs for cpg, X and Y.

        ``z`` takes the whole quotient, so a K tail past the reduction shows
        up as ``z >= Z`` (``y`` and ``x`` stay in range).
        """
        q_c, c = magic_divmod(
            b_,
            k_val,
            params["p_magic_k_cpg_mult"],
            params["p_magic_k_cpg_shift"],
            p_cpg,
            u24=True,
        )
        q_x, x = magic_divmod(
            b_,
            q_c,
            params["p_magic_k_X_mult"],
            params["p_magic_k_X_shift"],
            p_X,
            u24=True,
        )
        z, y = magic_divmod(
            b_,
            q_x,
            params["p_magic_k_Y_mult"],
            params["p_magic_k_Y_shift"],
            p_Y,
            u24=True,
        )
        return z, y, x, c

    def a_row_split_3d(
        b_: IRBuilder, m_val: Value
    ) -> Tuple[Value, Value, Value, Value]:
        """Row part of A's 3-D split offset: m -> (n, do, ho, wo), the
        (di, hi, wi) origin and the base, all loop-invariant per loader row."""
        q_wo, wo = magic_divmod(
            b_,
            m_val,
            params["p_magic_m_Wo_mult"],
            params["p_magic_m_Wo_shift"],
            p_Wo,
        )
        q_ho, ho = magic_divmod(
            b_,
            q_wo,
            params["p_magic_m_Ho_mult"],
            params["p_magic_m_Ho_shift"],
            p_Ho,
        )
        n, do = magic_divmod(
            b_,
            q_ho,
            params["p_magic_m_Do_mult"],
            params["p_magic_m_Do_shift"],
            p_Do,
        )
        di0 = b_.add(b_.mul(do, p_sD), neg_pD)
        hi0 = b_.add(b_.mul(ho, p_sH), neg_pH)
        wi0 = b_.add(b_.mul(wo, p_sW), neg_pW)
        base = b_.add(
            b_.add(
                b_.add(b_.mul(n, params["p_A_stride_n"]), b_.mul(di0, s_di)),
                b_.mul(hi0, s_hi),
            ),
            b_.mul(wi0, s_wi),
        )
        if grouped:
            base = b_.add(base, a_group_base)
        return di0, hi0, wi0, base

    def a_offset_split_3d(b_: IRBuilder, m_val: Value, k_val: Value):
        # Row part: m -> (n, do, ho, wo), the (di, hi, wi) origin and the base.
        di0, hi0, wi0, base = a_row_split_3d(b_, m_val)
        # k part.
        z, y, x, c = k_decode_3d(b_, k_val)
        di = b_.add(di0, b_.mul(z, p_dD))
        hi = b_.add(hi0, b_.mul(y, p_dH))
        wi = b_.add(wi0, b_.mul(x, p_dW))
        # 0 <= di < Di as one unsigned compare (Di is non-negative), and the
        # same for hi and wi.
        ok = b_.land(
            b_.land(b_.cmp_ult(di, p_Di), b_.cmp_ult(hi, p_Hi)),
            b_.cmp_ult(wi, p_Wi),
        )
        ok = b_.land(ok, b_.cmp_lt(z, p_Z))
        off = b_.add(
            b_.add(
                b_.add(b_.add(base, b_.mul(z, a_zstep)), b_.mul(y, a_ystep)),
                b_.mul(x, a_xstep),
            ),
            c,
        )
        return off, ok

    def b_offset_split_3d(b_: IRBuilder, k_out: Value, kg: Value):
        base = b_.mul(k_out, params["p_B_stride_k"])
        z, y, x, c = k_decode_3d(b_, kg)
        off = b_.add(
            b_.add(
                b_.add(
                    b_.add(base, mul_u24(b_, z, p_B_stride_z)),
                    mul_u24(b_, y, params["p_B_stride_y"]),
                ),
                mul_u24(b_, x, params["p_B_stride_x"]),
            ),
            c,
        )
        return off, b_.cmp_lt(z, p_Z)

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

    def a_row_split(b_: IRBuilder, m_val: Value) -> Tuple[Value, Value, Value]:
        """Row part of A's split offset: m -> (n, ho, wo), the (hi, wi)
        origin and the base offset, all loop-invariant per loader row."""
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
        return hi0, wi0, base

    def a_offset_split(b_: IRBuilder, m_val: Value, k_val: Value):
        # Row part: m -> (n, ho, wo), the (hi, wi) origin and the base offset.
        hi0, wi0, base = a_row_split(b_, m_val)
        # k part.
        y, x, c = k_decode(b_, k_val)
        # Plain multiplies on purpose: masking these two kept extra values
        # live and pushed large tiles past an occupancy step.
        hi = b_.add(hi0, b_.mul(y, p_dH))
        wi = b_.add(wi0, b_.mul(x, p_dW))
        # 0 <= hi < Hi as one unsigned compare (Hi is non-negative), and the
        # same for wi.
        ok = b_.land(b_.cmp_ult(hi, p_Hi), b_.cmp_ult(wi, p_Wi))
        ok = b_.land(ok, b_.cmp_lt(y, p_Y))
        off = b_.add(b_.add(b_.add(base, b_.mul(y, a_ystep)), b_.mul(x, a_xstep)), c)
        return off, ok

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

    # uniform_k_decode: a K tile lies inside one filter tap (cpg % tile_k ==
    # 0, a launch rule), so the tile's (y, x, c0) is decoded once from the
    # uniform k_off and every chunk adds the uniform tap offset to its
    # loop-invariant row/filter base plus column.
    # 3-D: the tap is (z, y, x, c0).
    ukd = spec.uniform_k_decode and split_ab

    def tap_decode(b_: IRBuilder, k_val: Value) -> Tuple[Value, ...]:
        return k_decode_3d(b_, k_val) if p.is_3d else k_decode(b_, k_val)

    # A K loop that carries the decoded taps of its tiles sets this around
    # its loads; otherwise the descriptors decode k_off.
    tap_capture: List[Optional[Tuple[Value, ...]]] = [None]

    def tile_tap(b_: IRBuilder) -> Tuple[Value, ...]:
        if tap_capture[0] is not None:
            return tap_capture[0]
        return tap_decode(b_, k_off_capture[0])

    def a_offset_ukd_3d(b_: IRBuilder, m_val: Value, col: Value):
        di0, hi0, wi0, base = a_row_split_3d(b_, m_val)
        z, y, x, c = tile_tap(b_)
        di = b_.add(di0, b_.mul(z, p_dD))
        hi = b_.add(hi0, b_.mul(y, p_dH))
        wi = b_.add(wi0, b_.mul(x, p_dW))
        ok = b_.land(
            b_.land(
                b_.land(b_.cmp_ult(di, p_Di), b_.cmp_ult(hi, p_Hi)),
                b_.cmp_ult(wi, p_Wi),
            ),
            b_.cmp_lt(z, p_Z),
        )
        tap = b_.add(
            b_.add(
                b_.add(b_.mul(z, a_zstep), b_.mul(y, a_ystep)), b_.mul(x, a_xstep)
            ),
            c,
        )
        return b_.add(b_.add(base, col), tap), ok

    def a_offset_ukd(b_: IRBuilder, m_val: Value, col: Value):
        if p.is_3d:
            return a_offset_ukd_3d(b_, m_val, col)
        hi0, wi0, base = a_row_split(b_, m_val)
        y, x, c = tile_tap(b_)
        hi = b_.add(hi0, b_.mul(y, p_dH))
        wi = b_.add(wi0, b_.mul(x, p_dW))
        # 0 <= hi < Hi as one unsigned compare (Hi is non-negative); y < Y
        # bounds a tile past the reduction.
        ok = b_.land(
            b_.land(b_.cmp_ult(hi, p_Hi), b_.cmp_ult(wi, p_Wi)),
            b_.cmp_lt(y, p_Y),
        )
        tap = b_.add(b_.add(b_.mul(y, a_ystep), b_.mul(x, a_xstep)), c)
        return b_.add(b_.add(base, col), tap), ok

    def b_offset_ukd(b_: IRBuilder, k_out: Value, col: Value):
        base = b_.mul(k_out, params["p_B_stride_k"])
        if p.is_3d:
            z, y, x, c = tile_tap(b_)
            tap = b_.add(
                b_.add(
                    b_.add(b_.mul(z, p_B_stride_z), b_.mul(y, params["p_B_stride_y"])),
                    b_.mul(x, params["p_B_stride_x"]),
                ),
                c,
            )
            return b_.add(b_.add(base, col), tap), b_.cmp_lt(z, p_Z)
        y, x, c = tile_tap(b_)
        # Uniform (scalar) products: full-width multiplies, no 24-bit masks.
        tap = b_.add(
            b_.add(
                b_.mul(y, params["p_B_stride_y"]),
                b_.mul(x, params["p_B_stride_x"]),
            ),
            c,
        )
        return b_.add(b_.add(base, col), tap), b_.cmp_lt(y, p_Y)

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
        if presplit:
            # Every global read first, then the split stores.
            for loader, dst, desc, rsrc_ in (
                (a_sync_loader, A_dst, a_descriptor, a_rsrc),
                (b_sync_loader, B_dst, b_descriptor, b_rsrc),
            ):
                staged = loader.load_global(b, tid=tid, descriptor=desc, rsrc=rsrc_)
                for row, col, v in staged:
                    _tf32_presplit_store(
                        b,
                        dst,
                        row,
                        col,
                        v,
                        loader.load_vec,
                        presplit_col,
                        pre_split=gps_b if loader is b_sync_loader else gps_a,
                    )
            return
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
                    )
                )
            flat = 0
            for mi in range(mfmas_m):
                for ni in range(mfmas_n):
                    new_accs[flat] = b.mma(op, a_rows[mi], b_cols[ni], new_accs[flat])
                    flat += 1
        return new_accs

    def emit_mfma_phase(
        A_src: Value,
        B_src: Value,
        iter_vars: Sequence[Value],
        a_row_map=None,
        between_steps: Optional[Callable[[int, int], None]] = None,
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

        # k_pack > 1: one packed step reads k_pack atoms' K columns per lane
        # (lane group k_blk holds columns k_blk * k_pack ..) and issues the
        # k_pack atoms, atom j on element j of A and B alike.
        for kk in range(k_atoms // k_pack):
            col_base = b.add(
                b.mul(k_blk, b.const_i32(a_per_lane * k_pack)),
                b.const_i32(kk * spec.warp_tile_k * k_pack),
            )
            a_rows = []
            for mi in range(mfmas_m):
                a_row = b.add(
                    warp_m_off, b.add(b.const_i32(mi * spec.warp_tile_m), m_in_atom)
                )
                if a_row_map is not None:
                    # The W-halo loop: the tap's row of the staged A run.
                    a_row = a_row_map(mi, a_row)
                if presplit:
                    a_rows.append(
                        _tf32_presplit_frag(
                            b, A_src, a_row, col_base, a_per_lane, presplit_col
                        )
                    )
                elif a_operand_override is not None:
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
                            col_base,
                            a_per_lane * k_pack,
                            smem_dtype=_smem_dtype,
                            data=spec.data,
                        )
                    )

            b_cols = []
            for ni in range(mfmas_n):
                b_row = b.add(
                    warp_n_off, b.add(b.const_i32(ni * spec.warp_tile_n), n_in_atom)
                )
                if presplit:
                    b_cols.append(
                        _tf32_presplit_frag(
                            b, B_src, b_row, col_base, b_per_lane, presplit_col
                        )
                    )
                    continue
                b_cols.append(
                    _load_mma_operand(
                        b,
                        B_src,
                        b_row,
                        col_base,
                        b_per_lane * k_pack,
                        smem_dtype=_smem_dtype,
                        data=spec.data,
                    )
                )

            for j in range(k_pack):
                flat = 0
                for mi in range(mfmas_m):
                    for ni in range(mfmas_n):
                        a_op, b_op = a_rows[mi], b_cols[ni]
                        if presplit:
                            new_accs[flat] = _emit_tf32_presplit_mma(
                                b, op, a_op, b_op, new_accs[flat]
                            )
                            flat += 1
                            continue
                        if k_pack > 1:
                            a_op = b.vec_extract(a_op, j)
                            b_op = b.vec_extract(b_op, j)
                        acc = _emit_mfma(b, atom, a_op, b_op, new_accs[flat])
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
                mfma_count=mfmas_m * mfmas_n * _mfmas_per_mma * k_pack,
            )
            if between_steps is not None:
                between_steps(kk, k_atoms // k_pack)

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
        _always_valid_d = b.const_i32(1)

        def d_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            # Pointwise D is a flat [M, K] matrix; no pad guards apply.
            # Ungrouped, K == kpg. Grouped, the group's columns start at g*kpg
            # (the loaders' k_out_group_base) within a row of all K channels.
            if grouped:
                k_out = b_.add(k_out_group_base, n_val)
                return b_.add(b_.mul(m_val, p_K), k_out), _always_valid_d
            return b_.add(b_.mul(m_val, p_kpg), n_val), _always_valid_d

    else:
        D_desc = make_d_descriptor_dynamic(b, params, is_3d=p.is_3d)
        # Grouped conv: the per-warp N coord is within-group (n_val < kpg);
        # recover the absolute N[D]HWK output filter k_out = g*kpg + n_val.
        # Merged: g is the merged group and the merged kpg is Gm, so the same
        # expression yields k_out = merged_group*Gm + g_n.
        _k_out_grp_base = (
            b.mul(group_idx if split else b.block_id_z(), c_gm if merged else p_kpg)
            if grouped
            else None
        )

        def d_addr(b_: IRBuilder, m_val: Value, n_val: Value):
            k_out = n_val if _k_out_grp_base is None else b_.add(_k_out_grp_base, n_val)
            return D_desc.offset(b_, m=m_val, k_out=k_out)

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
            if spec.nontemporal_store:
                epi = dc_replace(epi, store_cachepolicy=CACHE_STREAM)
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

    def _emit_whalo_loop(accs_in):
        """The W-axis halo K loop; returns ``(accs, k_lo)`` for the plain loop.

        Runs when the problem allows it (stride 1 in every axis and W
        dilation 1, an output the size of the input, packed N[D]HWC input,
        ``cpg % tile_k == 0`` so a K tile is one tap, ``1 < X <= XMAX``, one
        N tile per group: ``kpg <= tile_n``, which 2-D TF32 does not ask)
        and
        then covers the whole reduction: the plain loop that follows starts
        at ``K_gemm`` and runs no iteration. Otherwise it runs no iteration
        and the plain loop starts at 0.

        Per (z, y) tap row and channel chunk, LDS row r of A holds input
        pixel q0 + r, q0 = m0 + S(z, y) - pW with S(z, y) = (z*dD - pD)*Hi*Wi
        + (y*dH - pH)*Wi (linear NDHWC pixels; the output pixel index m of a
        same-size output is the input's). Tap x then reads row i + x for
        output row i. A row whose input pixel (do + z*dD - pD, ho + y*dH -
        pH, wo + x - pW) leaves the image reads the zero row instead: the
        bounds are per fragment row, the staged run itself is only bounded
        by the tensor. 2-D is the same with z = 0: the outer loop runs over
        the Y tap rows alone.
        """
        c1 = b.const_i32(1)
        is_3d = p.is_3d
        ok = b.cmp_eq(p_sW, c1)
        if is_3d:
            conds = (
                b.cmp_eq(p_dW, c1),
                b.cmp_eq(p_sH, c1),
                b.cmp_eq(p_sD, c1),
                b.cmp_lt(c1, p_X),
                b.cmp_lt(p_X, b.const_i32(_FWD_WHALO_XMAX + 1)),
                b.cmp_lt(p_kpg, b.const_i32(block_n + 1)),
                b.cmp_eq(p_Wo, p_Wi),
                b.cmp_eq(p_Ho, p_Hi),
                b.cmp_eq(p_Do, p_Di),
                b.cmp_eq(b.mod(p_cpg, c_block_k), c0),
                b.cmp_eq(p_A_stride_hi, b.mul(p_Wi, p_A_stride_wi)),
                b.cmp_eq(p_A_stride_di, b.mul(p_Hi, p_A_stride_hi)),
                b.cmp_eq(p_A_stride_n, b.mul(p_Di, p_A_stride_di)),
            )
        else:
            conds = [
                b.cmp_eq(p_dW, c1),
                b.cmp_eq(p_sH, c1),
                b.cmp_lt(c1, p_X),
                b.cmp_lt(p_X, b.const_i32(_FWD_WHALO_XMAX + 1)),
            ]
            if not _fwd_whalo_any_n(spec):
                conds.append(b.cmp_lt(p_kpg, b.const_i32(block_n + 1)))
            conds += [
                b.cmp_eq(p_Wo, p_Wi),
                b.cmp_eq(p_Ho, p_Hi),
                b.cmp_eq(b.mod(p_cpg, c_block_k), c0),
                b.cmp_eq(p_A_stride_hi, b.mul(p_Wi, p_A_stride_wi)),
                b.cmp_eq(p_A_stride_n, b.mul(p_Hi, p_A_stride_hi)),
            ]
        for cond in conds:
            ok = b.land(ok, cond)
        n_zy = b.select(ok, b.mul(p_Z, p_Y) if is_3d else p_Y, c0)
        plain_lo = b.select(ok, c_K_gemm, c0)
        zero_row = b.const_i32(whalo_rows)
        # The rows a tile really needs; the loader's last pass may run past.
        real_rows = b.add(b.const_i32(block_m - 1), p_X)
        hw_i = b.mul(p_Hi, p_Wi) if is_3d else None
        x_cpg = b.mul(p_X, p_cpg)
        # Zero row: every thread writes the same zeros (benign); the first
        # barrier of the loop orders it before any read, and the loader never
        # writes it.
        row_len = _smem_shape(1)[1]
        zvec = 8 if row_len % 8 == 0 else 4
        zcol = b.mul(b.mod(tid, b.const_i32(row_len // zvec)), b.const_i32(zvec))
        b.smem_store_vN(A_smem, [zero_row, zcol], b.zero_vec(smem_dtype_a, zvec), zvec)
        # (do, ho, wo) of every fragment row, once.
        decoded = decode_mfma_lanes(b, atom, lane)
        warp_m_off = grid.warp_m_off(b)
        frag_pix = []
        for mi in range(mfmas_m):
            a_row = b.add(
                warp_m_off, b.add(b.const_i32(mi * spec.warp_tile_m), decoded.m_in_atom)
            )
            m_val = b.add(block_m_off_v, a_row)
            q_wo, wo = magic_divmod(
                b,
                m_val,
                params["p_magic_m_Wo_mult"],
                params["p_magic_m_Wo_shift"],
                p_Wo,
            )
            q_ho, ho = magic_divmod(
                b,
                q_wo,
                params["p_magic_m_Ho_mult"],
                params["p_magic_m_Ho_shift"],
                p_Ho,
            )
            if is_3d:
                _, do = magic_divmod(
                    b,
                    q_ho,
                    params["p_magic_m_Do_mult"],
                    params["p_magic_m_Do_shift"],
                    p_Do,
                )
            else:
                do = None
            frag_pix.append((do, ho, wo))
        halo_loader = CoalescedTileLoader(
            tile_rows=whalo_rows,
            tile_cols=block_k,
            block_size=threads,
            load_vec=load_vec_a,
            elem_dtype=ir_dtype_a,
        )
        cap: dict = {}

        def halo_a(b_: IRBuilder, row: Value, col: Value):
            q = b_.add(cap["q0"], row)
            valid = b_.land(b_.cmp_ult(q, p_M), b_.cmp_lt(row, real_rows))
            off = b_.add(b_.add(b_.mul(q, p_A_stride_wi), cap["c_off"]), col)
            return off, valid

        def store_tile(loader, dst: Value, staged) -> None:
            if presplit:
                for row, col, v in staged:
                    _tf32_presplit_store(
                        b,
                        dst,
                        row,
                        col,
                        v,
                        loader.load_vec,
                        presplit_col,
                        pre_split=gps_b if loader is b_sync_loader else gps_a,
                    )
            else:
                loader.store_lds(b, smem_dst=dst, staged=staged)

        def named(tag: str, vals) -> list:
            return [(f"{name}{tag}", v) for (name, _), v in zip(accs_in, vals)]

        zy_for = b.scf_for_iter(c0, n_zy, c1, accs_in, iv_name="zy")
        with zy_for as (zy, zy_vars):
            if is_3d:
                z = b.div(zy, p_Y)
                y = b.sub(zy, b.mul(z, p_Y))
                dz = b.sub(b.mul(z, p_dD), p_pD)
                dy = b.sub(b.mul(y, p_dH), p_pH)
                shift_zy = b.add(b.mul(dz, hw_i), b.mul(dy, p_Wi))
            else:
                # 2-D: the tap row is the loop index (no depth axis).
                dy = b.sub(b.mul(zy, p_dH), p_pH)
                shift_zy = b.mul(dy, p_Wi)
            cap["q0"] = b.sub(b.add(block_m_off_v, shift_zy), p_pW)
            if is_3d:
                dh_ok = [
                    b.land(
                        b.cmp_ult(b.add(do, dz), p_Di), b.cmp_ult(b.add(ho, dy), p_Hi)
                    )
                    for do, ho, _ in frag_pix
                ]
            else:
                dh_ok = [b.cmp_ult(b.add(ho, dy), p_Hi) for _, ho, _ in frag_pix]
            k_zy = b.mul(zy, x_cpg)
            cc_for = b.scf_for_iter(
                c0, p_cpg, c_block_k, named("_c", zy_vars), iv_name="cc"
            )
            with cc_for as (cc, cc_vars):
                cap["c_off"] = b.add(a_group_base, cc) if grouped else cc
                a_st = halo_loader.load_global(
                    b, tid=tid, descriptor=halo_a, rsrc=a_rsrc
                )
                store_tile(halo_loader, A_smem, a_st)
                x_for = b.scf_for_iter(c0, p_X, c1, named("_x", cc_vars), iv_name="xt")
                with x_for as (xt, x_vars):
                    k_off_capture[0] = b.add(b.add(k_zy, b.mul(xt, p_cpg)), cc)
                    b_st = b_sync_loader.load_global(
                        b, tid=tid, descriptor=b_descriptor, rsrc=b_rsrc
                    )
                    store_tile(b_sync_loader, B_smem, b_st)
                    b.sync()
                    dw = b.sub(xt, p_pW)

                    def row_map(mi: int, a_row: Value) -> Value:
                        w_ok = b.cmp_ult(b.add(frag_pix[mi][2], dw), p_Wi)
                        return b.select(
                            b.land(dh_ok[mi], w_ok), b.add(a_row, xt), zero_row
                        )

                    new_accs = emit_mfma_phase(
                        A_smem, B_smem, list(x_vars), a_row_map=row_map
                    )
                    b.sync()
                    b.scf_yield(*new_accs)
                b.scf_yield(*x_for.results)
            b.scf_yield(*cc_for.results)
        return named("", zy_for.results), plain_lo

    plain_lo = c0
    if whalo:
        accs, plain_lo = _emit_whalo_loop(accs)

    if spec.prefetch_global_regs and spec.unroll_k:
        # Overlapped register-prefetch K loop on two LDS buffers. The phase
        # of tile t first issues tile t+2's global reads into VGPRs, then runs
        # tile t's MFMAs out of one buffer while it stores (splits, for
        # pre-split TF32 tiles) the tile t+1 it carries in VGPRs into the
        # other buffer, the stores spread between the MFMA steps so the
        # split shares the issue with the MFMAs instead of running between
        # two barriers. One LDS-only barrier per phase publishes the stored
        # buffer and orders this tile's fragment reads ahead of the stores
        # that reuse its buffer two tiles later. The body is unrolled twice to
        # bind each phase to a build-time buffer; the trailing phase of an
        # odd tile count and the reads past the last tile address
        # k >= K_gemm, which read zero (buffer loads), so they add nothing.
        c_2block_k = b.const_i32(2 * block_k)

        def _load_regs(k_off):
            k_off_capture[0] = k_off
            a_st = a_sync_loader.load_global(
                b, tid=tid, descriptor=a_descriptor, rsrc=a_rsrc
            )
            b_st = b_sync_loader.load_global(
                b, tid=tid, descriptor=b_descriptor, rsrc=b_rsrc
            )
            return a_st, b_st

        def _chunks(a_staged, b_staged, A_dst, B_dst):
            return [(a_sync_loader, A_dst, r, c, v) for r, c, v in a_staged] + [
                (b_sync_loader, B_dst, r, c, v) for r, c, v in b_staged
            ]

        def _store_chunk(loader, dst, row, col, v):
            if presplit:
                _tf32_presplit_store(
                    b,
                    dst,
                    row,
                    col,
                    v,
                    loader.load_vec,
                    presplit_col,
                    pre_split=gps_b if loader is b_sync_loader else gps_a,
                )
            else:
                loader.store_lds(b, smem_dst=dst, staged=[(row, col, v)])

        def _overlapped_phase(bufs, accs_in, staged):
            A_src, B_src, A_dst, B_dst = bufs
            work = _chunks(staged[0], staged[1], A_dst, B_dst)
            done = [0]

            def _store_until(end):
                while done[0] < end:
                    _store_chunk(*work[done[0]])
                    done[0] += 1

            def _between(kk, steps):
                _store_until((len(work) * (kk + 1)) // steps)

            out = emit_mfma_phase(A_src, B_src, accs_in, between_steps=_between)
            _store_until(len(work))
            return out

        def _with_values(template, values):
            return [(r, c, v) for (r, c, _), v in zip(template, values)]

        # Prologue: tile 0 into buffer 0, tile 1 in flight in VGPRs.
        _a0, _b0 = _load_regs(c0)
        for item in _chunks(_a0, _b0, A_smem, B_smem):
            _store_chunk(*item)
        _a1, _b1 = _load_regs(c_block_k)
        b.sync_lds_only()
        _n_acc = len(accs)
        _n_a = len(_a1)
        _iter = (
            list(accs)
            + [(f"pgra{i}", v) for i, (_, _, v) in enumerate(_a1)]
            + [(f"pgrb{i}", v) for i, (_, _, v) in enumerate(_b1)]
        )
        _n_regs = len(_iter)
        if ukd:
            # uniform_k_decode: the (y, x, c0) of the two tiles an iteration
            # reads ride along as uniform iteration arguments, decoded one
            # iteration ahead, so no division sits in front of the reads.
            _taps0 = [
                *tap_decode(b, c_2block_k),
                *tap_decode(b, b.const_i32(3 * block_k)),
            ]
            _iter += [(f"ukd{i}", v) for i, v in enumerate(_taps0)]
        for_op = b.scf_for_iter(c0, c_K_gemm, c_2block_k, _iter, iv_name="k_unroll")
        with for_op as (k_unroll, iter_vars):
            carried = (
                _with_values(_a1, iter_vars[_n_acc : _n_acc + _n_a]),
                _with_values(_b1, iter_vars[_n_acc + _n_a : _n_regs]),
            )
            _taps = list(iter_vars[_n_regs:])
            k_odd = b.add(k_unroll, c_block_k)
            # Phase A: tile k out of buffer 0, tile k+1 into buffer 1.
            _nt = len(_taps) // 2
            if ukd:
                tap_capture[0] = tuple(_taps[:_nt])
            loaded = _load_regs(b.add(k_unroll, c_2block_k))
            k_off_capture[0] = k_unroll
            accs_a = _overlapped_phase(
                (A_smem, B_smem, A_smem2, B_smem2), list(iter_vars[:_n_acc]), carried
            )
            b.sync_lds_only()
            # Phase B: the buffers swap roles.
            if ukd:
                tap_capture[0] = tuple(_taps[_nt:])
            carried = _load_regs(b.add(k_unroll, b.const_i32(3 * block_k)))
            tap_capture[0] = None
            _next = []
            if ukd:
                for step in (4, 5):
                    _next += tap_decode(
                        b, b.add(k_unroll, b.const_i32(step * block_k))
                    )
            k_off_capture[0] = k_odd
            accs_b = _overlapped_phase(
                (A_smem2, B_smem2, A_smem, B_smem), accs_a, loaded
            )
            b.sync_lds_only()
            b.scf_yield(
                *accs_b,
                *[v for _, _, v in carried[0]],
                *[v for _, _, v in carried[1]],
                *_next,
            )
        final_accs = list(for_op.results)[:_n_acc]
    elif spec.unroll_k:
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
        # Register-prefetch K loop (as wgrad's). The prologue issues tile
        # k_lo's global reads into VGPRs. Each iteration writes the tile it
        # carries to LDS (split once for pre-split TF32 tiles), publishes it,
        # and only then issues tile k+1's reads, which stay in flight under
        # tile k's MFMAs and arrive as the next iteration's carried values.
        # Both barriers are LDS-only: a full barrier would wait for those reads
        # too. The reads of the last iteration are never stored (past the
        # tensor they read zero: buffer loads).
        if a_load_override is not None:
            raise ValueError(
                "prefetch_global_regs does not support a_load_override: the "
                "override stages A itself"
            )
        k_lo_v, k_hi_v = (split_k_lo, split_k_hi) if split else (plain_lo, c_K_gemm)

        def _load_regs(k_off):
            k_off_capture[0] = k_off
            a_st = a_sync_loader.load_global(
                b, tid=tid, descriptor=a_descriptor, rsrc=a_rsrc
            )
            b_st = b_sync_loader.load_global(
                b, tid=tid, descriptor=b_descriptor, rsrc=b_rsrc
            )
            return a_st, b_st

        def _store(loader, dst, staged):
            if presplit:
                for row, col, v in staged:
                    _tf32_presplit_store(
                        b,
                        dst,
                        row,
                        col,
                        v,
                        loader.load_vec,
                        presplit_col,
                        pre_split=gps_b if loader is b_sync_loader else gps_a,
                    )
            else:
                loader.store_lds(b, smem_dst=dst, staged=staged)

        _a0, _b0 = _load_regs(k_lo_v)
        _n_acc = len(accs)
        _n_a = len(_a0)
        _iter = (
            list(accs)
            + [(f"pgra{i}", v) for i, (_, _, v) in enumerate(_a0)]
            + [(f"pgrb{i}", v) for i, (_, _, v) in enumerate(_b0)]
        )
        for_op = b.scf_for_iter(k_lo_v, k_hi_v, c_block_k, _iter, iv_name="k0")
        with for_op as (k0, iter_vars):
            _av = iter_vars[_n_acc : _n_acc + _n_a]
            _bv = iter_vars[_n_acc + _n_a :]
            _store(a_sync_loader, A_smem, [(r, c, v) for (r, c, _), v in zip(_a0, _av)])
            _store(b_sync_loader, B_smem, [(r, c, v) for (r, c, _), v in zip(_b0, _bv)])
            b.sync_lds_only()
            _an, _bn = _load_regs(b.add(k0, c_block_k))
            k_off_capture[0] = k0
            new_accs = emit_mfma_phase(A_smem, B_smem, list(iter_vars[:_n_acc]))
            b.sync_lds_only()
            b.scf_yield(*new_accs, *[v for _, _, v in _an], *[v for _, _, v in _bn])
        final_accs = list(for_op.results)[:_n_acc]
    elif not spec.async_dma:
        # mem / compv3 / compv4 / basic: all use scf_for_iter — only bound changes to runtime.
        for_op = (
            b.scf_for_iter(split_k_lo, split_k_hi, c_block_k, accs, iv_name="k0")
            if split
            else b.scf_for_iter(plain_lo, c_K_gemm, c_block_k, accs, iv_name="k0")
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
