# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""High-level helpers for authoring CK Tile-style GPU kernels.

This package sits one layer above `rocke._ir` (the SSA IR + builder) and
captures the patterns that every CK Tile-style GEMM, attention, or
convolution kernel re-implements by hand. Two cohesive layers:

CK Tile-inspired data abstractions (port of ``make_tensor_view`` etc.)
 - `TensorDescriptor` - shape + strides + dtype (``tensor_descriptor``).
 Stride entries can be ``int`` (compile-time)
 or SSA ``Value`` (runtime), paralleling
 CK Tile's ``number<>`` vs ``index_t``
 distinction.
 - `TensorView` - pointer + descriptor + addr space
 (``tensor_view<addr_space::*>``)
 - `TileWindow` - moveable origin + extents into a TensorView
 (``tile_window``). Supports ``move_to`` /
 ``shift_by`` for sliding-window patterns.
 - `TensorCoordinate`, Cached (index, offset) pair with incremental
 `make_tensor_coordinate`, ``move`` updates (``tensor_coordinate`` +
 `move_tensor_coordinate` ``move_tensor_coordinate``).
 - `make_global_view`, ``make_tensor_view<addr_space::global, lds>``
 `make_lds_view` plus ``make_naive_tensor_descriptor_packed``.
 - `make_naive_tensor_view_packed`, CK Tile literal-name aliases for the
 `make_tile_window` two free-function forms; use either.
 - `view_from_transforms_descriptor` Bridge ``rocke.helpers.transforms`` (rich
 transform-pipeline descriptors with
 named coords) into the :class:`TensorView`
 API; discards validity masks for now.
 - `sweep_row_chunks`, CK Tile-style "load X once, sweep Y" iteration
 `pass2_row_chunks` helpers; see ``ck_tile/core/tensor/sweep_tile.hpp``
 and :ref:`ck_tile_sweep_tile`.
 - `TileDistributionEncoding`, Full CK Tile distribution machinery (v1: no R,
 `make_static_tile_distribution`, 1D-2D X, Ps/Ys flexible). The encoding
 `TileDistribution`, carries the (Rs, Hs, Ps2RHs, Ys2RHs)
 `LoadStoreTraits`, tuples; :func:`make_load_store_traits`
 `make_load_store_traits`, analyses it to pick `vector_dim_y` +
 `StaticDistributedTensor`, `scalar_per_vector` + snake traversal
 `load_tile`, `store_tile` order; :func:`load_tile` / `store_tile`
 drive an automated, vectorised
 window <-> register-tile pass.
 - `io_ir_type`, `load_vec`, `store_vec`, `load_vec_as_f32`,
 `pack_f32_to` - dtype-string-tolerant I/O dispatch
 - `block_lds_reduce` - canonical LDS tree reduction (sum / max)
 - `IOSpecRule`, `validate_io`,
 `kernel_name_join`,
 `SignatureBuilder`,
 `ceil_div_grid` - one-line spec / signature / grid helpers

Kernel-shape abstractions (GEMM / conv / attention infrastructure):
 - `MfmaAtom` - one matrix-multiply intrinsic + its lane layout
 - `WarpGrid` - block/warp/lane decomposition and constants
 - `CoalescedTileLoader` - coalesced global-to-LDS sync tile copy
 - `AsyncTileLoader` - direct global-to-LDS async DMA copy (compv4)
 - `DirectEpilogue` - per-lane vector global stores
 - `CShuffleEpilogue` - LDS-staged wide-vector global stores
 - `compile_kernel` - one-shot IR -> LLVM IR -> HSACO pipeline
 - `compile_module` - several kernels (`KernelModule`) -> ONE HSACO
 - `make_gemm_manifest` - the standard manifest.json schema
 - `make_conv_manifest` - manifest schema for convolution kernels

The IR primitives in `rocke._ir` remain the source of truth and the
escape hatch: anything the helpers do can be re-derived directly from
the IR builder when a kernel needs something custom. The helpers exist
because *every* GEMM kernel in this repo (dsl/01 through dsl/07) and
*every* convolution kernel (dsl/08+) builds the same five-or-six-step
skeleton, and writing it from scratch is the single biggest source of
bugs (lane-mapping errors, off-by-one in the load distribution, missing
barriers, wrong epilogue indexing).

See `python/rocke/helpers/README.md` for a top-to-bottom worked
example that uses every helper in this module, and
`dsl_docs/architecture/transform_dag.md` for how the coord-transform algebra
in `rocke.helpers.transforms` composes with these helpers to build full
convolution kernels in the CK Tile style.
"""

from __future__ import annotations

from .atoms import (
    MFMA_ATOMS,
    MFMA_BF16_ATOMS,
    MFMA_F16_ATOMS,
    MFMA_FP8_ATOMS,
    WMMA_ATOMS,
    WMMA_BF16_ATOMS,
    WMMA_F16_ATOMS,
    MfmaAtom,
    WmmaAtom,
    mfma_atom,
    wmma_atom,
)
from .autotune import (
    AutotuneConfig,
    AutotuneKey,
    AutotuneResult,
    Autotuner,
    autotune_sweep,
    make_autotune_key,
    spec_replace,
)
from .attention import (
    BINARY_SEARCH_FALLBACK_ITERS,
    Attention2DConfig,
    Attention3DConfig,
    OnlineSoftmaxState,
    PagedKvDescriptor,
    apply_softcap_log2,
    apply_softcap_scalar,
    binary_search_seq_idx,
    binary_search_seq_idx_iters,
    binary_search_seq_idx_trip_count,
    apply_attention_mask,
    causal_mask,
    mfma_16x16x16_for_dtype,
    mfma_16x16x32_for_dtype,
    select_2d_config,
    select_3d_config,
    sliding_window_mask,
    use_2d_kernel,
    warp_xor_reduce_max,
    warp_xor_reduce_sum,
    wave_reduce_max,
    wave_reduce_stages,
    wave_reduce_sum,
)
from .compile import (
    KernelArtifact,
    KernelModule,
    ModuleArtifact,
    compile_kernel,
    compile_module,
)
from .mfma_attention import (
    MFMA_ATTN_BLOCK_K,
    MFMA_ATTN_BLOCK_M,
    mfma_attention_fwd_inner_body,
)
from .mfma_gemm_inner import (
    LaneDecode,
    decode_mfma_lanes,
    load_a_row_major_contiguous,
    load_b_col_strided_scalars,
    load_smem_frag_contiguous_f16,
    mfma_atom_for_dtype,
    mfma_k_loop,
    mfma_k_loop_dynamic_K,
    store_acc_to_global,
)
from .distribution import (
    LoadStoreTraits,
    StaticDistributedTensor,
    TileDistribution,
    TileDistributionEncoding,
    WmmaTensor,
    load_tile,
    load_wmma_fragment,
    load_wmma_tile,
    make_load_store_traits,
    make_static_distributed_tensor,
    make_static_tile_distribution,
    store_tile,
    store_tile_cshuffle,
    store_wmma_acc,
    store_wmma_tile,
    wmma_mma,
)
from .epilogues import CShuffleEpilogue, DirectEpilogue
from .fuse import (
    BiasAdd,
    Cast,
    Clamp,
    EpilogueOp,
    FusedEpilogue,
    FusionMatchError,
    FusionPlan,
    GELU,
    ReLU,
    ResidualAdd,
    ResidualMul,
    Scale,
    SiLU,
    TracedGraph,
    TracedNode,
    compile_fn,
    compile_graph,
    dtype_to_ir,
    explain_fn,
    explain_graph,
    fuse_matmul_bias_relu,
    ir_dtype_const,
    ir_dtype_global_load,
    ir_dtype_zero,
)
from .fusion_ir import (
    FusionGraph,
    FusionOp,
    FusionRegion,
    FusionTensor,
    build_graph,
)
from .fusion_legalize import FusionLegalizer, LegalResult
from .fusion_lowering import (
    BuiltRegion,
    ElementwiseLowerer,
    ExplainOnlyLowerer,
    GemmEpilogueLowerer,
    LoweringRegistry,
    ReductionLowerer,
    default_lowering_registry,
)
from .fusion_memory import (
    WorkspaceAllocation,
    WorkspacePlanner,
    materialize_plan,
)
from .fusion_scheduler import GreedyFusionScheduler, RegionCost
from .fusion_validation import (
    BackendTiming,
    BenchmarkCase,
    FusionMatrixRunner,
    ValidationReport,
    run_fusion_validation_matrix,
)
from .geometry import WarpGrid
from .grid import (
    NUM_XCDS_GFX942,
    NUM_XCDS_GFX950,
    SuperTileSwizzleResult,
    chiplet_aware_super_tile,
    chiplet_aware_super_tile_dynamic,
    chiplet_transform_chunked,
    chiplet_transform_chunked_dynamic,
    chiplet_transform_chunked_runtime,
    python_chiplet_transform_chunked,
    python_chiplet_transform_chunked_runtime,
    python_super_tile_swizzle,
    python_xcd_remap,
    super_tile_swizzle,
    super_tile_swizzle_dynamic,
    xcd_remap,
    xcd_remap_plane,
)
from .io import (
    concat_tree,
    io_ir_type,
    load_scalar,
    load_scalar_as_f32,
    load_vec,
    load_vec_as_f32,
    pack_f32_to,
    pack_quant_chunk_f32,
    smem_load_fragment,
    store_packed_chunk,
    store_scalar,
    store_scalar_from_f32,
    store_vec,
    vector_row_copy,
)
from .layouts import LdsLayout, TransposeLdsReader
from .loads import (
    AsyncPingPongLoader,
    AsyncTileLoader,
    AsyncTileLoaderSlot,
    CoalescedTileLoader,
    DescriptorFn,
    lane_contiguous_descriptor,
)
from .persistent import (
    build_persistent_counter_init,
    persistent_tile_for_each,
    persistent_tile_loop,
)
from .gather_scatter import (
    gather_row_offset,
    load_sorted_token_id,
    load_sorted_topk_weight,
    scatter_token_offset,
)
from .rotary import (
    RotaryLayout,
    RotarySpec,
    apply_rotary_pair_f32,
    load_cos_sin,
    pair_indices,
)
from .attention_dropout import (
    dropout_keep,
    dropout_row_counter,
    dropout_words,
)
from .rng import (
    PHILOX_M0,
    PHILOX_M1,
    PHILOX_ROUNDS,
    PHILOX_W0,
    PHILOX_W1,
    PhiloxCall,
    add_u32_wrap,
    mul_lo_u32_const,
    mulhilo_u32_wide,
    philox4x32_10,
    philox_counter_add,
)
from .qk_scale import (
    QkScaleLayout,
    QkScaleSpec,
    apply_qk_scales,
    load_k_scale_for_block,
    load_q_scale_for_block,
)
from .codebook import (
    apply_per_tensor_scale,
    codebook_lookup_i4_pair_to_bf8,
    codebook_lookup_i4_pair_to_fp8,
    codebook_lookup_i8_to_bf8,
    codebook_lookup_i8_to_fp8,
)
from .sparse_iter import (
    BlockSparseSpec,
    VsaSparseSpec,
    block_sparse_iter,
    load_block_count,
    vsa_lut_iter,
)
from .pipeline import SoftwarePipeline
from .i4_dequant import (
    dequant_i4_byte_to_f16_pair,
    unpack_i4_byte_to_pair_f16,
    unpack_i4_byte_to_pair_f32,
    unpack_i4_byte_to_pair_i32,
    unpack_i4_byte_to_pair_i8,
)
from .fp8_encoding import (
    BF8_E5M2_FNUZ,
    BF8_E5M2_OCP,
    FP8_E4M3_FNUZ,
    FP8_E4M3_OCP,
    Fp8ElementFormat,
    fp8_element_format,
)
from .mx_scale import (
    add_mx_scaled_dot,
    apply_mx_scale,
    decode_mx_scale_e8m0,
    largest_safe_mx_scale_code,
    load_and_decode_mx_scale_byte,
)
from .preshuffle import (
    PreshuffleBSpec,
    emit_preshuffleb_offset,
    host_preshuffle_layout,
)
from .quant import (
    LogicalQDType,
    QDType,
    dequantize_scalar_to_f32,
    ir_to_qdtype,
    quant_ir_type,
    quant_max_abs,
    quantize_prescaled_f32,
    quantize_scalar_f32,
    validate_quant_out_dtype,
)
from .reduction import (
    ReduceCombine,
    block_lds_reduce,
    block_lds_reduce_pair,
    block_lds_reduce_with_wave_prologue,
    welford_block_reduce,
)
from .mfma_attention_bwd import (
    mfma_attention_bwd_dot_do_o_inner_body,
    mfma_attention_bwd_dq_dk_dv_inner_body,
)
from .scan import (
    block_exclusive_scan_i32,
    block_histogram_i32,
    block_two_level_scan_i32,
    lds_zero_i32,
)
from .schedule import SchedulePolicy
from .streamk import (
    StreamKIterArgs,
    StreamKIterPartition,
    StreamKPartition,
    StreamKReductionStrategy,
    compute_streamk_grid_size,
    emit_streamk_decode,
    emit_streamk_iter_range,
    emit_streamk_sk_start_iter,
    streamk_end_iter,
    streamk_iter_partition,
    streamk_num_macro_tiles,
    streamk_start_iter,
)
from .spec import (
    IOSpecRule,
    SignatureBuilder,
    ceil_div_grid,
    kernel_name_join,
    ptr_type_str,
    sig_param,
    sig_scalar,
    validate_io,
)
from .sweep import (
    RowChunkSweepResult,
    pass2_row_chunks,
    sweep_row_chunks,
)
from .tensor_view import (
    BufferResource,
    TensorCoordinate,
    TensorDescriptor,
    TensorView,
    TileWindow,
    make_buffer_resource,
    make_buffer_view,
    make_global_view,
    make_lds_view,
    make_naive_tensor_descriptor_packed,
    make_naive_tensor_view_packed,
    make_tensor_coordinate,
    make_tile_window,
    move_tensor_coordinate,
    view_from_transforms_descriptor,
)
from .manifest import (
    MANIFEST_SCHEMA,
    attention_args_signature,
    gemm_args_signature,
    make_attention_manifest,
    make_conv_manifest,
    make_gemm_manifest,
    make_simple_op_manifest,
    write_artifact,
)

__all__ = [
    # Atoms
    "Attention2DConfig",
    "Attention3DConfig",
    "MFMA_ATOMS",
    "MFMA_BF16_ATOMS",
    "MFMA_F16_ATOMS",
    "MFMA_FP8_ATOMS",
    "MfmaAtom",
    "WMMA_ATOMS",
    "WMMA_BF16_ATOMS",
    "WMMA_F16_ATOMS",
    "WmmaAtom",
    "wmma_atom",
    "OnlineSoftmaxState",
    "PagedKvDescriptor",
    "apply_softcap_log2",
    "apply_softcap_scalar",
    "BINARY_SEARCH_FALLBACK_ITERS",
    "binary_search_seq_idx",
    "binary_search_seq_idx_iters",
    "binary_search_seq_idx_trip_count",
    "apply_attention_mask",
    "causal_mask",
    # MFMA GEMM inner helper
    "LaneDecode",
    "decode_mfma_lanes",
    "load_a_row_major_contiguous",
    "load_b_col_strided_scalars",
    "load_smem_frag_contiguous_f16",
    "mfma_atom_for_dtype",
    "mfma_k_loop",
    "mfma_k_loop_dynamic_K",
    "store_acc_to_global",
    # MFMA attention inner helper
    "MFMA_ATTN_BLOCK_K",
    "MFMA_ATTN_BLOCK_M",
    "mfma_attention_fwd_inner_body",
    "mfma_16x16x16_for_dtype",
    "mfma_16x16x32_for_dtype",
    "mfma_atom",
    "select_2d_config",
    "select_3d_config",
    "sliding_window_mask",
    "use_2d_kernel",
    "warp_xor_reduce_max",
    "warp_xor_reduce_sum",
    "wave_reduce_max",
    "wave_reduce_stages",
    "wave_reduce_sum",
    # Geometry
    "WarpGrid",
    # Autotuning
    "AutotuneConfig",
    "AutotuneKey",
    "AutotuneResult",
    "Autotuner",
    "autotune_sweep",
    "make_autotune_key",
    "spec_replace",
    # Chiplet / grid swizzle (multi-XCD L2 locality)
    "NUM_XCDS_GFX942",
    "NUM_XCDS_GFX950",
    "SuperTileSwizzleResult",
    "chiplet_aware_super_tile",
    "chiplet_aware_super_tile_dynamic",
    "chiplet_transform_chunked",
    "chiplet_transform_chunked_dynamic",
    "chiplet_transform_chunked_runtime",
    "python_chiplet_transform_chunked",
    "python_chiplet_transform_chunked_runtime",
    "python_super_tile_swizzle",
    "python_xcd_remap",
    "super_tile_swizzle",
    "super_tile_swizzle_dynamic",
    "xcd_remap",
    "xcd_remap_plane",
    # Loads
    "LdsLayout",
    "TransposeLdsReader",
    "AsyncPingPongLoader",
    "AsyncTileLoader",
    "AsyncTileLoaderSlot",
    "CoalescedTileLoader",
    "DescriptorFn",
    "lane_contiguous_descriptor",
    "SchedulePolicy",
    "SoftwarePipeline",
    # Epilogues
    "CShuffleEpilogue",
    "DirectEpilogue",
    # Fusion (graph capture + pattern match + lower)
    "BiasAdd",
    "Cast",
    "Clamp",
    "EpilogueOp",
    "FusedEpilogue",
    "FusionMatchError",
    "FusionPlan",
    "GELU",
    "ReLU",
    "ResidualAdd",
    "ResidualMul",
    "Scale",
    "SiLU",
    "TracedGraph",
    "TracedNode",
    "compile_fn",
    "compile_graph",
    "dtype_to_ir",
    "explain_fn",
    "explain_graph",
    "fuse_matmul_bias_relu",
    "ir_dtype_const",
    "ir_dtype_global_load",
    "ir_dtype_zero",
    # Fusion IR / solver scaffolding
    "FusionGraph",
    "FusionOp",
    "FusionRegion",
    "FusionTensor",
    "build_graph",
    "FusionLegalizer",
    "LegalResult",
    "BuiltRegion",
    "ElementwiseLowerer",
    "ExplainOnlyLowerer",
    "GemmEpilogueLowerer",
    "LoweringRegistry",
    "ReductionLowerer",
    "default_lowering_registry",
    "WorkspaceAllocation",
    "WorkspacePlanner",
    "materialize_plan",
    "GreedyFusionScheduler",
    "RegionCost",
    "BackendTiming",
    "BenchmarkCase",
    "FusionMatrixRunner",
    "ValidationReport",
    "run_fusion_validation_matrix",
    # Compile
    "KernelArtifact",
    "KernelModule",
    "ModuleArtifact",
    "compile_kernel",
    "compile_module",
    # Manifest
    "MANIFEST_SCHEMA",
    "attention_args_signature",
    "gemm_args_signature",
    "make_attention_manifest",
    "make_conv_manifest",
    "make_gemm_manifest",
    "make_simple_op_manifest",
    "write_artifact",
    # CK Tile-inspired tensor abstractions
    "BufferResource",
    "TensorCoordinate",
    "TensorDescriptor",
    "TensorView",
    "TileWindow",
    "make_buffer_resource",
    "make_buffer_view",
    "make_global_view",
    "make_lds_view",
    "make_naive_tensor_descriptor_packed",
    "make_naive_tensor_view_packed",
    "make_tensor_coordinate",
    "make_tile_window",
    "move_tensor_coordinate",
    "view_from_transforms_descriptor",
    # Distribution + distributed tensor + load_store_traits
    "LoadStoreTraits",
    "StaticDistributedTensor",
    "TileDistribution",
    "TileDistributionEncoding",
    "WmmaTensor",
    "load_tile",
    "load_wmma_fragment",
    "load_wmma_tile",
    "make_load_store_traits",
    "make_static_distributed_tensor",
    "make_static_tile_distribution",
    "store_tile",
    "store_tile_cshuffle",
    "store_wmma_acc",
    "store_wmma_tile",
    "wmma_mma",
    # Sweep iteration
    "RowChunkSweepResult",
    "pass2_row_chunks",
    "sweep_row_chunks",
    # I/O dispatch
    "concat_tree",
    "io_ir_type",
    "load_scalar",
    "load_scalar_as_f32",
    "load_vec",
    "load_vec_as_f32",
    "pack_f32_to",
    "pack_quant_chunk_f32",
    "smem_load_fragment",
    "store_packed_chunk",
    "store_scalar",
    "store_scalar_from_f32",
    "store_vec",
    "vector_row_copy",
    # Reductions
    "ReduceCombine",
    "block_lds_reduce",
    "block_lds_reduce_pair",
    "block_lds_reduce_with_wave_prologue",
    "welford_block_reduce",
    # Block-wide scan + histogram + LDS zero-init ( MoE infra)
    "block_exclusive_scan_i32",
    "block_histogram_i32",
    "block_two_level_scan_i32",
    "lds_zero_i32",
    # Persistent-kernel pattern ( MoE / StreamK shared)
    "build_persistent_counter_init",
    "persistent_tile_for_each",
    "persistent_tile_loop",
    # Gather / scatter address helpers ( fused MoE)
    "gather_row_offset",
    "load_sorted_token_id",
    "load_sorted_topk_weight",
    "scatter_token_offset",
    # StreamK partitioner ( StreamK GEMM)
    "StreamKIterArgs",
    "StreamKIterPartition",
    "StreamKPartition",
    "StreamKReductionStrategy",
    "compute_streamk_grid_size",
    "emit_streamk_decode",
    "emit_streamk_iter_range",
    "emit_streamk_sk_start_iter",
    "streamk_end_iter",
    "streamk_iter_partition",
    "streamk_start_iter",
    "mfma_attention_bwd_dot_do_o_inner_body",
    "mfma_attention_bwd_dq_dk_dv_inner_body",
    "streamk_num_macro_tiles",
    # Quantisation (f32 <-> {i8, fp8e4m3, bf8e5m2})
    "LogicalQDType",
    "QDType",
    "dequantize_scalar_to_f32",
    "ir_to_qdtype",
    "quant_ir_type",
    "quant_max_abs",
    "quantize_prescaled_f32",
    "quantize_scalar_f32",
    "validate_quant_out_dtype",
    # i4 packed-weight dequant
    "dequant_i4_byte_to_f16_pair",
    "unpack_i4_byte_to_pair_f16",
    "unpack_i4_byte_to_pair_f32",
    "unpack_i4_byte_to_pair_i32",
    "unpack_i4_byte_to_pair_i8",
    # fp8 / bf8 element encodings and the one each target uses
    "BF8_E5M2_FNUZ",
    "BF8_E5M2_OCP",
    "FP8_E4M3_FNUZ",
    "FP8_E4M3_OCP",
    "Fp8ElementFormat",
    "fp8_element_format",
    # MX (microscaling) shared-exponent helpers
    "add_mx_scaled_dot",
    "apply_mx_scale",
    "decode_mx_scale_e8m0",
    "largest_safe_mx_scale_code",
    "load_and_decode_mx_scale_byte",
    # preshuffled-B layout
    "PreshuffleBSpec",
    "emit_preshuffleb_offset",
    "host_preshuffle_layout",
    # Spec / signature / grid
    "IOSpecRule",
    "SignatureBuilder",
    "ceil_div_grid",
    "kernel_name_join",
    "ptr_type_str",
    "sig_param",
    "sig_scalar",
    "validate_io",
    # Rotary embedding helpers
    "RotaryLayout",
    "RotarySpec",
    "apply_rotary_pair_f32",
    "load_cos_sin",
    "pair_indices",
    # Philox RNG helpers
    "PHILOX_M0",
    "PHILOX_M1",
    "PHILOX_ROUNDS",
    "PHILOX_W0",
    "PHILOX_W1",
    "PhiloxCall",
    "add_u32_wrap",
    "mul_lo_u32_const",
    "mulhilo_u32_wide",
    "philox4x32_10",
    "philox_counter_add",
    # SDPA dropout mask (hipDNN SEM-015)
    "dropout_keep",
    "dropout_row_counter",
    "dropout_words",
    # QK scale (per-block / per-token attention scales)
    "QkScaleLayout",
    "QkScaleSpec",
    "apply_qk_scales",
    "load_k_scale_for_block",
    "load_q_scale_for_block",
    # Codebook lookups (low-bit weights)
    "apply_per_tensor_scale",
    "codebook_lookup_i4_pair_to_bf8",
    "codebook_lookup_i4_pair_to_fp8",
    "codebook_lookup_i8_to_bf8",
    "codebook_lookup_i8_to_fp8",
    # Sparse-attention block iterators
    "BlockSparseSpec",
    "VsaSparseSpec",
    "block_sparse_iter",
    "load_block_count",
    "vsa_lut_iter",
]
