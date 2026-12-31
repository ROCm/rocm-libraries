# Instances Index

Quick reference for the shipped instance builders. Each row points to the per-family doc.

The `File` columns list module basenames. Cross-arch builders live under
`instances/common/`; arch-specialized matrix-core bodies (e.g. the tiled
attention kernels) live in the per-arch dirs `instances/gfx942/`,
`instances/gfx950/`, `instances/gfx1151/`, `instances/gfx1201/`, and
`instances/gfx1250/`. Core public symbols are re-exported from
`rocke.instances`; arch-specific APIs use the indicated
`rocke.instances.<gfx>` package. Targets: gfx942 / gfx950
(CDNA, wave64, MFMA) and gfx1151 / gfx1201 (RDNA, wave32, WMMA — gfx1201 is
RDNA4); gfx950 is the default build target. See `instances/SUPPORT_MATRIX.md`
for the per-instance arch grid.

## GEMM Family

| File | Spec | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `gemm_universal.py` | `TileSpec`, `TraitSpec`, `DataSpec`, `UniversalGemmSpec` | `instances/gemm.md` |
| `batched_gemm.py` | `BatchedGemmSpec` | `instances/gemm.md` |
| `grouped_gemm.py` | `GroupedGemmProblem`, `GroupedGemmSpec`, `GroupedGemmLauncher` | `instances/gemm.md` |
| `gfx1250/nvfp4_gemm.py` | `NvFp4GemmSpec` | [gfx1250 NVFP4 GEMM](gemm.md#gfx1250-nvfp4-gemm) |

ABI: `(A, B, C, M, N, K)` for plain GEMM, with `stride_a/b/c` added for batched.

Atom set: `16x16x16`, `16x16x32`, `32x32x8`, `32x32x16` f16.

Pipelines: `mem`, `compv3`, `compv4`. Epilogues: `default`, `cshuffle`. Layout: `RCR`.

Quantized-weight GEMM:
[`matmul_nbits.py`](../../python/rocke/instances/common/matmul_nbits.py) ships
`MatMulNBitsSpec` for fp16 activations and packed-int4 weights with group size
32. Its validator accepts gfx1151 and gfx1201.

Deep fusion:
[`deep_fused_conv_pool.py`](../../../library/kernels/common/deep_fused_conv_pool.py)
ships the conv -> epilogue -> conv -> maxpool prototype. gfx950 and gfx1201 use
the shared target-selected `MmaOp` body; gfx1151 has a target-specific
implementation.

## Convolution Family

The convolution builders are library-owned (`library/kernels/common/`); their doc,
[`library/kernels/conv/docs/convolution.md`](../../../library/kernels/conv/docs/convolution.md),
lives with them. `pooling.py` is a platform instance documented in `instances/small_ops.md`.

| File | Spec | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `conv_implicit_gemm.py` | `ConvProblem`, `ImplicitGemmConvSpec` (incl. split-K forward: `split_k`, `split_k_cluster`; the register-prefetch K loop `prefetch_global_regs`; the patch-embedding GEMM `patch` / `dtl`) | `library/kernels/conv/docs/convolution.md` |
| `conv_fwd_split_k_reduce.py` | `FwdSplitKReduceSpec` (split-K forward Stage 2) | `library/kernels/conv/docs/convolution.md` |
| `conv_implicit_gemm_dgrad.py` | `DgradConvSpec` (backward data; tilde and stride-1 binaries, `tap_outer_k`, `dy_halo`, `patch` / `dtl`, `prefetch_global_regs`) | `library/kernels/conv/docs/convolution.md`, [`README_conv_implicit_gemm_dgrad.md`](../../../library/kernels/common/README_conv_implicit_gemm_dgrad.md) |
| `conv_direct_grouped.py` | `DirectConvProblem`, `DirectConv16cSpec`, `DirectConv4cSpec` (incl. 4c dgrad), `DirectConvSpec` (incl. fused-weight dgrad), `DirectDepthwiseDgradWindowedSpec`, `DirectDepthwiseDgradStreamSpec` (incl. channel-packed `cpl`), `DirectDepthwiseTiledSpec` (incl. the rotated-filter `dgrad` mode), `DirectConvWgradSpec` (incl. the gfx1250 image-per-block and small-C wgrad), `DirectDepthwiseWgradSpec` (VALU depthwise wgrad, cached for the wave32 targets); the gfx950 windowed-Toeplitz knobs (`dense`, `lds_swz`, `xcd_tiles`, `dma`, `wdma`) on `DirectDepthwiseDgradWindowedSpec` and `block_h` on `DirectDepthwiseSpatialSpec` | `library/kernels/conv/docs/convolution.md`, [`README_conv_direct_grouped.md`](../../../library/kernels/common/README_conv_direct_grouped.md) |
| `conv_direct_nongrouped.py` | `DirectNongroupedConvSpec` (`groups == 1`) | `library/kernels/conv/docs/convolution.md` |
| `conv_dgrad_patch_wmma.py` | `DgradPatchWmmaSpec` (gfx1250 patch-embedding dgrad) | `library/kernels/conv/docs/convolution.md` |
| `conv_dgrad_smallc_wmma.py` | `DgradSmallcWmmaSpec` (gfx1250 small-C stem dgrad) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_dgrad_wmma.py` | `DirectDgradWmmaSpec` (gfx1250 dgrad) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_dgrad_pp_mfma.py` | `DgradPpMfmaSpec` (gfx950 LDS-DMA ping-pong dgrad, dense and grouped) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_fwd_wmma.py` | `DirectFwdWmmaSpec` (gfx1250 forward; register-staged on gfx12 RDNA) | `library/kernels/conv/docs/convolution.md` |
| `conv_fwd_small_wmma.py` | `FwdSmallcWmmaSpec`, `FwdSmallkWmmaSpec` (gfx1250 forward, tiny C / K; register-staged on gfx12 RDNA) | `library/kernels/conv/docs/convolution.md` |
| `conv_fwd_small_mfma.py` | `FwdSmallcMfmaSpec`, `FwdSmallkMfmaSpec` (gfx950 forward, tiny C / K) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_fwd_pp_mfma.py` | `FwdPpMfmaSpec` (gfx950 LDS-DMA ping-pong forward, "same" or valid padding) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_pp_mfma.py` | `PpMfmaSpec` (the ping-pong pipeline the two specs above share) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_fwd_flex_mfma.py` | `FwdFlexMfmaSpec` (gfx950 flattened-pixel implicit-GEMM forward, any filter/stride/dilation/padding; also serves dgrad: stride 1 via the forward of the transposed problem, strided in one launch) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_fwd_rr_mfma.py` | `FwdRrMfmaSpec`, `FwdRrWfmtSpec` (gfx950 rows-in-registers 3x3 / 3x1 forward and its weight-format helper) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_fwd_tap1d_mfma.py` | `FwdTap1dMfmaSpec` (gfx950 1-D tap-reuse `1 x S` forward, any width dilation) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_nchw_fwd.py`, `conv_direct_nchw_fwd_smallk.py`, `conv_direct_nchw_dgrad.py`, `conv_direct_nchw_wgrad.py` | `DirectNchwFwdSpec`, `DirectNchwDgradSpec`, `DirectNchwWgradSpec` (gfx950 native-NCHW direct conv) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_nchw_dw_fwd.py`, `conv_direct_nchw_dw_bwd.py` | `DirectNchwDwFwdSpec`, `DirectNchwDwDgradSpec`, `DirectNchwDwWgradSpec` (gfx950 native-NCHW depthwise) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_nchw_patch.py` | `DirectNchwPatchFwdSpec`, `DirectNchwPatchDgradSpec`, `DirectNchwPatchWgradSpec` (gfx950 native-NCHW strided patches) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_dw_fwd_wmma.py` | `DwFwdWmmaSpec` (gfx1250 Toeplitz WMMA depthwise forward) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_fwd_gstream_wmma.py` | `FwdGstreamWmmaSpec` (gfx1250 small-group forward; register-staged on gfx12 RDNA) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_fwd_tapouter_wmma.py` | `DirectFwdTapOuterSpec` (gfx1250 forward of large dilations; register-staged on gfx12 RDNA) | `library/kernels/conv/docs/convolution.md` |
| `conv_wmma_rdna.py` | `RdnaWmmaAtom`, `rdna_wmma_atom`, `rdna_wmma_reason` (the 16x16x16 atom and register-staged LDS accesses of the WMMA forward families on gfx12 RDNA) | `library/kernels/conv/docs/convolution.md` |
| `conv_winograd_fwd.py`, `conv_winograd_fwd_rt.py`, `conv_winograd_gemm_wmma.py`, `conv_winograd_gen.py`, `conv_winograd_fused_1d_wmma.py`, `conv_winograd_select.py` | `WinogradFwdSpec`, `WinogradMergedSpec`, `RtFilterSpec` / `RtPrescaleSpec` / `RtInputSpec` / `RtOutputSpec` (shape-generic, AOT), `WinogradGemmWmmaSpec`, `WinogradGemmReduceSpec`, `WinogradGenSpec`, `FusedWino1DSpec`; plan selector `select_winograd` (gfx1250 Winograd forward) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_wgrad_tiled.py` | `DirectWgradTiledSpec` (direct wgrad, atomics; 16-bit dW `dw16` / `pk16` / `slab`, `WgradSlabFoldSpec`, `l64`) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_dw_wgrad.py` | `DwWgradLdsSpec` (incl. `lane_ch`, `xcd_pair`), `DwWgradColsSpec`, `DwWgradFoldSpec` (depthwise wgrad) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_wgrad_gather.py` | `WgradGatherSpec` (dense small-C wgrad; `grouped` mode) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_dw_wgrad_mfma.py` | `DwWgradMfmaSpec` (depthwise wgrad, 4x4x4 MFMA; stride 2, `xcd_pair`, `swz`, `adir`) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_grouped_wgrad_mfma.py` | `GroupedWgradMfmaSpec` (4/8-channel grouped wgrad, 4x4x4 MFMA) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_wgrad_wmma.py` | `DirectWgradWmmaSpec` (gfx1250 dense wgrad, WMMA) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_grouped_wgrad_wmma.py` | `GroupedWgradWmmaSpec` (gfx1250 4/8-channel grouped wgrad, WMMA) | `library/kernels/conv/docs/convolution.md` |
| `conv_direct_dw_wgrad_wmma.py` | `DwWgradWmmaSpec` (gfx1250 Toeplitz WMMA depthwise wgrad) | `library/kernels/conv/docs/convolution.md` |
| `img2col.py` | `Img2ColSpec` | `library/kernels/conv/docs/convolution.md` |
| `pooling.py` | `PoolingProblem`, `Pooling2DSpec`, `PoolOp` | `instances/small_ops.md` |

ABI: conv kernels are ahead-of-time compiled and shape-generic. Every implicit-GEMM / direct grouped conv kernel takes `(A, B, D, A_bytes, B_bytes, D_bytes)` followed by the problem block -- extents, strides, padding, dilation, groups and the host-computed magic-division constants -- whose names and order come from `kernels.common.conv_abi` (`conv_arg_names(direction)` / `conv_direct_arg_names(direction)`; C++ twin `library/cpp/include/rocke/instance_conv_abi.h`). Hosts fill them with `kernels.common.conv_args.ConvArgs.from_problem(...).to_launch_values(...)`; wgrad appends the split-K `ks` / `ks_count` pair (and the two-stage `ws_ptr` / `ws_bytes`), the split-K forward (`conv_arg_names("fwd", two_stage=True)`) appends `ws_ptr` / `ws_bytes` / `ks` / `ks_count`, dgrad its sub-GEMM table. See `library/kernels/conv/docs/convolution.md`. Img2col writes `Y`. Pooling reads `X` and writes `Y`.

Layouts: NHWC input, KYXC weight, NHWK output for conv. Grouping via `cpg`/`kpg`.

Bake-off results (per `runbook_compliance.md`):

```text
Implicit-GEMM conv (N=8 H=W=56 C=K=64 Y=X=3):
 111 TFLOPS -> 280 TFLOPS by applying 5 runbook levers in series.

Direct grouped 16c (N=32 H=W=200 R=S=3 pad=1):
 ~92 TFLOPS -> ~214 TFLOPS.

Direct grouped 4c (same shape, cpg=kpg=4):
 ~44 TFLOPS -> ~48 TFLOPS.
```

## Attention Family

| File | Spec | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `attention_unified.py` | `UnifiedAttentionProblem`, `UnifiedAttention2DSpec`, `UnifiedAttention3DSpec`, `UnifiedAttentionReduceSpec` (scalar kernels) | `instances/attention.md` |
| `attention_tiled_2d.py` | `UnifiedAttention2DTiledSpec` | `instances/attention.md` |
| `attention_tiled_3d.py` | `UnifiedAttention3DTiledSpec`, `UnifiedAttentionReduceTiledSpec` | `instances/attention.md` |
| `_fmha_common.py` | `FmhaCommonSpec`, `FmhaShape`, `FmhaMaskMode` (scaffold) | `instances/attention.md` |
| `fmha_varlen.py` | `FmhaFwdVarlenSpec` (CK Tile 01 varlen) | `instances/attention.md` |
| `fmha_appendkv.py` | `FmhaAppendKvSpec` (CK Tile 01 appendkv; optional rotary) | `instances/attention.md` |
| `fmha_paged_prefill.py` | `FmhaFwdPagedPrefillSpec` (CK Tile 01 pagedkv_prefill) | `instances/attention.md` |
| `fmha_splitkv_decode.py` | `FmhaFwdSplitKvDecodeSpec` (CK Tile 01 splitkv; 2 launches) | `instances/attention.md` |
| `fmha_head_grouping.py` | `FmhaFwdHeadGroupingSpec` (CK Tile 01 head_grouping; GQA/MQA) | `instances/attention.md` |
| `fmha_bwd.py` | `FmhaBwdSpec` (CK Tile 01 bwd; atomic fp32 dQ/dK/dV) | `instances/attention.md` |
| `fmha_fwd_fp8.py` | `FmhaFwdFp8Spec` (CK Tile 01 fp8; per-tensor scales) | `instances/attention.md` |
| `sage_attention.py` | `SageAttentionSpec`, `SageQuantMode` (CK Tile 49; 4 variants) | `instances/attention.md` |
| `sparse_attention.py` | `JengaSparseSpec`, `VsaSparseSpec` (CK Tile 50; jenga + VSA) | `instances/attention.md` |

Runtime entry point: `run_unified_attention_torch(...)`.

Path selection: `select_2d_config` / `select_3d_config` / `use_2d_kernel`. The runtime picks 3D split-KV for long-context decode and 2D for chunked-prefill / sliding-window / qq-bias rows.

Coverage: fp16 / bf16, head_size in `{64, 128, 256}`, block_size in `{16, 64}`, causal / sliding window / softcap / sinks / ALiBi / QQ-bias.

FP8 K/V cache + output scale/clamp is wired through `UnifiedAttentionProblem.use_fp8` (the kernel takes per-tensor `k_scale` / `v_scale` and stores the cache as `fp8e4m3`); see attention parity README.

## Attention Backward Family (SDPA dQ / dK / dV)

Library builders under `library/kernels/` (Python-only; see the C++-engine
statement in `instances/attention_bwd.md` section 0.3). The `fmha_bwd.py`
row above is a separate, older scalar backward.

| File | Spec / entry points | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `common/attention_bwd.py` | `AttnBwdSpec`, `validate_attn_bwd_spec`, `build_attn_bwd_main` (layout-general main kernel) | `instances/attention_bwd.md` |
| `common/attention_bwd_dq.py` | `AttnBwdDqSpec`, `build_attn_bwd_dq` (split dQ kernel) | `instances/attention_bwd.md` |
| `common/attention_bwd_aux.py` | `AttnBwdAuxSpec`, `build_attn_bwd_prep`, `build_attn_bwd_convert`, `build_attn_bwd_reduce`, `build_attn_bwd_page_zero`, `build_attn_bwd_page_convert` | `instances/attention_bwd.md` |
| `common/attention_bwd_plan.py` | `AttnBwdRequest`, `attn_bwd_support`, `attn_bwd_plan`, `attn_bwd_declaration`, `AttnBwdPolicy` | `instances/attention_bwd.md` |
| `common/attention_bwd_run.py`, `attention_bwd_cache.py`, `attention_bwd_comgr.py` | launch glue, the on-disk code-object cache, the process-tree comgr cache directory | `instances/attention_bwd.md` |
| `common/attention_dense_bwd_spec.py`, `attention_dense_bwd_plan.py`, `attention_dense_bwd_dq.py`; `gfx942/attention_dense_bwd.py`, `gfx950/attention_dense_bwd.py` | `AttentionDenseBwdSpec`, `ArchAttentionDenseBwdSpec` (bound per target by `Gfx942AttentionDenseBwdSpec`, `Gfx950AttentionDenseBwdSpec`), `build_attention_dense_bwd`, `AttentionDenseBwdDqSpec`, `attn_dense_bwd_plan` (dense family) | `instances/attention_bwd.md` (8.2) |
| `common/attention_bwd_unified.py`, `attention_bwd_unified_plan.py`, `attention_bwd_unified_run.py` | `AttnBwdUnifiedSpec`, `build_attn_bwd_unified_main`, `AttnBwdUnifiedRequest`, `attn_bwd_unified_support`, `attn_bwd_unified_plan` (paged KV) | `instances/attention_bwd_unified.md` |
| `common/_attention_bwd_*.py`, `_attention_dense_bwd_shell.py`, `_lse_store.py` | family glue (tile step, LDS planner, rings, schedules, addressing, sinks, refusals); the forward LSE store | `instances/attention_bwd.md` (0.2) |

Routing, tuning and the dispatcher: `library/dispatch/attention_bwd/`
(`tuning_common.py`, `dense_tuning.py`, `unified_tuning.py`,
`gfx942_tuning.py`, `gfx950_tuning.py`, `tuned_tables.py`, `routing.py`,
`registry.py`). Coverage: fp16 / bf16, head sizes 32 / 64 / 128 (d = 256
declined); general family on gfx942, gfx950, gfx1151, gfx1201; dense and
split dQ on gfx942 / gfx950; unified served on gfx942 / gfx950 (built on
RDNA, declined `ARCH_NOT_VALIDATED` there).

## Linear Attention Family

A gated delta-rule recurrence rather than softmax attention, so it shares no
code with the family above.

| File | Spec | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `gfx942/kda_chunkwise.py` | `KdaChunkFusedSpec`, `KdaChunkPrepSpec`, `KdaChunkScanSpec`, `KdaTileSpec` | `instances/kda.md` |
| `gfx950/kda_chunkwise.py` | `KdaChunkFusedSpec`, `KdaChunkPrepSpec`, `KdaChunkScanSpec`, `KdaTileSpec` | `instances/kda.md` |

Three kernels: a fused prefill, and a two-phase split path (per-chunk tile
builder, then state scan). gfx942 and gfx950 are bf16-only; prefill only, no varlen.
Dispatch is `library/dispatch/kda/` (`dispatch_kda`), which defaults to the
fused kernel and keeps the split halves opt-in.

### GDN

| File | Spec | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `gfx950/gdn_decode.py` | `GdnDecodeSpec` (gated delta rule; single-token decode over a paged recurrent state) | `instances/gdn.md` |

Runtime entry points: `dispatch_gdn_decode(GdnDecodeRequest(...))` (single-token decode) and `dispatch_gdn_prefill(GdnPrefillRequest(...))` (split chunkwise prefill — the shared KDA chunkwise kernels run in `gate_kind="gdn"` mode; there is no fused single-kernel GDN prefill, so the caller pins `chunk_prep` then `chunk_scan`).

Linear attention carries a fixed-size recurrent state per value head instead of re-reading past tokens, so cost per token does not grow with sequence length. GDN ships a single-token decode kernel and a split chunkwise prefill mode; gfx950.

GDN decode runs one static `auto` configuration per case (gate kind x fused x
state width; `instances/gdn.md`); batch changes its grid, not its configuration.
GDN prefill picks `value_splits` per `batch_heads`. Both tune the same tension
-- splitting a head's value dimension across workgroups buys parallelism when
the natural grid starves, and costs redundant tile reads once it does not.

## Small Ops

| File | Spec | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `elementwise.py` | `ElementwiseSpec` | `instances/small_ops.md` |
| `reduce.py` | `Reduce2DSpec`, `ReduceOp` | `instances/small_ops.md` |
| `layernorm2d.py` | `LayerNorm2DSpec` | `instances/small_ops.md` |
| `rmsnorm2d.py` | `RMSNorm2DSpec` | `instances/small_ops.md` |
| `batchnorm2d.py` | `BatchNorm2DSpec` | `instances/small_ops.md` |
| `transpose.py` | `Transpose2DSpec` | `instances/small_ops.md` |

## MoE Family

| File | Spec / launcher | Doc |
|-----------------------------------|--------------------------------------------------------------------|------------------------------|
| `topk_softmax.py` | `TopkSoftmaxSpec` (CK Tile 09) | `instances/small_ops.md` |
| `moe_smoothquant.py` | `MoeSmoothQuantSpec` (CK Tile 14) | `instances/small_ops.md` |
| `moe_sorting.py` | `MoeSortingSpec` (CK Tile 13; three-kernel pipeline) | `instances/small_ops.md` |
| `fused_moe.py` | `FusedMoeSpec`, `FusedMoeLauncher` (CK Tile 15) | `instances/small_ops.md` |

The fused-MoE forward (`fused_moe.py`) is a *composition*: it ships
the three MoE-specific kernels (gather, SwiGLU activation fusion,
topk-weighted reduce) and the launcher class describes how to stitch
them together with the upstream builders (topk_softmax
-> moe_sorting -> moe_smoothquant -> block_scale_gemm x2 -> silu_mul
-> moe_smoothquant -> block_scale_gemm -> reduce).

ABI shapes (from `helpers/spec.py::SignatureBuilder`):

```text
Elementwise unary: (A, C, N)
Elementwise binary: (A, B, C, N)
Reduce2D: (X, Y, M, N)
LayerNorm2D: (X, Gamma, Beta, Y[, mean, invstd], M, N, eps)
RMSNorm2D: (X, Gamma, Y[, inv_rms], M, N, eps)
BatchNorm2D: (X, Gamma, Beta, Y, RunningMean, RunningVar[, mean, invstd], N, C, H, W, eps, momentum)
Transpose2D: (X, Y, M, N)
```

Allowed dtypes / block sizes / vecs from `IOSpecRule`:

```text
allowed_dtypes = ("f16", "fp16", "bf16")
allowed_block_sizes = (64, 128, 256, 512, 1024)
allowed_vecs = (2, 4, 8)
```

## Sparse Attention Family (DSA)

The DeepSeek Sparse Attention scorer. A score-only kernel: it rates every allowed
key against the query so a later top-k can keep the highest-scoring subset. No
softmax and no value output, and the index-key is shared across heads (MQA-style,
one D_I vector per token).

| File | Spec | Doc |
|-----------------------------------|-------------------------------------------------------------------|------------------------------|
| `common/lightning_indexer.py` | `IndexerSpec`, `IndexerTileSpec` | `instances/dsa.md` |
| `common/dsa_topk.py` | `TopkSpec`, `TopkTileSpec` | `instances/dsa_topk.md` |

Arch-neutral kernel on gfx942 and gfx950 (bf16), runtime seqlen_q/seqlen_k, with
two bodies: a scalar reduction (sub-tile seqlen_q and single-query decode
fallback, correctness oracle) and an MFMA matrix-core body (tail-masked for any
seqlen_q/seqlen_k; index_head_dim 16-aligned). fp8 is a later phase. Dispatch is
`library/dispatch/dsa/` (`dispatch_lightning_indexer`) in its own registry, so a
DSA request never selects a standard-attention kernel and vice versa.

DSA stage two is `common/dsa_topk.py`, the selection that turns those scores
into the per-query list of key positions the subset attention gathers against.
It is a counting-only radix select with an order-preserving compaction, so the
output is sorted ascending without a sort step and ties at the threshold resolve
to the lower position. `seqlen_q`, `seqlen_k` and `k` are runtime arguments, so
one binary per tile serves every shape and every k. It takes its own registry
again (`dispatch_dsa_topk`), and `seqlen_k <= k` is refused by the dispatch relation as the dense-fallback
shape.

## Cross-Family Capability Matrix

From `helpers/README.md`:

| Instance | tensor_view | transform DAG | sweep | io | reduction | spec | distribution | GEMM-shape helpers |
|-------------------------|--------------|------------------------|-------|-----|-----------|------|--------------|--------------------|
| elementwise | yes | - | - | yes | - | yes | - | - |
| layernorm2d | yes | - | yes | yes | yes | yes | - | - |
| rmsnorm2d | yes | - | yes | yes | yes | yes | - | - |
| batchnorm2d | yes | - | yes | yes | yes | yes | - | - |
| reduce | yes | - | yes | yes | yes | yes | - | - |
| transpose | yes | - | - | yes | - | yes | - | - |
| gemm_universal | yes | partial (view strides) | - | - | - | yes | - | `MfmaAtom`, `WarpGrid`, `LdsLayout`, `CoalescedTileLoader`, `AsyncTileLoader`, `CShuffleEpilogue`, `DirectEpilogue`, `SchedulePolicy`, `SoftwarePipeline` |
| batched_gemm | - | - | - | - | - | yes | - | (wraps gemm_universal) |
| grouped_gemm | - | planned | - | - | - | yes | - | (wraps gemm_universal) |
| conv_implicit_gemm | yes (buffer) | full (unmerge+embed+pad) | - | - | - | yes | - | `AsyncTileLoader`, `CoalescedTileLoader`, `CShuffleEpilogue`, `MfmaAtom`, `WarpGrid`, `LdsLayout`, `SchedulePolicy` |
| conv_direct_grouped | - | input/output/weight + H/W pad | - | - | - | yes | - | `MfmaAtom` (4x4x4 / 16x16x{16,32}), `chiplet_transform_chunked_runtime` (`helpers.grid`, `xcd_tiles`) |
| conv_direct_nongrouped | - | - | - | - | - | yes | - | `chiplet_aware_super_tile_dynamic` (`helpers.grid`), `emit_direct_params` (AOT kernargs) |
| conv_dgrad_patch_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` / `tensor_store_from_lds`, `ds_read_tr16_b128` |
| conv_dgrad_smallc_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` / `tensor_store_from_lds`, `ds_read_tr16_b128` |
| conv_direct_dgrad_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` / `tensor_store_from_lds`, `ds_read_tr16_b128` |
| conv_direct_dgrad_pp_mfma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), `async_buffer_load_lds`, `ds_read_tr16_b64`, `s_setprio`, `sched_barrier`, `lds_alias_scopes` |
| conv_direct_fwd_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` / `tensor_store_from_lds`, split barriers, `permlane16`, register-staged buffer loads / stores (gfx12 RDNA) |
| conv_fwd_small_wmma (smallc / smallk) | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` / `tensor_store_from_lds`, register-staged buffer loads / stores (gfx12 RDNA) |
| conv_fwd_small_mfma (smallc / smallk) | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), buffer loads with sentinel offsets |
| conv_direct_fwd_pp_mfma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), `async_buffer_load_lds`, `s_setprio`, `sched_barrier`, `lds_alias_scopes` |
| conv_direct_fwd_flex_mfma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), `async_buffer_load_lds`, `permlane32_swap`, `s_setprio`, `sched_barrier`, `lds_alias_scopes` |
| conv_direct_fwd_rr_mfma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), `async_buffer_load_lds`, `permlane32_swap`, `s_setprio`, `sched_barrier`, `lds_alias_scopes` |
| conv_direct_fwd_tap1d_mfma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), `async_buffer_load_lds`, `sched_barrier`, `lds_alias_scopes` |
| conv_direct_dw_fwd_wmma | - | - | - | - | - | yes | - | the windowed depthwise Toeplitz builder of `conv_direct_grouped` (wave32 `fwd` form): `emit_direct_params` (AOT kernargs), buffer loads / stores with sentinel offsets |
| conv_direct_wgrad_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds`, `global_load_async_to_lds`, `ds_read_tr16_b128` |
| conv_direct_grouped_wgrad_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), `global_load_async_to_lds`, `ds_read_tr16_b128` |
| conv_direct_dw_wgrad_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), buffer loads with sentinel offsets |
| conv_direct_fwd_gstream_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` halo ring, `s_setprio`, register-staged buffer loads / stores (gfx12 RDNA) |
| conv_direct_fwd_tapouter_wmma | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` / `tensor_store_from_lds`, `s_setprio`, register-staged buffer loads / stores (gfx12 RDNA) |
| conv_winograd (fwd / fwd_rt / gemm_wmma / gen / fused_1d_wmma) | yes (buffer) | - | - | - | - | yes | - | TDM `tensor_load_to_lds` / `tensor_store_from_lds` (K3), `chiplet_transform_chunked_runtime` (`helpers.grid`), `global_load_async_to_lds`, `ds_read_tr16_b128` (fused 1-D) |
| conv_direct_wgrad (tiled / dw / gather) | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), kernel attr `lds_alias_scopes` |
| conv_direct_wgrad (gfx1250 image / small-C; depthwise) | - | - | - | - | - | yes | - | `emit_direct_params` (AOT kernargs), TDM `tensor_load_to_lds` (image `tdm_stages`), `buffer_atomic_fadd_f32` two-stage scratch |
| img2col | - | reuses A descriptor | - | yes | - | yes | - | - |
| pooling | - | full (input + pad) | - | yes | - | yes | - | - |
| attention_unified | - | Q + output + paged-KV | - | - | - | yes | - | `OnlineSoftmaxState`, `PagedKvDescriptor` |
| attention_tiled_2d | - | Q + output + paged-KV | - | - | - | yes | - | `TransposeLdsReader`, `OnlineSoftmaxState`, MFMA helpers |
| attention_tiled_3d | - | Q + workspace + paged-KV| - | - | - | yes | - | `TransposeLdsReader`, `OnlineSoftmaxState`, MFMA helpers |
| kda_chunkwise | - | - | - | - | yes (grouped cumsum) | yes | - | `MfmaAtom` (bf16 16x16x16 / 32x32x8), `SignatureBuilder` |
| lightning_indexer | - | - | - | - | yes (dot + head sum) | yes | - | scalar FMA reduction (bf16), `SignatureBuilder` |
| dsa_topk | - | - | - | - | yes (histogram + prefix scan) | yes | - | `lds_zero_i32` / `block_exclusive_scan_i32`, `SignatureBuilder` |

## Building Any Instance

```python
from rocke.helpers import compile_kernel
from rocke.instances import (
 UniversalGemmSpec, TileSpec, TraitSpec, build_universal_gemm)

spec = UniversalGemmSpec(
 name="hero",
 tile=TileSpec(tile_m=128, tile_n=128, tile_k=32,
 warp_m=2, warp_n=2,
 warp_tile_m=32, warp_tile_n=32, warp_tile_k=16),
 trait=TraitSpec(pipeline="compv4", scheduler="intrawave",
 epilogue="cshuffle"))
kernel = build_universal_gemm(spec)
art = compile_kernel(kernel)
```

`art.hsaco` is ready for `KernelLauncher`; `art.llvm_text` is ready for `analyze_llvm_ir`; `art.timings` is the per-stage codegen budget.

For end-to-end execution, see `runtime/compile_launch_and_manifest.md` and `runtime/manifest_schema.md`.

## Native gfx950 block-scaled GEMM

[`gfx950/block_scaled_gemm.py`](../../python/rocke/instances/gfx950/block_scaled_gemm.py)
provides `BlockScaledGemmSpec`, `build_block_scaled_gemm`, signature and grid helpers.
It consumes all 25 F8/F6/F4 format pairs with K32 E8M0 scales and a wave64
32x32x64 native scaled MFMA. See [the family contract](gfx950_block_scaled_gemm.md)
and [F8, F6, F4 and mixed examples](../../python/rocke/examples/gfx950/gemm/README.md).
