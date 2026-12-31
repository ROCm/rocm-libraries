# rocke instance support matrix

What each instance supports across the currently-targeted architectures.
A cell is ✅ if `compile_kernel(build_*(spec, arch), arch)` produces a HSACO
for that target, ❌ if the instance's validator rejects the arch (no suitable
matrix atom / unsupported path).

| Arch | µarch | Matrix engine | Wave | f16 fp32-acc atoms |
|---|---|---|---|---|
| gfx942 | CDNA3 | MFMA | 64 | 16x16x16, 32x32x8 |
| gfx950 | CDNA4 | MFMA | 64 | 16x16x16, 16x16x32, 32x32x8, 32x32x16, scaled 32x32x64 |
| gfx1151 | RDNA3.5 | WMMA | 32 | 16x16x16 (`wmma_f32_16x16x16_{f16,bf16}`) |

Matrix-core instances below were exercised with a portable f16 **16x16x16**
atom (CDNA: `pipeline=mem`/`compv*`; gfx1151: `pipeline=mem`, `epilogue=default`,
`wave_size=32`). Generated 2026-05-29; cross-compiled on a gfx1151 box.

---

## Elementwise / norm / reduce / data-movement (no matrix core)

| Instance | gfx942 | gfx950 | gfx1151 |
|---|:--:|:--:|:--:|
| `elementwise` | ✅ | ✅ | ✅ |
| `reduce2d` | ✅ | ✅ | ✅ |
| `rmsnorm2d` | ✅ | ✅ | ✅ |
| `layernorm2d` | ✅ | ✅ | ✅ |
| `batchnorm2d` | ✅ | ✅ | ✅ |
| `add_rmsnorm2d_bf16` | ✅ | ✅ | ✅ |
| `add_rmsnorm2d_rdquant` | ✅ | ✅ | ✅ |
| `smoothquant` | ✅ | ✅ | ✅ |
| `moe_smoothquant` | ✅ | ✅ | ✅ |
| `transpose2d` | ✅ | ✅ | ✅ |
| `batched_transpose2d` | ✅ | ✅ | ✅ |
| `transpose_bc` | ✅ | ✅ | ✅ |
| `permute_nd` | ✅ | ✅ | ✅ |
| `pooling2d` | ✅ | ✅ | ✅ |
| `img2col` | ✅ | ✅ | ✅ |
| `topk_softmax` | ✅ | ✅ | ✅ |
| `moe_sorting` (histogram/scan/scatter/persistent) | ✅ | ✅ | ✅ |

These emit generic AMDGPU IR; arch only sets the comgr target triple.

`elementwise` and `reduce2d` also accept `dtype="f64"` (native f64
compute, `vec=2`). f64 elementwise is limited to the native f64 ops `copy`,
`neg`, `abs`, `relu`, `add`, `sub`, `mul`, `max` and `min`.

---

## gfx950 native scaled GEMM

`gfx950/block_scaled_gemm` supports all 25 ordered homogeneous/mixed FP8 E4M3,
BF8 E5M2, FP6 E2M3, BF6 E3M2 and FP4 E2M1 pairs with native 32x32x64 scaled
MFMA. E8M0 scales cover K32 groups; accumulation is FP32 and output BF16/FP16.
M/N must be multiples of 32 and K a multiple of 64, within signed i32 indexing.
LLVM 20/22/23 lowering is supported on gfx950. Use the spec-driven builder
directly. The [four focused examples](../examples/gfx950/gemm/README.md)
cover F8, F6, F4 and mixed inputs with independent non-unity scales. These are
untuned correctness examples and make no performance claim. Python/C++
IR and LLVM identity, compiler ISA checks and bounded hardware numeric suites
cover this consumer; arbitrary-input rounding and special scales remain outside
the finite verification fixtures.

## gfx1250 native scaled GEMM

`block_scaled_gemm` supports homogeneous and mixed FP8 E4M3, BF8 E5M2,
FP6 E2M3/E3M2, and FP4 E2M1 through SCALE and SCALE16 with the `llvm23`
emission flavor. FP8/BF8/FP6/BF6 operands require E8M0 scales; FP4 accepts
E8M0, E4M3, or E5M3. FP4 × FP4 requires matching scale formats. Host tests
cover admission and rejection; numeric fixtures cover bounded finite inputs,
varying non-unit scales, and fixed-byte selector discrimination through COMGR/HIP.
See the [scale-format contract](../examples/gfx1250/gemm/SCALE_FORMATS.md)
and [packed FP6 input contract](../examples/gfx1250/gemm/FP6.md).

## GEMM family

| Instance | gfx942 | gfx950 | gfx1151 | Notes |
|---|:--:|:--:|:--:|---|
| `universal_gemm` | ✅ | ✅ | ✅ | gfx1151: `mem`+`default` only |
| `batched_gemm` | ✅ | ✅ | ✅ | |
| `grouped_gemm` | ✅ | ✅ | ✅ | |
| `flatmm` | ✅ | ✅ | ✅ | |
| `gemm_multi_d` | ✅ | ✅ | ❌ | needs `cshuffle` epilogue (not on WMMA) |
| `gemm_multi_abd` | ✅ | ✅ | ❌ | needs `cshuffle` epilogue (not on WMMA) |
| `mfma_gemm` | ❌ | ✅ | ❌ | needs f16 16x16x32 kpack atom (CDNA4) |
| `streamk_gemm` | ✅ | ✅ | ❌ | MFMA stream-K reduction path |
| `block_scale_gemm` | ✅ | ✅ | ❌ | MFMA quantized GEMM |
| `mx_gemm` | ✅ | ✅ | ❌ | MFMA microscaling GEMM |

`universal_gemm`, `batched_gemm` and `grouped_gemm` also accept fp64 on gfx90a,
gfx942 and gfx950 (A/B/C fp64, fp64 accumulation, warp tile 16x16x4): pipelines
`mem`, `compv3` and `compv4`, `default` and `cshuffle` epilogues, and
`pad_m`/`pad_n`/`pad_k`. `split_k > 1` and fused epilogues are rejected for fp64,
and so is `direct_to_lds` on gfx90a, which has no DRAM->LDS DMA. `direct_to_lds`
with `pad_k` is rejected for every dtype: the direct-to-LDS loader has no K mask. With `direct_to_lds`, global byte offsets are 32-bit, so A and B must each
be smaller than 2 GiB.

---

## Convolution

| Instance | gfx942 | gfx950 | gfx1151 | Notes |
|---|:--:|:--:|:--:|---|
| `conv_implicit_gemm` | ✅ | ✅ | ✅ | gfx1151: WMMA 16x16x16, `mem`+`default`, `wave_size=32`, `groups=1` |
| `conv_implicit_gemm` / `_dgrad` / `_wgrad` TF32 (`mma_dtype="tf32"`, fp32 storage) | ✅ | ✅ | ❌ | gfx942 native XF32 16x16x8 / 32x32x4; gfx950 BF16x3 emulation 16x16x32 / 32x32x16; MFMA only, M-outer LDS (no `lds_k_outer` / wgrad `async_dma`); dgrad 2-D only, as for every dtype |
| `direct_conv_16c` | ❌ | ✅ | ❌ | `fold_k32` needs 16x16x32 atom (CDNA4) |
| `direct_conv_4c` | ✅ | ✅ | ❌ | 4x4x4 MFMA atom not in WMMA catalog; fp16 and bf16 (`_1k` atom); no fp32 / TF32 (no 4x4 atom: those problems use the generic kernel) |
| `direct_conv_4c` dgrad (`direct_grouped_dgrad_4c`) | ✅ | ✅ | ❌ | `cpg=kpg=4`, 1x1/3x3 "same" padding, stride 1, fused weights (no pre-pass); LDS-staged weights and `stage_rows` need `ds_read_b64_tr_b16` (gfx950). In the AOT direct cache and registered in the dispatcher through the gfx950 and gfx942 backward-data instance lists (`grouped_convolution_instances/<arch>_dgrad.json`) |
| `direct_conv` (generic) dgrad, fused weights (`direct_grouped_dgrad_fused`) | ✅ | ✅ | ❌ | stride 1, "same" padding, 1x1..7x7, `cpg`/`kpg` multiples of 4 up to 32 (`cpg != kpg` too), single kernel (no pre-pass); LDS-staged weights need `ds_read_b64_tr_b16` (gfx950), `fold_k32` the 16x16x32 atom; row-stream knobs (`prefetch_rows`, `lds_only_sync`, `waves_m`, `lds_pad`, `stage_out`, `row_exit`), `xcd_tiles` gfx950 only. In the AOT direct cache and registered in the dispatcher through the gfx950 and gfx942 backward-data instance lists (`grouped_convolution_instances/<arch>_dgrad.json`) |
| `direct_depthwise_dgrad_win` | ✅ | ✅ | ❌ | gfx950 Toeplitz-form knobs (`dense`, `lds_swz`, `xcd_tiles`, `dma`, `wdma`, 2/4-channel block-diagonal forward groups, up to 16 waves; all default off); `cpg=kpg=1`, stride 1, any padding; VALU form (scalar FMA, channel vectors); `dot2` tap pairing (`arith.fdot2`) and the Toeplitz MFMA form (`mfma_f32_16x16x32`, `groups % 8 == 0`) gfx950 only; the same Toeplitz form on the wave32 WMMA (`wmma_f32_16x16x32`, `mfma` at `wave_size=32`) gfx1250 only, dgrad and the depthwise stride-1 `fwd` (the kernel of `conv_direct_dw_fwd_wmma`); with `fwd=True` (rotated filter, square filter only) the MFMA form runs the depthwise or grouped (`cpg=kpg` a multiple of 8 up to `DW_WIN_MAX_GROUP_CH`) forward at stride 1 or 2 (`out_stride=2` keeps every 2nd row/col) (AOT variant `direct_depthwise_win`, in the gfx950 fwd dispatcher list). The dgrad forms are in the AOT direct cache and registered in the dispatcher through the gfx950, gfx942 and gfx1250 backward-data instance lists (`grouped_convolution_instances/<arch>_dgrad.json`) |
| `direct_depthwise_dgrad` (`DirectDepthwiseDgradStreamSpec`) | ✅ | ✅ | ❌ | `cpg=kpg=1`, any stride and padding; row-streaming scalar FMA at the target's wave size (wave64, or wave32 on gfx1250); `cpl` 2/4/8 channels per lane with packed `<2 x f32>` FMAs (`groups % cpl == 0`, `cpl*KH*KW <= 200`, `cpl*block_w*KH <= 192`). In the AOT direct cache and registered in the dispatcher through the gfx950, gfx942 and gfx1250 backward-data instance lists (`grouped_convolution_instances/<arch>_dgrad.json`) |
| `direct_depthwise_tiled_dgrad` (`DirectDepthwiseTiledSpec(dgrad=True)`) | ✅ | ✅ | ❌ | `cpg=kpg=1`, stride 1, the forward tiled kernel with the filter rotated by 180 degrees; filters up to 64 on a side incl. non-square (51x5 / 5x51), per-axis padding (`pad_w`) with `PAD <= KH-1`, `PAD_W <= KW-1`. Served by the direct-conv AOT cache, not the dispatcher |
| `conv_implicit_gemm` / `_wgrad` `prefetch_global_regs` (register-prefetch K loop) | ✅ | ✅ | ❌ | MFMA only; the synchronous `mem`/`compv3`/`compv4`/`basic` loop (not `async_dma`, `unroll_k`, wavelet, wgrad `prefetch_addr` / stream-K); at most 32 global loads per thread per operand. AOT grid: gfx950 only, on the `CACHE_FWD_PREFETCH_GLOBAL_REGS_GEOMETRIES` / `CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES` covers; served from the AOT cache |
| `conv_implicit_gemm` / `_dgrad` `patch` (+ `dtl`, `lds_k_pad=16`) | ✅ | ✅ | ❌ | Patch embeddings only: forward 2-D, ungrouped, no padding or dilation, `X == 1`, `sH >= Y`; dgrad stride >= filter, no padding or dilation, ungrouped, tilde path. No `wavelet`; forward without split-K, dgrad split-K with the cshuffle epilogue only. `dtl` (two-stage DRAM-to-LDS DMA loop): gfx950, wave64, fp16 / bf16, no split-K. Dgrad `prefetch_global_regs` needs `uniform_k_decode` (not `tap_outer_k` / `dy_halo`). AOT grid: gfx950 only; served from the AOT cache |
| `conv_implicit_gemm_dgrad` stride-1 knobs | ✅ | ✅ | ❌ | folded sub-GEMM record (stride capability), `tap_outer_k` (wave64 MFMA, `kpg % tile_k == 0`), `dy_halo` / `dy_halo_setprio` / `dy_halo_kouter_pad` / `halo_max_wo` (on the tap-outer path, `Ho == Hi`, `Wo == Wi`; the pad needs `lds_k_outer`, gfx950); `xcd_tile_order` remaps only on gfx950. AOT grid: stride-1 tap-outer binaries next to the tilde ones, halo sub-grid on gfx950; registered in the dispatcher through the gfx950 and gfx942 backward-data instance lists |
| direct conv fp32 / TF32 (`dtype="fp32"` / `"tf32"`, fp32 storage) | ✅ | ✅ | ❌ | 16c, 8c, 32c, generic, MFMA dgrad, direct wgrad, nongrouped: TF32 atoms (gfx942 native XF32, gfx950 BF16x3), `fp32` uses the exact fp32 atoms; scalar-FMA depthwise / scalar dgrad run fp32 math for both, one channel per lane (the channel-packed `cpl > 1` depthwise kernels are fp16 / bf16 only) |
| `conv_implicit_gemm_wgrad` | ✅ | ✅ | ✅ | gfx942: registered in the dispatcher through `grouped_convolution_instances/gfx942_wgrad.json` (the packaged gfx942 wgrad engine's implicit-GEMM instances). gfx1151/gfx1201/gfx1250: WMMA, `mem` with the `default` or `cshuffle` epilogue (gfx1250 adds the `async_dma` K loop over `global_load_async_to_lds`); split-K (WMMA packed atomic, cshuffle, or two-stage f32 workspace) on gfx1250 and gfx12 RDNA (gfx1200/gfx1201), automatic for bf16/fp16/fp32, `split_k=1` on gfx1151; register-transpose operand loads (`reg_transpose`) on the WMMA targets |
| `conv_implicit_gemm_wgrad` stream-K | ✅ | ✅ | ❌ | CK iteration-balanced partition; `linear`/`tree` deterministic fixups need the cross-workgroup flag ops |
| `conv_implicit_gemm` split-K forward (`split_k > 1`) | ❌ | ✅ | ❌ | gfx1250 (WMMA, `mem` or `wavelet` pipeline) and gfx950 (MFMA, `mem` / `compv3` / `compv4` pipeline); fp16 / bf16 output on both (Stage 2 has no fp32 form, so not fp32 or TF32): 2-D, not pointwise, identity `acc_epilogue`; no `async_dma`, `unroll_k`, `chiplet_swizzle` or `group_merge`. Each slice stores an fp32 partial tile into its slab of a `[ks_count][M][K]` workspace and `conv_fwd_split_k_reduce` folds the slabs into D; the degree is the `ks_count` kernarg, and `split_k = -1` resolves it (`resolve_conv_split_k`; 1 where splitting does not pay). Built into the AOT kernel cache; the dispatcher does not select it |
| `conv_implicit_gemm` cluster split-K (`split_k_cluster`) | ❌ | ❌ | ❌ | gfx1250 only (llvm23, workgroup-cluster launch): fp16 / bf16 output (the fold casts like Stage 2), `mem` pipeline, `split_k_cluster` in 2..15, `tile_n % 4 == 0`, K and kpg multiples of 4 (checked at build and on every launched problem). The slices of one output tile form a (1, 1, S) workgroup cluster and fold through a cluster barrier, so there is no Stage 2 launch; one binary per S. Built into the AOT kernel cache; the dispatcher does not select it |
| `conv_implicit_gemm` RDNA4 forward knobs | ❌ | ❌ | ❌ | gfx1201 / gfx1200 / gfx12-generic (WMMA 16x16x16, wave32): a tile_k 128 grid axis; `uniform_k_decode` (uniform per-tile reduction decode, 2-D); `regt_prefetch = 1` (register-prefetch K loop, gfx12 RDNA only); `lds_swizzle` (XOR-swizzled unpadded A/B LDS tiles); `group_fast_raster` (group on `blockIdx.y`, M tile on `blockIdx.z`; grouped problems). Built into the AOT kernel cache; the dispatcher does not select them |
| `conv_fwd_split_k_reduce` | ❌ | ✅ | ❌ | Stage 2 of the gfx1250 / gfx950 split-K forward: sums the fp32 slabs in a fixed order and casts to fp16/bf16 (deterministic); `degree > 0` unrolls the fold for that many slabs. Plain global loads/stores, no arch-specific ops |
| `conv_direct_nongrouped` | ✅ | ✅ | ❌ | `groups=1`; gfx942 uses 32x32x8 / 16x16x16 atoms, gfx950 also 32x32x16 / 16x16x32; MFMA-only; the only direct kernel with dilation on gfx942 / gfx950 (on gfx1250 `conv_direct_fwd_wmma`, `conv_direct_fwd_tapouter_wmma` and `conv_direct_dgrad_wmma` compute one). Built from `library/kernels`; not yet wired into dispatch |
| `direct_wgrad_tiled` | ❌ | ✅ | ❌ | dense and grouped wgrad, stride 1 (3x3, 5x5, 1xN / Nx1); needs `ds_read_b64_tr_b16` and `mfma_f32_16x16x32`; fp32 atomic dW or a 16-bit dW (`dw16` one-split store, `pk16` packed atomics, `slab` + `WgradSlabFoldSpec` fold), `l64` for batches past the 2^31-byte buffer range. Built from `library/kernels`; registered for gfx950 wgrad dispatch (`gfx950_wgrad.json`) and shipped by the provider's gfx950 wgrad AOT engine (its catalog has no `pk16`, `slab` or `l64` instance: those are AOT sweep only) |
| `dw_wgrad_lds` / `direct_wgrad_gather` | ❌ | ✅ | ❌ | depthwise (`C % 8 == 0` / `C <= 8`; 3x3 to 7x7 with `lane_ch` and `xcd_pair` on gfx950), dense small-C and grouped (`cpg = kpg` 8 / 16, any stride, `grouped` gather) wgrad, partial slots + `dw_wgrad_fold`; validated on gfx950 only (the LDS kernels DMA 16 bytes per lane). Registered for gfx950 wgrad dispatch (`gfx950_wgrad.json`) and shipped by the provider's gfx950 wgrad AOT engine |
| `dw_wgrad_cols` (`direct_wgrad_dw_cols`) | ✅ | ✅ | ❌ | depthwise small-C (`C <= 8`) wgrad of the stems, partial slots + `dw_wgrad_fold` (an fp32 dW, or a 16-bit dW through the cast). Registered for gfx942 wgrad dispatch (`gfx942_wgrad.json`, the two instances the packaged gfx942 wgrad engine ships) and for gfx950 (`gfx950_wgrad.json`); the provider's gfx950 wgrad AOT engine holds it back until its ranker codes it |
| `dw_wgrad_mfma` / `grouped_wgrad_mfma` | ❌ | ✅ | ❌ | depthwise (`C % 8 == 0`, any filter; stride 1, or stride 2 as phased sub-problems for `dw_wgrad_mfma`; `xcd_pair` / `swz` / `adir` knobs) and 4/8-channel grouped wgrad (stride 1), on `mfma_f32_4x4x4`; partial slots + `dw_wgrad_fold`; need `ds_read_b64_tr_b16`. Registered for gfx950 wgrad dispatch (`gfx950_wgrad.json`) and shipped by the provider's gfx950 wgrad AOT engine |
| `direct_wgrad` image-per-block / `direct_wgrad_small_c` / `direct_wgrad_small_k` | ❌ | ❌ | ❌ | gfx1250 only: wave32 direct wgrad on WMMA 16x16x32: image-per-block dense / grouped, stride 1, filters within its register estimate (up to 4x4; 5x5 and 7x7 are refused), cached for 3x3; small-C ungrouped stems (`kpg` a multiple of 8), cached for the 3- and 4-channel stems and the narrow 64 -> 128 3x3 stride-2 layer; small-K (`direct_wgrad_small_k`, the small-C GEMM on the swapped problem) for ungrouped stride-1 output layers with `cpg` a multiple of 8, cached for the 3- and 4-channel 3x3 outputs. Two-stage reduction into `ws_replicas` fp32 slabs folded by `direct_wgrad_reduce`; TDM staging (`tdm_stages`) needs llvm23 or llvm24. Served by the direct-conv AOT cache, not the dispatcher |
| `direct_wgrad_wmma` / `direct_wgrad_grouped_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 direct wgrad, stride 1: dense (`C`, `K` multiples of 8, rows streamed by TDM or per-lane async copies, cascade atomics into the zeroed fp32 `dW`; cached for 3x3) and grouped with `cpg = kpg` in (4, 8) packed block-diagonally (partial slots + `dw_wgrad_fold`; cached for 3x3). Built from `library/kernels`; served by the direct-conv AOT cache, not the dispatcher |
| `direct_depthwise_wgrad_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 depthwise wgrad (`C % 8 == 0`), stride 1, one-hot Toeplitz operands, any filter and a column padding of its own; two-stage reduction into `ws_replicas` fp32 slabs folded by `direct_wgrad_reduce`. Cached for 7x7 and for 1x31 with "same" column padding. Built from `library/kernels`; served by the direct-conv AOT cache, not the dispatcher |
| `direct_depthwise_wgrad` | ✅ | ✅ | ✅ | depthwise (`cpg=kpg=1`) wgrad on VALU at the target's wave size, any stride; two-stage reduction into `ws_replicas` fp32 slabs folded by `direct_wgrad_reduce`. The direct-conv AOT cache carries it for the wave32 targets only (gfx11, gfx12, gfx1250): 3x3, 5x5 and 7x7, stride 1 and 2. Not the dispatcher |
| `conv_dgrad_patch_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 + TDM dgrad of a patch embedding (stride == square filter, no padding, ungrouped), `kpg` a multiple of 8; one GEMM with a pixel-shuffle TDM store. Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 backward-data instance list (`grouped_convolution_instances/gfx1250_dgrad.json`) |
| `conv_dgrad_smallc_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 + TDM dgrad of an ungrouped stem with `C <= 4` (not a patch embedding), `PAD` in 0..K-1, `kpg` a multiple of 8; GEMM over the flattened filter plus an LDS overlap-add. Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 backward-data instance list (`grouped_convolution_instances/gfx1250_dgrad.json`) |
| `direct_depthwise_tiled` | ✅ | ✅ | ❌ | `cpg=kpg=1`, filters up to 31x31, any padding; scalar FMA at the target's wave size (wave64, or wave32 on gfx1250; spec `wave_size` must match). Built from `library/kernels`; registered in the dispatcher through the gfx950, gfx942 and gfx1250 forward instance lists (`grouped_convolution_instances/`) |
| `conv_direct_dgrad_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 + TDM, dgrad with stride 1 or 2 (phase decomposition) or per-axis dilation, dense and grouped (`cpg`, `kpg` multiples of 8, or 2/4/8/16 packed into block-diagonal super-groups with `pack_groups`, at stride 1 or 2), `PAD` in 0..(K-1)*dil. Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 backward-data instance list (`grouped_convolution_instances/gfx1250_dgrad.json`) |
| `conv_direct_dgrad_pp_mfma` | ❌ | ✅ | ❌ | dense (`groups=1`) or grouped (one group per block, `block_k` 64) stride-1 undilated dgrad of 3x3 / 5x5 "same"-padded filters on wave64 `mfma_f32_16x16x32` with LDS DMA staging and a two-rank `s_setprio` ping-pong; the KRSC filter is read flipped and transposed in-kernel (`ds_read_b64_tr_b16`), `K` a multiple of 8, `C` a multiple of 4, `block_k` 128 / 256 (5x5 at 128 only, LDS). Built from `library/kernels`; served by the direct-conv AOT cache, not the dispatcher |
| `conv_direct_fwd_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 + TDM forward, dense and grouped (`cpg`, `kpg` multiples of 8, or small groups packed block-diagonally), square filters and rectangular filters with their own column padding (unpacked; dilated only as 1 x R at stride 1), stride 1 or 2 (1x1 / 2x2 stride 2 also as a strided GEMM; 1-D 1 x m*S stride S over a polyphase view), per-axis dilation. gfx1200 / gfx1201 / gfx12-generic: the register-staged form (16x16x16 WMMA, operand chunks staged through registers, one or two LDS slots; no split barrier, per-wave epilogue, ping-pong, ring variants, tap reuse, phase split or strided / polyphase views). Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 forward instance list (`grouped_convolution_instances/gfx1250_fwd.json`) |
| `conv_direct_fwd_smallc_wmma` / `conv_direct_fwd_smallk_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 + TDM forward of tiny channel counts, ungrouped and undilated: `C <= 4` stems (square filters, `K` a multiple of 8) and `K <= 8` layers (`C` a multiple of 8; rectangular filters with per-axis padding). gfx1200 / gfx1201 / gfx12-generic: the register-staged form (16x16x16 WMMA; no `tdm_store`), plus small C with `C` a multiple of 8 up to 32 (tap-major) and the `k_fast` raster. Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 forward instance list (`grouped_convolution_instances/gfx1250_fwd.json`) |
| `conv_direct_fwd_smallc_mfma` / `conv_direct_fwd_smallk_mfma` | ❌ | ✅ | ❌ | gfx950 (wave64) MFMA 16x16x32 forward of tiny channel counts, ungrouped and undilated, input windows staged by buffer loads: `C <= 4` stems (square filters, one padding, `K` a multiple of 4) and `K <= 8` layers (`C` a multiple of 8; rectangular filters with per-axis padding). Built from `library/kernels`; served by the direct-conv AOT cache, not the dispatcher |
| `conv_direct_fwd_pp_mfma` | ❌ | ✅ | ❌ | dense (`groups=1`) stride-1 undilated forward of "same"- or valid-padded square odd filters on wave64 `mfma_f32_16x16x32` with LDS DMA staging and a two-rank `s_setprio` ping-pong, `C` a multiple of 8, `K` a multiple of 4, `block_k` 64 / 128 / 256 (5x5 up to 128, 7x7 at 64, LDS). Built from `library/kernels`; served by the direct-conv AOT cache (3x3), not the dispatcher |
| `conv_direct_fwd_flex_mfma` (fwd, and dgrad as `direct_dgrad_flex_mfma`) | ❌ | ✅ | ❌ | dense forward of any filter, stride, dilation and padding on wave64 `mfma_f32_16x16x32` (fp16 / bf16), flattened-pixel implicit GEMM over a persistent grid with LDS-DMA for both operands; `C` a multiple of 64 (8 with `c_tail` / `flat`), `K` a multiple of 8 (any with `k_tail`), `bk` 64 / 128 / 192 / 256, `bx` 128 / 256, `split_c` (fold via `direct_split_reduce`), in-block split `cs` 2 / 4, XCD tile walk, grouped tiles (`grp`). Dgrad: stride 1 as a forward over dY with the flipped filter (own filter via `wt`, else the tiled runtime-channel weight transpose), strided in one launch (`ds`: phase-major pixels; `h1` one-row, `zf` / `zl` zero-filled tapless phases). Built from `library/kernels`; served by the direct-conv AOT cache (gfx950), not the dispatcher or the packaged launch |
| `conv_direct_fwd_rr_mfma` | ❌ | ✅ | ❌ | dense 3x3 / 3x1 forward (stride 1, undilated, row padding 0..2) on wave64 `mfma_f32_16x16x32`; input rows kept in registers across filter rows, weights read from a pre-formatted workspace straight into VGPRs (helper `build_fwd_rr_wfmt`), persistent grid, register epilogue; `C` a multiple of 64 (8 with `c_tail` / `one_c`), `K` a multiple of the block K (64 / 96 / 128 / 256), grouped and width-1 unfolded rows. Built from `library/kernels`; served by the direct-conv AOT cache, not the dispatcher |
| `conv_direct_fwd_tap1d_mfma` | ❌ | ✅ | ❌ | dense (`groups=1`) `1 x S` forward, stride 1, any width dilation, width padding in `[0, dilation * (S - 1)]` and no height padding, on wave64 `mfma_f32_16x16x32` with LDS DMA staging; input fragments read once and reused across taps, `bk` 32 / 64 / 128, `ck` 32 / 64, `K % bk == 0`. Built from `library/kernels`; served by the direct-conv AOT cache, not the dispatcher |
| `conv_direct_nchw_fwd` / `_dgrad` / `_wgrad` (native NCHW) | ❌ | ✅ | ❌ | gfx950 wave64 MFMA direct convolution that reads and writes NCHW (no transpose); fp16 / bf16, stride 1 or 2, `groups == 1` or grouped (`grouped`, `cpg`, `kpg` >= 2); dilated filters at stride 1 (wide halos, `row_bands`); column padding of its own (`pad_w`); width and channel tails (`w_tail`, `c_tail`, `c_mask`). Served by the direct-conv AOT cache (variants `direct_nchw_*`), not the dispatcher |
| `conv_direct_nchw_dw_fwd` / `_dw_dgrad` / `_dw_wgrad` (native NCHW depthwise) | ❌ | ✅ | ❌ | gfx950 VALU depthwise (`cpg=kpg=1`) convolution on NCHW, fp16 / bf16, stride 1 or 2, any padding (per axis too); the wgrad writes partial slots folded by `dw_wgrad_fold`. Served by the direct-conv AOT cache, not the dispatcher |
| `conv_direct_nchw_patch_fwd` / `_dgrad` / `_wgrad` (native NCHW) | ❌ | ✅ | ❌ | gfx950 `mfma_f32_32x32x8` implicit GEMM over non-overlapping strided patches, `KH = mH * S`, `KW = mW * S`, `m` 1 or 2 (the 4x4 s4 / 16x16 s16 stems, the 1 x 16 s8 audio rows), fp16 / bf16; the wgrad writes partial slots folded by `dw_wgrad_fold`. Served by the direct-conv AOT cache, not the dispatcher |
| `conv_direct_dw_fwd_wmma` | ❌ | ❌ | ❌ | gfx1250 only: Toeplitz wave32 WMMA 16x16x32 depthwise forward (one-hot weights x 8 channels; the wave32 `fwd` form of `direct_depthwise_dgrad_win`'s Toeplitz builder under its own limits), stride 1, undilated, one padding for both axes, `groups` a multiple of 8. Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 forward instance list (`grouped_convolution_instances/gfx1250_fwd.json`) |
| `conv_direct_fwd_gstream_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 + TDM grouped forward for 8 / 16 / 32 / 56 / 64 channels per group (`cpg == kpg`), square filters, stride 1 or 2, undilated, one padding for both axes. gfx1200 / gfx1201 / gfx12-generic: the register-staged form (each 32-wide k-step as two 16x16x16 WMMAs, one or two LDS slots, no `phase_split`). Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 forward instance list (`grouped_convolution_instances/gfx1250_fwd.json`) |
| `conv_direct_fwd_tapouter_wmma` | ❌ | ❌ | ❌ | gfx1250 only: wave32 WMMA 16x16x32 + TDM forward of large per-axis dilations (taps as shifted 1x1 GEMMs, taps in the padding skipped), dense and grouped (`cpg`, `kpg` multiples of 8), stride 1, one padding for both axes. gfx1200 / gfx1201 / gfx12-generic: the register-staged form (16x16x16 WMMA, one or two LDS slots, no `tdm_split`). Built from `library/kernels`; served by the direct-conv AOT cache, and registered in the dispatcher through its gfx1250 forward instance list (`grouped_convolution_instances/gfx1250_fwd.json`) |
| Winograd forward (`conv_winograd_fwd`, `conv_winograd_gemm_wmma`, `conv_winograd_gen`, `conv_winograd_fused_1d_wmma`) | ❌ | ❌ | ❌ | gfx1250 only: fp16 / bf16 I/O, stride 1, 2-D, `C/g` and `K/g` >= 32, dilation up to 35; 3x3 as F(m x n, 3x3) with tiles 2..6 (not 6x6), 1-D / 7x1 / 5x5 and segmented long filters through the generalized pipeline, fused 1-D kernel for `1 x r` with `C` in {32, 64, 128} (fp16). Kernels built per problem; opt-in route `algorithm="winograd_aot"` (candidate `conv_winograd_fwd_aot`) uses the shape-generic transforms and is registered for gfx1250 only (see the next row for the AOT pipeline); explicit K2 specs with long register-path runs (`tiles_per_thread`) of tiles >= 4 spill to scratch (see `library/kernels/conv/docs/convolution.md`); plan from `conv_winograd_select`; opt-in dispatcher route `algorithm="winograd"` (candidate `conv_winograd_fwd`), never picked by `auto` |
| Winograd forward AOT 3x3 cache pipeline (`conv_winograd_fwd_rt` transforms + K3 GEMM, built and run by `benchmark_winograd_aot.py`) | ✅ | ✅ | ✅ | Also builds the dense stride-1 dgrad as a forward over dY (`RtFilterSpec(dgrad=True)`). Transforms are arch-generic (not WMMA code): `--compile-all --arch <arch>` builds them on gfx942, gfx950, and gfx1151 (builds only; not run on gfx942 or gfx1151). gfx1250 and gfx950 are the run targets. On gfx950, K3 is the implicit-GEMM conv only (the WMMA K3, `conv_winograd_gemm_wmma`, is gfx1250 only); its K3 grid adds the 32x32 warp tile and the compv3 / compv4 pipelines to the gfx1250 list. The opt-in dispatcher route `algorithm="winograd_aot"` (candidate `conv_winograd_fwd_aot`) is registered for gfx1250 alone |

---

## Attention / FMHA

| Instance | gfx942 | gfx950 | gfx1151 | Notes |
|---|:--:|:--:|:--:|---|
| `fmha_fwd_mfma` | ✅ | ✅ | ✅ | auto-dispatches to WMMA on gfx1151; opt-in `free_stride` (any Q/K/V/O layout via per-tensor batch strides) has no C++ builder twin; numeric-verified on gfx942 and gfx950 for the contiguous BSHD/BHSD, padded-head-dim and packed-QKV placements, with gfx942 run in CI |
| `fmha_bwd` | ✅ | ✅ | ✅ | |
| `fmha_appendkv` | ✅ | ✅ | ✅ | |
| `fmha_paged_prefill` | ✅ | ✅ | ✅ | |
| `fmha_varlen` | ✅ | ✅ | ❌ | explicit MFMA-atom lookup |
| `fmha_splitkv_decode` | ✅ | ✅ | ❌ | explicit MFMA-atom lookup |
| `sage_attention` | ✅ | ✅ | ❌ | MFMA FMHA atom required |
| `vsa_sparse_attention` | ✅ | ✅ | ❌ | MFMA FMHA atom required |
| `jenga_sparse_attention` | ✅ | ✅ | ❌ | MFMA FMHA atom required |
| `fmha_head_grouping` | ❌ | ❌ | ❌ | config-dependent atom lookup (not built by default config) |
| `fmha_fwd_fp8` | ❌ | ❌ | ❌ | fp8 attention path (config-dependent) |
| `unified_attention_2d` | ✅ | ✅ | ✅ | scalar (no matrix core) |
| `unified_attention_3d` | ✅ | ✅ | ✅ | scalar |
| `unified_attention_reduce` | ✅ | ✅ | ✅ | scalar |
| `attention_dense` | ✅ | ✅ | ❌ | dense (non-paged) flash prefill, separate per-arch bodies; bf16/fp16 D64/D128. Both arches also take an fp8 e4m3 K/V cache with per-tensor scales, each in its target's own dialect: OCP e4m3fn on gfx950, FNUZ e4m3fnuz on gfx942. Both run fp8 on the non-persistent grid at either head size, KV-segment split included, and both are packed-only there (contiguous, aligned KV). Both arches refuse the same fp8 set, and `persistent`, `paged`, `ragged` and `varlen` are refused identically, in each spec's `__post_init__`. Sinks and the fp32 additive bias are refused too, but not from the same place on both: gfx942 returns both as `(False, reason)` from `supports()` (`_fp8_kv_refusal`), while gfx950 returns sinks from `supports()` and raises on the bias in `__post_init__`. Both also refuse a tile whose `block_n * head_size` does not divide evenly across the CTA's threads in chunks of 8, since the shared sync-dequant loader emits no tail guard (the CTA thread count is `block_m / 32 * 64` on gfx942 and `num_waves * 64` on gfx950). The only feature delta is the transposed-V path (`use_cfvst`), which exists on gfx942 only and is refused there under fp8. Lives in `library/kernels/{gfx942,gfx950}/attention_dense.py` |
| tiled 3D `kv_layout="strided"` | ✅ | ✅ | ❌ | non-paged Sq=1, fp16/bf16 D64/128/256, aligned unit-D KV views; existing tiled segment/reduce pipeline |
| tiled 2D/3D `use_attn_bias=True` | ❌ | ✅ | ❌ | f32 additive bias only, added as `bias * log2e` to the log2-domain score; every gfx950 tiled geometry except the non-transposed wide32 2D path (see `dispatch.attention.gfx950_unified._variant_features`) |
| `mla_prefill_fwd` | ✅ | ❌ | ❌ | bf16 only; paged compressed KV, `W_UK` absorbed into the query and `W_UV` applied in the epilogue (the latent KV is never expanded). Takes an already projected, RoPE-rotated query. Lives in `library/kernels/mla/`, dispatched by the separate `dispatch.mla` registry (not `dispatch.attention`). gfx950 is a later phase. |

---

## Linear attention (chunkwise gated delta rule)

Not part of the 2026-05-29 sweep above; added with the KDA family and verified
as described in the notes.

| Instance | gfx942 | gfx950 | gfx1151 | Notes |
|---|:--:|:--:|:--:|---|
| `kda_chunk_fused` | ✅ | ✅ | ❌ | bf16 only; fused prefill; gfx942 partitions V, gfx950 owns a full head |
| `kda_chunk_prep` | ✅ | ✅ | ❌ | bf16 only; split path phase 1, one workgroup per chunk |
| `kda_chunk_scan` | ✅ | ✅ | ❌ | bf16 only; split path phase 2, consumes what prep wrote |

## Sparse attention (DSA lightning indexer + top-k)

Added with the DSA lightning-indexer family. Both kernels are arch-neutral
(`kernels/common/lightning_indexer.py`, `kernels/common/dsa_topk.py`): the ✅
cells are compile- and golden-verified (spec, wiring, IR sha, Python/C++
byte-identity); on-GPU numeric parity runs on the matching device and is not
implied by the ✅ here.

| Instance | gfx942 | gfx950 | gfx1151 | Notes |
|---|:--:|:--:|:--:|---|
| `lightning_indexer` | ✅ | ✅ | ❌ | bf16; score-only DSA scorer (no softmax/value); runtime seqlen_q/seqlen_k; scalar body (sub-tile seqlen_q / single-query decode fallback, correctness oracle) + MFMA body (tail-masked for any seqlen_q/seqlen_k; index_head_dim 16-aligned); fp8 is a later phase; gfx1151 (RDNA wave32) unsupported |
| `dsa_topk` | ✅ | ✅ | ❌ | f32 scores; DSA stage-two selection over the indexer's score matrix; counting-only radix select + order-preserving compaction (sorted-ascending output, lowest-position tie-break); runtime seqlen_q/seqlen_k/k, so one binary per tile serves every shape, bounded by `seqlen_q*seqlen_k < 2^31` because element offsets are i32 (NOT_YET_IMPLEMENTED, not a hardware limit); tiles are exactly `TOPK_BLOCK_SIZES = (64, 256, 1024)` x `TOPK_BITS_PER_PASS = (4, 8)` minus `(64, 8)`, which needs 256 bins through a 64-wide single-block scan and has no primitive, so five tiles; 128 and 512 are refused `NOT_YET_IMPLEMENTED`; `seqlen_k <= k` is admitted by the kernel validator and refused by the dispatch relation as the dense-fallback shape; `seqlen_q*k < 2^31` bounds the output offset, and `seqlen_k` and `k` each need `block_size` of headroom below i32 for the loop counters; standalone form (fusing onto the indexer is a later phase); gfx1151 (RDNA wave32) unsupported |

## Linear attention / recurrent-state decode

| Instance | gfx942 | gfx950 | gfx1151 | Notes |
|---|:--:|:--:|:--:|---|
| `gdn_decode` | ❌ | ✅ | ❌ | gated delta rule, single-token decode over a paged recurrent state; no softmax |
| `gdn_prefill` | ❌ | ✅ | ❌ | gated delta rule, chunkwise prefill, **bf16 only**; the KDA chunkwise pair in `gate_kind="gdn"` mode, two launches (`chunk_prep` then `chunk_scan`), no fused default |
---

## Arch-specific native instances

| Instance | gfx942 | gfx950 | gfx1151 | Notes |
|---|:--:|:--:|:--:|---|
| `gfx1151/wmma_gemm` | ❌ | ❌ | ✅ | native WMMA GEMM (GPU-verified) |
| `gfx1151/wmma_fmha_fwd_v2` | ❌ | ❌ | ✅ | native WMMA FMHA prefill, gfx11/gfx12 (GPU-verified on gfx1100/gfx1101/gfx1150/gfx1201; not run on gfx1151) |
| `gfx1151/wmma_fmha_decode` | ❌ | ❌ | ✅ | native split-KV WMMA FMHA decode, gfx11/gfx12 (GPU-verified on gfx1100/gfx1101/gfx1150/gfx1201; not run on gfx1151) |

---

## Notes

- **gfx1151 (WMMA) only ships the `mem` pipeline + `default` epilogue** for the
  GEMM family. The `compv3`/`compv4` pipelines and the `cshuffle` epilogue are
  MFMA-only paths, so any instance that mandates them (e.g. `gemm_multi_d`,
  `gemm_multi_abd`) is rejected on gfx1151.
- **Convolution on gfx1151:** `conv_implicit_gemm` runs on WMMA
  (16x16x16, `mem` pipeline, `default` epilogue, `wave_size=32`, `groups=1`).
  TF32 compute (`ConvDataSpec.mma_dtype="tf32"`) is MFMA-only: no WMMA
  catalog carries a TF32 atom, so `is_valid_spec` rejects it on gfx1151.
- **Merged groups (`group_merge`)** is available in the forward
  (`conv_implicit_gemm`) and wgrad (`conv_implicit_gemm_wgrad`) directions for
  **depthwise** problems only (`cpg == kpg == 1`), and is inert at its default
  of `1`. Forward builds it on MFMA (wave64) and WMMA (wave32) targets alike
  (GPU-numeric-verified on gfx1250; the gfx11 WMMA targets are covered by the
  parity gate only); wgrad is `wave_size == 64` (MFMA) only. The degree must be a power of two
  in {2, 4, 8, 16, 32, 64} and divide `groups`. Beyond that the two directions
  restrict differently. Forward additionally rejects `async_dma`, an explicit
  `vector_size_b` other than 1, a `vector_size_a`/`vector_size_c` that does not
  divide the degree, the pointwise fast path (`Y == X == 1`), **3-D
  convolution**, a degree larger than `tile_n` (the merged GEMM-N is `Gm`), and
  an `a_mhw_index_fn` override; since merging widens the default store vector,
  it also requires `epilogue="cshuffle"` unless `vector_size_c=1` is pinned.
  wgrad additionally rejects `split_k > 1` without `two_stage=True`, and a
  merged GEMM that does not fit one tile (`Gm > tile_m`, or `Z*Y*X*Gm > tile_n`).
  Forward merged kernels are built into the AOT kernel cache at every
  admissible degree and selected there by timing; the grouped-conv dispatcher
  selects one only as an instance of its forward lists (each fixes its own
  degrees), never by choosing a degree for the problem. **Engine coverage differs between the two directions.** Forward is
  implemented in **both** engines — `group_merge` is a field on the C-ABI spec
  struct (`rocke_implicit_gemm_conv_spec`), is carried across the pybind
  boundary, and the fwd parity emitters build eight depthwise configs
  (`conv_implicit_gemm_emit.{py,c}` indices 21–28: 22–27 merged, 21 and 28 the
  unmerged default/cshuffle controls), plus four merged WMMA ones (29–32:
  gfx1250 `mem` and `wavelet` with cshuffle, gfx1250 with the direct epilogue,
  and gfx1151) and three unmerged grouped gfx1250 controls (33–35), spanning
  both epilogues, the 1-wide
  cshuffle store, `unroll_k`, and degrees with `groups/Gm > 1` as well as
  `Gm == groups` (one merged group; the grouped decode stays engaged). Byte-identity is therefore a
  real gate on merged emission, not a vacuous one. **wgrad is Python-engine
  only:** the C++ engine has no merged wgrad configuration to express and its
  parity emitter builds unmerged configs exclusively, so merged *wgrad* specs
  carry no structural parity coverage and are verified by on-GPU numerics
  alone. That gap predates the forward port and is tracked as follow-up work.
- **GPU-numeric verification on gfx1151** (launched on a 40-CU gfx1151,
  output compared against a numpy reference). **Verified PASS:**
  `elementwise`, `reduce2d`, `rmsnorm2d`, `layernorm2d`, `transpose2d`,
  `batched_transpose2d`, `transpose_bc`, `permute_nd`, `pooling2d`,
  `img2col`, `batched_gemm`, `universal_gemm`,
  `grouped_gemm`, `flatmm`, `conv_implicit_gemm`, `add_rmsnorm2d_bf16`,
  `add_rmsnorm2d_rdquant` (i8 out only on RDNA), `smoothquant`,
  `moe_smoothquant`, `topk_softmax`, `moe_sorting` (all 4 phases),
  `fmha_fwd_mfma`, `fmha_appendkv`, `unified_attention_2d/3d/reduce`,
  `gfx1151/wmma_gemm`.
  **Marginal PASS** (a few elements over a strict 2e-2 but 0 bad at 3e-2;
  their scalar bodies hardcode `WARP_SIZE=64`/`block=(64,1,1)`, i.e. 2 waves
  on wave32, but resolve correctly): `fmha_paged_prefill` (2.43e-2),
  `fmha_bwd` (2.75e-2).
  The matrix-core GEMMs match the numpy f32 reference to ~2e-5 max-abs (WMMA
  accumulates the f32 partials in a different order than numpy, so a handful
  of elements drift ~1 fp16 ULP — judged within tolerance, not bit-exact).
  The reductions (`reduce2d`/`rmsnorm2d`/`layernorm2d`) **must be built with
  `wave_size=32`** on gfx1151: the XOR-butterfly cross-lane reduction emits
  `log2(wave_size)` shuffle stages, so a `wave_size=64` build issues a
  lane-mask-32 shuffle that is invalid on wave32 hardware and silently
  corrupts the result.
- **`batchnorm2d`** is a new family (own dispatch family, NCHW layout, one CTA
  per channel — see `platform/dsl_docs/instances/small_ops.md`). Its Python/C++
  byte-identity parity (`batchnorm2d_emit.py`/`.c`) is GREEN at all 4 LLVM
  flavors, its dispatch tests pass, and its GPU-numeric differential cases
  (`differential/numeric.py::BATCHNORM_CONFIGS`, both training and inference,
  both dtypes) are GREEN on gfx950 (max_rel ≤ 1.1e-2, well inside the
  `rtol=2e-1` tolerance; training mode's in-place `RunningMean`/`RunningVar`
  EMA update also verified against a non-trivial prior).
  - **`channels_per_block`** (default `1`, byte-identical when `1`) is a
    default-off grid lever: `>1` groups multiple channels into one CTA,
    processed sequentially, shrinking the grid (`C // channels_per_block`
    CTAs). Implemented + byte-identity-verified (16 parity configs, all 4
    LLVM flavors) + GPU-numeric-verified (including training-mode LDS reuse
    across channels within one CTA). Measured on gfx950 against the two
    known-weak shapes (`n16c256h16w16`, `n16c256h32w32`, both train/infer):
    **every `channels_per_block>1` value measured slower than `=1`**,
    monotonically so (larger `channels_per_block` measured slower than
    smaller) — shrinking the grid does not help here, so the dispatcher never
    auto-selects it (lowest priority, reachable only by pinning `spec_id`).
    The weak shapes' actual bottleneck is still open; this lever is real,
    correct infrastructure that did not pan out for the cases it targeted.
  - **`n_groups`** (default `1`, byte-identical when `1`) is a default-off
    thread-decomposition lever, supporting both `training=False` and
    `training=True`: `>1` splits one CTA's `block_size` threads into
    `n_groups` sub-groups of `block_size // n_groups` threads, each sweeping
    a *different* `N` sample's `H*W` row concurrently instead of every
    thread sweeping the same row one sample at a time — mirroring MIOpen's
    spatial-batchnorm thread mapping (threads split across both the spatial
    and batch dimensions). Targets shapes whose `H*W` is small enough to
    structurally cap `block_size` well below what the hardware can usefully
    run. A masked scalar tail (same idiom as the `n_groups=1` HW tail below,
    scoped to `hw_threads = block_size // n_groups` instead of
    `block_size`) means `H*W` no longer needs to divide `hw_threads * vec`
    exactly either, reaching shapes (e.g. `7x7=49`) no power-of-two
    `hw_threads` can tile exactly. Implemented in both engines
    (byte-identity-verified: 3 new parity configs, all 4 LLVM flavors, see
    `batchnorm2d_emit.py`/`.c` configs 16-18) + GPU-numeric-verified
    (`differential/numeric.py::BATCHNORM_CONFIGS`, `ng=2`/`ng=4`, both
    dtypes, including combined with `channels_per_block>1`) + dispatch-wired
    as a new candidate axis (default/auto-selected priority stays at
    `n_groups=1`, same pattern as `channels_per_block`). Measured on gfx950,
    staged protocol, against the actual dispatcher-selected `n_groups=1`
    candidate vs. every registered `n_groups>1` candidate for the same
    shape: **no measurable win on the originally-targeted weak shape**
    (`n16c256h16w16`, inference, both dtypes — every candidate landed at the
    measurement floor, indistinguishable from the default), nor on
    its small-grid variant (`n16c16h16w16`) or the larger-`H*W` neighbors
    (`n16c256h32w32`, `n32c64h32w32`, `n16c128h32w32` — within noise,
    with several `n_groups>1` candidates measurably *worse*).
    The lever **does** produce a real win when `N` is large enough to give
    each thread sub-group multiple `og` outer-loop iterations to amortize
    the decomposition over: `n64c256h16w16` (same `C`/`H`/`W`, `N` bumped
    from 16 to 64) measured faster at `n_groups=4`. Like `channels_per_block`, this is correct,
    GPU-numeric-verified infrastructure that does not pan out for the
    narrow shape it was built to target — the original weak case's
    bottleneck remains open — but it is a real, measured win for
    large-`N`/small-`H*W` shapes, left registered as an opt-in lever
    (reachable by pinning `spec_id`, e.g. `batchnorm_b256_v4_ng4`).

    Since adding the masked tail above, this lever also now reaches the
    *training*, non-exactly-dividing small-`H*W` shapes that motivated the
    HW scalar tail in the first place (real conv feature maps whose `H*W`
    has no power-of-two divisor, e.g. `14x14=196`, `7x7=49`) — the
    `n_groups=1` path alone still falls into its own all-scalar tail for
    these, which trails MIOpen. Not yet measured against the best
    pre-existing candidate for these shapes (only against the dispatcher's
    naive default, which overstates the win) -- see the follow-up measurement
    task before citing a number here.
  - **`fast_reduce`** (default `false`, byte-identical when `false`) is a
    default-off, **training-only** (`training=False` + `fast_reduce=True` is
    rejected by `is_valid_spec`) reduction-shape lever: replaces the flat
    `block_size`-wide LDS Welford tree
    (`welford_block_reduce_stable`; 9 barriers / 3 LDS buffers for
    `block_size=256`) with a wave-shuffle-first reduction
    (`welford_block_reduce_stable_wave_prologue`): a butterfly-shuffle merge
    of the `(mean, M2, count)` triple inside each wavefront (no LDS, no
    barrier) followed by a small cross-warp LDS merge (`num_warps` slots, 1
    barrier) — mirroring MIOpen's `shfl_interleaved_reduction_welford` +
    `lds_reduce2_welford` spatial-batchnorm reduction shape, investigated
    after `channels_per_block` and `n_groups` both failed to close the
    `n16c256h16w16` gap against MIOpen. Implemented in both engines
    (byte-identity-verified: 3 new parity configs covering the single-wave
    trivial path, the cross-warp path, and composition with
    `channels_per_block`, all 4 LLVM flavors, see `batchnorm2d_emit.py`/`.c`
    configs 19-21) + GPU-numeric-verified
    (`differential/numeric.py::BATCHNORM_CONFIGS`, both dtypes, both the
    single-wave and cross-warp shapes) + dispatch-wired as a new candidate
    axis (default/auto-selected priority stays at `fast_reduce=false`, same
    pattern as `channels_per_block`/`n_groups`). Staged-protocol measurement
    on gfx950 against the dispatcher-selected training candidate for the
    same `(block_size, vec)` found a reproducible, small win on every
    training shape tested, with no regression observed on any shape tried --
    still left as an opt-in lever (reachable by pinning `spec_id`, e.g.
    `batchnorm_b128_v2_fr`) rather than promoted to the auto-selected
    default, pending a wider shape sweep.
  - **HW scalar tail** (`n_groups=1` only; always on, no spec flag): the row
    sweep no longer requires `H*W` to be divisible by `block_size * vec`.
    Real conv feature maps (`56x56`, `24x24`, `14x14`, ...) have no
    power-of-two divisor large enough to satisfy that old requirement, so
    `is_valid_spec` used to reject every registered candidate for them --
    the op was simply unusable on these shapes. The vectorized main sweep is
    unchanged; the remainder (`< block_size * vec` elements) is handled by a
    small scalar pass per row. Pass 1's reduction contribution is
    branch-free (masked via `select`, not a guarded branch, since an
    out-of-range lane's zeroed contribution is harmless to a sum/count);
    pass 2's write-back uses a real guarded branch (a masked/clamped store
    would let multiple out-of-range lanes race to write the same element).
    Implemented in both engines (byte-identity-verified: 7 new parity
    configs spanning training/inference, `N>1`, `channels_per_block>1`, and
    `fast_reduce`, all 4 LLVM flavors, see `batchnorm2d_emit.py`/`.c` configs
    22-28) and dispatch-tested (`combos()`/`batchnorm_sweep_space` non-empty
    for `14x14`/`24x24`/`56x56`). The dispatcher's default candidate
    ranking now also accounts for whether a given `(block_size, vec)` would
    need this tail for the request's actual `H*W`, so an exact-fit `vec`
    still outranks a wider `vec` that would only "work" via the tail, inside
    the same `(channels_per_block, n_groups, fast_reduce)` priority tier --
    without this, relaxing the old hard divisibility check would have let
    dispatch regress already-exact-fit shapes toward a needlessly
    tail-heavy candidate. `n_groups>1` now shares this same masked-tail
    support, scoped to `hw_threads = block_size // n_groups` (see the
    `n_groups` entry above).
  - **Cross-CTA spatial-split reduction** (new, standalone -- not wired
    into `dispatch_batchnorm`): a two-kernel, workspace-based design
    targeting the opposite gap from the tail -- large-`H*W`/small-`C`
    shapes (e.g. `N=1,C=16,H=640,W=640`) where one CTA per channel leaves
    most of the device idle (as few as 16 CTAs on gfx950's 256 CUs) and
    there is no axis to split one channel's spatial reduction across more
    CTAs. Unlike GEMM split-K (plain float accumulation, composes under a
    single atomic add), a Welford `(mean, M2, count)` triple does not
    compose under atomics, so this needs two kernels, not an epilogue
    tweak: `build_batchnorm2d_reduce_partial` (one CTA per
    `(channel-group, spatial split)`, writes a partial `(mean, M2, count)`
    to a caller-owned workspace, every read masked via `select`/`smin`) and
    `build_batchnorm2d_combine_apply` (one CTA per channel-group, merges
    that channel's `split_hw` partials with the SAME
    `welford_block_reduce_stable`/`_wave_prologue` primitive the
    single-kernel path's reduction already uses, then performs the normal
    pass-2 normalize+write, including the HW scalar tail above).
    Implemented in both engines, byte-identity-verified (18 new parity
    configs across both kernels, `N>1`, `channels_per_block>1`,
    `fast_reduce`, and a non-divisible-by-`split_hw` shape, all 4 LLVM
    flavors, see `batchnorm2d_split_emit.py`/`.c`). The split-Welford merge
    math was also independently cross-checked against a direct batch
    mean/variance computation in plain numpy (not GPU execution) and found
    numerically identical to float64 precision. **Deliberately not wired
    into `dispatch_batchnorm`/`KernelCandidate`**: that abstraction assumes
    one candidate = one kernel launch with no inter-kernel workspace
    contract, and extending it to a multi-kernel candidate is a bigger,
    cross-family change than this feature's scope -- callers build and
    launch the two kernels directly, in order, sharing one `Workspace`
    buffer sized by `batchnorm2d_split_workspace_floats`. Training-only (no
    batch reduction to split in inference); does not support
    `save_mean_invstd`. **Not GPU-verified this round**: no GPU-numeric
    test harness was added for this two-kernel-launch-plus-workspace shape
    (the existing single-kernel-launch harness in `differential/numeric.py`
    does not fit it without its own orchestration logic, which needs a live
    GPU to validate rather than write blind), and it is **not
    dispatch- or benchmark-measured** -- this is infrastructure proven
    correct by construction (byte-identity in both engines + an independent
    numpy cross-check of the split-Welford merge math against a direct
    batch mean/variance) and ready for a GPU-available follow-up to add
    GPU-numeric coverage, wire up an example two-launch orchestration, and
    measure against the single-kernel path on the shapes it targets.
- **`add_rmsnorm2d_rdquant` on gfx1151 (RDNA):** only `out_dtype="i8"` is
  supported. fp8/bf8 output needs the CDNA-only `v_cvt_pk_{fp8,bf8}_f32`
  conversion, so fp8/bf8 specs are rejected by the validator on non-CDNA
  families.
- **KDA (`kda_chunk_*`)** has separate gfx942 and gfx950 emitters, each with an
  architecture gate and schedule matched to that ISA. gfx942 partitions a
  logical value head into 64-channel workgroups to fit its LDS budget; gfx950
  uses CDNA4 K-packed bf16 atoms and supports both full-head and value-split
  scans. Both ✅ columns are GPU-numeric-verified by their architecture-specific
  tests, and their emitted IR is pinned by `test_kda_gfx942_golden.py` and
  `test_kda_gfx950_golden.py`. gfx1151 remains an explicit refusal, not an
  untested gap.
- All other ✅ cells remain compile-verified only (HSACO produced for the
  target; not yet GPU-numeric-verified).
- gfx942/gfx950 cells use a portable f16 16x16x16 config; an instance marked ❌
  for a CDNA arch lacks the specific atom that config selects (e.g. `mfma_gemm`
  and `direct_conv_16c` need the CDNA4 16x16x32 atom absent on gfx942).
- **`gdn_decode` dispatch is gfx950-only by registration and a wave64 target
  match.** Its candidates are registered only for gfx950 and create a default
  `GdnDecodeSpec` with `wave_size=64`. `is_valid_spec` requires that value to
  match the target's hardware wave size, rejecting wave32 targets before it
  considers the thread-block limit. The lane mapping and XOR butterfly depend
  on this match. Adding an arch requires a new module under
  `library/dispatch/gdn/` plus a tuning run. This instance is GPU-numeric-verified on
  gfx950 against an fp32 reference, covering both the output and the in-place
  recurrent-state update.

The gfx1250 `NvFp4GemmSpec` builder consumes packed E2M1 with K=16 E4M3
block scales and runtime FP32 tensor factors, producing BF16 or FP16 output.
It is a packed-input example; numerical validation uses bounded exact fixtures.
See [the NVFP4 input contract](../examples/gfx1250/gemm/NVFP4.md).
