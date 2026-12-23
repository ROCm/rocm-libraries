# Changelog for hipconv

## v0.6.0 - 2026-12-22

### Added

* `last_error_message` gives the message of the calling thread's last failed `launch`,
  `ConvLaunch::launch` or `ConvLaunch::prepare`; `hipconv_plugin_last_error` gives it after a plugin
  launch or prepare call returns a HIP error.
* `grouped` and `grouped_wgrad` (CDNA 4) run 3 × 3 filters at 2 channels per group when the number
  of groups is a multiple of 32: fprop, dgrad and wgrad, stride 1 and 2, conv2d and conv3d, fp16,
  bf16 and tf32.
* `patch_embed`'s explicit-GEMM kernel runs padded patch embeddings, a filter equal to its stride
  with any padding, in fp16, bf16 and tf32, all three directions, NHWC.
* `patch_embed` (CDNA 4) runs padded patch embeddings, filters past 1 × 1 at a stride at or past
  the filter, at any padding; fp16, bf16 and tf32, all three directions.
* `direct_wgrad` (CDNA 5) runs 7 × 7, 1 × 7, 7 × 1, 3 × 5 and 5 × 3 filters at stride 1 in fp16,
  bf16 and tf32 (7 × 1 in fp16 and bf16), and 7 × 7 at stride 2 in fp16 and bf16.
* `stream_pointwise_wgrad` (CDNA 5) runs 1 × 1 conv2d wgrad at stride 1, fp16 and bf16, NHWC,
  grouped or not, at multiples of 8 channels and filters per group or 2 to 16 of each, into an fp32
  or 16-bit dW.
* `grouped_wgrad` (CDNA 5) writes an fp16 or bf16 dW from operands of the same type, for 3 × 3
  filters at stride 1 with 4, 8, 16 or 32 channels per group. dW is summed in fp32 and rounded
  once: at the store for one partition, otherwise in the reduction kernel.
* `direct` (CDNA 5) runs 1 × 7 filters, fprop and dgrad, at stride 1 in fp16, bf16, tf32 and fp32.
  Such layers had no `direct` kernel.
* `Algorithm::Stream` in `hipconv/conv_params.hpp`, the family of kernels that hold the weights in
  registers and stream the activations through them. `parse_algorithm` accepts `stream`.
  A plugin function can now return `Algorithm::Stream`.
* `stream_pointwise` (CDNA 5) runs 1 × 1 conv2d fprop and dgrad, stride 1, no padding, fp16 and
  bf16, NHWC, grouped or not, with at most 256 reduction channels per group (C in fprop, K in
  dgrad). Its `config_table.hpp` lists the supported C and K.
* `direct_wgrad` (CDNA 5) runs fp32 conv2d wgrad with an fp32 dW, computed in fp32 with the
  16 × 16 × 4 WMMA, for 2 × 2 to 5 × 5, 3 × 1, 1 × 3, 5 × 1 and 1 × 5 filters at stride 1 without
  dilation, or where each axis of two or more taps has a stride equal to its dilation.
* `stream_pointwise` (CDNA 5) runs grouped 1 × 1 conv2d fprop and dgrad at stride 1, fp16 and bf16,
  at 2, 4 and 8 channels per group, with C a multiple of 8.
* `stream_pointwise` (CDNA 5) runs 1 × 1 conv2d fprop and dgrad at any stride, no padding, fp16 and
  bf16, ungrouped, or grouped with C = K at 2 to 256 channels per group (powers of 2), and any
  ungrouped layer with at most 256 reduction channels (C in fprop, K in dgrad).
* `direct_wgrad` (CDNA 5) writes an fp16 or bf16 dW from operands of the same type,
  deterministically. A launch of one batch split stores dW from the kernel. With several, each
  split stores an fp32 partial to a workspace, and a second kernel sums them into dW.
* `Algorithm::Fast` in `hipconv/conv_params.hpp` names fast convolution, which takes fewer
  multiplications than direct convolution. `parse_algorithm` accepts `fast`.
* `ConvParams::fast_conv_enabled`, false by default: selection, `is_applicable` and launch accept a
  `fast` kernel only when it is set. `HIPCONV_PLUGIN_API_VERSION` is 3.
* `cook_toom_f43` (CDNA 5, `fast`) runs dense conv2d fprop, fp16, NHWC, with Kh(3) to Kh(13) ×
  Kw(3) to Kw(7) filters at stride 1, padding up to Kh − 1 and Kw − 1, C ≥ 512 and K ≥ 192, by
  Cook-Toom F(4, 3) and F(3, 4) along the output columns.
* `cook_toom_f43` with config `nest=1` runs Kw(5) to Kw(8) filters, within the other limits above,
  as F(2, 2) across the even and odd filter columns, with F(4, 3) or F(3, 4) along each set. Only
  this config runs Kw(8).
* `cook_toom_f43` makes `get_tolerance` report `TOLERANCE_UNAVAILABLE`, and an input above 12,790
  in magnitude, or 6,395 with `nest=1`, can make its output infinite.
* `depthwise_wgrad_hankel` (CDNA 5) writes an fp16 or bf16 dW from operands of the same type, for
  3 × 3, 5 × 5, 7 × 7, 9 × 9 and 11 × 11 filters at stride 1 and 2. A launch of several
  partitions sums their partial dW in fp32 and rounds once, in the reduction kernel.
* `direct_wgrad` (CDNA 5) divides each batch split's output rows and Q windows among workgroups
  when small N, C and K leave WGP slots idle, for an fp16 or bf16 dW. The fp32 partials sum in the
  reduction kernel, so dW stays deterministic.
* `direct_wgrad` (CDNA 5) divides output rows and Q windows the same way for an fp32 dW with fp16,
  bf16, tf32 or fp32 inputs: each slice stores an fp32 partial that the reduction kernel sums,
  deterministically. Launches with batch splits alone still add into dW atomically.
* `direct_wgrad` (CDNA 5) stages dW in LDS without bank conflicts for 2 × 2 and 4 × 4 filters.
* `direct_wgrad` (CDNA 5) adds C(32) × K(32) and C(64) × K(64) workgroup tiles for fp16 and bf16
  3 × 3 wgrad at stride 1 and dilation 1.
* `direct_wgrad` (CDNA 5) runs tf32 wgrad with an fp32 dW, each product computed as three bf16
  WMMAs. Every configuration with kh > 1 gets a one-row variant that covers one filter row per
  workgroup.
* `direct_flex_wgrad` (CDNA 4) runs dense conv2d and conv3d wgrad with filters of any width, up to
  16 rows high and 16 deep, at any stride and dilation, in fp16 and bf16, a conv3d's tensors under
  2 GiB. Such a strided or dilated conv2d, or a conv3d not reducible to a conv2d, had no kernel.
* `lowk_fprop` (CDNA 4) runs conv2d fprop in fp16 and bf16, NHWC, with 3 × 3 and 5 × 5 filters at
  stride 1 or 2, K ≤ 16 and an even C from 16 to 426 at 3 × 3 and to 153 at 5 × 5. Such a layer
  at stride 2 with C not a multiple of 8 had no kernel.
* `stem` (CDNA 4) runs conv2d fprop over 1 to 15 input channels, fp16 and bf16, NHWC, for 3 × 3,
  5 × 5 and 7 × 7 filters at stride 1 and 2, any padding and any k, and dgrad of such filters
  with fewer than 16 filters and any C, at stride 1 and 2.
* `stem` (CDNA 5) runs conv2d fprop over 1 to 15 input channels at any padding and any k, and
  dgrad from 1 to 15 filters over any C, fp16 and bf16, NHWC, 3 × 3, 5 × 5 and 7 × 7 filters at
  stride 1 and 2.
* `stem_wgrad` (CDNA 4) runs conv2d wgrad over 1 to 15 input channels, fp16 and bf16, NHWC, for
  3 × 3, 5 × 5 and 7 × 7 filters at stride 1 and 2, any padding and any k. An odd channel count
  had no wgrad kernel, nor had stride 2 except at 8 channels.
* `stem_wgrad` (CDNA 4) runs conv2d wgrad with K from 1 to 15 over 16 or more channels where no
  other kernel applies, fp16 and bf16, NHWC: 3 × 3, 5 × 5 and 7 × 7 filters at stride 1, and at
  stride 2 over an even channel count.
* `lowk_wgrad` (CDNA 4) runs conv2d wgrad of 3 × 3 filters at stride 1 from 8, 16, 24 or 32
  filters over an even channel count, fp16 and bf16, NHWC, any padding, dW in fp32 or the input
  type. It ranks after every other family that applies.
* `stem_dgrad` (CDNA 4) runs conv2d dgrad onto 1 to 15 channels from 16 or more filters, fp16 and
  bf16, NHWC: 3 × 3, 5 × 5 and 7 × 7 at stride 2 and 3 × 3 at stride 1, any padding, any even K.
  An odd channel count, or one not a multiple of 8 at stride 2, had no such kernel.
* `grouped_pointwise` and `grouped_pointwise_wgrad` (CDNA 4) run grouped 1 × 1 conv2d and conv3d
  at 2, 4 or 8 channels and as many filters per group, fp16 and bf16, NHWC, all three directions,
  with C a multiple of 8 up to 2048, stride 1 and no padding.
* `DataType::fp32` in `hipconv/conv_params.hpp`: input, weights, and output in fp32, computed in
  fp32 rather than split into bf16 like `tf32`. `parse_data_type` accepts `fp32`.
* `direct` (CDNA 5) runs fp32 fprop and dgrad.
* `direct` (CDNA 5) runs fprop and dgrad with dilation, dh and dw independent, in every data type
  it supports, except dgrad with padding greater than $(k_h - 1) d_h$ or $(k_w - 1) d_w$ along a
  dilated axis of more than one tap.
* `direct_wgrad` (CDNA 5) runs conv2d wgrad, fp16 and bf16, NHWC, at stride 2 for 2 × 2 to 5 × 5,
  3 × 1, 1 × 3, 5 × 1 and 1 × 5 filters and at dilation 2 for 2 × 2, 3 × 3, 3 × 1 and 1 × 3, in
  each axis with two or more taps, except at stride equal to the filter with no padding.
* `direct` (CDNA 5) runs fprop and dgrad in fp16, bf16, tf32 and fp32 where along each axis of k
  taps the dilation divides the stride s (s divided by it: s ≤ 4 in dgrad, min(s, k) ≤ 4 in fprop,
  ⌈k / s⌉ ≤ 12), or, for the filters it runs at stride 1, the stride divides the dilation.
* `patch_embed` (CDNA 4) and the explicit-GEMM `patch_embed` write an fp16 or bf16 dW in wgrad.
  The CDNA 4 kernel takes a workspace of 4 bytes per dW element for a 16-bit dW.
* `grouped` and `grouped_wgrad` (CDNA 5) run fprop, dgrad and wgrad on conv2d layers whose
  tensors pass 2 GiB, at 4, 8, 16 and 32 channels per group.
* `grouped` (CDNA 5) runs stride-1 fprop and dgrad at 64 channels per group in fp16, bf16 and
  tf32.
* `get_tolerance`, `get_recursive_summation_tolerance` and `ConvLaunch::get_tolerance` fill a
  `hipconv::Tolerance` in an overload, adding `rtol_result`, the rounding of the result to fp16 or
  bf16, as a bound relative to `|exact|`. The two-coefficient forms fold it into `rtol`.
* `direct_wgrad` (CDNA 4) runs conv3d wgrad in fp16, bf16 and tf32, groups included, for Kh(3) ×
  Kw(3) and Kd up to 255: H and W at stride and dilation 1, depth stride, dilation and padding up
  to 255, D up to 65,535. A tf32 layer of one group with Kd above 1 had no kernel.
* `hipconv/plugin_api.hpp` declares C-linkage functions for selecting, describing and launching
  kernels, and `hipconv_add_plugin` builds a shared library of those functions from one
  `hipconv_<gpu>`, for a consumer that loads a per-GPU library at run time.
* `hipconv_plugin_has_device_code` tells whether a plugin's code objects load on a HIP device.
* `Device::ordinal`, the HIP ordinal of the device. Set it when ranking for gfx950: without it,
  hipconv ranks `pointwise` and the explicit-GEMM `patch_embed` without hipBLASLt's kernel choice.
* `ConvLaunch::prepare()` and `hipconv_plugin_plan_prepare` resolve an explicit-GEMM kernel's
  hipBLASLt algorithm before the first launch, returning `hipErrorNotSupported` when there is none.
* `get_predicted_time` and `hipconv_plugin_get_predicted_time` return the predicted time of a
  config on a layer in milliseconds, or `PREDICTED_TIME_UNAVAILABLE` where the architecture has no
  model or its model was not trained on the config's family. `HIPCONV_PLUGIN_API_VERSION` is 3.

### Changed

* `grouped_wgrad` (CDNA 4) runs 3 × 3 wgrad at stride 1 and 2, fp16, bf16 and tf32, at 4 to 32
  channels per group, when X or dY is 2 GiB or larger and each image, or each depth slice of a
  conv3d, is under 2 GiB. Such layers ran on `direct_wgrad`.
* `depthwise_1d_toeplitz` (CDNA 4) runs kh × 1 filters, where faster, on its 1 × kw kernels with
  H and W exchanged: fprop and dgrad, stride 1 and 2, fp16, bf16 and tf32. tf32 at kh 26-31 had no
  kernel.
* `direct` (CDNA 5) runs fprop and dgrad of a layer of height 1 with a 1 × 3, 1 × 5 or 1 × 7
  filter, or of width 1 with a 3 × 1, 5 × 1 or 7 × 1 filter, as one image of height N. Stride 1,
  no padding along the extent of 1, fp16, bf16, tf32 and fp32.
* `direct` (CDNA 5) launches 16-workgroup clusters and multicasts the input and weight tiles of
  fprop and dgrad over channel rows that are a multiple of 128 B, on layers with at least 4 filter
  tiles, or with a reduction of at least 2048 and at least one workgroup per compute unit.
* With HIP headers older than 7.14, such as ROCm 7.13's, which lack the launch attribute for
  workgroup clusters, CDNA 5 `direct` launches without clusters, so no tensor is multicast.
* `grouped` (CDNA 4) tf32 wgrad at 16 and 32 channels per group no longer spills its wider wave
  tiles to scratch.
* tf32 kernels split each fp32 operand into its two bf16 halves with fewer conversions, which
  speeds up tf32 `depthwise_1d_toeplitz` on CDNA 5 most.
* `direct_wgrad` (CDNA 4) can pack 16 or 32 images in wgrad of 3×1 layers (fp16, bf16, tf32) and
  5×1 layers (fp16, bf16) with input and output width 1 and a batch above 4, as it does for the
  1×3 or 1×5 layer of height 1 that shares its memory.
* A build compiles each architecture only for the GPUs in `CMAKE_HIP_ARCHITECTURES` that it
  supports, and omits an architecture that supports none. Such an architecture had been compiled
  for gfx942.
* hipconv builds a static `hipconv_<gpu>` for each GPU in place of the `hipconv` library, with
  GPU-independent host code in `hipconv_host`; `HIPCONV_GPU_LIBRARIES` lists them.
  `HIPCONV_FORCE_STATIC` is removed.
* Host-only sources compile once as C++, with the warning flags MIOpen applies to them, instead
  of as HIP for every GPU. Device code is unchanged.
* On gfx950 and gfx1250, `get_valid_configs` ranks configs by the time a learned performance
  model, with each architecture's own weights, predicts for each, shortest first. Configs without
  a prediction follow, in table order.
* `depthwise_1d_toeplitz` (CDNA 4) fprop and dgrad stage the weights of a 1 × kw filter in LDS
  for kw ≥ 12 in fp16 and bf16 and kw ≥ 32 in tf32, and load the weights of a filter smaller
  than its compiled size without a branch per tap.
* `direct_flex` (CDNA 4) issues each accumulator's two MFMAs of a C(64) step back to back on its
  X(256) × K(128) and X(256) × K(192) tiles. Fp16 and bf16 fprop and dgrad layers of any filter
  size and stride at the GPU's power limit run at a higher clock.
* `direct_flex` (CDNA 4) X(256) × K(256) kernels no longer spill registers to scratch in fp16 and
  bf16 fprop and dgrad. Some layers with large filters, such as 7 × 7, spilled.
* `get_tolerance` and `ConvLaunch::get_tolerance` count one rounding per product of a matrix
  instruction over the kernel's blocked reduction, tripling only the instruction chain in tf32.
  Wgrad bounds tighten for CDNA 5 `direct_wgrad` and `grouped_multi_g_wgrad`, loosen for others.
* `grouped` (CDNA 5) runs up to four WMMA tiles per wave in stride-1 fprop at 4 to 32 channels per
  group, in fp16, bf16 and tf32, and can stage a wave's output in LDS for one tensor store. Its
  configs gain the fields `tiles`, `pertile` and `lds_store`.
* `depthwise_wgrad_hankel` (CDNA 4) wgrad sums a layer's partial dW in up to 72 workgroups when the
  layer has more than 256 partial results per dW element. Its workspace grows by 4 bytes per
  64 dW elements.
* `direct_l1` (CDNA 4) sums the partials of a split-K launch with more than 3 splits in 4 waves
  per wave of the convolution kernel, except in configs that put several images in one tile.
* `direct_l1` (CDNA 4) fprop transposes its weights faster: each lane moves its own fragments with
  buffer loads, without LDS or a barrier.
* `direct_flex` (CDNA 4) sums 4 partial copies at once when its split reduction has at most 2
  workgroups per CU; the CU count thus selects the order of that sum.
* `direct` (CDNA 5) streams its input rows through one LDS ring across channel tiles, and adds
  16 × 16 and 16 × 32 tiles with `tile_size_k` 128 for fp16 and bf16 fprop and dgrad.
* `direct` (CDNA 5) writes its output tile with one TDM store, and its configs lose the `aligned`
  field: their full descriptions change, so v0.5 perf-db records no longer match.
* `grouped` (CDNA 4) fprop and dgrad at 4 to 32 channels per group prefetch the input of later
  output rows while computing a row, and store output rows non-temporally. At 32 channels per
  group, conv2d at stride and dilation 1 gains configs with `groups_per_wg` 4 and 8.
* `depthwise_1d_toeplitz` (CDNA 5) fprop and dgrad store their output non-temporally, and put the
  two workgroups that write halves of one output line on the same XCC.

### Removed

* `get_weighted_throughput_index`. A caller that ranks hipconv against other providers by a
  weighted throughput index computes 10 ms / `get_predicted_time` where `has_predicted_time`
  returns true.

### Fixed

* `launch`, `ConvLaunch::launch` and `ConvLaunch::prepare` return an error an earlier HIP call on
  the calling thread left pending, and clear it, before making a HIP call. `launch` used to run the
  kernel and then return that error as its own.
* Explicit-GEMM launches, pointwise and patch embedding, run on `hipStreamLegacy`; under ROCm 10.3
  they faulted.
* `direct_l1` (CDNA 4) no longer runs layers whose weights it would pad by more than 16 GiB and by
  more than the weights' size.
* CDNA 4 `direct`, `direct_l1` and `patch_embed` compute their buffer byte offsets as `uint32_t`;
  on layers whose tensors hold 2^32 elements, the `int` offsets overflowed. The offsets the hardware
  receives are unchanged.
* `direct_wgrad` (CDNA 5) waits for a wave's LDS operand loads before the barrier after which TDM
  loads refill those ring rows, in blocks of more than one filter row; the refill could corrupt dW.
* CDNA 5 kernels flush LDS before Tensor Data Mover loads and stores, unless the compiler inserts
  the flush. A load or store could miss LDS writes still pending after `s_wait_dscnt 0`, and corrupt
  the output.
* CDNA 5 `grouped` has fprop and dgrad configurations with 8-wave workgroups and no height split,
  which v0.5 lacked.
* The explicit-GEMM `pointwise` and `patch_embed` return `hipErrorNotSupported` from an fprop or
  dgrad launch whose grid hipBLASLt cannot launch, and clear the HIP error hipBLASLt leaves pending.
  Such a launch returned `hipErrorUnknown`, and the next launch reported that error as its failure.
* `has_device_code` no longer crashes when hipconv is loaded after HIP's initialization and holds no
  code object for the queried device.

## v0.5.1 - 2026-11-20

### Added

* `ConvParams::expected_output_size()` gives the output size p, q and e in 64 bits, and
  `ConvParams::output_size_matches()` is true when the layer passes `is_valid()` and p, q and e
  equal `expected_output_size()`.

### Changed

* Every function that takes a `Device` rejects a `cu_count` above `MAX_CU_COUNT`, 1024, as it
  rejects one below 1.
* `get_valid_configs` returns no kernel, and `is_applicable` returns false, for a layer with a
  tensor above `MAX_TENSOR_ELEMENTS`, 2^38 elements.
* `get_workspace_size`, `is_deterministic`, `get_weighted_throughput_index`, `get_tolerance` and
  `get_recursive_summation_tolerance` throw `std::invalid_argument` for a layer that
  `get_valid_configs` rejects as invalid.
* `ConvParams::unfolded()` returns a layer unchanged if it fails `is_valid()`, sets a p, q or e
  that differs from the computed size, or has a computed size past `INT_MAX`.

### Fixed

* `get_valid_configs`, `find_config`, `is_applicable`, `ConvLaunch::make` and `launch` reject a
  layer that fails `is_valid()` or whose p, q or e is unset (-1) or differs from the computed
  size; such layers had matched kernels or divided by zero.
* `ConvParams::compute_output_size()` computes in 64 bits, so a layer whose w + 2 × pad_w, or the
  same sum on another axis, exceeds `INT_MAX` gets the correct output size.
* `ConvParams::compute_output_size_checked()` returns false when an output size exceeds `INT_MAX`.
* `direct_wgrad` (CDNA 4) rejects a wgrad layer whose kh × kw × C/g exceeds `INT_MAX`. Before, it
  accepted such a layer and the launch faulted.
* CDNA 4 `direct`, `direct_flex`, `direct_l1`, `direct_wgrad`, `patch_embed`, `grouped`,
  `grouped_wgrad` and `depthwise_wgrad_hankel` reject a layer whose tile counts, byte spans or grid
  size overflow 32 bits; it had written wrong output or failed to run.
* CDNA 5 `direct_wgrad`, `grouped`, `grouped_wgrad`, `depthwise_1d_toeplitz` and
  `depthwise_wgrad_hankel` reject a layer within a few rows or columns of 2^31, with 2^32 or more dW
  elements, or past HIP's grid limits; such a layer had written wrong output or failed to launch.

## v0.5.0 - 2026-11-04

### Added

* `direct_flex` (CDNA 4) runs dense conv2d and conv3d fprop and dgrad in fp16 and bf16, with C (K in
  dgrad) a multiple of 8, filters up to 16 per axis and any stride, dilation and padding, except
  strided dilated dgrad and dgrad past 8 stride phases. Dilated layers had no kernel.
* `direct_flex` (CDNA 4) splits the reduction of 9-tap filters, such as 3×3, across a workgroup's
  waves in fprop and unit-stride dgrad, on some layers with at most one tile per CU.
* `direct_l1` (CDNA 4) runs conv3d fprop and stride-1 dgrad for 3×3×3 filters in fp16 and bf16,
  with split-K for layers too small to fill the GPU. Such a layer had no kernel.
* `direct_l1` (CDNA 4) runs tf32 conv3d fprop and stride-1 dgrad for 3×3×3 filters, including odd
  channel counts. Such a layer had no kernel.
* `direct_l1` (CDNA 4) has a K(64) split-K tile for 3×3 conv2d and 3×3×3 conv3d in fp16 and bf16,
  for layers that underfill the GPU.
* `direct_l1` (CDNA 4) runs fprop and dgrad for 1×3 and 1×5 filters at stride 1 and pad_h 0, in
  fp16 and bf16. Such a layer had no kernel.
* `direct_l1` (CDNA 4) runs tf32 fprop and dgrad for 3×1 filters, including single images past
  2 GiB. Such a layer had no kernel.
* `direct_l1` (CDNA 4) has a chunked unfold tile for 3×3 conv2d fprop and dgrad at output widths
  above 8 in fp16 and bf16, and a K192 tile for output channels divisible by 192 but not 256.
* `direct_wgrad` (CDNA 4) runs 5×1, 1×3 and 1×5 filters in fp16 and bf16, and 1×3 also in tf32,
  at stride 1 and dilation 1 for tensors within 2 GiB, grouped layers included. Such a layer had
  no kernel.
* `direct_wgrad` and `grouped_wgrad` (CDNA 4) and the explicit-GEMM `pointwise` write dW in the
  operand type (`weight_grad_type` fp16 or bf16) for 16-bit operands, so a caller can drop its cast
  from fp32. `grouped_wgrad` needs a workspace of 4 bytes per dW element for it.
* `grouped` (CDNA 4) runs conv3d fprop, dgrad and wgrad at 4, 8, 16 and 32 channels per group in
  fp16, bf16 and tf32 at any depth stride, padding and dilation, with kd ≤ 7 in fprop and dgrad.
  Such a layer had no kernel unless it unfolded to a conv2d or was a 3×3×3 stride-1 fprop or dgrad.
* `grouped` (CDNA 4) runs stride-2 dgrad at 8 channels per group and `grouped_wgrad` (CDNA 4)
  stride-2 wgrad at 4, 8, 16 and 32, both in fp16, bf16 and tf32. Such a layer had no kernel.
* `grouped` (CDNA 4) runs fprop and dgrad on layers whose tensors pass 2 GiB, single images past
  2 GiB included, at 4, 8, 16 and 32 channels per group in conv2d and conv3d.
* `depthwise_1d_toeplitz` and `depthwise_wgrad_hankel` (CDNA 4) run depthwise conv3d in fp16, bf16
  and tf32 at any depth stride, padding and dilation; wgrad at any square filter, fprop and dgrad
  at kd ≤ 7 and plane stride 1 or 2, with smaller plane filters at larger kd and in tf32.
* `depthwise_wgrad_hankel` (CDNA 4) runs tf32 wgrad with fp32 dW, computed as three bf16 MFMAs
  on a (big, small) bf16 split.
* `depthwise_1d_toeplitz` and `depthwise_wgrad_hankel` (CDNA 4) run 1×kw (kw 2–127) and kh×1
  (kh 2–31) filters in fprop, dgrad and wgrad at stride 1 or 2; in tf32, kh×1 stops at 25 for
  fprop and dgrad and at 29 for stride-1 wgrad. Such layers had no kernel.
* `depthwise_1d_toeplitz` and `depthwise_wgrad_hankel` (CDNA 4 and CDNA 5) run layers whose image
  exceeds 2 GiB, and on CDNA 5 wgrad layers whose whole tensor does. Such a layer had no kernel.
* `patch_embed` (CDNA 4) runs fprop, dgrad and wgrad for 1×1 filters at stride 1, which only the
  explicit-GEMM `pointwise` served, for strides larger than the filter, which had no kernel, and
  for filter rows shorter than 8 elements (`kw·c < 8`).
* `patch_embed` (CDNA 4) and the explicit-GEMM `patch_embed` run tf32 fprop, dgrad and wgrad.
  A tf32 patch embedding had no kernel.
* The explicit-GEMM `pointwise` runs grouped 1×1 convolution, depthwise included, in fp16, bf16 and
  tf32, except 16-bit wgrad with fp32 dW on narrow groups, which hipBLASLt has no algorithm for. On
  CDNA 5 it ranks above `direct` for grouped 1×1 fprop and dgrad.
* `direct` (CDNA 5) runs 1×3, 3×1, 1×5, 5×1 and 7×1 filters, and `direct_wgrad` (CDNA 5) runs
  1×5 and 5×1.
* The CMake option `HIPCONV_DISABLE_ASAN` (default `OFF`) compiles hipconv without ASAN
  instrumentation, for a consumer built with `-fsanitize=address` whose link otherwise fails with
  an out-of-range relocation.
* `describe_kernel(kernel)` returns `family[full description]`, or the bare family when the full
  description is empty, and `find_kernel(arch, description)` returns the kernel it names.
* `is_deterministic(kernel, device, par)` reports whether two launches on the same inputs write
  bitwise-identical outputs; it is false for a kernel that adds into dW atomically.
* `has_device_code(hip_device)` reports whether the loaded binary holds hipconv's device code for
  a HIP device.

### Changed

* libhipconv is a shared library when `BUILD_SHARED_LIBS` is `ON`. A consumer that links it into a
  shared library of its own sets `HIPCONV_FORCE_STATIC` to `ON` before `add_subdirectory(hipconv)`;
  a shared libhipconv does not configure on Windows.
* `hipconv/export.hpp` is generated in the build directory; a target that includes hipconv headers
  without linking `hipconv` links the new `hipconv_headers` interface target.
* Selection and launch take a `hipconv::Device { ArchHandle arch; int cu_count; }`: in place of the
  `ArchHandle` in `get_valid_configs` and `find_config`, and after the kernel handle elsewhere.
  Selection makes no HIP calls, and a null `arch` or a `cu_count` below 1 is rejected.
* `resolve_arch` no longer checks the current device for device code; it is the same registry
  lookup as `find_arch`. Without device code for the GPU, `launch()` fails; `has_device_code`
  reports beforehand whether a HIP device has it.
* `launch()` requires the stream's device to be current, as hipBLASLt does.
* `ConvLaunch::make` no longer asks hipBLASLt for an algorithm. If hipBLASLt has none for the
  layer, the first `launch()` returns `hipErrorNotSupported`.
* The explicit-GEMM kernels give hipBLASLt a workspace for wgrad, so it can choose Stream-K
  algorithms. Fprop and dgrad get none, since hipBLASLt before rocm-libraries #11691 can return
  wrong results from Stream-K's fix-up on gfx950.
* `direct_l1` (CDNA 4) adds a narrow K64 tile for 3×3 conv2d fprop and ranks every valid config
  for a layer, best first, where it claimed one per shape; MIOpen's Find and tuning reach them all.
* `direct_l1` (CDNA 4) ranks its K64 tiles for 3×3 conv2d by estimated launch time, so a layer whose
  output channel count is not a multiple of 256 no longer defaults to a tile padded in K.
* `direct_l1` (CDNA 4) divides the input channels of a 3×3 conv2d layer (output channels in dgrad)
  among workgroups when its tiles alone would leave the GPU idle, as it does for 3×3×3.
* `direct_l1` (CDNA 4) runs its K(64) tiles in C(64) steps in place of C(32), for 2×2 to 5×5 conv2d,
  3×3×3 conv3d and reductions of at most 64 channels, in fp16 and bf16.
* `direct_wgrad` (CDNA 4) no longer zeroes dW and adds into it atomically: an unsplit grid stores dW
  directly, with `no_splits` in the full description, and a split one sums fp32 partials from a
  workspace in a second kernel, so `get_workspace_size` is nonzero for it.
* `direct_wgrad` (CDNA 4) divides an image of height H into up to about √H row segments where its
  column blocks alone would leave workgroups idle or unevenly loaded, on 3×3, 3×1 and 5×5 filters in
  16-bit and tf32, and processes 16 or 32 images together on 1×3 and 1×5 wgrad at input height 1.
* The full description of a CDNA 4 `grouped_wgrad` kernel carries `elem_bytes`, so its fp16/bf16
  and tf32 kernels no longer share a description.
* `grouped` (CDNA 4) at 32 channels per group keeps its input row loads in flight across rows.
* `grouped` (CDNA 4) fprop and dgrad split each image's rows across the GPU's XCDs when a layer
  has fewer than 8 images (output planes in conv3d), which had left XCDs idle.
* `grouped` (CDNA 5) splits a group's image height across waves in stride-1 fprop and dgrad,
  choosing the split and waves per SIMD from the CU count; full descriptions carry `h_split` and
  `waves_per_simd`.

### Fixed

* A build that names no GPU hipconv has kernels for still compiles one empty kernel for each of its
  GPUs, which TheRock's artifact split requires.
* A shared libhipconv exports `sizeof_data_type`, the `to_string` overloads, `parse_algorithm`,
  `parse_data_type`, `parse_direction_mask` and `ConvParams::unfolded`, which lacked `HIPCONV_API`.
* `is_applicable` and `ConvLaunch::make` accept only the kernels `get_valid_configs` lists, where
  they also accepted others, such as a depthwise kernel for a dense layer.
* `get_tolerance`, `ConvLaunch::get_tolerance` and `get_recursive_summation_tolerance` returned
  `atol` 0 for an fp16 result, so a correctly rounded subnormal output could fail the bound; it is
  now 2^-25. `depthwise_1d_toeplitz` drops its 1e-6 floor on `atol` and returns the same.
* Explicit-GEMM launches failed on every device but the first, which owned the one process-wide
  hipBLASLt handle. Handles are now per device, keyed by the stream's device.
* Selecting a CDNA 4 `depthwise_wgrad_hankel` kernel no longer initializes the HIP runtime to read
  the CU count.
* CDNA 4 `direct_wgrad` ignores a `HIPCONV_WGRAD_UNFOLD_N` other than 1, 2 or 4, which forced one
  image per column block.
* `direct_wgrad` (CDNA 4) could write wrong dW when compiled with clang 23, on layers whose C or K
  does not fill the last tile. v0.4.0 has the same defect.
* `direct_wgrad` (CDNA 4) closes a race on the LDS ring of input rows it stages.
* `direct_l1`, `direct_wgrad` and `grouped` (CDNA 4) close three synchronization gaps that held only
  under the compiler's current instruction order or the current configs.
* `direct` (CDNA 4) closes two LDS races: it adds a missing LDS drain, and each wave waits for
  exactly the input loads it issued.
* `direct` (CDNA 5) closes a race on the input ring it stages in LDS.
* `direct` (CDNA 5) no longer crashes on layers with large padding.
* `grouped_wgrad` (CDNA 5) 3 × 3 wgrad in fp16, bf16 and tf32 no longer races a Tensor Data Mover
  load into LDS with the same wave's earlier LDS stores and loads, which could corrupt dW.
* A Debug build compiles and links, with or without UBSan in `CMAKE_CXX_FLAGS_DEBUG`, and the
  build-time generators no longer need `libamdhip64` to run. Device code compiles at `-O3` in
  every build type, with no debug info beyond the line tables that `HIPCONV_LINE_TABLES` enables.
* `direct` and `direct_l1` (CDNA 4) reject an fprop or dgrad layer whose weights per group take
  4 GiB or more. Before, both accepted such a layer and the launch faulted.

## v0.4.0 - 2026-10-06

### Added

| Kernel         | Architecture     | Layer type            | Direction | Data type           | Filter, stride                          |
|----------------|------------------|-----------------------|-----------|---------------------|-----------------------------------------|
| `direct_wgrad` | CDNA 5 (gfx1250) | dense, grouped conv2d | wgrad     | fp16, bf16; dW fp32 | 2×2, 3×3, 4×4, 5×5, 3×1, 1×3; stride 1  |

* `describe_config(kernel, full)`: `full` includes default values, so the description selects
  exactly that config through `matches_descriptor()`.
* `version()`, this build's version as `git describe --tags` names it.
* `config_version()`, the major and minor version (e.g. `v0.4`), for keying a stored config
  description. Within a minor version, a full description always selects the same config.

### Fixed

* Add the missing config descriptors to `grouped`, `grouped_wgrad`, and `depthwise_2d_toeplitz`.
  Change the `depthwise_1d_toeplitz` descriptors to use the standard form. Add the missing
  `row_pad` field to the `patch_embed` descriptor.
* Every config descriptor registers every field of its kernel's `Config`, so a `--config` spec
  can name any of them. Fields added to `direct` (CDNA 4 and CDNA 5), `direct_l1`,
  `direct_wgrad`, and `depthwise_wgrad_hankel` (CDNA 4 and CDNA 5). The short description of
  every `direct` config now includes `kh` and `kw`, and on CDNA 4 also `tile_size_c`.
* `ConvParams::is_valid()` rejects a layer whose dilated filter is wider than its padded
  input on some axis (`output_is_empty()`). Such a layer reached kernel matching and scored
  a NaN weighted throughput index.
* `ConvLaunch::make` returns `nullopt`, and `launch()` returns `hipErrorNotSupported`, for
  an explicit-GEMM pointwise or patch-embedding layer whose GEMM hipBLASLt has no algorithm
  for on the current device. The launch failed with `HIPBLAS_STATUS_INTERNAL_ERROR` instead,
  and ended the driver's run. Selection is unchanged and still needs no GPU; the driver
  binds the next ranked kernel or reports `no_match`.
* `launch()` and `ConvLaunch::launch` return `hipErrorUnknown` when any other hipBLASLt call
  in an explicit-GEMM launch fails. The hipBLASLt exception escaped both instead.

## v0.3.2 - 2026-10-02

### Added

| Kernel                   | Architecture     | Layer type             | Direction           | Data type           | Filter, stride                        |
|--------------------------|------------------|------------------------|---------------------|---------------------|---------------------------------------|
| `patch_embed`            | CDNA 4 (gfx950)  | patch-embedding conv2d | fprop, dgrad, wgrad | fp16, bf16; dW fp32 | stride = filter, no padding           |
| `depthwise_wgrad_hankel` | CDNA 5 (gfx1250) | depthwise conv2d       | wgrad               | fp16, bf16; dW fp32 | 3×3 … 11×11 odd square, stride 1 or 2 |

* tf32 on three CDNA 4 kernels, stored as fp32 and computed as three bf16 MFMAs on a
  (big, small) bf16 split: `depthwise_1d_toeplitz` fprop and dgrad, `direct_l1`
  fprop and dgrad at 2×2 … 5×5, and `direct_wgrad` at 2×2, 3×1, 3×3, 4×4 and 5×5.
* In builds with `HIPCONV_ENABLE_EXPLICIT_GEMM=ON` (default OFF; MIOpen leaves it off),
  tf32 on pointwise layers, stored as fp32 and computed by hipBLASLt's
  `HIPBLAS_COMPUTE_32F_FAST_TF32`. That compute type asks for "at least tf32 precision"
  and leaves the method to the backend, so the accuracy it delivers is
  architecture-dependent: an architecture without xf32 MFMA decomposes into bf16 and
  lands inside the error bound hipconv derives for tf32, while one with xf32 computes a
  single lower-precision pass that the bound does not cover.
* `find_arch()`, which resolves a GFX name to an `ArchHandle` without the device-code
  check `resolve_arch()` makes, and `arch_names()`, which lists the architectures the
  registry holds. Neither needs a device or a HIP context, so a host with no gfx1250 can
  enumerate which layers the gfx1250 kernels claim. Call `resolve_arch()` before a launch.

### Changed

* Renamed the `pointwise` algorithm to `explicit_gemm`, which now serves non-overlapping
  patch-embedding convolutions as well as 1×1 through hipBLASLt. Its CMake option
  `HIPCONV_ENABLE_POINTWISE` is now `HIPCONV_ENABLE_EXPLICIT_GEMM`, still default OFF and
  left off by MIOpen. CMake ignores the old name without a warning, so a consumer that sets
  it must rename it.
* CDNA 4 `depthwise_wgrad_hankel` stores each partition's dW with plain stores into a
  channel-major workspace, and a fold kernel sums the partitions, replacing per-tap
  atomics: geometric mean +88% over fifteen shapes. With `weight_grad_type` equal
  to the input type, it writes dW as fp16 or bf16 in that final store, so a caller needs
  no separate cast kernel.
* CDNA 5 `direct` launches a one-dimensional grid and unfolds the block index into batch,
  group, spatial and K tiles. It rejects depthwise layers (`k == c`, one channel per
  group) and configs whose thread count exceeds 2^32.

### Fixed

* CDNA 5 `direct` put groups × batch tiles in the grid's z dimension, so a layer with more
  than 65535 of them crashed. Reported as ALMIOPEN-2624.
* CDNA 5 `direct`: a TDM load could overwrite an LDS buffer another wave was still
  reading, because the compiler placed that wave's `s_wait_dscnt` in the following stage.
  The kernel now drains `dscnt` after each tile load, and the odd-K dgrad restriction
  from v0.3.1 is lifted.
* CDNA 5 `direct` sized its output staging LDS for one image of a batch-folded tile
  (`tile_size_n > 1`).
* CDNA 4 `direct_wgrad` ordered its staging reuse only between partitions, so on
  single-partition configs clang 24 let a lane's next-position stores reach LDS words
  other lanes were still draining, and dW came back holding the next position's gradient.
  Already in MIOpen develop through rocm-libraries #12406; this release is its first
  hipconv version.
* Fixed builds with compilers that reject implicit conversions between vector types
  (`-flax-vector-conversions=none`): builtin operands are now converted explicitly.

## v0.3.1 - 2026-09-17

### Added

* `gfx1250-strict` among the CDNA 5 targets, so a build serving MI455 A0 gets its own
  offload bundle and registry row, and the `GPU_TARGETS` filter keeps the `-strict` suffix
  it had dropped as a non-offload target. rocm-libraries #12085 made this change to the
  vendored copy; carrying it here is what keeps it across snapshots.
* `CHANGELOG.md` ships with the snapshot.

### Changed

* `-fno-offload-lto` on hipconv's own device targets, since device LTO costs up to 8× on
  these kernels. `-DHIPCONV_OFFLOAD_LTO=ON` opts back in. Reported as
  ROCm/llvm-project#4434.

### Fixed

* CDNA 5 `direct` dgrad rejects shapes whose input or weight extent ends mid-dword, where
  a TDM load corrupts a concurrent `ds_load_tr16_b128`.
* Moved `direct_wgrad`'s ladder identity out of a `static_assert` and into a test. The
  compile-time search cost four seconds of each shard's front end and sat close enough to
  clang's constexpr step limit that GCC 14's libstdc++ pushed it over. Reported as
  rocm-libraries #11990, and patched there in the vendored copy by rocm-libraries #11989.

## v0.3.0 - 2026-09-11

### Added

| Kernel                   | Architecture     | Layer type       | Direction    | Data type           | Filter, stride                        |
|--------------------------|------------------|------------------|--------------|---------------------|---------------------------------------|
| `depthwise_wgrad_hankel` | CDNA 4 (gfx950)  | depthwise conv2d | wgrad        | fp16, bf16; dW fp32 | 3×3 … 11×11 odd square, stride 1 or 2 |
| `depthwise_1d_toeplitz`  | CDNA 5 (gfx1250) | depthwise conv2d | fprop, dgrad | fp16, bf16, tf32    | 3×3 … 11×11 odd square, stride 1 or 2 |

* tf32 on every CDNA 5 kernel, stored as fp32 and computed by a three-way bf16
  decomposition.
* conv3d descriptors, and the unfolding that reduces a degenerate 3D convolution to an
  equivalent conv2d so those layers reach the existing 2D kernels.
* An option to emit DWARF line tables for device code.

### Changed

* Take an unserved architecture's offload target from a declared GPU.
* Removed 1×1 from the CDNA 4 `direct` filter set.

### Fixed

* Worked around the gfx1250 WMMA C-operand hazard.

## v0.2.8 - 2026-09-08

### Changed

* Take an unserved architecture's offload target from a declared GPU, rather than the
  build machine's.

## v0.2.7 - 2026-08-24

* clang-format over the CDNA 5 grouped kernels.

## v0.2.6 - 2026-08-24

### Fixed

* CDNA 5 grouped convolution: `s_wait_tensorcnt` does not order a `ds_store` against a TDM
  into the same slot, which corrupted the staged tile.
* CDNA 5 grouped wgrad failure on gfx1250.

## v0.2.5 - 2026-08-20

### Changed

* Build the kernels for `GPU_TARGETS` rather than the build machine's devices.
* Derive `direct_wgrad`'s error tolerance from its blocked accumulation.

## v0.2.4 - 2026-08-16

### Changed

* Compile the device code against Microsoft's standard library.

## v0.2.3 - 2026-08-16

### Changed

* Build `libautoshard` as a static library.

## v0.2.2 - 2026-08-14

### Fixed

* Guard `direct_wgrad`'s kernel entry on the gfx950 builtins it needs, so it no longer
  fails to compile for another target.

## v0.2.1 - 2026-08-14

* Formatting.

## v0.2.0 - 2026-08-14

### Added

| Kernel                  | Architecture    | Layer type       | Direction    | Data type           | Filter, stride                        |
|-------------------------|-----------------|------------------|--------------|---------------------|---------------------------------------|
| `direct_wgrad`          | CDNA 4 (gfx950) | dense conv2d     | wgrad        | fp16, bf16; dW fp32 | 2×2, 3×3, 4×4, 5×5, 3×1; stride 1     |
| `depthwise_1d_toeplitz` | CDNA 4 (gfx950) | depthwise conv2d | fprop, dgrad | fp16, bf16          | 3×3 … 11×11 odd square, stride 1 or 2 |
| `depthwise_2d_toeplitz` | CDNA 4 (gfx950) | depthwise conv2d | fprop        | fp16, bf16          | 3×3, 5×5, 7×7; stride 1 or 2          |

* The `Depthwise` algorithm and its backend gate, `groups == C == K`.
  `depthwise_2d_toeplitz` is opt-in behind `HIPCONV_ENABLE_CDNA4_DW_2D_TOEPLITZ` and never
  wins the auto-pick even when built.
* CDNA 5 `direct` filters to 5×5, up from 4×4, on a row ring buffer.

### Changed

* Replaced the preprocessor architecture guard with feature guards at the call sites, and
  built every architecture in every configuration rather than only the one the build
  targets.
* Reworked the CDNA 5 `direct` inner loop: NHW folding, a Gray-code MFMA walk order (also
  enabled on CDNA 4), modulo LDS indexing in place of the prologue and the TDM zero
  writes, and bank-conflict removal on fprop and dgrad.
* Let spec layers declare their own directions and data type.

## v0.1.2 - 2026-07-24

### Changed

* Ship `.clang-format` with the snapshot so the consumer's format check applies hipconv's
  style, and adopt the pre-commit framework.

## v0.1.1 - 2026-07-22

### Changed

* Dropped references to an internal document from shipped comments.

## v0.1.0 - 2026-07-22

### Added

| Kernel          | Architecture     | Layer type       | Direction           | Data type                 | Filter, stride                                   |
|-----------------|------------------|------------------|---------------------|---------------------------|--------------------------------------------------|
| `pointwise`     | CDNA 3, 4, 5     | pointwise conv2d | fprop, dgrad, wgrad | fp16, bf16; dW fp32       | 1×1, stride 1                                    |
| `direct_l1`     | CDNA 4 (gfx950)  | dense conv2d     | fprop, dgrad        | fp16, bf16                | 2×2 … 5×5, stride 1                              |
| `direct`        | CDNA 4 (gfx950)  | dense conv2d     | fprop, dgrad        | fp16, bf16                | 1×1, 3×3 … 7×7; stride 1                         |
| `grouped`       | CDNA 4 (gfx950)  | grouped conv2d   | fprop, dgrad        | fp16, bf16, tf32          | 3×3, stride 1 or 2; 4/8/16/32 channels per group |
| `grouped_wgrad` | CDNA 4 (gfx950)  | grouped conv2d   | wgrad               | fp16, bf16, tf32; dW fp32 | 3×3, stride 1; 4/8/16/32 channels per group      |
| `direct`        | CDNA 5 (gfx1250) | dense conv2d     | fprop, dgrad        | fp16, bf16                | 1×1 … 4×4, stride 1                              |
| `grouped`       | CDNA 5 (gfx1250) | grouped conv2d   | fprop, dgrad        | fp16, bf16, tf32          | 3×3, stride 1 or 2; 4/8/16/32 channels per group |
| `grouped_wgrad` | CDNA 5 (gfx1250) | grouped conv2d   | wgrad               | fp16, bf16, tf32; dW fp32 | 3×3, stride 1; 4/8/16/32 channels per group      |

* `pointwise` is a hipBLASLt GEMM behind the `ConvKernel` interface, off by default.
  A library vendoring hipconv serves 1×1 through its own GEMM.
* The multi-architecture registry mapping a GFX name to an `ArchHandle` and a
  per-architecture algorithm list, the `ConvKernel` interface with its weighted throughput
  index, per-kernel configuration descriptors, the autoshard build that splits each kernel
  family across translation units, and CDNA 3 stub backends.
