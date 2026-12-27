
# Change Log for MIOpen

Full documentation for MIOpen is available [here](https://rocm.docs.amd.com/projects/MIOpen/en/latest/)

## (Unreleased) MIOpen 3.6.4 for ROCm 10.4.0

### Resolved Issues
* [BatchNorm] Fixed `miopenStatusUnknownError` from BatchNorm kernels that failed to compile at
  runtime when the host C++ standard library could not be parsed by the device compiler.
  Runtime-compiled kernels no longer include the host STL headers.
* [Conv] The NHWC Winograd solvers (`TransposedConv*Wino*`) now report the same `IsDynamic()` as
  the solver they wrap. They were skipped in the default `DYNAMIC_HYBRID` Find and in immediate
  mode when a problem was missing from the find-db (for example deterministic convolutions), which
  selected a 2-3 times slower GEMM or implicit-GEMM solver.
* [Pooling][BatchNorm] Fixed wrong results on gfx12 from 2D pooling (forward and backward) and
  BatchNorm forward inference when a launch exceeds the device's Y or Z workgroup limit (65536 on
  gfx120X, 65535 on gfx125X; [#15001](https://github.com/ROCm/rocm-libraries/issues/15001)).
* [DB] Fixed a SQLite kernel-cache shutdown use-after-free and network-filesystem detection
  for missing relative cache and database paths.
* [Numerics] Fixed missing CheckNumerics statistics and incorrect minimum and maximum values
  for same-sign, zero, infinity, and BF16 subnormal inputs. Limited GPU blocks per compute
  unit to reduce contention when collecting statistics. Empty tensors now skip allocation
  and GPU launch, and large element counts are no longer narrowed to `int`.
* [Pooling] Fixed 2D, ND, and naive pooling rejecting or misindexing some large tensors at kernel
  launch. Configurations whose launch exceeds HIP's 32-bit global work-size limit or 32-bit kernel
  indexing bounds are now skipped during solver selection and tuning so a legal configuration can
  be used when available.
* [Reduce] `miopenReduceTensor` now accepts unaligned device workspace slices, and
  `miopenGetReductionWorkspaceSize` includes 63 bytes of alignment slack. Query the workspace size
  before execution rather than reusing cached pre-change values.
* [RNN] Fixed padded ReLU, tanh, and GRU forward and backward-data execution staging unused
  cell-state buffers outside the workspace reserved for layout conversion.
* [Conv] Fixed `ConvHipDirectFwdFused` returning wrong values for a grouped convolution: its kernel
  ignored the group count. The solver is no longer applicable to grouped problems.
* [Convolution, Pooling] Fixed incorrect results for transposed Winograd convolution and backward pooling with padded channels-last strides.
  Explicit compilation prepares the fallback for padded Winograd before first use, and Find 2.0 saves it when attaching binaries.

### Added
* [DB] Added warnings for user kernel caches and find/performance databases on network filesystems.
* [RNN] Added BF16 support for ReLU, tanh, LSTM, and GRU using `miopenRNNdefault` on the rocBLAS
  backend across both legacy and sequence-descriptor APIs (inference, training forward, backward
  data, and backward weights), along with `rnnbfp16` and `rnn_seqbfp16` MIOpenDriver commands.
  Also enabled BF16 for 1D-3D `miopenOpTensor` and `miopenReduceTensor` (both with FP32 compute
  and `MIOPEN_USE_RNE_BFLOAT16` output rounding).
* [Tensor] Added the beta API `miopenGetTensorCastType`. A convolution on a tensor with a cast type
  fails with `miopenStatusUnsupportedOp` when hipDNN forwarding is on.
* [DB] Added validated gfx1150 find-db and perf-db files (`gfx115010`), so gfx1150 uses tuned
  solver selection and performance configs instead of untuned defaults.
* [Conv] Enabled Composable Kernel (CK) grouped convolution on gfx1170 and gfx1171 (`gfx117X`) when built with CK support for the target GPU.
* [GPU Support] Added initial MIOpen support for `gfx1251`, including legacy Composable Kernel
  tensor reduction and the grouped-convolution plugin. The bundled hipconv solver remains
  unsupported on `gfx1251`.

### Changed
* [Conv][Numerics] Migrated `ConvDepthwiseFwd3D` and CheckNumerics from legacy HIP BF16 types to `__hip_bfloat16`, without requiring disk HIP headers during HIPRTC compilation.
* MIOpen contributors now add individual changelog fragments for user-facing changes. A weekly bot PR consolidates them into the unreleased changelog, reducing conflicts between concurrent PRs.
* [hipDNN] hipDNN forwarding now runs grouped, depthwise and transposed convolution. The fused
  `miopenConvolutionBiasActivationForward` still fails for transposed convolution.
* [Conv] With hipDNN forwarding enabled, convolutions with `MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC` set now run on a deterministic hipDNN engine instead of being declined; calls still fail with `miopenStatusUnsupportedOp` when no deterministic engine can serve the problem.

## MIOpen 3.6.3 for ROCm 10.3.0

### Resolved Issues
* [Conv] Fixed an out-of-bounds shared-memory read in the CK depthwise forward and backward-data
  solvers (`ConvDepthwiseFwd2D`, `ConvDepthwiseBwdData2D`); LDS grows by up to 640 B for some instances.
* [MultiMarginLoss] Fixed incorrect results and HIP kernel launch failures on Windows caused by
  packing the `p` argument as a 32-bit `long` instead of the kernel's 64-bit integer.
* [Reduce] Fixed `miopenReduceTensor` returning inf, NaN or imprecise results above 1024 reduced
  elements per output when the compute type is wider than the input type (for example FP16 `AVG`
  with FP32 compute). The workspace size now follows the compute type: allocate the workspace with the
  size that `miopenGetReductionWorkspaceSize` returns.
* [Reduce] `miopenReduceTensor` now applies `alpha` and `beta` in the compute type in every
  reduction; they were converted to the input and output type first (a fractional INT8 `alpha` or
  `beta` became 0). The blend with the prior output is made in the compute type and rounded once.
* [Reduce] Fixed an out-of-bounds shared-memory read in warp-wise reductions that return indices,
  when the compute type has no built-in shuffle support (compute types other than FP32 and FP64, for
  example FP16). The results were not affected.
* [Conv] Fixed deterministic convolutions that reused the find-db record and the cached invokers
  of a non-deterministic call with the same problem. The deterministic call could return a stale
  time and, in one handle, run a non-deterministic split-K kernel. The find-db key now contains
  `_det` and the network config contains `det` when the deterministic attribute is set.
  Non-deterministic keys do not change, so existing find-db and perf-db records stay valid for
  non-deterministic calls. The shipped find-db has no `_det` records. Thus the first deterministic
  Find for each problem measures again, and the user waits for it. Deterministic immediate mode no
  longer reads the shipped find-db times. Those times can come from split-K > 1 kernels, so they
  do not apply to deterministic mode.
* [Conv] Added a `DET` suffix to the text perf-db key when the deterministic attribute is set, so
  deterministic tuning no longer overwrites default-mode user perf-db records. Default-mode keys
  and the SQLite perf-db schema do not change. Untuned deterministic runs no longer load shipped
  system or default-mode user perf-db configs and fall back to the perf-config picker or solver
  default until tuned in deterministic mode.
* [Conv] Fixed the 3D grouped backward-weights CK xdlops convolution solver skipping
  `valid_kernels[0]` during exhaustive tuning: the populate branch fell through instead of emitting
  the seeded first config, so GenericSearch began enumeration at `valid_kernels[1]` and the first
  applicable CK instance was never tuned.
* [Conv] Fixed deterministic-mode tuning of the 3D grouped backward-weights CK xdlops solver, which
  used an inverted `NextLinear` exit condition in `SetNextValue`: enumeration stopped after the
  first step, so an exhaustive Find tuned only the GenericSearch fallback config, and with exactly
  one applicable CK instance the enumeration never terminated.
* [RNN] Fixed an intermittent wrong forward output from the multi-stream LSTM path (bias, more than
  one layer, `seq_len` >= 32) caused by an unordered bias add and input GEMM on different streams.
* [Conv] Fixed incorrect gfx1200 backward-weights results for the bf16 problem
  `96-18-18-3x3-96-35-35-256`, pad 1, stride 2, by removing the Composable Kernel
  `DeviceGroupedConvBwdWeight_Wmma_CShuffleV3<96, 96, 96, 48, ...>` entry the system database
  served for it. That kernel returned a weight gradient with a relative error of about 0.306.
  The problem now uses the next recorded solver, `GemmWrwUniversal`.
* [Conv] Fixed wrong backward-weights results from `ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC`
  when a batch row read past N reaches 4 GiB. The fp16/bf16 kernels with filter padding read
  batch rows in packs of 4 or 8, and those rows wrapped back into the tensor through 32-bit
  offsets. Perf configs and problems that can wrap are now rejected.
* [Conv] On gfx950, `ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC` again accepts FP32 NCHW or
  NHWC activations up to 4 GiB (previously 2 GiB), and the FP32 gfx950 find-db rows removed by
  the 2 GiB bound are restored where the tuned config passes the new check. This restores
  ResNet-50/101 FP32 batch-1024 backward-weights speed. FP16/BF16 keep the 2 GiB bound, and so
  does the weight tensor in every case.
* [Conv] On gfx942, `ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC` now accepts FP32 NCHW or NHWC
  activations up to 4 GiB (previously 2 GiB), as on gfx950. The FP32 gfx942 (MI300X) find-db rows
  removed by the 2 GiB bound are restored where the tuned config passes the batch-padding check.
  This restores ResNet-50 FP32 batch-1024 backward-weights speed on MI300X. FP16/BF16 keep the
  2 GiB bound, and so does the weight tensor in every case.
* [Conv] Fixed convolution solution queries trusting the workspace size stored in the find-db.
  `miopenConvolution*GetSolution`, Hybrid and Fast Find, and TrustVerify now use the size the
  solver requires: Find checks the buffer against the workspace of the configuration that runs
  and reports the maximum, as `miopenConvolution*GetWorkSpaceSize` does. A stored size that was
  too small could make `miopenConvolution*Immediate` run with too little workspace. A stored size
  that was too large could make Find skip the best solver, and TrustVerify copied the wrong size
  into the user find-db. `miopenConvolution*GetSolution` reports the workspace of the
  configuration `miopenConvolution*Immediate` runs; for solvers whose workspace depends on the
  configuration (the CK grouped backward-weights solvers, `ConvHipConv`) this can be smaller than
  what `miopenConvolution*GetSolutionWorkspaceSize` returns, which covers every configuration.
* [Conv] Fixed wrong workspace sizes in the system find-dbs for gfx908, gfx90a (104 CU), gfx942,
  gfx950, gfx1100, gfx1102, gfx1151 and gfx1201, mostly for `GemmWrwUniversal`, the CK grouped
  solvers and `TransposedConvBinWinoRxS`. DBSync now checks the workspace stored in each
  find-db record.
* [FP8] Fixed wrong FP8 and BF8 results on gfx942 from a library built for several targets that
  include gfx950 or gfx12 ([#14375](https://github.com/ROCm/rocm-libraries/issues/14375)). The
  FP8 exponent bias was picked once at build time from `GPU_TARGETS`. MIOpen now picks it at run
  time from the device: the IEEE bias on gfx950 and gfx12, the FNUZ bias everywhere else.
* [Conv] Fixed HIP graph captures of convolutions failing with `hipErrorStreamCaptureInvalidated`
  after a find had skipped a naive solver for exceeding `MIOPEN_NAIVE_TIMEOUT` (#12121). Scratch
  held by a skipped evaluation is now released by a background thread as soon as its kernel
  finishes, rather than from a later kernel launch, so it is also released in workloads that only
  replay a captured graph.
* [Conv] Fixed the 2D grouped CK xdlops convolution solvers (forward/backward-data/backward-weights)
  skipping `valid_kernels[0]` during exhaustive tuning: `SetNextValue` returned the first config
  unseeded, so GenericSearch began enumeration at `valid_kernels[1]` and the first applicable CK
  instance was never tuned.
* [Conv] Fixed incorrect gfx1200 backward-weights results from Composable Kernel
  `DeviceGroupedConvBwdWeight_Xdl_CShuffleV3` wave32 instances by removing the gfx1200 system
  database entries that the CK host-side support check now rejects. Affected problems use the
  next recorded solver instead.
* [Conv] Fixed `miopenConvolutionForwardGetWorkSpaceSize` and its backward variants reporting no
  GEMM workspace for dilated convolutions. Find, given the reported size, dropped `GemmFwdRest`,
  so a dilated fp32 Conv1d on RDNA ran on the naive solver and failed with "No suitable algorithm
  was found" when the naive solver was disabled (#14965). Dilated GEMM workspace is now reported
  when GEMM is the only alternative to the naive solvers and the workspace fits in 85% of the
  device memory free at query time. Where another solver applies, it stays unreported, so Find
  does not also benchmark GEMM; larger requests stay unreported to avoid the out-of-memory
  failures that caused #6974. The memory limit also applies when a find-db record names a GEMM
  solver for a dilated problem (that workspace used to be reported whatever its size), and to the
  workspace `miopenFindSolutions` allocates when no workspace is preallocated, so it can now
  return GEMM solutions for dilated problems. When free memory cannot be read, no dilated GEMM
  workspace is reported.
* [BatchNorm] Fixed spatial `miopenBatchNormBackwardActivation` with an activation other than
  PASTHRU, RELU, CLIPPEDRELU or CLAMP, which ran the per-activation kernel, wrote `dscale` and
  `dbias` past their per-channel buffers, ignored the activation and returned success. It now
  returns `miopenStatusNotImplemented`.
* [Conv] Fixed the default kernel pick on gfx950 for FP16 and BF16 3D forward convolutions with
  input depth of at least 3 and input width of at least 256 (for example Wan VAE layers). A
  hard-coded rule in `ConvHipImplicitGemm3DGroupFwdXdlops` returned one fixed CK instance for
  these problems ahead of the AI heuristic, and Composable Kernel now accepts that instance for
  larger problems. The gfx950 rule is removed, so these problems use the AI heuristic.
* [BatchNorm] Fixed wrong `dx`, `dscale` and `dbias` in NCHW backward training without saved
  statistics when H*W is at least 4096 and not a multiple of 4. Also fixed BF16 conversion that
  ignored `MIOPEN_USE_RNE_BFLOAT16=OFF`, unsafe NHWC forward configurations and wave-width choice.
* [Conv] Fixed TF32 grouped CK convolutions (2D and 3D, all directions) silently running as FP32,
  about 2 times slower, when the CK perf config came from the user perf-db or a heuristic instead
  of an in-process search. TF32 is now taken from the problem.
* [Conv] Fixed `ConvHipConv` (hipconv v0.5.1) accepting layers it could not run: output sizes that
  overflow 32 bits and gfx950/gfx1250 layers near 2^31 tile, byte-span, grid or dW limits gave
  wrong output or failed to launch. They are now rejected, so Find picks another solver.
* [Build] Made the hipRTC kernel headers self-contained, so kernels that include `<type_traits>`,
  `<utility>` or `<initializer_list>` compile on Windows runtime-only ROCm stacks that have no host
  C++ standard library.

### Added
* [Conv] Added a gfx1250 system find-db and perf-db (`gfx1250100`), generated from exhaustive
  tuning results and checked with DBSync on gfx1250 hardware. The databases are installed with the
  other system databases, and `StaticFDBSync` checks them on gfx1250. A device that reports a
  target variant, such as `gfx1250-strict`, now loads its base architecture's system find-db and
  perf-db; user databases and kernel caches keep the full device name.
* [Conv] Added gfx1250 (`gfx1250`/`gfx1250-strict`) conv AI heuristic support on the precomputed
  config-tower runtime: TunaNet solver-selection and KTN candidate-selection model assets plus the
  precomputed config-embedding tables for the grouped xdlops forward, backward-data, and
  backward-weights solvers (2D and 3D).
* [Build] ROCm builds now enable `MIOPEN_ENABLE_HIPDNN_WRAPPER` by default. MIOpen is built as a
  thin public `libMIOpen.so` over the new `libMIOpen_private.so`; set it to `Off` for the previous
  single-library build. Programs that link a hand-written `-lMIOpen` need no change; only programs
  that use MIOpen's internal C++ symbols must also link `-lMIOpen_private`. See
  `docs/install/build-source.rst`.
* [hipDNN] Added experimental hipDNN forwarding of `miopenConvolutionForward`,
  `miopenConvolutionBackwardData`, `miopenConvolutionBackwardWeights` and
  `miopenConvolutionBiasActivationForward`. It is off by default and not intended for production
  use; enable it with `MIOPEN_HIPDNN_FORWARDING=1`. See `docs/how-to/use-hipdnn-forwarding.rst`.
* [hipDNN] Added the experimental `miopenGetLastForwardedError` API, which reports whether the last
  call failed in hipDNN.
* [hipDNN] Added `stderr` logging for hipDNN forwarding. See `docs/how-to/debug-log.rst`.
* [Conv] Added `ConvDirectDepthwiseFwd2D`, a direct 2D depthwise forward convolution solver for
  RDNA3, RDNA3.5 and RDNA4 (`gfx110X`, `gfx115X`, `gfx120X`). It covers fp16, bf16 and fp32 NCHW
  filters up to 7x7 and is selected through Find mode.
* [Conv] Enabled the CK depthwise backward-data solver `ConvDepthwiseBwdData2D` (fp16/bf16,
  stride-1 3x3/5x5/7x7) on RDNA wave32 GPUs (gfx11, gfx12) with a wave32 instance set,
  including a 3x3 112x112 tile.
* [DB] Added validated gfx1101 (Navi 32) find-db and perf-db files, so gfx1101 uses tuned
  solver selection and performance configs instead of untuned defaults.
* [Conv] Updated the bundled hipconv from v0.4.0 to v0.5.1. This adds `ConvHipConv` kernels for
  gfx950 (including `direct_flex`, dilated layers, conv3d, more filter shapes and layers past
  2 GiB) and wider filter coverage on gfx1250, and fixes wrong backward-weights results from the
  gfx950 `direct_wgrad` kernel when built with clang 23. See
  [`src/hipconv/CHANGELOG.md`](src/hipconv/CHANGELOG.md) for the full list.
* [Conv] Added `ConvHipImplicitGemmFma3dFwd`, a forward 3D convolution solver for RDNA (`gfx101X`,
  `gfx103X`, `gfx110X`, `gfx115X`, `gfx117X`, `gfx120X`). It is an implicit GEMM on plain FMA
  instructions, so it also runs on targets without WMMA, and covers fp32, fp16 and bf16, NCDHW and
  NDHWC, and grouped convolutions with at least 16 output channels per group. On gfx1151 it is
  3.6x to 6.8x faster than `GemmFwdRest` on fp32 3x3x3 convolutions and is selected through Find
  mode.
* [Conv] Added `ConvHipImplicitGemmFma2dFwd`, a forward 2D convolution solver for RDNA (`gfx101X`,
  `gfx103X`, `gfx110X`, `gfx115X`, `gfx117X`, `gfx120X`). It runs the `ConvHipImplicitGemmFma3dFwd`
  kernel with depth 1 and reads NCHW weights in place, so it needs no workspace, and covers fp32,
  fp16 and bf16, NCHW and NHWC, and grouped convolutions with at least 16 output channels per group.
  On gfx1151, for grouped dilated convolutions run without workspace, Find selects it over
  `ConvDirectNaiveConvFwd` in fp32 (7.7x to 17.8x faster) and over the CK grouped solver in fp16 and
  bf16 (1.0x to 2.2x faster).

### Changed
* [DB] Refreshed the system find-db and perf-db for gfx942, gfx950, gfx1100, gfx1151 and gfx1201
  from current exhaustive tuning results (gfx950 also takes the `ConvHipConv` v0.5 results). New
  results are merged per solver over the shipped entries, which are kept where they were recorded
  faster, where the shipped choice measured faster on hardware, or where DBSync rejects the new
  perf config. Each database passes DBSync on its architecture with a CI build of MIOpen and CK.
  Winograd solvers that were recorded under the direct algorithm now carry the Winograd algorithm.
* [Conv] The gfx942/gfx950 two-tower config-selection heuristic now ranks a shipped precomputed
  config-embedding table instead of running the per-candidate fdeep config tower at run time, then
  checks CK applicability lazily top-down; on a miss (no table, or nothing applicable) selection
  falls through to the solver's non-AI heuristic. The two-tower models for the grouped CK
  implicit-GEMM solvers (2D and 3D; forward, backward-data, backward-weights) are refreshed on
  current tuning data. Set `MIOPEN_DEBUG_AI_DISABLE_PRECOMPUTED_CONFIG_EMB=1` to disable the table
  and revert to the non-AI heuristic; set `MIOPEN_DEBUG_3D_CONV_IMPLICIT_GEMM_HIP_FWD_XDLOPS_HARDCODE=0`
  to skip the remaining gfx942 3D forward hard-coded kernel pick and use the AI heuristic.
* [Conv] On gfx942, `ConvHipImplicitGemm3DGroupFwdXdlops` now takes the default kernel for FP16
  and BF16 3D forward convolutions from the AI heuristic in all but one of the input and output
  channel ranges that had a hard-coded pick. Only the pick for ungrouped convolutions with at most
  32 input channels and fewer than 128 output channels remains, and it applies to 1x1 filters with
  no padding. On the problems the removed picks covered, the AI pick is closer to the tuned kernel
  more often than the removed pick was.
* [Conv] Refreshed the 2D and 3D TunaNet solver-selection heuristics for gfx942 and gfx950 to
  support the current solver set (including `ConvHipConv`, depthwise, and Winograd variants) and
  improve top-1 accuracy and time-regret across all four architecture/dimension combinations.
* [Conv] Enabled the 2D and 3D grouped forward CK xdlops solvers in deterministic mode. Forward
  never uses split-K, so these solvers are deterministic; previously, deterministic forward
  convolutions could only use the GEMM and naive solvers.
* [Conv] The AI performance-config picker again selects `ConvHipConv` configs on gfx950 for
  forward and backward-data convolutions, using a model retrained on hipconv v0.5 configurations.
  On gfx950 backward weights it uses a pick only if the score exceeds the default config's score
  by a margin. Otherwise it runs the default config. gfx1250 keeps the default config because the
  retrained model has no gfx1250 data.
* [DB] Windows installs now place the system find-db, perf-db, kernel-db and AI heuristic model
  files in `share\miopen\db`, the same location as Linux, instead of `bin`. MIOpen looks for them
  in `share\miopen\db` under the parent of the directory that holds `MIOpen.dll`.
  `MIOPEN_SYSTEM_DB_PATH` still overrides the location. A Windows build tree stages the same
  files under `build\share\miopen\db` instead of `build\bin`, so a `BUILD_DEV=OFF` build runs
  from the build tree without an install.
* [Conv] The bundled AI heuristic models (`*.tn.model` and `*.ktn.model`) are now Keras 3 exports
  for frugally-deep v0.21.0 or newer (fixes ROCm/rocm-libraries#889). Builds against
  frugally-deep 0.15.x instead install temporary Keras 2 copies of the same models. Configuring
  against frugally-deep 0.16 to 0.20 is an error because those versions can load neither set.
* [Conv] The `ConvHipConv` config version is now `v0.5`, so user perf-db records written with
  hipconv v0.4 are rejected and those layers run the default config until re-tuned.
* [Conv] `ConvHipConv` fp16 and bf16 backward weights now write dW directly in the weight type for
  the kernels that support it, instead of staging fp32 and casting. With
  `MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC` set, only kernels that accumulate into dW atomically
  are rejected.
* [Conv] The shipped LGBM heuristic files `lgbm_rank.bin` and `lgbm_pcfg.bin` are now stored in
  compact formats (2.0 MB and 6.1 MB, down from 5.5 MB and 46.6 MB), and the layer-2 perf-config
  models of 13 solvers are retrained on current tuning data. Files in the old format no longer
  load, so regenerate any custom system database directory that carries them.

### Removed
* [Conv] Stopped shipping the per-solver `{arch}_{solver}_kernel_config_encoder.tn.model` files; the
  precomputed config-embedding table replaces the live config tower, so the config encoder is no
  longer loaded at run time.
* Removed the unused `miopenOperatorDescriptor` type from `miopen.h` (source-level only, ABI-neutral).
* Removed `miopenAlphaBetaCase_t` and its unprefixed enumerators `DEFAULT`, `SCALE`, `BILINEAR` and `ERROR_STATE` from `miopen.h` (source-level only, ABI-neutral).
* Removed the `MIOPEN_FP8_IEEE_EXPONENT_BIAS` CMake option and its `config.h` define. The FP8
  exponent bias now follows the device at run time.

### Optimized
* [Conv] Restored gfx1200 backward-weights performance that #13697 gave up when it removed the
  Composable Kernel entries invalidated by #13373 from 838 find-db keys. 835 of those problems were
  re-tuned on gfx1200, and the 475 whose config verifies on a fresh-process replay and beats the
  post-#13697 pick by at least 5 percent are back in the system database, for a geomean 2.64x and
  up to 50x over the GEMM and Winograd fallbacks. Every restored perf config carries an explicit
  split_k instead of auto split-K, so no entry depends on a runtime occupancy query that differs
  between builds.
* [Conv] Sped up convolution solution queries (`miopenConvolution*GetSolution`,
  `GetSolutionCount`, `GetWorkSpaceSize` and Find). The run configuration is resolved only for
  solvers whose workspace depends on it, and the CK grouped solvers keep per-process caches of
  their instance lists, applicability answers and default backward-weights configurations. The
  LGBM perf-config picker remembers its ranking per problem. `MIOPEN_DEBUG_CK_PROBLEM_CACHE=0`
  turns off the per-problem CK caches.
* [Conv] Skip a naive convolution solver before building and launching it when a run-time lower
  bound already exceeds its existing find timeout budget. This prevents work that the timeout
  would abandon from continuing on the GPU and slowing the next call. The bound counts only the
  filter taps that read inside the input and assumes the naive kernel reaches at most 10 percent of
  the device's fp32 FMA peak. While the bound is on, Find also leaves a naive solver out of its
  parallel precompile when another solver is available, and builds it only if it is evaluated. Set
  ``MIOPEN_NAIVE_BOUND_SKIP=0`` to disable the shortcut and precompile naive solvers as before.
* [Conv] Creating a convolution or GEMM descriptor no longer draws from `std::random_device`. On
  CPUs where `RDSEED` often reports no entropy available, each draw cost tens of microseconds, so
  applications that create a convolution descriptor per call paid it on every convolution.
* [Conv] Restored gfx1201 backward-data performance that the removal of invalid CK entries from the
  gfx1201 system database (#12088) had cost. 117 split-K problems were re-tuned on gfx1201 with an
  exhaustive search restricted to `ConvHipImplicitGemmGroupBwdXdlops`, and their find-db and
  perf-db entries are back. Without them these problems ran a fallback such as `GemmBwdRest`, a
  median 6.15 times slower and up to 69.5 times slower.
* [Conv] Sped up split-K candidate selection for the CK grouped convolution solvers. One CK
  instance list and a type-string index are kept per device-op type, instead of rebuilding the list
  and scanning it for every kernel and split-K pair.

## MIOpen 3.6.2 for ROCm 10.2.0

### Resolved Issues
* [Reduce] Fixed `miopenReduceTensor` silently truncating tensor lengths, strides, element counts
  and byte spans above INT32_MAX, and single reductions of about 2^30 or more fp16, bf16 or int8
  elements, which produced incorrect results. Such tensors are now rejected with
  `miopenStatusBadParm`.
* [Conv] Fixed a `ConvHipConv` crash on gfx1250 for grouped convolutions with more than
  65535 group-batch tiles, and an LDS race in its gfx1250 direct kernel
  (hipconv v0.3.2).
* [Conv] Fixed `ConvHipConv` losing its tuned config on a perf-db reload, which could fail
  execution with "not enough workspace for direct kernel" after an exhaustive Find. Records
  now carry the hipconv minor version, and records from another version are discarded.
* [Conv] Fixed incorrect backward-weights results from the `ConvHipConv` gfx950 direct kernel
  for configurations with `waves_q == 1`, where the LDS staging tile was reused across filter
  positions without cross-lane ordering.
* [Conv] Fixed up to 8x slower `ConvHipConv` `direct`, `direct_l1` and `direct_wgrad` kernels
  under ROCm 10.1's full AMDGCN link-time optimization default by building the hipconv device
  targets with `-fno-offload-lto`.
* [Conv] Fixed a multi-node data-parallel training throughput regression on gfx942 by excluding
  the backward-pass GEMM solvers for single-group 1x1 stride-1 pad-0 NHWC convolutions with a
  batch size below 4.
* [Conv] Fixed invalid Composable Kernel (CK) perf-config entries in the gfx1201 and gfx1100
  system databases that MIOpen could not resolve, which caused a fallback to untuned defaults.
* [BatchNorm] Fixed just-in-time compilation failures for the batch normalization kernels on
  non-GFX9 targets by restricting the Welford reduction's DPP inline assembly to GFX9 instead
  of a per-architecture denylist.
* Fixed an out-of-bounds write in `miopenLoadSolution` when a serialized solution carries more
  than three kernel work dimensions; such solutions are now rejected.
* Fixed a `uint64_t` typedef conflict between `miopen_cstdint.hpp` and the system `<stdint.h>`
  that broke runtime kernel compilation on LP64 Linux.
* [Conv] Fixed `TransposedConvWinoRageRxS<2,3>` being unreachable: it was registered in the solver registry and explicitly instantiated but missing from both Find solver lists, so it could never be enumerated or selected for NHWC convolutions.

### Added
* [Conv] Added gfx950 depthwise backward-weights (fp16/bf16) and gfx1250 depthwise
  kernels to the `ConvHipConv` solver (hipconv v0.3.1).
* [Conv] Added gfx950 patch-embedding kernels (fp16/bf16), gfx950 TF32 kernels for dense
  and depthwise forward/backward-data and dense backward-weights, and gfx1250 depthwise
  backward-weights kernels (fp16/bf16) to the `ConvHipConv` solver (hipconv v0.3.2).
* [Conv] Added a gfx1250 dense backward-weights kernel (fp16/bf16) to the `ConvHipConv`
  solver (hipconv v0.4.0).
* [Conv] Added NHWC (channel-last) support to the GEMM convolution solvers, together with the
  im2col and col2im kernels the layout requires.
* [Conv] Added cross-architecture AI heuristics for immediate mode (`MIOPEN_FIND_MODE=2`): a
  LightGBM ranker selects the solver and a per-solver model selects its performance config,
  extending data-driven selection to the Navi architectures.
* [Conv] Added the missing 3x3 stride-1 pad-1 tile-28 CK depthwise backward-data instance.

### Changed
* [Reduce] `miopenGetReductionWorkspaceSize` and `miopenGetReductionIndicesSize` now reject tensors
  of rank greater than 6, matching `miopenReduceTensor`.
* [Reduce] Invalid arguments to the reduction API (mismatched descriptors, unsupported types,
  undersized workspace or indices buffers) now return `miopenStatusBadParm` instead of
  `miopenStatusUnknownError`.
* [Conv] `ConvHipConv` is held out of the AI performance-config picker and uses its own default
  config until the model is retrained against the current hipconv config vocabulary.
* [Conv] Large forward and backward-data convolutions are no longer gated off CK by tensor byte
  span. The 32-bit byte-offset overflow that motivated the gate is fixed in CK itself, so these
  problems can again use the faster int32 CK instances.
* [Conv] Relaxed the ASM-GTC NHWC large-tensor guard for forward and backward-data. Those kernels address a full 4 GiB window per dispatch slice and advance the base pointer per batch-split, so the input and output bounds were redundant; what remains is a bound on the per-group weight size. Backward-weights keeps the stricter int32 bound, because 292 of its 900 kernels ignore the batch-split dimension (#11805). This restores 8,978 forward and backward-data entries across the six system find-databases that the guard's first revision removed.

### Optimized
* [Conv] Optimized the `ConvDirectNaiveConv` solver with per-direction kernel files, float
  accumulators for fp32/fp16/bf16 inputs, spatial tiling and a bfloat16 path, for 2-35x
  speedups on representative model shapes.
* Optimized the kernel cache by reusing cached database connections instead of opening and
  closing SQLite on every binary load or store.

### Removed
* [Conv] Removed gfx803 convolution solver `ConvBinWinogradRxSFused` and its kernel sources.
* [Conv] Removed the gfx803 code paths and kernel sources from `ConvBinWinograd3x3U` and `ConvBinWinogradRxS`.
* [Conv] Removed the gfx803 find-database files.

## MIOpen 3.6.1 for ROCm 10.1.0

### Resolved Issues
* [Conv] Fixed silently incorrect results from the grouped backward-weights CK xdlops solver when a tensor's element extent exceeds INT_MAX but its individual lengths and strides still fit int32; such problems now use a large-tensor (int64) CK instance instead of overflowing int32 indexing.
* [Conv] Fixed a HIPRTC compilation failure in the ConvDepthwiseFwd3D (gfx942/gfx950) FP16/BFP16 solver.
* [BatchNorm] Fixed MIOpen#3900 by implementing Welford's algorithm in FwdTrainSpatial variant 1
* [Conv] Fixed a batch-split miscalculation that produced incorrect results for large backward-weights (WrW) tensors.
* [Conv] Fixed a convolution failure on XNACK-unsupported gfx9 APUs (gfx902, gfx909, gfx90c).
* [BatchNorm] Fixed a device heap-buffer-overflow in the forward spatial `FinalMeanVariance` kernel.
* [Conv] Fixed incorrect `SetNextValue` polarity in deterministic mode for the grouped backward-data and backward-weights CK solvers.
* [LRN][LayerNorm] Fixed grid alignment and out-of-bounds thread access on gfx1250.
* [Conv] Removed stale gfx950 grouped backward-weights SystemDB entries that caused suboptimal solver selection.
* [Conv][Windows] Fixed system-database path resolution to use the MIOpen module location.
* [Conv] Fixed system-database fallback so certain gfx942 machines resolve to a usable tuned database.
* Fixed JSON performance logs (`MIOPEN_PERFORMANCE_LOGS`) dropping the last solver evaluated during Find, so naive convolution solvers are no longer omitted.
* Fixed a build failure when compiling against GCC 15's libstdc++ under C++20.

### Added

* Added support for building kernels with debug symbols. Set `MIOPEN_DEBUG_SYMBOLS_KERNEL=1` to add debug symbols.
* [BatchNorm] Implements Welford's algorithm for calculating variance in FwdTrainSpatial variant 1
* [RNN] Added a fused single-layer LSTM forward-inference kernel, gated behind `MIOPEN_DEBUG_RNN_FUSED_INFERENCE` (disabled by default).
* [Conv] Added a naive reference kernel enabling 3D INT8 forward convolution.
* [Conv] Added the `ConvHipConv` solver backed by vendored hipconv kernels.
* [Conv] Added float8 vector type support and deduplicated the shared math kernels.
* [Conv] Added validated gfx1151 and gfx1200 (Navi) SystemDBs so immediate-mode lookups use tuned entries instead of generic heuristics.
* [Conv] Added `MIOPEN_DEBUG_DISABLE_SYSTEM_DB` and `MIOPEN_DEBUG_DISABLE_USER_DB` runtime environment variables to disable the system and user databases.
* [Conv] Enabled Composable Kernel (CK) depthwise convolution on RDNA wave32 GPUs.

### Changed
* [Conv] Pruned ASM-GTC NHWC entries from the gfx908, gfx90a, gfx942, and gfx950 system find-databases for shapes the new large-tensor guard rejects, so immediate-mode lookups no longer resolve to a solver that is gated off at runtime. This removes 12,907 entries across the six databases, 4,668 of them rank-1, and empties 81 keys.
* [Conv] Enabled the Winograd Rage RxS f2x3 solver on gfx950 and updated the gfx942 kernels to v4_6_1/v4_9_1.
* [Conv] Updated the 3D AI heuristics (solver selection) for gfx942 and gfx950.

### Optimized
* [Conv] Use a single GEMM for point (1x1) output convolutions in all three directions (forward, backward-data, and backward-weights) for both 2D and 3D.
* [Conv] Optimized the naive backward-data convolution kernel by widening its work group to 1024 threads.

### Removed
* Removed disabled convolution solver `ConvCkIgemmFwdV6r1DlopsNchw`.
* Removed disabled convolution solver `ConvHipImplicitGemmBwdDataV1R1Xdlops`.
* Removed disabled convolution solver `ConvHipImplicitGemmBwdDataV4R1`.

## MIOpen 3.6.0 for ROCm 10.0.0
### Added
* [Conv] Added gfx950 (MI350X/MI355X) 7x7 depthwise forward and backward-data convolution support (fp16/bf16), fixing a slow fallback-to-naive-kernel regression in ConvNeXt-style depthwise convolutions.

### Changed
* [Conv] Restored gfx12x support in the Winograd Rage solver, recovering performance that regressed when earlier gfx12 support was reverted.
* [Conv] Refreshed the gfx1100, gfx1102, and gfx1201 (Navi) SystemDBs with updated tuned find/perf-database entries.
* [Conv] Refreshed the gfx950 SystemDB with additional tuned entries to cover more models.
* [Conv] Naive convolution solvers are now time-bounded during find when a non-naive solver has already succeeded. The warmup run is launched on a separate stream with a budget of 3x the best non-naive time; if it exceeds this budget the solver is skipped. Set `MIOPEN_NAIVE_TIMEOUT=0` to disable this behavior.

### Resolved Issues
* [BatchNorm] Fixed an off-by-stride indexing bug in the backward CalcStats mean/variance remainder loop that caused a ~1% systematic bias in NCHW batch normalization backward results.
* [Conv][gfx1250] Fixed an integer overflow in tensor operation kernels for large allocations that could cause memory access faults.
* [Conv] Fixed a naive convolution solver failure mode where a global work size of 2^32 or more work-items silently failed to launch and left a stale HIP error visible after Find returned success; such launches are now rejected up front.

### Removed
* Removed the OpenCL (OCL) backend; MIOpen now supports the HIP backend only.

## MIOpen 3.5.2 for ROCm 7.14.0
### Added
* Added an informational log when the Composable Kernel (CK) dynamic library is loaded.
* [Conv] Added a gfx950 (MI350X/MI355X) SystemDB, so gfx950 runs use tuned find/perf-database entries instead of falling back to runtime tuning on every invocation.
* [Conv] Added initial gfx1250 architecture support.
* Added JSON-formatted performance logs (`MIOPEN_PERFORMANCE_LOGS`) for convolution driver commands, replacing ad hoc text logs to simplify parsing kernel names and execution times.

### Changed
* [Conv] Load the Composable Kernel (CK) dynamic library during handle creation (`miopenCreate`) instead of on first CK use, so the one-time library-load cost is paid at a predictable setup point rather than as an unpredictable mid-run stall.
* [Conv] Refreshed the gfx942 SystemDB with updated tuned entries from recent perf-eval runs.
* [Conv] Refined the 2D AI heuristics (Tunanet solver selection and kernel-tuning-network candidate ranking) with feature-engineered inputs for gfx942 and gfx950, improving selection for grouped implicit-GEMM convolutions.

### Resolved Issues
* [RNN] Fix RNN workspace tensor descriptor int overflow
* [Conv] Enabled grouped Composable Kernel (CK) xdlops fwd, bwd, and wrw convolution (2D and 3D) for tensors whose strides exceed the int32 range.
* [Conv] Gated the unmaintained ASM-GTC NHWC solvers (`ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC`, `ConvAsmImplicitGemmGTCDynamicBwdXdlopsNHWC` and `ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC`) off tensors whose size in bytes exceeds the int32 addressable range, preventing them from being selected and silently returning incorrect results on large convolutions.
* [Conv] Fixed `miopenStatusInternalError` thrown by Find on depthwise NHWC grouped convolutions under `MIOPEN_FIND_MODE=NORMAL`.
* Fixed a thread-safety issue where concurrent access to the AI-heuristic model caches was not guarded by a mutex.
* [Conv] Fixed Composable Kernel (CK) grouped-convolution solvers not always being registered in host code.
* [Conv][gfx1250] Fixed a legacy CK buffer resource descriptor issue.
* [Conv] Removed stale gfx942 SystemDB entries that incorrectly recorded the naive convolution solver as fastest, allowing the correct (non-naive) solver to be selected.
* [Softmax] Fixed a NaN result when `beta=0`.
* [BatchNorm] Fixed a cross-channel vectorized memory access bug in the backward spatial variant 1 kernel.
* [Conv] Fixed a use-after-free of `kernel_id` in `InitInvokerFactoryNCHW`.
* Fixed a kernarg corruption bug in the SoftMarginLoss forward reduce kernel.
* Fixed a build failure when compiling with `MIOPEN_ENABLE_AI_KERNEL_TUNING=OFF`.
* Fixed the install RPATH for `MIOpenDriver` and Composable Kernel (CK) backend libraries.
* Fixed a dangling lambda capture that could cause a segfault at `MIOPEN_LOG_LEVEL=6`.
* [Windows] Enabled long-path support for `addkernels`.

### Removed
* Removed OpenCL solver `ConvOclDirectFwd1x1`.
* Removed OpenCL convolution solver `conv_ocl_dir2Dfwdgen`.
* Removed OpenCL solvers `ConvOclBwdWrW1x1` and `ConvOclBwdWrW2`.
* Removed OpenCL solvers `OpTensorLeadingOnes` and `Op5dTensorGeneric` (replaced by HIP equivalents).

## MIOpen 3.5.1 for ROCm 7.13.0
### Added
* Added `MIOPEN_LOG_BUFFER_SIZE` option: when set to non-zero, dumps recent MIOpen logs to file on error.
* [Conv] Added `ConvDepthwiseFwd3D` solver for optimizing specific 3D depthwise convolutions.
* [Conv] Added NHWC layout support for Winograd convolution solvers.
* [Conv] Added regular GEMM solver support for Conv3D forward and backward-data with 1x1x1 filters.
* [Conv] Added configurable problem size threshold (`MIOPEN_CONV_DIRECT_MAX_SIZE`) for direct solver.
* [Softmax] Added tuning support via Generic Search.

### Changed
* [Conv] Improved default kernel selection for Composable Kernel (CK) convolution solvers with ranked shortlists.
* [Conv] Split CK grouped convolution kernels into per-architecture runtime-loaded dynamic libraries.

### Optimized
* Optimized transpose operations with tiled and vectorized variants for NCHW/NHWC conversions.
* [BatchNorm] Optimized batchnorm reduction using warp shuffle intrinsics.
* [Conv] Added heuristic filtering of slow GEMM solver configurations during tuning.

### Deprecated
* [Conv] Deprecated CK non-grouped convolution forward and backward solvers.
* Deprecated `miopenConvolutionBackwardBias`: the underlying OpenCL kernel (`MIOpenConvBwdBias.cl`) has been removed. The function now returns `miopenStatusNotImplemented` and will be removed in a future release.

### Removed
* Removed GraphAPI experimental feature and related code

### Resolved issues
* [Conv] Fixed Winograd Fury grouped convolution correctness on gfx12 when G > 1.
* [Conv] Fixed bf16 WrW convolution precision loss in inter-batch accumulation.
* [Conv] Fixed GPU memory fault in Winograd v3.0 WrW solver for large tensor shapes.
* Fixed BF16 `abs` function precision error caused by unnecessary cast through FP16.
* Fixed pooling kernel runtime compilation failure.
* Fixed gfx1151 inline assembly compilation errors in batchnorm kernels.
* Fixed use-after-free in HIPOCProgram binary loading.

## MIOpen 3.5.1 for ROCm 7.12.0
### Added
* [Conv] Enabled gfx1103 (Phoenix).
* [Conv] Enabled CK wrw and bwd solvers with split-k disabled in deterministic mode.
* [Conv] Added `ConvDepthwiseFwd2D` solver for optimizing specific depthwise convolutions.

## MIOpen 3.5.1 for ROCm 7.11.0
### Added
* [BatchNorm] Added V3 batch normalization API with separate running statistics buffers (prevResultRunningMean/Variance and nextResultRunningMean/Variance)
* [BatchNorm] New API entry-points `miopenBatchNormalizationForwardInferenceInvVariance` and
  `miopenBatchNormForwardInferenceActivationInvVariance` to support hipDNN.
* [Conv] Added initial Composable Kernel (CK) support for RDNA3.X and RDNA4

### Changed
* Ported additional OCL kernels to HIP

### Optimized
* Added `MIOPEN_SEARCH_CUTOFF` option which can reduce tuning times by skipping slow solvers and kernels
* [Conv] Improved 3D solver selection and kernel tuning heuristics for gfx942 and gfx950
* [Conv] Removed obsolete explicit gemm solver VRAM limit

### Resolved issues
* Fixed calculation of workspace size for fusions when tuning is done
* Fixed RoPE error tolerance issue for bf16
* Quieted some harmless workspace warnings that could be emitted in immediate mode
* Fixed runtime kernel compilation issues for TheRock
* Fixed Windows Conv2d GPU timeout issue
* Fixed solver selection bug caused by incorrect handling of unpacked tensors
* [Conv] Fixed parsing of CK type strings for 3D heuristics

## MIOpen 3.5.1 for ROCm 7.2.0
### Changed
* Ported several OCL kernels to HIP
* Improved user DB file locking to better handle network storage

### Optimized
* [Conv] Improve Composable Kernel (CK) kernel selection during tuning.
* Added 3D heuristics for gfx950
* [Conv] Added Winograd Fury 4.6.0 for gfx12 for improved convolution performance
* Added optional timestamps to MIOpen logging
* Added option to log when MIOpen starts and finishes tuning
* Improved performance for MIOpen check numerics capabilities

### Resolved issues
* Addressed an issue in the stride adjustment logic for ASM (MISA) kernels when the output dimension is one
* Fixed an issue with the CK bwd solver applicability checks when deterministic is set
* [BatchNorm] Fixed issue where batchnorm tuning would give incorrect results
* Fixed issue where generic search was not providing sufficient warm-up for some kernels

## MIOpen 3.5.1 for ROCm 7.1.0
### Added

* Added a new trust verify find mode.
* Ported Op4dTensorLite kernel from OpenCL to HIP.
* Implemented a generic HIP kernel for backwards layer normalization.
* [BatchNorm] Enabled tuning using `miopenSetTuningPolicy`.

### Changed

* Kernel DBs moved from Git LFS to DVC (Data Version Control).

### Optimized

* [Conv] Enabled Composable Kernel (CK) implicit gemms on gfx950.

### Resolved issues

* [BatchNorm] Fixed a bug for the NHWC layout when a variant was not applicable.
* Fixed a bug that caused a zero-size LDS array to be defined on Navi.

## MIOpen 3.5.0 for ROCm 7.0.0
### Added
* [Conv] Added misa kernels for gfx950
* [Conv] Enabled split_k support for CK backward data solvers (2D)
* Added grouped convolution + activation fusion
* Added grouped convolution + bias + activation fusion
* [BatchNorm] Enabled NHWC in OpenCL
* Composable Kernel (CK) can now be built inline as part of MIOpen
* Changed to using median value with outliers removed when deciding on the best solution to run
* [Conv] Enabled CK wrw solver on gfx950 for bf16 datatype
* [Conv] Updated igemm asm solver

### Optimized
* [BatchNorm] Optimized NHWC OpenCL kernels and improved heuristics
* [RNN] Dynamic algorithm optimization
* [Conv] Eliminated redundant clearing of output buffers
* [RNN] Updated selection heuristics
* Updated tuning for MI300

### Resolved issues
* Fixed a segmentation fault when user specifies workspace smaller than what is required
* Fixed a layout calculation logic error that returned incorrect results and enabled less restrictive layout selection
* Fixed memory access faults in misa kernels due to out-of-bounds memory usage
* Fixed incorrect stride calculation in misa solvers
* Fixed performance drop on gfx950 due to transpose kernel use
* Fixed memory access fault caused by not allocating enough workspace
* Fixed a name typo that caused kernel mismatches and long startup times


## MIOpen 3.4.0 for ROCm 6.4.0
### Added

* [Conv] Enabled tuning through the `miopenSetConvolutionFindMode` API
* [RNN] Added the new algorithm type `miopenRNNroundedDynamic` for LSTM
* [TunaNet] Enabled NHWC for MI300
* [BatchNorm] Enabled broad support for NHWC
* [BatchNorm] Enabled tuning through MIOPEN_FIND_ENFORCE
### Optimized
* Updated KernelTuningNet for CK solvers
* NHWC Batchnorm

### Resolved issues

* Fixed tuning timing results
* Accuracy for ASM solvers


## MIOpen 3.3.0 for ROCm 6.3.0
### Added

* [RNN] LSTM fwd
* [Mha] Mask is added for Forward pass
* [GLU] Gated Linear Unit (this is an experimental feature)
* [PReLU] Implemented PReLU bwd (this is an experimental feature)
### Optimized

- MI300 TunaNet Update: CK FWD and WRW Solvers Updated
### Resolved issues

- Fixed unset stream when calling `hipMemsetAsync`
- Fixed a memory leak issue caused by an incorrect transpose in find 2.0 (see PR #3285 on GitHub)
- Fixed a `memcopy` data race by replacing `hipMemcpy` with `hipMemcpyWithStream`


## MIOpen 3.2.0 for ROCm 6.2.0
### Added
- [Conv] bilinear (alpha beta) solvers
- [Conv] enable bf16 for ck-based solvers
- [Conv] Add split_k tuning to 2d wrw ck-based solver
- [MHA] graph API fp8 fwd
- [RNN] multi-stream as default solution.
- TunaNetv2.0 for MI300
- Added adam and amp adam optimizer
### Fixed
- Memory access fault caused by GemmBwdRest
- Context configuration in GetWorkSpaceSize
- Fixes to support huge tensors

### Performance
- Find: Improve precision of benchmarking

## MIOpen 3.1.0 for ROCm 6.1.0
### Added
- CK-based 2d/3d convolution solvers to support nchw/ncdhw layout
- Fused solver for Fwd Convolution with Residual, Bias and activation
- AI Based Parameter Prediction Model for conv_hip_igemm_group_fwd_xdlops Solver
- Forward, backward data and backward weight convolution solver with fp8/bfp8
- check for packed tensors for convolution solvers
- Integrate CK's layer norm
- Combine gtests into single binary
### Fixed
- fix for backward passes bwd/wrw for CK group conv 3d
- Fixed out-of-bounds memory access : ConvOclDirectFwdGen
- fixed build failure due to hipRTC
### Changed
- Standardize workspace abstraction
- Use split CK libraries
### Removed
- clamping to MAX from CastTensor used in Bwd and WrW convolution

## MIOpen 3.0.0 for ROCm 6.0.0
- This release adds 3D convolution, enablement of fp8 convolution, NHWC batch norm, RNN padding support. It also removes
INI8x4 support and fix minor issues and bugs.
### Notes
### Added
- 3D forward convolution solver with non-packed input tensors
- 3D group backward weight convolution solver
- 3D group backward data convolution solver
- 3D group forward convolution solver
- winograd fury convolution support
- NHWC Batchnorm support
- RNN padding and SeqTensorDescriptor
- FP8 and BFP8 convolution enablement
### Fixed
- transposed convolutions
- issue with parameter truncation for CK solvers
### Changed
- Ck kernels invocation refactoring
- Replace miopen::ProblemDescription with conv::ProblemDescription
### Removed
- Remove INT8x4 support
- Remove target ids from kdb args

## MIOpen 2.21.0 for ROCm 5.7.0
### Added
- AI Heuristic for Immediate Mode Fallback
- CK group forward convolution integration
- additional tunings into performance database
### Fixed
- [HOTFIX] Workaround for HIP iGEMM in buffer_load_max_length
### Changed
- Update fdb data to use solver keys [MI100][MI200]

## MIOpen 2.20.0 for ROCm 5.6.0
### Added
- AI Based Heuristic for Kernel Parameter Prediction
- LSTM multi-stream solver
### Fixed
- Tuning fails for ResNet50
- FP16 precision issues in pooling
- Winograd kernel failure
- Perf DB updates for gfx908 and gfx90a

## MIOpen 2.19.0 for ROCm 5.5.0
### Added
- ROCm 5.5 support for gfx1101 (Navi32)
### Changed
- Tuning results for MLIR on ROCm 5.5
- Bumping MLIR commit to 5.5.0 release tag
### Fixed
- Fix 3d convolution Host API bug
- [HOTFIX][MI200][FP16] Disabled ConvHipImplicitGemmBwdXdlops when FP16_ALT is required. 

## MIOpen 2.16.0 for ROCm 5.1.1
### Notes
- This release includes enhanced support for MI210 and MI250 along with various other improvements.
- This release consists of various bug fixes and performance improvements
### Added
- Improved support for Navi21
- Performance improvements via performance database updates
### Fixed
- various issues in convolution kernels specific to certain ASICs
- an accuracy issue in reduction kernels
- an accuracy issue in Batchnormalization kernels

## MIOpen 2.14.0 for ROCm 4.5.2
### Notes
- This release consists of various bug fixes and performance improvements
### Added
- Improved support for Navi21
- Performance improvements via performance database updates
### Fixed
- various issues in convolution kernels specific to certain ASICs
- an accuracy issue in reduction kernels
- an accuracy issue in Batchnormalization kernels

## MIOpen 2.12.0 for ROCm 4.3.1
### Notes
- This release includes support for Navi21 and various other bug fixes and performance improvements
### Added
- MIOpen now supports Navi21!! (via MIOpen PRs 973, 780, 764, 740, 739, 677, 660, 653, 493, 498)
- Updated the performance data for new kernel versions
- Improved MIOpen build time by splitting large kernel header files
### Fixed
- a correctness issue with ImplicitGemm algorithm
- an issue in reduction kernels for padded tensors
- Various other bug fixes and performance improvements

## MIOpen 2.11.0 for ROCm 4.2.0
- This release contains various bug fixes and performance improvements.
### Added
- Updates for Target ID features in ROCm stack
### Fixed
- Various bug for MIOpenGEMM on the OpenCL backend
- Various bug in 3x3 assembly kernels
- Correctness fix in Batchnorm kernels

## MIOpen 2.10.0 for ROCm 4.1.0
### Notes
- This release contains new reduction operations, Winograd algorithm performance improvements as well as bug fixes. Various host side performance improvements have been added as well.
### Added
- a GPU reference kernel implementation for faster testing.
- TargetID support for new AMD GPU architectures.
- Implementation of four additional generic tensor reduction operations (AVG, AMAX, NORM1, NORM2).
- support for AMD Code Object V4.
- various host side improvements for better find and tuning performance.
### Fixed
- a bug where Batchnorm would give incorrect results when the product of image height and image width is not a factor of four.

## MIOpen 2.9.0 for ROCm 4.0.0
### Notes
- This release contains implicit GEMM algorithm performance updates and bug fixes. Additional performance improvements have been implemented for batch normalization.
### Added
- new assembly implicit GEMM kernels
- batch normalization optimizations
- missing tunings from 2.8.0 release cycle
### Fixed
- issue where miopen-hip backend install would not search for rocBLAS dependency
### Removed
- deprecated implicit GEMM xDLOPs solvers
- incorrect error messages from implicit GEMM solvers
- Disabled ConvAsmBwdWrW3x3 solver for stride > 1 cases
- Disabled bidirectional multi-pass Winograd kernels due to stability issues

## MIOpen 2.8.0 for ROCm 3.9.0
### Notes
- This release provides additional bug fixes and support for embedded build using MIOpen as a static library.
### Added
- cmake flag for embedding system databases when building a static library
- a way to disable building MIOpenDriver when building a static library
- CC compiler detection in ROCm environment
### Fixed
- workspace size calculation for GEMM group convolutions
- performance regression for M/N
- issue with faulty compiler option
- typo in components dependency variable in CMakeLists.txt
- issues with COMgr backed online compilation for HIP kernels
### Known issues
- This release may show warnings for "obsolete configs" in the performance database. This can be fixed by rerunning tuning on a specfic network; [see tuning documentation](https://ROCm.github.io/MIOpen/doc/html/perfdatabase.html#miopen-find-enforce)

## MIOpen 2.7.0 for ROCm 3.8.0
- This release contains a new reduction API; see [API documentation](https://ROCm.github.io/MIOpen/doc/html/apireference.html) for more information. Additional features for embedded builds have been added, and further support for 3D convolutional networks.
### Added
- additional tunings into performance database
- general reduction API
- cmake flag for embedding binary database into a static MIOpen build
- cmake flag for embedding system find-db text files into static MIOpen build
### Fixed
- issue with GEMM workspace size calculation for backwards data convolutions [#381](https://github.com/ROCm/MIOpen/issues/381)
- issue with 3D pooling indexing [#365](https://github.com/ROCm/MIOpen/issues/365)

## MIOpen 2.6.0 for ROCm 3.7.0
### Notes
- This release contains convolution performance improvements, improved multi-threading behavior, and improved stability for half precision convolutions. Initial iteration time has been reduced with the introduction of hybrid find mode. Builds for a static library have been refined for this release.
### Added
- MIOPEN_FIND_MODE=3 as the new default convolution Find mode; see documentation [here](https://ROCm.github.io/MIOpen/doc/html/find_and_immediate.html#find-modes) for details
- a more runtime-parameterized version of pooling to reduce the number of online compilations
- Improved the performance of backwards spatial batch normalization for small images
### Fixed
- issue with std::logic_error in SQLite deleter [#306](https://github.com/ROCm/MIOpen/issues/306)
- issues with half precision stability for convolutions
- issues with multi-threaded SQLite database accesses
- issues with 3-D convolutions and incorrect parameters
- various issues with implicit GEMM static assert failures
### Removed
- inactive implicit GEMM convolution solvers
- SCGEMM convolutional algorithm from MIOpen

## MIOpen 2.5.0 for ROCm 3.5.0
### Notes
- This release contains convolution performance improvements, various minor fixes and documentation updates.
### Added
- a script to detect and install appropriate precompiled kernels
- 3D convolution backwards weights implicit GEMM implementation
- Improve performance of convolution implicit GEMM algorithm
- Improved database coverage for batch size 1
- Improved logging and error reporting
- Improved documentation for debugging with numeric checks
### Fixed
- issue with potential infinities and NaNs appearing during low precision training on CNNs

## MIOpen 2.4.0 for ROCm 3.5.0
### Notes
- This release contains new implementations of 3D convolutions using implicitGEMM, general performance improvements for convolutions, bug fixes, better versioning in directories, integration with the new rocclr, and dropout support in RNNs.
### Added
- 3D convolutions for the implicitGEMM algorithm in the forward and backward-data passes
- dropout support for RNN layer; e.g., RNN-vanilla, GRU, and LSTM
- support for AMD's rocclr runtime and compiler
- Improved performance for implicitGEMM and Winograd algorithms
- Improved database locking
### Fixed
- issue with GPU memory segmentation fault on asymmetric padding [#142](https://github.com/ROCm/MIOpen/issues/142)

## MIOpen 2.3.0 for ROCm 3.1.0
### Notes
- This release contains new implementations of the implicitGEMM and Winograd algorithms, performance improvements for convolutions, further support for 3D convolutional networks, and various bug fixes.
### Added
- 3D Pooling layers
- backwards data algorithm for implicitGEMM
- GEMM performance improvements via relaxed constraints in rocBLAS-Tensile
- full CO v3 support for all kernels in MIOpen
- new Winograd group convolution kernels
- an API to query MIOpen's version
- parallel compilation in initial convolutional algorithm search; partial solution to [#130](https://github.com/ROCm/MIOpen/issues/130)
- SQLite binary program cache
- Improved logging across all layers
- Improved MIOpen's internal design for calling convolutional solvers
### Fixed
- various bugs for the implicitGEMM algorithm

## MIOpen 2.2.1 for ROCm 3.1.0
### Notes
- This release contains bug fixes, documentation updates, and further code object version 3 support
### Added
- support for multiple ROCm installations
- additional support for code object v3
### Fixed
- issue with incorrect LRN calculation [#127](https://github.com/ROCm/MIOpen/issues/127)
- incorrect performance database documentation
- issue with incorrect workspace calculation in group convolutions
- issue with unsupported hardware instructions used with inline assembly

## MIOpen 2.2.0 for ROCm 3.0.0
### Notes
- This release contains bug fixes, performance improvements, and expanded applicability for specific convolutional algorithms.
- MIOpen has posted a citable paper on ArXiv [here](https://arxiv.org/abs/1910.00078).
- An SQLite database has been added to replace the text-based performance database. While the text file still exists, by default SQLite is used over the text-based performance database; see [documentation](https://ROCm.github.io/MIOpen/doc/html/perfdatabase.html) from more details.
### Added
- per solution algorithm filtering environmental variable for debugging
- SQLite3 database and build dependency. The text-based performance database support is deprecated and will be removed in the next release.
- citation page to documentation pointing to [MIOpen's paper](https://arxiv.org/abs/1910.00078) overall documentation
- Improved applicability of implicit GEMM convolution algorithm
- Improved performance of calls to miopenConvolutionXXXGetWorkSpaceSize() functions
- Improved conformance to code object version 3
- Improved performance of forward pooling
- Improved performance of convolutions
- Improved performance of spatial training batch normalization for some large batch size input configurations
### Changed
- "hip_hcc" to "hip-hcc" for the MIOpen package requirements in CMakeLists.txt
### Removed
- SCGEMM convolution algorithm by default; this algorithm is deprecated and will be removed in future releases
### Fixed
- fusion compilation check issue
- fusion group convolution warning

## MIOpen 2.1.0 for ROCm 2.10.0
### Notes
- This release contains new layers, bug fixes, and a new convolution algorithm.
### Added
- a dropout layer API for training
- a new SCGEMM algorithm for convolutions
- further support for bfp16 in convolutions
- a [docker hub link](https://hub.docker.com/r/rocm/miopen/tags) for MIOpen docker images.
- Improved performance of batch normalization fp16 forward training layers
- Improved performance of convolutions layers
### Fixed
- issue with NaN appearing on batch normalization backwards pass in fp16
- softmax kernel bug in log mode [#112](https://github.com/ROCm/MIOpen/issues/112)
- ROCm gfx803 support issue [#869](https://github.com/RadeonOpenCompute/ROCm/issues/869)
### Removed
- MIOpenGEMM as a requirement for the HIP backend. It is now optional.

## MIOpen 2.0.1 for ROCm 2.7.0
### Notes
- This release contains bug fixes and performance improvements.
- Additionally, the convolution algorithm Implicit GEMM is now enabled by default
### Added
- Winograd multi-pass convolution kernel
- Improved logging
- Improved how symbols are hidden in the library
### Fixed
- issue with hip compiler paths
- immediate mode behavior with auto-tuning environment variable
- issue with system find-db in-memory cache, the fix enable the cache by default
### Changed
- Updated default behavior to enable implicit GEMM
### Known issues
- Backward propagation for batch normalization in fp16 mode may trigger NaN in some cases
- Softmax Log mode may produce an incorrect result in back propagation

## MIOpen 2.0.0 for ROCm 2.6.0
### Notes
- This release contains several new features including an immediate mode for selecting convolutions, bfloat16 support, new layers, modes, and algorithms.
- MIOpenDriver, a tool for benchmarking and developing kernels is now shipped with MIOpen.
- BFloat16 now supported in HIP requires an updated rocBLAS as a GEMM backend.
- Immediate mode API now provides the ability to quickly obtain a convolution kernel.
- MIOpen now contains HIP source kernels and implements the ImplicitGEMM kernels. This is a new feature and is currently disabled by default. Use the environmental variable "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=1" to activation this feature. ImplicitGEMM requires an up to date HIP version of at least 1.5.9211.
- A new "loss" catagory of layers has been added, of which, CTC loss is the first. See the API reference for more details.
- 2.0 is the last release of active support for gfx803 architectures. In future releases, MIOpen will not actively debug and develop new features specifically for gfx803.
- System Find-Db in memory cache is disabled by default. Please see build instructions to enable this feature.
### Added
- support for bfloat16 datatype in convolutions
- softmax channel mode and new softmax version 2 API
- fast / accurate / log softmax algorithms
- new implicit GEMM convolution algorithm for forward and backwards data passes, disabled by default
- int32 datatype support for output tensors in int8 convolutions
- immediate mode for finding the best convolution kernel for a given configuration
- a Find-Db infrastructure which stashes results of find on a user's system
- a shipped System Find-Db containing offline run Find() results
- an additional, faster batch norm assembly kernel for fp16
- CTC loss layer
- MIOpenDriver as a default component in MIOpen's build [#34](https://github.com/ROCm/MIOpen/issues/34)
- Improved performance of 1x1 stride 2 fp32 convolutions in the forward and backwards data passes
- Improved 3-D convolution stability
- Improved applicability of direct convolution backwards weights for 2x2, 5x10, and 5x20 filter sizes
- Improved maintainability in kernels and cpp code
### Changed
- Updated rocBLAS minimum version to branch [master-rocm-2.6](https://github.com/ROCm/rocBLAS/tree/master-rocm-2.6)
### Fixed
- C compatability for boolean types in C API [#103](https://github.com/ROCm/MIOpen/issues/103)
- incorrect calculation in per-activation batch norm backwards pass [#104](https://github.com/ROCm/MIOpen/issues/104)
- bug [#95](https://github.com/ROCm/MIOpen/issues/95) with asm batch norm ISA
- IsApplicable bug in Conv3x3Asm for group convolutions

## MIOpen 1.8.1 for ROCm 2.5.0
### Notes
- This release contains minor bug fixes and additional performance database improvements.
### Added
- workaround for 5x10 and 5x20 filter performance regression
- Improved support in performance database for Radeon VII
### Fixed
- accuracy issue with backwards weights
- issue with name parsing for newer architectures

## MIOpen 1.8.0 for ROCm 2.3.0
### Notes
- This release contaings full 3-D convolution support and int8 support for interfence.
- Additionally, there are major updates in the performance database for major models including those found in Torchvision.
- This release contains full 3-D convolution support and int8 support for inference.
- Additionally, there are updates in the performance database for major models including those found in Torchvision.
- An assortment of bugs have been resolved in this release.
### Added
- Winograd suport for fp32 backwards weights
- Winograd support for fp32 backwards weights
- pooling inclusive mode
- tuning for direct group convolution algorithms
- additional kernel supoort for group convolutions
- additional kernel support for group convolutions
- API for 3-D convolutions
- support for int8 inference convolutions
- integer selection for pooling indexing
- minimum dependencies support
- RNN fp16 support on the MIOpen-HIP backend
- 1x1 convolution + bias + activation fusions
- workaround for issue #84 GPU memory access fault
- performance tuning for direct backwards weights
- Improved performance database coverage
- Improved internal quality by reducing redunant code
- Improved build instructions in README.md
- Improved performance database coverage for fusions
### Changed
- Updated Docker components and requirements
### Fixed
- various issues in assembly kernels
- issue #92 and #79 for miopenOpTensor
- issue #88 for bzip2
- issue #77 algorithm mismatch
### Known Issues
- RNNs do not support fp16 on the MIOpen-OpenCL backend
- OpenCL backend does not support GEMM convolutions in fp16

## MIOpen 1.7.1 for ROCm 2.3.0
### Notes
- This release contains minor bug fixes and performance improvements.
### Added
- a workaround for softmax fp16 correctness issue
- check to only make MIOpen with static boost libraries
- Improved performance database coverage
### Fixed
- corrupt and obsolete performance database entries
- issue #70, "SIGFPE (DIV/0) in ConvOclBwdWrW2::GetSolution()"
- issue #72, "workSpaceSize check assertion fails in ConvolutionBackwardWeights() - DEBUG builds only"
- issue #77, "Results of ConvBwdWeightsAlgoDirect and ConvBwdWeightsAlgoGEMM mismatch for some specific parameters"
### Removed
- default dependency of RNNs on rocBLAS
### Known Issues
- RNNs do not support fp16
- OpenCL backend does not support GEMM convolutions in fp16
- Layer fusions for convolution 1x1 fp16 are not supported
- Layer fusions for large image 1x1 convolutions may cause an exception instead of a warning during compile phase if plan is not supported

## MIOpen 1.7.0 for ROCm ROCm 2.1.0
### Notes
- This release contains general bug fixes and an updated performance database
- Group convolutions backwards weights performance has been improved
- Logging across the library has been improved
- Performance database has been updated
### Added
- support for large image backwards weights in direct convolution
- fp16 support for RNNs on the HIP backend
- Improved performance database coverage
### Fixed
- logging issues with group convolution and pooling
- sphinx version issue in document generation
- issues with corrupt entries in performance database
### Removed
- external dependency on libSSL and libCrypto
### Known issues
- RNNs do not support fp16
- OpenCL backend does not support GEMM convolutions in fp16
- Layer fusions for convolution 1x1 fp16 are not supported
- Layer fusions for large image 1x1 convolutions may cause an exception instead of a warning during compile phase if plan is not supported

## MIOpen 1.6.0 for ROCm 1.0.0
### Added
- support fp16 Winograd convolutions
- support for fp16 pooling
- Training in fp16 (half precision) including mixed-precision
- Batch Normalization in fp16 (half precision) including mixed-precision
- Layer fusions for BatchNorm+Activation
- Layer fusions with convolutions now support varying strides and padding configurations
- Improved error reporting for convolutions and layer fusions
- Improved documentation
### Changed
- rocBLAS is now used as the default BLAS library for the HIP backend (minimum version 14.3.0)
### Fixed
- various bugs in convolution kernels
- issues with bad references in layer fusion
- gfx803 assembily issues
### Known issues
- RNNs do not support fp16
- OpenCL backend does not have full fp16 support
- Layer fusions for convolution 1x1 fp16 are not supported

## MIOpen 1.5.0 for ROCm 1.0.0
### Added
- A new kernel fusion API is now available for inference for convolution, bias, batch normalization, and activations.
- fused kernels for Winograd and direct with bias and activations
- Getting started guide for kernel fusion.
- Group and depthwise API for convolutions
- 3-D batch normalization support with 5-D tensors
- new features and bug fixes
- Group and Depthwise convolutions are now available
- 3D Batch Normalization has been implemented for fully packed tensors
- Dilation for convolutions have been implemented
- incremental support for fp16
- debug and error reporting information
- documentation for convolutions
- improved max pooling performance
### Fixed
- bugs in direct convolutions
- issue with paths when $HOME variable is not set
- padding issues with 1x1 convolutions

### Known issues
- RNNs do not support fp16
- Training with CNNs does not support fp16

## MIOpen 1.4.2 for ROCm 1.0.0
### Fixed
- This release is a hot-fix to enable ICNet and PSPNet
### Known issues
- RNNs do not support fp16
- Training with CNNs does not support fp16
- Users may encounter a warning that their performance database is out of date. The performance database can be updated by setting the environment variable for just the initial run of an application: `MIOPEN_FIND_ENFORCE=search`. For more information on the performance database, see: https://ROCm.github.io/MIOpen/doc/html/perfdatabase.html#

## MIOpen 1.4.1 for ROCm 1.0.0
### Added:
- This release includes a bug fix for 3x3 convolutions Changed
- Updated README file configuration instructions
### Known issues
- RNNs do not support fp16
- Training with CNNs does not support fp16
- Users may encounter a warning that their performance database is out of date. The performance database can be updated by setting the environment variable for just the initial run of an application: `MIOPEN_FIND_ENFORCE=search`. For more information on the performance database, see: https://ROCm.github.io/MIOpen/doc/html/perfdatabase.html#

## MIOpen 1.4.0 for ROCm 1.0.0
### Notes:
- This release includes a number of performance improvements and bug fixes
- New features have been added to convolutions for auto-tuning kernels
- Activations now have new modes available
- Documentation has been updated and corrected
### Added
- to performance database functionality
- leaky-ReLU, clipped, and exponential-ReLU modes to activation
- documentation for performance database usage
- support for 1x1 convolutions with non-zero padding
- API for printing status codes as strings
- auto-tuning feature for convolutions
- LSTM and GRU backwards pass performance
- debug and error reporting information
- performance of batch normalization spatial mode
- find stage for convolutions
- readability for user database file
### Fixed
- documentation errors
- bug in activations with pass-through mode
- performance database locking issues
- Winograd kernel behavior for stride 2 backwards data
- a bug in OpTensor layer
- a timing issue with batch normalization inline assembly
- issue with an unnecessary binary creation in assembly bug detection
- issue with disk program cache directory not being created
- a bug with convolution+bias
### Known issues
- RNNs do not support fp16
- Training with CNNs does not support fp16

## MIOpen 1.3.0 for ROCm 1.0.0
### Added
- This release adds preliminary fp16 support for Inference using CNNs
- 2 new API for RNNs: miopenGetRNNLayerParamOffset and miopenGetRNNLayerBiasOffset
- support for uninitialized hidden states and nullptr outputs in RNNs
- support for Set and Scale operations for strided tensors with dimensions 1 to 5
- multi-thread and multi-process support for the performance database
- performance improvements for RNNs
- performance improvements for convolutions using 1x1 filters
- performance improvement for Batch Normalization
- performance Improved performance for OpTensor
### Fixed
- bug in convolutions for backward bias
- logic issues in get and set layer functions and related w_supertensor test
- hang in batch norm with batch sizes greater than 256
- Bug fixes for various components of MIOpen
### Known Issues
- RNNs do not support fp16
- Training with CNNs does not support fp16

## MIOpen 1.2.1 for ROCm 1.0.0
### Added
- adds support for ROCm 1.7.1.

## MIOpen 1.2.0 for ROCm 1.0.0
### Notes
- This release adds the support for recurrent neural networks (RNNs) for three flavors - Vanilla, LSTMs, and GRU
- Users can now themselves update the perf-db file, which hosts the tuning parameters for convolutions, by setting appropriate environment variables
### Added
- Multiple padding modes like Same and Valid added
- Winograd convolution kernels added for strided bwd-data convolutions
- Tensor Ops allow for beta and alpha scaling values and support up to 5 dimensions with strides and offsets
- Tensor Copy supports up to 5 dimesnional copies with strides and offsets
- Unit-tests for LRN are added
- Over 50% improvement in ResNet performance since the last release
### Fixed
- Several bug fixes for all the layers of the library
### Known issues
- RNNs may give incorrect result due to a known compiler bug; issue may particulary arise during some RNNs configs with GEMM of size power of 4
- Potential issue where OpenCL resources will be exhausted for large RNN

## MIOpen 1.1.0 for ROCm 1.0.0
### Notes
- The scaling parameter alpha and shift parameter beta for layers kernels are only supported for alpha = 1 and beta = 0.
- The exceptions to this are for miopenOptTensor, miopenConvolutionForwardBias, and miopenConvolutionBackwardBias.
- Currently, only 32-bit floats are supported in MIOpen.
- MIOpen only supports tensor layout NCHW.
### Added
- persistent cache for compiled GPU kernels
- performance improvements for batch normalization kernels
- performance improvements for all types of convolutions for 1x1 filters
- performance improvements for all types of convolutions with non-unit strides
- performance improvements for backward-weights convolutions for 3x3 filters
- performance improvements for the AddTensor operation
### Fixed
- Various bug fixes for Winograd convolutions

## MIOpen 1.0.2 for ROCm 1.0.0
### Fixed
- 1x1 forward and backward convolutions for large input
- pooling MIOpendriver
### Disabled
- 1x1 Winograd convolution for HIP
- asm. backward-weights convolutions for input width == 175

## MIOpen 1.0.1 for ROCm 1.0.0
### Added
- dilation support for convolutions
- unit-tests for Softmax
- miopengemm as a required dependency for MIOpen build
- Performance improvements for batch normalization via activation of data-parallel primitives (DPP) hardware instructions
### Fixed
- documentation to remove GEMM API interface
- Bwd-Weights Convolutions with 1x1 filters with stride=2
- Softmax grid-size selection
- debug prints of kernel launch parameters.
### Removed
- GEMM interface from the MIOpen API

## MIOpen 1.0.0 for ROCm 1.0.0
### Added
- Initial release
