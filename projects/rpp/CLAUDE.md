# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is RPP

ROCm Performance Primitives — a tensor based vision operations library for images (2D), voxels (3D), and audio, with HOST (CPU/AVX2) and HIP (AMD GPU) backends. The library exposes a C API (`extern "C"`) with opaque handles. Current version: 3.3.0.

## Build Commands

```bash
# HIP backend (default)
mkdir build && cd build
cmake ../ -DCMAKE_BUILD_TYPE=Release && make -j$(nproc)
sudo make install

# CPU-only backend
cmake ../ -DBACKEND=CPU && make -j$(nproc)
```

Key CMake options: `BACKEND=HIP|CPU`, `CODE_COVERAGE=ON`, `SIMD_ENABLE=1` (default 1), `BUILD_TESTING=ON` (CTest default; gates `utilities/test`), `GPU_TARGETS=gfx908;gfx90a;...` (`AMDGPU_TARGETS` is deprecated; when unset, CMakeLists uses a broad default arch list, so a targeted `GPU_TARGETS` dramatically cuts HIP build time).

`cmake/CppCheck.cmake` defines an `enable_cppcheck()` macro but nothing invokes it — there is **no** `make cppcheck` target in the current build.

RPP is also built as part of [TheRock](https://github.com/ROCm/TheRock) (`ninja -C build rpp+dist`), which is what produces the released packages. Downstream consumption is `find_package(rpp REQUIRED)` + `target_link_libraries(... rpp::rpp)`; `rpp::rpp` transitively propagates HIP includes/libs and `rpp/rpp.h` pulls in the generated `rpp_backend.h` that defines `RPP_BACKEND_HIP`.

Audio is always built; there is no audio CMake option. The CPU `spectrogram` uses the in-house FFT in `src/include/common/cpu/rpp_cpu_fft.hpp`. The HIP `spectrogram` uses rocFFT, loaded at runtime with `dlopen` (`src/modules/rocfft_dlopen/`), so rocFFT is not a build dependency and is only a soft package dependency. If `librocfft.so.0` cannot be loaded, the HIP spectrogram returns `RPP_ERROR_NOT_IMPLEMENTED`; every other function is unaffected.

## Running Tests

Under `BUILD_TESTING` the top-level `CMakeLists.txt` adds `utilities/test/` (the GoogleTest suite). `utilities/test_suite/` is **not** added to the build — it is installed as data to `$ROCM_PATH/share/rpp/test/` and configured standalone from there.

`utilities/test/` is the real correctness suite (`rpp_tests`): every op checked against an independent, host-computed reference model across datatypes, layouts, ROIs, and both backends.

```bash
# In-tree, as part of the library build
cmake ../ -DBUILD_TESTING=ON && make -j$(nproc)
./bin/rpp_tests

# Standalone, against an installed RPP
cd utilities/test && mkdir build && cd build
cmake .. -DROCM_PATH=$ROCM_PATH && cmake --build . --parallel

./rpp_tests                                      # every case (~24.6k)
./rpp_tests --gtest_filter='*BrightnessTest*'    # one operator
./rpp_tests --gtest_filter='Image_Color/*'       # one category
./rpp_tests --gtest_filter='*/HIP_*'             # HIP cases only
ctest -L quick                                   # tiered CI label (in-monorepo builds; see test_categories.yaml)
```

Case names are structured and greppable: `{Domain}_{Category}/{Op}Test.{Intent}/{Backend}_{DType}_{Layout}_{Roi}_{Size}`, e.g. `Image_Color/BrightnessTest.Correctness/HIP_U8toU8_PKD3_FullRoi_2x36x48`.

Suite details:
- Builds standalone against an installed rpp (`find_package(rpp 3.0.0)`), or in-tree reusing the `rpp` target. Uses a system GoogleTest if `find_package(GTest 1.12)` succeeds, else fetches pinned v1.17.0 (SHA256-checked). Own sources compile `-Wall -Wextra -Werror`.
- The suite includes `<rpp/...>` like an installed consumer, but the in-tree `rpp` target exports the flat `api/` dirs. An in-tree build therefore stages an installed-style `include/rpp/` layout in its binary dir and puts it on the include path `BEFORE` everything else, so a stale `$ROCM_PATH/include/rpp` can never shadow the headers being built.
- CTest only registers the tier tests from `test_categories.yaml` (below); run `rpp_tests` directly for anything finer. To find the case behind a segfault or GPU fault, `RPP_TEST_PLAIN_OUTPUT=1 ./rpp_tests --gtest_filter='<Suite>.*'` prints each case before running it.
- A custom console reporter prints one line per suite plus failure detail. `RPP_TEST_PLAIN_OUTPUT=1` restores stock GTest output (**any** value counts as set, including `0`). `--gtest_list_tests` and `--gtest_output=xml:/json:` are unaffected.
- Known kernel defects are skipped, not left red — glob patterns in `src/framework/skip_list.hpp`. Fixing a kernel means deleting its entry in the same change. `RPP_TEST_NO_SKIP_LIST=1` runs them anyway.
- `test_categories.yaml` maps patterns to TheRock's tiered-CI labels (`quick`/`smoke`, `standard`/`pr`, `comprehensive`/`nightly`, `full`). Applied via `shared/ctest/TestCategories.cmake` when `ROCM_LIBRARIES_ROOT` resolves; `rpp_tests` installs to `$ROCM_PATH/bin` (component `test`, RPATH `$ORIGIN/../lib`) alongside a generated `bin/rpp/CTestTestfile.cmake`.

The legacy QA suite under `utilities/test_suite/` (C++ executables + Python runners + `REFERENCE_OUTPUT*/` golden data) is still the source of performance numbers and golden-output comparison, configured from the install tree:

```bash
mkdir rpp-test && cd rpp-test
cmake ${ROCM_PATH}/share/rpp/test/ && make -j$(nproc) && ctest -VV

# Python runners (from utilities/test_suite/HOST/ or HIP/); --qa_mode 1 compares golden output
python3 runImageTests.py --case_list 0 21 --test_type 0 --qa_mode 1
python3 runImageTests.py --case_list 0 2 20 21 37 49 51 54 --single_image 1 --qa_mode 1
python3 runAudioTests.py --qa_mode 1
```

Image runner essentials: cases numbered 0–102 (`--case_start`/`--case_end`, or `--case_list`), `--test_type 0` = unit, `1` = performance, `--profiling YES` is HIP-only. Runs drop timestamped `QA_RESULTS_*` directories next to the runner (`--preserve_output 0` to clean up). Dependencies: Python3, OpenMP (required); OpenCV, libsndfile, NIfTI, Pandas (optional).

For review work, the GoogleTest suite is the one that catches dtype/tail-loop defects the golden QA suite passes over; run both.

## Architecture

### Call Flow

```
rppt_color_temperature()                              [api/rppt_tensor_color_augmentations.h]
  → rppt_tensor_color_augmentations.cpp               [src/modules/tensor/ — dispatch layer]
    → HOST: color_temperature_host_tensor()           [src/modules/tensor/cpu/kernel/color_temperature.cpp]
    → HIP:  hip_exec_color_temperature_tensor()       [src/modules/tensor/hip/kernel/color_temperature.cpp]
              → color_temperature_pkd_hip_tensor<<<>>>()
```

Every entry point uses the spec-driven dispatch (design in `.vscode/.notes/operator-dispatch-design.md`). A dispatcher validates against its op's spec (`src/include/tensor/spec/<op>_spec.hpp`, e.g. `BrightnessSpec`, included only by the dispatch file; checked by `rpp::validate` in `src/include/dispatch/op_spec.hpp`, which also runs the spec's optional `check` for value rules such as kernel sizes or array lengths) and then calls `rpp::dispatch_dtypes` and `rpp::dispatch_backend` (`src/include/dispatch/dispatch.hpp`). `dispatch_dtypes` instantiates only the dtype tuples the spec declares (e.g. `lut`'s U8 to F16/F32, `crop_mirror_normalize`'s U8 to F16/F32), and `rpp::view` takes both `RpptDesc` and `RpptGenericDesc`. A backend lacking a declared dtype or the whole op returns `RPP_ERROR_NOT_IMPLEMENTED` from its lambda. Ops not yet moved onto a driver still call their original kernels; their HOST executors are overloads of one name per op on the element pointer types (`flip_host_tensor(Rpp8u*, ...)`, `flip_host_tensor(Rpp16f*, ...)`). The ported ops have one executor per backend templated on `T` (`brightness_host_tensor<T>`, `hip_exec_brightness_tensor<T>`). Each of those executors passes a per-backend value op to a pointwise driver (`src/include/driver/pointwise/cpu.hpp`, `src/include/driver/pointwise/hip.hpp`). The drivers size work from `n` and read LTRB ROIs without modifying the caller's buffer. Ops of two images (`blend`, `bitwise_and`/`or`/`xor`, `magnitude`, `phase`) use the drivers' two-source overloads, `pointwise_host(src1, src2, srcDesc, ...)` and `pointwise_hip(src1, src2, srcDesc, ...)`, with an op taking `(a, b)`. The drivers also take a dst type that differs from the src type (`lut`'s U8 to F16/F32). An op that must store its results unclamped specializes `rpp::StoresUnclamped<Op>` (`src/include/driver/core/pixel_traits.hpp`). Ops beyond `+ - *` use the driver's `vfloor`/`vmin`/`vmax`/`vpow`/`vselect_ge` (overloaded for `float`, `vfloat8` and `float4`). U8/I8 HOST can skip f32 widening by specializing `rpp::HostByteOp<Op>` (native 32-byte step, posterize; two-source ops get a second `__m256i`, bitwise) or `rpp::HostByteLut<Op>` (per-image 256-entry table, gamma_correction); on HIP, a params functor can specialize `rpp::HipByteLut<MakeOp>` to fill the same table on the device and look it up. `bayer_to_rgb` keeps op-local executors over the shared row and border helpers, with the per-site formula in `src/include/tensor/op/bayer_to_rgb.hpp`. `jpeg_compression_distortion` also keeps op-local executors: HOST reads each row of MCUs as padded float planes (`load_padded_row`/`store_row_planes`), HIP runs one kernel over type and source/destination layout for three channels and another for one. `histogram_equalize` builds a table per image in its own kernels and applies it through the pointwise (1-channel) or pixelwise (3-channel) driver (`src/include/tensor/op/histogram_equalize.hpp`). Ops that need all three channels of a pixel at once (`channel_dropout`, `channel_permute`, `color_cast`, `color_jitter`, `color_temperature`, `color_twist`, `hue`, `saturation`, `threshold`, and `copy`'s layout toggle) use the pixelwise driver instead (`src/include/driver/pixelwise/cpu.hpp`, `src/include/driver/pixelwise/hip.hpp`): 3-channel only, the op is `operator()(V& r, V& g, V& b)` with `V` = `float`/`vfloat8` on HOST and `float4` on HIP. An op that reduces a pixel to one value (`color_to_greyscale`) sets `rpp::PixelwiseToOneChannel<Op>`. Ops exact on raw bytes can specialize `rpp::HostBytePixelOp<Op>` to run U8/I8 HOST on 32-pixel byte planes without f32 widening (channel_dropout, channel_permute). On HIP, ops that only move or replace stored values set `rpp::HipOpOnStoredValues<Op>` and are called on one pixel's stored elements (`T&`), with no conversion to float, rounding or clamping (channel_dropout, channel_permute, copy). A null ROI tensor means the full image in every driver (HIP kernels read ROIs through `rpp::RoiTensor` in `driver/core/hip/pixel_io.hpp`) (`channel_permute` takes no ROI). HSV ops share `rpp::hsv_adjust(r, g, b, hue, sat)` from the `rpp_{cpu,hip}_rgb_hsv_conversion.hpp` headers. KxK neighbourhood filters (`box_filter`, `gaussian_filter`, `median_filter`, `emboss`, `sobel_filter`, `prewitt_filter`, `bilateral_filter`, `erode`, `dilate`) use the stencil driver (`src/include/driver/stencil/cpu.hpp`, `src/include/driver/stencil/hip.hpp`): a window op from `src/include/driver/stencil/ops.hpp`, shared by both backends, maps `w(i, j)` (the KxK neighbourhood in the working range, clamped to the ROI) to one value; fixed tap tables live in `src/include/driver/stencil/taps.hpp`. Window ops take K at compile time (`rpp::with_kernel_size`, k in 3/5/7/9); separable ops (`is_separable`: box, gaussian, erode/dilate) run a horizontal then a vertical pass. HOST gives each thread a band of output rows over a ring of K padded rows (`rpp::load_padded_row`, `src/include/driver/core/cpu/float_rows.hpp`, which also holds the vectorized `load_row_planes`/`store_row_planes`) and runs 8 float lanes at a time, or 32 bytes for U8/I8 ops whose `rpp::HostStencilSchedule<Op, T>` sets `kByteRows` (median, erode/dilate); HIP loads a 32x8 output tile and its apron into LDS once for all channels. Each stencil driver's tuning choices live in a schedule struct (`HostStencilSchedule`, `HipStencilSchedule`: tile shape, register vs LDS windows) that an op specializes in its own kernel file; the driver body never tests which op it runs. Inverse-map ops (`warp_affine`, `rotate`, `warp_perspective`, `remap`, `lens_correction`, `fisheye`, `water`) use the sampler driver (`src/include/driver/sampler/cpu.hpp`, `src/include/driver/sampler/hip.hpp`): a map from `src/include/driver/sampler/ops.hpp` gives each output pixel's ROI-local source coordinate, and interpolation (`NearestInterp`, `BilinearInterp`) and border (`BorderPolicy<BorderMode>` in `src/include/driver/core/border.hpp`) are independent compile-time policies the executor passes in (`rpp::with_interp<Interps...>` picks one from the runtime enum, among the modes the op lists), along with the output extent and a value op on HIP. Resizes (`resize`, `resize_crop_mirror`, `resize_mirror_normalize`, `pixelate`) share `src/include/driver/resample/ops.hpp`. On HOST every interpolation runs on the separable resample driver (`src/include/driver/resample/cpu.hpp`), which only applies per-axis tap tables (`driver/resample/cpu_axis_taps.hpp`); interpolation and border live in building the tables. On HIP (`src/include/driver/resample/resize_hip.hpp`), nearest/bilinear/bicubic and `pixelate` use the sampler driver, and lanczos/gaussian/triangular use a two-pass resample driver that keeps the intermediate rows of each tile in LDS (`src/include/driver/resample/hip.hpp`). HOST resolves each tap to an integer index per border (`rpp::resolve_lanes`) and gathers straight from the source in its own type (`rpp::TexelGather`), with no padded copy. Ops whose result depends on the pixel position (`vignette`, `non_linear_blend`, `gaussian_noise`, `gaussian_noise_voxel`, `shot_noise`, `salt_and_pepper_noise`) use the spatial driver (`src/include/driver/spatial/cpu.hpp`, `src/include/driver/spatial/hip.hpp`): the op is `operator()(V (&v)[N][C][R], int x, int y)` over planar registers of adjacent pixels in the working range (`V` = `vfloat8` on HOST, `float4` on HIP) with ROI-local coordinates, and declares `static constexpr int kGroup`, the fewest pixels HOST gives it; `HostSpatialByteOp<Op>` is the native U8/I8 HOST path, and the voxel forms bind the slice and channel through `op.at(z, channel)`. The noise ops (`src/include/driver/spatial/noise_ops.hpp`) draw from the counter-based generator in `src/include/driver/core/rng.hpp` (HOST block form in `driver/core/cpu/rng.hpp`): Philox4x32-7 keyed on (seed, image) with counter (x >> 2, y, z, channel), so output does not depend on backend, layout, strides or threads, and that mapping is part of the output contract. Per-image reductions (`tensor_sum`, `tensor_min`, `tensor_max`, `tensor_mean`, `tensor_stddev`) use the reduce driver (`src/include/driver/reduce/cpu.hpp`, `src/include/driver/reduce/hip.hpp`): a reduce op from `src/include/driver/reduce/ops.hpp`, shared by both backends, folds each stored value of a channel into a few sum/min/max terms, and its `finish` turns one image's merged terms into the results (`[R, G, B, overall]` for three channels, one value for one). Partials merge in a fixed order (HOST: float lanes per row, then rows in double in row order; HIP: per-block partials, then one block per image in double), so results do not depend on the thread count. `normalize` folds its statistics with the ND reduce driver (`src/include/driver/nd_reduce/cpu.hpp`, `src/include/driver/nd_reduce/hip.hpp`): `driver/nd_reduce/ops.hpp` turns each sample's window and axis mask into slots (one per combination of unreduced coordinates), viewed as folded rows (HOST, and the apply pass on both) or as slot-by-element spaces (HIP reduction), and the driver writes each slot's mean or standard deviation; the apply pass is in the op's kernel files. `slice`, `concat` and `transpose` use the ND move driver (`src/include/driver/nd_copy/cpu.hpp`, `src/include/driver/nd_copy/hip.hpp`): a map from `src/include/driver/nd_copy/maps/` builds one `rpp::NdCopyWindow` per sample on the host (`driver/nd_copy/ops.hpp`: up to N pieces, each a box copied from one source with its own per-axis source steps, plus an optional fill outside them), and the driver moves raw elements after folding contiguous axes. Ops that move pixels without resampling (`crop`, `flip`, `crop_mirror_normalize`, `crop_and_patch`, `ricap`, and the box fills `erase`, `cutout_dropout`, `coarse_dropout`, `grid_dropout`, `random_erase`) use the copy driver (`src/include/driver/copy/cpu.hpp`, `src/include/driver/copy/hip.hpp`): a map (types in `src/include/driver/copy/ops.hpp`; the maps in `src/include/driver/copy/maps/{roi_copy,crop_and_patch,ricap,box_fill,random_erase}.hpp`) gives each image's output window, written at the dst origin, and for each row a fixed number of spans (`CopyRow<N>`), each a run of pixels from one image of one source, optionally mirrored; a later span wins where they overlap. ROIs resolve through `rpp::roi_rect` (null means the full image, LTRB honoured, clipped) without touching the caller's buffer. A value op (`CopyValue`, `NormalizeValue`) maps each channel in the source's working range; integer destinations round and saturate, float destinations are stored unclamped. Copies that keep the type, layout and value move elements raw on both backends; the rest run one fused vector step per block (HOST: `HostPixelIO` `load`/`load_mirror`, value, `store`; HIP: through float). A map's image may also give fills (`fill_count()`, `fill(k)` returning a `FillRect`: a rectangle of the window set to a colour or read from a buffer, in the destination type, after the value op; later fills win). HOST copies a band of 16 rows, then writes the fills over it; HIP gathers the fills touching each block's tile into LDS once (at most 64, otherwise each thread scans them all) and lays them over its 8 pixels in registers. HIP executors put small host-memory parameter tensors (boxes, counts, ROIs, noise) on the device with `rpp::ScratchStage` (`src/include/driver/core/hip/stage.hpp`), which takes the scratch buffer from offset 0 for the call. Voxel ops take `RpptGenericDesc` and an `RpptROI3D` box: `rpp::roi_box` (`driver/core/roi.hpp`) is the 3D form of the ROI rule and `rpp::VoxelDesc` (`src/include/driver/core/voxel.hpp`) views NCDHW/NDHWC as planes of rows. The scalar arithmetic ops use the voxel pointwise driver (`src/include/driver/voxel_pointwise/cpu.hpp`, `src/include/driver/voxel_pointwise/hip.hpp`), which runs the pointwise row code over each row of the box; `flip_voxel` has its own kernels on the same helpers. The element-wise ND ops (`tensor_{add,subtract,multiply,divide}_tensor`, `tensor_{and,or,xor}_tensor`, `log`, `log1p`) use the ND pointwise driver (`src/include/driver/nd_pointwise/cpu.hpp`, `src/include/driver/nd_pointwise/hip.hpp`): `rpp::NdDesc` and `rpp::nd_window` (`src/include/driver/core/nd.hpp`) give each sample's clipped, broadcast iteration space over up to four axes, and the value ops in `src/include/driver/nd_pointwise/ops.hpp` work on stored values (no I8 shift); HOST vector paths opt in with `rpp::HostNdVec`. The pointwise, pixelwise, stencil, sampler and reduce HOST drivers sit on `rpp::for_each_image` (batch loop, ROI resolution, intra-image thread count) and `rpp::for_each_row`, which a hand-written HOST executor can also use.

### Backend Selection

Every `rppt_*` entry point takes an explicit `RppBackend executionBackend` argument (`RPP_HOST_BACKEND` / `RPP_HIP_BACKEND`, a plain C enum in `rppdefs.h`). It is a *second* input to dispatch, not a replacement for the handle's own backend — both are consulted. `rpp::dispatch_backend` in `src/include/dispatch/dispatch.hpp` holds the rule once: HOST runs on the selector alone, HIP runs only when the selector and the handle are both HIP, and anything else returns `RPP_ERROR_INCOMPATIBLE_BACKEND`. So a HIP selector against a HOST-created handle does not run — switching the argument alone is not enough, since a HOST handle has no stream or GPU scratch memory.

A HIP-built library therefore serves both paths from one binary; HIP calls in a dispatcher are wrapped in `RPP_HIP_CALL(...)`, which compiles to `RPP_ERROR_INCOMPATIBLE_BACKEND` in a CPU-only build.

There is no separate single-image path: a batch of one runs the tensor executors. The QA suite's `--single_image 1` binaries therefore exercise the same kernels.

### HOST Intra-Image Threading

`get_intra_image_threads(handle, batchSize, imageHeight)` in `src/include/common/cpu/rpp_cpu_common.hpp` decides row-level parallelism for HOST kernels. It returns 1 when `batchSize > 1` (the outer batch loop already parallelizes — never nest) or when `imageHeight < numThreads * RPP_MIN_ROWS_PER_THREAD` (4); otherwise all handle threads. Kernels written for this index rows by `i` (`ptr + i * hStride`) rather than carrying a running pointer, so rows are independent, then apply `#pragma omp parallel for if(intraThreads > 1) num_threads(intraThreads)`.

Consequence for review: any SIMD store that writes past its nominal width (e.g. a 48-byte store touching 52 bytes) becomes a cross-row data race under this scheme, not merely a benign overrun.

### Key Directories

- `api/` — Public C API headers (installed to `$ROCM_PATH/include/rpp/`)
- `src/include/driver/` — One folder per shared driver (`cpu.hpp`, `hip.hpp`, and `ops.hpp` for math both backends share), with the pieces drivers have in common in `core/`. Include them by their path from `src/include`
- `src/include/dispatch/` — `op_spec.hpp` (spec validation) and `dispatch.hpp` (backend and dtype selection)
- `src/modules/tensor/rppt_tensor_*.cpp` — 10 dispatch files (one per operation category), validate against the op's spec, then `dispatch_dtypes` + `dispatch_backend`
- `src/modules/tensor/cpu/kernel/` — CPU kernel implementations (~95 files), heavy AVX2/SSE SIMD
- `src/modules/tensor/hip/kernel/` — HIP kernel implementations (~91 `.cpp` files, not `.cu`)
- `src/include/common/cpu/` — CPU SIMD helpers (load/store, math, interpolation, RNG)
- `src/include/common/hip/` — HIP device helpers (load/store, math, interpolation, ROI conversion, RNG)
- `src/include/common/rppt_validate.hpp` — Shared dispatch-layer helpers: `get_layout_params()` (channel/stride params per layout), `check_roi_out_of_bounds()`
- `src/include/tensor/spec/` — One `<op>_spec.hpp` per ported op, holding only its `<Op>Spec`; included by the dispatch file, not the kernels
- `src/include/tensor/host_tensor_executors.hpp` — Declares all HOST kernel function prototypes
- `src/include/tensor/hip_tensor_executors.hpp` — Declares all HIP executor function prototypes
- `utilities/test/` — GoogleTest correctness suite: `src/framework/` harness, `src/reference/` independent golden models (`<op>_ref.hpp`), `src/tests/{core,image,misc,voxel}/` the tests
- `utilities/test_suite/` — Legacy QA suite with C++ test executables, Python runners, and golden reference outputs (installed as data, not built in-tree)

### 10 Operation Categories

arithmetic, audio, bitwise, color, data_exchange, effects, filter, geometric, morphological, statistical — each has a matching `api/rppt_tensor_<category>.h` header and `src/modules/tensor/rppt_tensor_<category>.cpp` dispatch file.

### Key Types (`api/rppdefs.h`)

- `Rpp8u/Rpp16f/Rpp32f/...` — Sized numeric typedefs
- `RpptDataType` — `U8`, `F16`, `F32`, `I8` (and more)
- `RpptLayout` — `NCHW`, `NHWC`, `NCDHW`, `NDHWC`, `NHW`, `NFT`, `NTF`
- `RpptDesc` / `RpptGenericDesc` — Tensor descriptors (dims, strides, layout, datatype)
- `RpptROI` — Per-image ROI (union of LTRB and XYWH formats)
- `rppHandle_t` — Opaque handle managing batch state, threads, GPU stream, scratch memory

### API Function Signature Pattern

Every function takes: source/dest `void*` pointers + descriptor structs, per-image parameter tensors (batch-sized 1D arrays), ROI tensor + ROI type, an RPP handle, and an `RppBackend executionBackend` selector.

### Handle System

`rppCreate()` / `rppDestroy()` manage lifecycle. Host handle stores batch size, thread count, CPU scratch buffers. HIP handle adds `hipStream_t`, GPU scratch memory, allocator callbacks. Internal C++ class `rpp::Handle` in `src/include/common/handle.hpp`, wrapped as opaque `rppHandle_t`.

## Adding a New Primitive

Follow any existing primitive as a template (e.g., `brightness` for a simple example). Files to create/modify:

1. **`api/rppt_tensor_<category>.h`** — Add `extern "C"` function declaration (datatypes are a descriptor concern, not an API-level one)
2. **`src/include/tensor/spec/<name>_spec.hpp`** + **`src/modules/tensor/rppt_tensor_<category>.cpp`** — Declare the op's spec and add the dispatch function: `validate`, `dispatch_dtypes`, `dispatch_backend`, call the executors
3. **`src/include/tensor/host_tensor_executors.hpp`** — Declare the HOST executor, templated on the element type
4. **`src/modules/tensor/cpu/kernel/<name>.cpp`** — Implement HOST kernel
5. **`src/include/tensor/hip_tensor_executors.hpp`** — Declare HIP executor prototypes
6. **`src/modules/tensor/hip/kernel/<name>.cpp`** — Implement HIP kernel (`__global__` kernels + `hip_exec_*` launcher)
7. **`utilities/test/src/reference/<name>_ref.hpp`** — Independent host-computed golden model for the op
8. **`utilities/test/src/tests/<domain>/<category>/`** — A short `TEST_P` exercising it across the config grid
9. **Legacy QA (optional)** — Add cases in `utilities/test_suite/` test executables, update Python runners, add `REFERENCE_OUTPUT*/` data

## Naming Conventions

- Public API: `rppt_<name>()` (C linkage, snake_case)
- HOST executors: `<name>_host_tensor()`, a template or overloads on the element pointer types
- HIP device kernels: `<name>_pkd_hip_tensor()` (packed/NHWC), `<name>_pln_hip_tensor()` (planar/NCHW)
- HIP launchers: `hip_exec_<name>_tensor()`
- Types: `Rpp<bits><sign>` (e.g., `Rpp32f`), `Rppt*` for tensor types
- Macros: `RPP_*` prefix

## Conventions

- C++17 required. Compiler: `amdclang++` with `-Wall -fPIC -mavx2 -mf16c -mfma -ffast-math`
- MIT license header block on every source file
- Header guards use `#ifndef` (not `#pragma once`)
- Formatting is inherited from the monorepo root: `.clang-format` (Google base, 4-space indent, 100-col, left-aligned pointers) plus the `clang-format -i -style=file` pre-commit hook in `.pre-commit-config.yaml` (v18.1.4, over `.c/.cpp/.cc/.h/.hpp/...`). rpp is *not* in that hook's exclude list, so touched sources get reformatted — run `pre-commit run --files <changed files>` before pushing. Note older rpp sources predate the hook and are not uniformly formatted; the hook only reformats files a commit already touches, so expect formatting-only noise in the diff when editing one
- HIP kernels are `.cpp` files (not `.cu`), compiled as HIP C++
- Specific files have FMA disabled for numerical precision — audio kernels, statistical reductions, `normalize`, `slice`, `threshold`. The list is `add_fma_property()` in `src/modules/CMakeLists.txt` (`-mno-fma` on x86_64, `-ffp-contract=off` elsewhere). Adding a kernel whose golden references were generated without contraction means adding it to that list.
- HIP kernels process 8 elements per thread (`id_x * 8`), with `id_y` = row, `id_z` = batch index
- CPU kernels use vectorized batches (48/24/16/8 elements) with inline SIMD compute functions
