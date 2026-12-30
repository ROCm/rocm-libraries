# Changelog for rocWMMA

Documentation for rocWMMA is available at
[https://rocm.docs.amd.com/projects/rocWMMA/en/latest](https://rocm.docs.amd.com/projects/rocWMMA/en/latest).

## Unreleased

### Added

* Added gfx1251 wave32 WMMA support, including native FP64 16x16x4 operations and repeated operations for larger K, with target detection, sample support, and focused validation tests.
* Added `mma_sync` support for mixed FP8 x BF8 inputs on gfx942 (`float8_fnuz_t` with `bfloat8_fnuz_t`, in either order) and gfx950 (`float8_t` with `bfloat8_t`, in either order). These combinations previously failed to compile with "Input fragment register layouts do not match", although the MFMA instructions were available.

### Changed

* `rocwmma::is_arithmetic`, `rocwmma::is_floating_point`, and `rocwmma::is_signed`, including their `_v` forms, are now rocWMMA-owned traits rather than aliases of the `std::` traits. Use them to classify the FP8/BF8 types and XF32. Code that imports both `std` and `rocwmma` and names these traits unqualified can become ambiguous, and code that relies on the old aliases' type identity must be updated. On MSVC STL, the `rocwmma::*_v` forms now also report these types correctly. HIPRTC's trait implementation is unchanged.
* rocWMMA no longer specializes `std::is_arithmetic`, `std::is_floating_point`, or `std::is_signed` by default with libc++ 20 or later, or with an MSVC STL that annotates these traits, when the compiler supports the `no_specializations` attribute. These standard libraries reject such specializations, so rocWMMA now compiles there without extra flags. In this configuration the `std::` traits are false for the FP8/BF8 types and XF32. Other toolchains keep the legacy specializations by default. Define `ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS` as `0` or `1` to override the selection.
* Enabled existing FP32 GEMM validation cases on gfx1250 and gfx1251 in the test harness.
* Restructured the WMMA backend. Each native WMMA operation is described once, each target lists its operations explicitly, and smaller K values are served by one padding rule. Supported operations, selection and generated code are unchanged.
* A register layout transform without a transform path, for example between fragments whose register layouts are not compatible, is now a compile error. It used to return the input unchanged, which silently scrambled the data, with only a deprecation warning that `NDEBUG` disabled. Code that compiles such a kernel for every target but only runs it where it is supported can define `ROCWMMA_ALLOW_UNSUPPORTED_LAYOUT_TRANSFORM` to restore the previous behavior.
* **Source compatibility break:** `mma_sync` now fails to compile if the target supports the operand types but has no MMA instruction for the fragment size, for example 64x64x4 float16 on gfx9. Previously, it compiled but left the accumulator unchanged. Use a supported fragment size, for example by increasing K. Code that compiles a kernel for every target but only runs it where supported can define `ROCWMMA_ALLOW_UNSUPPORTED_MMA` to restore the previous no-op behavior on unsupported sizes. Operand types that the target does not support, for example float64 on gfx11, still compile and leave the accumulator unchanged, so that kernels can be selected at run time.

### Resolved issues

* Fixed WMMA compilation errors with compilers that do not implicitly convert between vector types of the same size.
* Fixed a `-Wconstant-logical-operand` warning from `mma_config.hpp` in every hipRTC compilation that includes `rocwmma.hpp`.
* Fixed `mma_sync` with an `xfloat32_t` accumulator leaving the accumulator unchanged. No target has an `xfloat32_t` accumulator, so it now fails to compile with a message to use a `float32_t` accumulator with `xfloat32_t` inputs. The data type support documentation listed xf32 / xf32 / xf32 for gfx942 and now lists xf32 / f32 / f32.
* Removed the `KPerMma` member of the MFMA backend (`Mfma_impl`) for accumulators smaller than 32 bits, for example `float16_t`. It referred to a member that no MFMA operation defines, so reading it or explicitly instantiating the backend failed to compile.
* Fixed `-Wundef` warnings in rocWMMA headers, so applications can build with `-Werror=undef`. Defining `NDEBUG` with no value no longer causes a preprocessor error.
* Fixed `mma_sync` leaving the accumulator unchanged for fragments larger than 16 in both M and N with a small K, for example 32x32x4 float16 and bfloat16 and 32x32x8 int8, float8 and bfloat8 on gfx9, and 32x64x2 float16 on gfx11 and gfx12. These fragments are computed as 16x16 blocks, and K is now padded with zeros so that each block has an MMA instruction. 32x32x2 float32 on gfx9, which failed to compile, is fixed by the same change. Fragments of the wave size in both M and N (64x64 on gfx9, 32x32 on gfx11 and gfx12) are not padded, because `apply_register_file` uses this size. They still need a K of at least one register per thread in a 16x16 block, for example 8 for float16 on gfx9.
* Fixed `matrix_a` and `matrix_b` fragments without a data layout (`void`) when they hold more than one mma block, for example 32x16x16 float16. Loading or storing them with the run-time `layout_t` overloads silently scrambled the data when the two layouts differed, and `mma_sync` was only correct for row-major A and column-major B. These fragments now keep the register layout of row-major A and column-major B.
* Fixed cooperative `accumulator` fragments. With more than one wave, `store_matrix_sync` after `load_matrix_sync` did not return the loaded data, and some sizes, such as 16x16 over two waves, failed to compile. Cooperative accumulators now keep the loaded register layout, like cooperative `matrix_a` and `matrix_b` fragments. As before, cooperative fragments can't be used with `mma_sync`.
* Fixed `fill_fragment` on padded `matrix_a` and `matrix_b` fragments, for example 16x16x6 float16, 16x16x2 float32 and 16x16x12 int8 on gfx9, also writing the fill value into the padding. `mma_sync` added the products of the padding, so the result was too large, for example 11 instead of 9 for A = B = 1 and C = 3 at 16x16x6. The padding is now zero, as after `load_matrix_sync`.
* Fixed a compilation error in `fill_fragment` for cooperative fragments, for example `fragment<matrix_a, 64, 64, 16, float16_t, row_major, coop_row_major_2d<256, 1>>` on gfx9: "Broadcast input and fragment access types do not match". Each wave now fills its own share of the fragment. As after `load_matrix_sync`, the padding of cooperative `matrix_a` and `matrix_b` fragments is zero.

### Upcoming changes

* The legacy `std::` specializations of `is_arithmetic`, `is_floating_point`, and `is_signed` for the FP8/BF8 types and XF32 are deprecated. The C++ standard forbids them. Uses of the specialized `std::` class traits now emit deprecation warnings; define `ROCWMMA_SUPPRESS_LEGACY_STD_TRAIT_DEPRECATION=1` to suppress them temporarily. Standard-library `_v` forms and traits queried inside system headers might not warn, so the diagnostics cannot find every use. rocWMMA 4.0.0 is planned to disable the specializations by default and rocWMMA 5.0.0 to remove them. Define `ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS=0` to adopt the permanent behavior now. See the [migration guide](docs/conceptual/migration-guide.rst).

## rocWMMA 2.2.2 for ROCm 10.3

### Changed

* int8 WMMA on gfx11, gfx1170, gfx1171, gfx1200 and gfx1201 now wraps on int32 overflow instead of saturating. This matches gfx1250, uint8 inputs, MFMA targets and the reference implementations. Results differ only when an int32 result overflows.
* Applications using OpenMP must now discover and link it explicitly instead of relying on `roc::rocwmma` to supply OpenMP flags and libraries. Use `find_package(OpenMP REQUIRED COMPONENTS CXX)` and link the application to `OpenMP::OpenMP_CXX`. Without this change, OpenMP loops may execute serially and calls to `omp_*` functions may fail to link.

### Resolved issues

* Removed the OpenMP requirement from the public CMake target and installed CMake package. OpenMP remains a dependency of samples, tests, and community samples; DEB/RPM OpenMP dependencies are scoped to client packages.
* Fixed uint8 WMMA with an int32 accumulator at BlockK 8 on gfx1170, gfx1171, gfx1200, gfx1201 and gfx1250. It was reported as unsupported, while a uint32 accumulator was reported as supported but failed to compile.
* Fixed `numeric_limits` for `xfloat32_t`, `bfloat16_t`, `float16_t`, `hfloat16_t`, `float8_fnuz_t` and `bfloat8_fnuz_t`. Only the member functions were specialized, so `is_specialized`, `digits` and the other data members were zero or false, and under hipRTC they were missing. Several values were also wrong: `xfloat32_t` `max()`, `lowest()` and `epsilon()` (now 2^-10), `bfloat16_t` and FNUZ fp8 `min()`, OCP E4M3 `max_exponent` and `has_signaling_NaN`, and the signaling NaNs of `xfloat32_t`, `bfloat16_t` and OCP E5M2, which were quiet. OCP E4M3 now declares `infinity()`. `has_denorm` of the OCP fp8 types is now a `float_denorm_style`, as the standard specifies, instead of a `bool`. For the fp8 types without infinity, `infinity()` returns zero, as for other types without infinity, instead of NaN. `maxExactInteger<xfloat32_t>()` now returns 2048 instead of 256. Test validation that scales its tolerance by `epsilon()` is less strict for `xfloat32_t` data, in line with `float16_t`, which has the same precision.
* Fixed `xfloat32_t(float)` turning a NaN into infinity when the NaN payload was only in the 13 low mantissa bits that `xfloat32_t` drops. The truncating constructor now keeps such values NaN in the same way as the rounding constructor.
* Fixed comparisons involving NaN. `xfloat32_t` `<=` and `>=` returned true when either value was NaN. fp8 and bf8 `==` and `!=`, both OCP and FNUZ, compared the raw bits, so a NaN compared equal to itself and `+0 == -0` was false. All of these now compare the values as `float`. Code that detects NaN sentinels with `x == nanValue` must use `isnan` instead. Code that requires bitwise equality must compare the stored bit representations explicitly. The `bfloat16_t` comparison operators come from HIP and are unchanged.
* Fixed `rocwmma::convert<bfloat16_t>` from `double` rounding twice, first to `float` and then to `bfloat16_t`, which could give a result one unit in the last place too small or too large. For example, 1 + 2^-8 + 2^-40 gave 1 instead of 1 + 2^-7. It now rounds once to nearest even, on host and device, including for subnormal values and values that overflow to infinity.
* Fixed a compilation error when `rocwmma_transforms.hpp` is included before `rocwmma.hpp`, or on its own.
* Fixed compilation with `HIP_NO_HALF` defined. The MFMA backend referred to `hfloat16_t`, which is not available in that configuration.
* Fixed a `-Wc++11-narrowing` compilation error in `fill_fragment` when the value type differs from the fragment data type, for example an `int` value for a `float32_t` fragment. This error appeared with hipRTC and when the rocWMMA headers are not system headers.
* Fixed a compilation error in the host pass for `mma_sync` with mixed `float8_t` and `bfloat8_t` inputs on gfx12 when the kernel is not guarded by an architecture check.
* Fixed `float8_t` and `bfloat8_t` operators and `rocwmma::numeric_limits` with hipRTC on gfx950 and gfx12. Comparisons failed to compile as ambiguous, and `numeric_limits` failed to link.
* Added missing `<cstddef>` and `<ostream>` includes to rocWMMA headers that use `size_t` and `std::ostream`.

## rocWMMA 2.2.2 for ROCm 10.2

### Added

* Added support for the `gfx1250-strict` target.
* Added community samples for grouped MoE GEMM (`grouped_gemm_moe`), Stream-K GEMM (`simple_gemm_streamk`), and Flash Attention v2 (`simple_flash_attn_v2`).
* Added host tests for test-kernel generation.

### Changed

* Reduced test build time through shared support objects, split GEMM instantiations, and lower template overhead.
* Consolidated documentation dependencies in `rocm-docs-core`.

### Resolved issues

* Fixed HIP and OpenMP dependency discovery in the installed CMake package.
* Fixed host/device annotations on constexpr functions for compatibility with stricter Clang diagnostics.
* Fixed resource leaks in DLRM and hipRTC regression tests.

## Since last release (ROCm 7.12)

### Added

* Added gfx1170 and gfx1171 WMMA support for FP16, BF16, INT8, FP8 and BF8 inputs.

* Added the following community samples for external contributions, with build support and documentation
  * `simple_gemm_silu`: demonstrates a GEMM + SiLU fused operator using the rocWMMA API
  * `simple_gemm_fusion`: demonstrates block-tile-level dual-GEMM fusion using the rocWMMA API
  * `simple_gemm_swiglu`: demonstrates a SwiGLU fused dual-GEMM kernel (LLaMA/Mistral FFN gate layer) using the rocWMMA API

### Changed

* Updated the `find_package` search for OpenMP to prefer the `openmp-config.cmake` provided by ROCm, with a fallback to module search mode.
* Updated `INSTALL_RPATH` and added `BUILD_RPATH` for OpenMP

### Resolved issues

* Improved HIP RTC regression test portability when deployed outside the default path

## rocWMMA 2.2.0 for ROCm 7.2.0

### Added

* Added sample `perf_i8gemm` to demonstrate `int8_t` as matrix input data type
* Added support for the gfx1150 target

### Changed

* Removed unnecessary const keyword to avoid compiler warnings
* rocWMMA has been moved into the new rocm-libraries "monorepo" repository (https://github.com/ROCm/rocm-libraries). This repository consolidates a number of separate ROCm libraries and shared components.
  * The repository migration requires a few changes to the CMake configuration of rocWMMA
  * The repository migration rquired the GTest dependency to be updated to v1.16.0

### Resolved issues

* Skip invalid test configurations when using 'register file' LDS mapping
* Ensured transform functions in samples are only available on the device

## rocWMMA 2.1.0 for ROCm 7.1.1

### Added

* Added more unit tests to increase the code coverage.

### Changed

* Increased compile timeout and improved visualization in `math-ci`.

### Removed

* Removed absolute paths from the `RPATH` of sample and test binary files.

### Resolved issues

* Fixed issues caused by HIP changes:
    * Removed the .data member from HIP_vector_type.
    * Broadcast constructor now only writes to the first vector element.
* Fixed a bug related to `int32_t` usage in `hipRTC_gemm` for gfx942, caused by breaking changes in HIP.
* Replaced `#pragma unroll` with `static for` to fix a bug caused by the upgraded compiler which no longer supports using `#pragma unroll` with template parameter indices.
* Corrected test predicates for `BLK` and `VW` cooperative kernels.
* Modified `compute_utils.sh` in `build-infra` to ensure rocWMMA is built with gfx1151 target for ROCm 7.0 and beyond.

## rocWMMA 2.0.0 for ROCm 7.0.0

### Added

* Added internal register layout transforms to support interleaved MMA layouts
* Added support for the gfx950 target
* Added mixed input `bf8` / `fp8` types for MMA support
* Added fragment scheduler API objects to embed thread block cooperation properties in fragments

### Changed

* Augmented load / store / MMA internals with static loop unrolling
* rocWMMA mma_sync API now supports `wave tile` fragment sizes
* rocWMMA cooperative fragments are now expressed with fragment scheduler template arguments
* rocWMMA cooperative fragments now use the same base API as non-cooperative fragments
* rocWMMA cooperative fragments register usage footprint has been reduced
* rocWMMA fragments now support partial tile sizes with padding

### Optimized

* Added internal flow control barriers to improve assembly code generation and overall performance
* Enabled interleaved layouts by default in MMA to improve overall performance

### Removed

* Removed support for the gfx940 and gfx941 targets
* Removed the rocWMMA cooperative API
* Removed wave count template parameters from transforms APIs

### Resolved issues

* Fixed a validation issue for small precision compute types `< B32` on gfx9
* Fixed CMake validation of compiler support for `bf8` / `fp8` types
* Fixed linkage of rocwmma::synchronize_workgroup to inline

## rocWMMA 1.7.0 for ROCm 6.4.0

### Added

* Added interleaved layouts that enhance the performance of GEMM operations
* Added emulation test suites. These suites are lightweight and well-suited for execution on emulator platforms

### Changed

* Used GPU_TARGETS instead of AMDGPU_TARGETS in `cmakelists.txt`
* The binary sizes can be reduced on supported compilers by using the `--offload-compress` compiler flag

### Resolved issues

* For a CMake bug workaround, set `CMAKE_NO_BUILTIN_CHRPATH` when `BUILD_OFFLOAD_COMPRESS` is unset

## rocWMMA 1.6.0 for ROCm 6.3.0

### Added

* Added OCP f8/bf8 datatype support
* Added support for gfx12 architecture targets

### Changed

* Optimized some aos<->soa transforms with half-rotation offsets
* Refactored the rocBLAS reference entry point for validation and benchmarking
* ROCWMMA_* preprocessor configurations are now all assigned values
* Updated the default architecture targets for ASAN builds
* Updated the actor-critic implementation

### Resolved issues

* Fixed a bug in f64 validation due to faulty typecasting
* Fixed a bug causing runtime compilation errors with hipRTC
* Various documentation updates and fixes

### Upcoming changes

* rocWMMA 2.x plans to augment fragment API objects with additional meta-properties which will improve API expressiveness and configurability of parameters including multiple-wave cooperation. As part of this change, cooperative rocWMMA API functions `load_matrix_coop_sync` and `store_matrix_coop_sync` will become deprecated in a future ROCm release.

## rocWMMA 1.5.0 for ROCm 6.2.0

### Additions

* Added internal utilities for element-wise vector transforms
* Added internal utilities for cross-lane vector transforms
* Implemented internal aos<->soa transforms for block sizes of 16, 32, 64, 128 and 256 and vector widths of 2, 4, 8 and 16
* Added tests for new internal transforms

### Changes

* Improved loading layouts by increasing vector width for fragments with blockDim > 32
* API applyDataLayout transform now accepts WaveCount template argument for cooperative fragments
* API applyDataLayout transform now physically applies aos<->soa transform as necessary
* Refactored entry-point of std library usage to improve hipRTC support
* Documentation updates for installation, programmer's guide and API reference

### Fixes

* Fixed some header includes ordering to improve portability

## rocWMMA 1.4.0 for ROCm 6.1.0

### Additions

* Added bf16 support for hipRTC sample

### Changes

* Changed Clang C++ version to C++17
* Updated rocwmma_coop API
* Linked rocWMMA to hiprtc

### Fixes

* Fixed compile/runtime arch checks
* Built all test in large code model
* Removed inefficient branching in layout loop unrolling

## rocWMMA 1.3.0 for ROCm 6.0.0

### Additions

* Support for gfx940, gfx941, and gfx942 targets
* Support for f8, bf8, and xfloat32 data types
* support for `HIP_NO_HALF`, `__ HIP_NO_HALF_CONVERSIONS__`, and
    `__ HIP_NO_HALF_OPERATORS__` (e.g., PyTorch environment)

### Changes

* rocWMMA with hipRTC now supports `bfloat16_t` data type
* gfx11 WMMA now uses lane swap instead of broadcast for layout adjustment
* Updated samples GEMM parameter validation on host arch

### Fixes

* Disabled GoogleTest static library deployment
* Extended tests now build in large code model

## rocWMMA 1.2.0 for ROCm 5.7.0

### Changes

* Fixed a synchronization bug
* Updated rocWMMA CMake versioning

## rocWMMA 1.1.0 for ROCm 5.6.0

### Additions

* Cross-lane operation backends (Blend, Permute, Swizzle, and Dpp)
* GPU kernels for rocWMMA unit test pre-process and post-process operations (fill, validation)
* Performance GEMM samples for half, single, and double precision
* rocWMMA CMake versioning
* Vectorized support in coordinate transforms
* Included ROCm SMI for runtime clock rate detection
* Fragment transforms for transpose and change data layout

### Changes

* Default to GPU rocBLAS validation against rocWMMA
* Re-enabled int8 GEMM tests on gfx9
* Upgraded to C++17
* Restructured the unit test folder for consistency
* Consolidated rocWMMA samples common code

## rocWMMA 1.0 for ROCm 5.5.0

### Additions

* Support for Wave32 on gfx11+
* Infrastructure changes to support hipRTC
* Performance tracking system
* Library config to support multiple architectures
* Vector cross-lane operations support

### Changes

* Modified the assignment of hardware information
* Modified data access for unsigned data types
* Refactored vector backend to be compatible with `HIP_vector_type`

## rocWMMA 0.9 for ROCm 5.4.0

### Additions

* GEMM driver APIs for flow control built-ins
* benchmark logging systems
* Restructured tests to follow naming convention; added macros for test generation

### Changes

* Changed CMake to accommodate the modified test infrastructure
* Fine-tuned the multi-block kernels with and without lDs
* Adjusted maximum vector width to dWordx4
* Updated efficiencies to display as whole number percentages
* Updated throughput from GFlops/s to TFlops/s
* Reset the ad-hoc tests to use smaller sizes
* Modified the output validation to use CPU-based implementation against rocWMMA
* Modified the extended vector test to return error codes for memory allocation failures

## rocWMMA 0.8 for ROCm 5.3.0

### Additions

* Runtime checks to disable tests on non-target GPUS
* Workgroup-aware GEMM kernels
* Workgroup-aware validation and benchmark test suite
* Warm-up run to existing tests

### Changes

* Refactored `lds_mapping_util` into GEMM global, local mapping, GEMM driver, GEMM config, and
  scheduling classes
* Modified resource allocation and tracking of GEMM and DLRM buffers
* Improved low-level data loading patterns
* Reduced branching on cooperative load and store
* Updated GEMV sample
* Updated GEMM sample

## rocWMMA 0.7 for ROCm 5.2.0

### Additions

* Unit tests for DLRM kernels
* GEMM sample
* DLRM sample
* SGEMV sample
* Unit tests for cooperative WMMA load and stores
* Unit tests for `IOBarrier.h`
* WMMA load and store tests for different matrix types (A, B, and Accumulator)
* More block sizes (1, 2, 4, 8) to test `MmaSyncMultiTest`
* Block sizes 4, 8 to test `MmaSynMultiLdsTest`
* Support for WMMA load and store layouts with a block dimension greater than 64
* IOShape structure to define the attributes of mapping and layouts for all WMMA matrix types
* CI testing for rocWMMA

### Changes

* Renamed WMMA to rocWMMA in CMake, header files, and documentation
* Renamed library files
* Modified `Layout.h` to use different matrix offset calculations (base offset, incremental offset, and
  cumulative offset)
* Opaque load and store continue to use incremental offsets as they fill the entire block
* Cooperative load and store use cumulative offsets as they fill only small portions for the entire block
* Increased max split counts to 64 for cooperative load and store
* Moved all the WMMA definitions and API headers to the rocWMMA namespace
* Modified WMMA fill unit tests to validate all matrix types (A, B, Accumulator)

## rocWMMA 0.6

### Additions

* Unit tests for `MappingUtil.h`
* Unit tests for `Layout.h`
* Unit tests for non-native vector class in `Types.h`
* Unit tests for WMMA load and store contamination check
* Doxygen support for rocWMMA documentation
* MFMA barrier in `IOBarrier.h`
* A CMake flag to support WMMA kernel assembly code generation
* MMA sync test WMMA operation with LDS usage
* A script to generate the plots of different WMMA benchmarks
* Multi-block kernels with LDS usage
* Unit tests for multi-block WMMA kernels

### Changes

* Modified GLlops calculation to accommodate multiple devices
* Removed half-types packing quirk with col major output
* Moved HIP resource management to `HipResource` class
* Fixed NaN errors during output comparison

## rocWMMA 0.5

### Additions

* Templatization for the `amdgcn_convert` class
* WMMA load, store, and fill support for integral data types and float64
* MFMA support for i8
* Support for `bf16_1k` MFMA instructions
* Code to identify the card type and its support during runtime

### Changes

* Refactored and simplified `IOBroadcast.h`
* Modified the fragment interface compatible with NVIDIA's definition
* Modified CMake to create a lean build of the rocWMMA library

## rocWMMA 0.4

### Additions

* CMake support for the library and unit tests
* Integrated unit test with GoogleTest and OpenMP
* Host overload operators for `hfloat16_t`

### Fixes

* Relative error calculation for non-integral data comparison
* Assembly generation of cooperative load and store code
* Compiler issues with new versions of ROCm

### Changes

* Sped up compilation time by moving thread block sizes to function arguments instead of template
  parameters
* Moved all the existing unit tests to a `test` folder
* Moved all the header files to `library/include`
* Modified `Layout.h` to use RowNT/ColNT to eliminate LDS usage in `mma_sync`
* Deprecated buffer load/store and local load/store

## rocWMMA 0.3

### Additions

* support for the bfloat16 compute type

### Changes

* Renamed `__half` to `hfloat_16` for consistency
* Modified `Convert.h` to support native to bfloat16 conversion and vice versa
* Modified `IOBroadCast.h` to incorporate bfloat16 data packing
* Modified `IOTraits.h` to add bfloat16 packing traits
* Modified `MFMA.h` to add MFMA invocation calls to bfloat16 data
* Modified WMMA types to include `bfloat16_t`
* Modified the WMMA load, store, and MMA unit tests to validate bfloat16

## rocWMMA 0.2

### Additions

* Support for fp16 compute type
* Direct MFMA support for non-native `__half` data type

### Changes

* Adjusted the vector storage to accommodate non-native types
* Fixed data comparison operators for fp16 data types
* Modified `Convert.h` to support native to `__half` conversion and vice versa
* Modified `IOBroadCast.h` to incorporate `__half` data packing
* Modified `IOTraits.h` to add `__half` packing traits
* Modified `MFMA.h` to add MFMA invocation calls to `__half` data
* Modified WMMA Types to include `__half _t`
* Modified the WMMA load, store, and MMA unit tests to validate `__half`

## rocWMMA 0.1

### Additions

* Defined a WMMA namespace with the supported matrix types, memory, and layouts
* Defined a fragment datatype to control the data transfer between HIP and MFMA
* Implemented the rocWMMA functions : `load_matrix_sync`, `load_matrix_coop_sync`,
  `store_matrix_sync`, `fill_fragment`, and `mma_sync`
* Implemented `Types.h` to define the supported data types
* Implemented the class `IOTraits` to define packing traits for the defined types as WMMA works on the
  packed registers
* Buffer load, store to support LLVM data instructions
* Opaque load, store
* Cooperative load, store to optimize the memory overhead
* Local load, store to perform register packing
* Implemented `Convert.h` to perform non-native data type conversion to native types and vice versa
* `IOBroadcast` class to perform packing for all input data (multiple registers)
* Implemented `IOConfig` to set the optimal input/output configurations for rocWMMA matrix types
* Implemented `IOPack` and `IOUnpack` to convert the unpacked device memory into packed registers
  and vice versa
* `Layout` class to define the data layout in matrix space
* MFMA to call the low-level MFMA hardware instructions
* Implemented the `MappingUtil` class to map from workgroup configurations to functional wave units
* `Performance.h` to compute GFLOPS based on hardware configurations
* `Reference.h` to implement the CPU GEMM operation
* `Utils.h` to implement matrix data operations
* `rocBLASReference.h` to invoke the rocBLAS GEMM function
* Unit tests to validate WMMA APIs (`load`, `store`, `fill`, and `mma`)
* Makefile support to build library and tests
