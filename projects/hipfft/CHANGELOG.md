# Changelog for hipFFT

Documentation for hipFFT is available at
[https://rocm.docs.amd.com/projects/hipFFT/en/latest/](https://rocm.docs.amd.com/projects/hipFFT/en/latest/).

## (Unreleased) hipFFT 1.0.29

### Changed

* `hipfftXtSetWorkArea` is now declared in `hipfftXt.h`, where it belongs. The declaration remains in `hipfft.h` for compatibility, is hidden from the documentation, and will be removed in a future release. Code that uses it must include 
  `hipfftXt.h`.

### Resolved issues

* `hipfftCreate` no longer leaks the plan it allocates when it fails.
* `hipfftPlan1d`, `hipfftPlan2d`, `hipfftPlan3d` and `hipfftPlanMany` now destroy the plan
  and return an invalid handle when they fail, instead of returning a plan that callers
  had to destroy (aligning behavior across backends).
### Removed

* Removed the explicit gfx90c compilation target. gfx90c now uses the generic `amdgcnspirv` target.

## hipFFT 1.0.28 for ROCm 10.3

### Resolved issues

* `hipfftXtMemcpy` with `HIPFFT_COPY_DEVICE_TO_DEVICE` no longer returns
  `HIPFFT_INTERNAL_ERROR` when direct peer access is unavailable, and no longer
  calls `hipDeviceEnablePeerAccess`. The copy uses `hipMemcpyPeerAsync`. The
  runtime stages through host memory when the devices cannot access each other.

* Fixed the public headers to work in a pure-C (not C++) program.

### Known issues

* `hipfftXtSetWorkArea` is incorrectly declared in `hipfft.h`, when it should instead be declared in `hipfftXt.h`.  This 
  will be fixed in a future release.

## hipFFT 1.0.27 for ROCm 10.2

### Changed

* Minor internal changes.

## hipFFT 1.0.26 for ROCm 10.1

### Added

* Added amdgcnspirv architecture to client programs, so that they are functional even on gfx architectures that they have not been explicitly compiled in.
* `hipfftXtSetWorkArea` API for setting work areas on single-process, multi-device plans.

* Implemented `hipfftXtSetJITCallback` API, to allow for user-defined device functions to be called when loading
  input or storing output of a transform.  These callback functions are specified after a plan is allocated with
  `hipfftCreate` but before the plan is initialized with one of the `MakePlan` functions.  The backend FFT library
  will Just-In-Time (JIT) compile the code into its own kernels.

  On AMD platforms, the device function is provided as SPIR-V.  On CUDA platforms, the device function is provided as
  LTO-IR fatbin.

  These APIs are not currently compatible with multi-GPU transforms.  This
  support will be added in a future release of hipFFT.

### Changed

* Modified the rocFFT backend's implementation details of hipFFT so that cuFFT backend's
  behavior is matched for single-process, multi-device plans configured via
  `hipfftMakePlan{2,3}d` and `hipfftMakePlanMany`, with respect to data distribution
  within descriptors. Behaviors are now aligned for unbatched multi-dimensional transforms
  (in-place only) and all batched transforms (in-place and out-of-place).
  Multi-device, unbatched one-dimensional transforms remain unimplemented pending
  further analyses of the exact behavior(s) to be matched.

### Deprecations

* The `hipfftXtSetCallback` and `hipfftXtClearCallback` APIs are now deprecated and will be removed in a future
  release.  They allow for specifying callbacks as device function pointers at plan execution time, but rocFFT cannot
  optimize the combined code.  Instead, users should specify JIT callbacks with `hipfftXtSetJITCallback` before
  initializing the plan.

### Resolved issues

* Fixed a hang when creating a plan with a zero length or zero batch. These now return `HIPFFT_INVALID_SIZE`.
* `hipfftGetSize*` work area estimates now account for the plan's pre-initialization
  state (e.g. multi-device configuration) instead of ignoring it.

## hipFFT 1.0.25 for ROCm 10.0

### Changed

* Minor internal changes.

## hipFFT 1.0.24 for ROCm 7.14

### Added

* Support for the gfx1250 architecture.

## hipFFT 1.0.23 for ROCm 7.13

### Added

* hipFFTW plan creation functions for advanced and general plans:

  * fftw_plan_many_dft
  * fftwf_plan_many_dft
  * fftw_plan_many_dft_r2c
  * fftwf_plan_many_dft_r2c
  * fftw_plan_many_dft_c2r
  * fftwf_plan_many_dft_c2r
  * fftw_plan_guru_dft
  * fftwf_plan_guru_dft
  * fftw_plan_guru_dft_r2c
  * fftwf_plan_guru_dft_r2c
  * fftw_plan_guru_dft_c2r
  * fftwf_plan_guru_dft_c2r
  * fftw_plan_guru64_dft
  * fftwf_plan_guru64_dft
  * fftw_plan_guru64_dft_r2c
  * fftwf_plan_guru64_dft_r2c
  * fftw_plan_guru64_dft_c2r
  * fftwf_plan_guru64_dft_c2r

### Changed

* Moved library to C++20 standard.
* Removed Boost as a dependency for clients and samples.
* Callback functions specified as function pointers to hipfftXtSetCallback will be deprecated in a future release.

### Added
* Support for gfx1150 architecture.
* Support for the gfx90c compilation target.

### Resolved issues

* Fixed potential launch failure of data generation kernels in test and benchmark programs.

## hipFFT 1.0.22 for ROCm 7.2.0

### Added

* hipFFTW execution functions, where input and output data buffers differ from the
  buffers specified at plan creation:

  * fftw_execute_dft
  * fftwf_execute_dft
  * fftw_execute_dft_r2c
  * fftwf_execute_dft_r2c
  * fftw_execute_dft_c2r
  * fftwf_execute_dft_c2r

## hipFFT 1.0.21 for ROCm 7.1.0

### Added

* Improved test coverage of multi-stream plans.
* Improved test coverage of user-specified work areas.
* Improved test coverage of default stride calculation.
* **[Experimental]** Introduced the hipFFTW library, interfacing rocFFT on AMD platforms using the same symbols as FFTW3 (with partial support).
* Support for the gfx1152 and gfx1153 architectures

## hipFFT 1.0.20 for ROCm 7.0.0

### Added

* Added gfx950 support.

### Removed

* Removed hipfft-rider legacy compatibility from clients
* Remove support for the gfx940 and gfx941 targets from the client programs.

## hipFFT 1.0.18 for ROCm 6.4.0

### Added

* Implemented the `hipfftMpAttachComm`, `hipfftXtSetDistribution`, and `hipfftXtSetSubformatDefault` APIs to allow
  computing FFTs that are distributed between multiple MPI (Message Passing Interface) processes.  These APIs can be enabled
  with the `HIPFFT_MPI_ENABLE` CMake option, which defaults to `OFF`.
* The backend FFT library called by hipFFT must support MPI for these APIs to work.

### Changed

* Building with the address sanitizer option sets xnack+ for the relevant GPU
  architectures.
* Use find_package CUDAToolkit instead of CUDA in cmake for modern-cmake compatibility.
* The `AMDGPU_TARGETS` build variable should be replaced with `GPU_TARGETS`. `AMDGPU_TARGETS` is deprecated.

### Resolved issues

* Fixed client packages to depend on hipRAND instead of rocRAND.

## hipFFT 1.0.17 for ROCm 6.3.0

### Added

* Support for the gfx1151, gfx1200, and gfx1201 architectures
* hipfft-test now includes a --smoketest option.

### Changed

* The AMD backend is now compiled using amdclang++ instead of hipcc. The NVIDIA CUDA backend still uses hipcc-nvcc.
* CLI11 replaces Boost Program Options as the command line parser for clients.

## hipFFT 1.0.16 for ROCm 6.2.4

### Changed
* Support gfx1151 architecture.

## hipFFT 1.0.15 for ROCm 6.2.0

### Fixes

* Added hip::host as a public link library, as hipfft.h includes HIP runtime headers.
* Prevent C++ exceptions leaking from public API functions.
* Make output of hipfftXt match cufftXt in geometry and alignment for 2D and 3D FFTs.

## hipFFT 1.0.14 for ROCm 6.1.0

### Changes

* When building hipFFT from source, rocFFT code no longer needs to be initialized as a git submodule.

### Fixes

* Fixed error when creating length-1 plans.

## hipFFT 1.0.13 for ROCm 6.0.0

### Changes

* `hipfft-rider` has been renamed to `hipfft-bench`; it is controlled by the `BUILD_CLIENTS_BENCH`
  CMake option (note that a link for the old file name is installed, and the old `BUILD_CLIENTS_RIDER`
  CMake option is accepted for backwards compatibility, but both will be removed in a future release)
* Binaries in debug builds no longer have a `-d` suffix
* The minimum rocFFT required version has been updated to 1.0.21

### Additions

* `hipfftXtSetGPUs`, `hipfftXtMalloc, hipfftXtMemcpy`, `hipfftXtFree`, and `hipfftXtExecDescriptor` APIs
  have been implemented to allow FFT computing on multiple devices in a single process

## hipFFT 1.0.12 for ROCm 5.6.0

### Additions

* `hipfftXtMakePlanMany`, `hipfftXtGetSizeMany`, and `hipfftXtExec` APIs have been implemented to
  allow half-precision transform requests

### Changes

* Added the `--precision` argument to benchmark and test clients (`--double` is still accepted, but has
  been deprecated as a method to request a double-precision transform)

## hipFFT 1.0.11 for ROCm 5.5.0

### Fixes

* Fixed old version ROCm include and lib folders that were not removed during upgrades

## hipFFT 1.0.10 for ROCm 5.4.0

### Additions

* Added the `hipfftExtPlanScaleFactor` API to efficiently multiply each output element of an FFT by a
  given scaling factor (result scaling must be supported in the backend FFT library)

### Changes

* rocFFT 1.0.19 or higher is now required for hipFFT builds on the rocFFT backend
* Data are initialized directly on GPUs using hipRAND
* Updated build files now use standard C++17

## hipFFT 1.0.9 for ROCm 5.3.0

### Changes

* Cleaned up build warnings
* GNUInstallDirs enhancements
* GoogleTest 1.11 is required

## hipFFT 1.0.8 for ROCm 5.2.0

### Additions

* Added file and folder reorganization changes with backward compatibility support when using
  rocm-cmake wrapper functions
* New packages for test and benchmark executables on all supported operating systems that use
  CPack
* Implemented `hipfftMakePlanMany64` and `hipfftGetSizeMany64`

## hipFFT 1.0.7 for ROCm 5.1.0

### Changes

* Use `fft_params` struct for accuracy and benchmark clients

## hipFFT 1.0.6 for ROCm 5.0.0

### Fixes

* Incorrect reporting of rocFFT version

### Changes

* Unconditionally enabled callback functionality: On the CUDA backend, callbacks only run
  correctly when hipFFT is built as a static library, and linked against the static cuFFT library

## hipFFT 1.0.5 for ROCm 4.5.0

### Additions

* Added support for Windows 10 as a build target

### Changes

* Packaging has been split into a runtime package (`hipfft`) and a development package
  (`hipfft-devel`):
  The development package depends on the runtime package. When installing the runtime package,
  the package manager will suggest the installation of the development package to aid users
  transitioning from the previous version's combined package. This suggestion by package manager is
  for all supported operating systems (except CentOS 7) to aid in the transition. The `suggestion`
  feature in the runtime package is introduced as a deprecated feature and will be removed in a future
  ROCm release.

## hipFFT 1.0.4 for ROCm 4.4.0

### Fixes

* Add calls to rocFFT setup and cleanup
* CMake fixes for clients and backend support

### Additions

* Added support for Windows 10 as a build target

## hipFFT 1.0.3 for ROCm 4.3.0

### Fixes

* CMake updates

### Additions

* New callback API in `hipfftXt.h` header

## hipFFT 1.0.2 for ROCm 4.2.0

* No changes

## hipFFT 1.0.1 for ROCm 4.1.0

### Fixes

* Batch support for `hipfftMakePlanMany`
* Work area handling during plan creation and `hipfftSetWorkArea`
* Honour `autoAllocate` flag

### Changes

* Testing infrastructure reuses code from [rocFFT](https://github.com/ROCmSoftwarePlatform/rocFFT)
