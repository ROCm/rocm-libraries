# Changelog for hipSPARSE

Documentation for hipSPARSE is available at
[https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/](https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/).


## (Unreleased) hipSPARSE 4.10.0

### Changed
* `hipsparseDenseToSparse` and `hipsparseSparseToDense` now return `HIPSPARSE_STATUS_INVALID_VALUE` when the dense and sparse dimensions differ, for every format. A BSR descriptor, whose `mb` and `nb` count blocks, is compared as `mb * rowBlockDim` by `nb * colBlockDim`. A blocked ELL descriptor whose rows or columns were rounded up past the dense size is rejected.
* `hipsparseCreateBlockedEll` and `hipsparseCreateConstBlockedEll` now return `HIPSPARSE_STATUS_INVALID_VALUE` when `ellCols` is not a multiple of the block size, so a width that used to succeed with a partial last block now fails. They also return it when `rows * ellCols` does not fit in `int64_t`. They accept an `ellCols` up to `cols` rounded up to a multiple of the block size.
* `hipsparseDenseToSparse_bufferSize` now returns `HIPSPARSE_STATUS_NOT_SUPPORTED` when the sparse matrix is not in CSR, CSC, COO, or blocked ELL format, as `hipsparseDenseToSparse_analysis` and `hipsparseDenseToSparse_convert` already did. It previously returned success without setting the buffer size. For blocked ELL, it returns `HIPSPARSE_STATUS_INVALID_VALUE` when the block-row workspace does not fit in `size_t`.
* `hipsparseSpMM` returns `HIPSPARSE_STATUS_NOT_SUPPORTED` when the blocked ELL columns are not a multiple of the block size. To multiply such a matrix, pad the dense matrix with zero columns to whole blocks before `hipsparseDenseToSparse_convert`, and pad the rows of B to match. `hipsparseSpMM` returns `HIPSPARSE_STATUS_INVALID_VALUE` when the result rows differ from the blocked ELL rows of a non-transposed product.

### Resolved issues
* With the ROCm backend, `hipsparseSpMM_bufferSize`, `hipsparseSpMM_preprocess`, and `hipsparseSpMM` now return `HIPSPARSE_STATUS_NOT_SUPPORTED` for a BSR matrix when the batch count of A, B, or C is not 1. Previously, all three calls could return `HIPSPARSE_STATUS_SUCCESS` even when `hipsparseSpMM` computed only the first batch. The `hipsparseSpMM` documentation no longer lists Blocked ELL as supporting batched computation.
* Fixed the routines that take an enumeration (`hipDataType`, `hipsparseOperation_t`, `hipsparseFillMode_t`, `hipsparseOrder_t`, the algorithm enumerations, and the others), which could throw a C++ exception out of the C API when the value was not a valid enumerator. They now validate each enumeration in parameter order. A value outside the enumeration returns `HIPSPARSE_STATUS_INVALID_VALUE`. A valid value that the backend does not support, such as `HIPSPARSE_INDEX_16U` with the rocSPARSE backend, returns `HIPSPARSE_STATUS_NOT_SUPPORTED`.
* Fixed incorrect results from `hipsparseSpMV` with `HIPSPARSE_SPMV_CSR_ALG3` for CSR and CSC matrices. For non-transposed CSR and for transposed or conjugate-transposed CSC, part of the sum of the first row, or of the first column for CSC, could be added to `y[0]` a second time. For transposed or conjugate-transposed CSR and for non-transposed CSC, a NaN or infinity in `x[0]` could incorrectly make `y[0]` NaN even without a `(0, 0)` entry.
* Fixed `hipsparseXgebsr2gebsc` on AMD GPUs writing through a null `bscColPtr` when the matrix has block rows and block columns but no stored blocks (`mb > 0`, `nb > 0`, `nnzb == 0`). It now returns `HIPSPARSE_STATUS_SUCCESS` without writing, as it already did for `mb == 0` or `nb == 0` and as cuSPARSE does. The documentation now states that the array arguments may be null when `mb`, `nb`, or `nnzb` is zero.
* Fixed `hipsparse.h` not compiling as C99, C11, or C17 with `-pedantic-errors`, or as C++11 or C++14 with Clang and `-pedantic-errors`. Using a deprecated function or enumerator still warns with its message. The documentation now marks `HIPSPARSE_ORDER_COLUMN` and `hipsparseSpSM_solve` as deprecated, and the `HIPSPARSE_ORDER_COLUMN` message now says it will be removed in a future release.
* With the [ILU0 fix in rocSPARSE 5.4.0](https://github.com/ROCm/rocm-libraries/pull/16213), `hipsparseXcsrilu02_zeroPivot` and `hipsparseXbsrilu02_zeroPivot` now return `HIPSPARSE_STATUS_ZERO_PIVOT` and the first affected row (block row for BSR) when a pivot is exactly zero after numeric boost. Previously, they returned `HIPSPARSE_STATUS_SUCCESS` and position -1 when numeric boost was enabled and a pivot was exactly zero after the boost.

## (Unreleased) hipSPARSE 4.9.0

### Changed
* Build dependency and test-data handling has changed:
  * ROCmCMakeBuildTools 0.11.0 or later is now required. By default, CMake configuration fails when it isn't found instead of downloading rocm-cmake from GitHub. Configure with `-DALLOW_FETCH_DEPS=ON` to download rocm-cmake 0.14.0 from ROCm 7.2.4 instead. The deprecated `ROCM` package fallback was removed.
  * GoogleTest must be installed before building the clients. Alternatively, set `FETCHCONTENT_SOURCE_DIR_GOOGLETEST` to a googletest source tree, or configure with `-DALLOW_FETCH_DEPS=ON` to download GoogleTest 1.15.2. Both options build GoogleTest statically and don't install it.
* `install.sh -d` no longer configures and installs the `deps` directory.
* The 19 SuiteSparse test matrices are now stored with DVC in `clients/matrices`. Run `dvc pull -R projects/hipsparse/clients/matrices` before building the tests. In a sparse checkout, add the repository-root `.dvc` directory first with `git sparse-checkout add .dvc`. By default, CMake configuration fails when matrices are missing instead of downloading them from SuiteSparse. Configure with `-DALLOW_FETCH_DEPS=ON` to download them instead, which also applies to `HIPSPARSE_TEST_MIRROR`. The `--matrices-dir` options of `install.sh` and `rmake.py` still download missing matrices.

### Removed
* Removed the no-op `deps` CMake project and the unused `deps/external-gtest.cmake`.

### Resolved issues
* Fixed `hipsparseGetVersion`, which crashed when `version` was a null pointer. It now returns `HIPSPARSE_STATUS_INVALID_VALUE`.
* Fixed missing documentation in IDEs, clangd and libclang-based binding generators. Every S/D/C/Z variant of a routine family now carries the family's documentation instead of only the first variant. Documentation for generic API functions and the `hipsparseStatus_t` and `hipsparseCsr2CscAlg_t` types is now attached to their declarations. Corrected the documentation of `hipsparseXgtsv2_bufferSizeExt`, `hipsparseXgebsr2gebsc_bufferSize`, `hipsparseXgebsr2gebsc`, `hipsparseXpruneDense2csr_bufferSizeExt`, `hipsparseXcsric02`, `hipsparseXbsric02`, `hipsparseXcsrsv2_solve`, and `hipsparseXgpsvInterleavedBatch`.
* Fixed an integer overflow in `hipsparseXcsr2hyb` when processing matrices whose padded ELL part exceeds `INT32_MAX` (~2.1 billion) elements. The overflow caused the ELL element count to wrap to an incorrect value, resulting in undersized ELL device allocations and out-of-bounds device writes during CSR-to-HYB conversion.
* Fixed `hipsparseSpGEMM_workEstimation`, `hipsparseSpGEMM_compute`, and the `hipsparseSpGEMMreuse` routines, which returned the untransposed product when `opA` or `opB` was not `HIPSPARSE_OPERATION_NON_TRANSPOSE`. They now return `HIPSPARSE_STATUS_NOT_SUPPORTED`, which matches the documentation.

## hipSPARSE 4.8.0 for ROCm 10.1

### Added
* Added the generic API routines `hipsparseSpGEAM_createDescr`, `hipsparseSpGEAM_destroyDescr`, `hipsparseSpGEAM_bufferSize`, `hipsparseSpGEAM_nnz`, and `hipsparseSpGEAM` for sparse matrix-matrix addition (`C = alpha * op(A) + beta * op(B)`), along with the `hipsparseSpGEAMDescr_t` type and the `hipsparseSpGEAMAlg_t` algorithm enum, to match the cuSPARSE 13.3 generic `SpGEAM` API.
* Added batched support to `hipsparseSDDMM` for CSR format.

## hipSPARSE 4.7.0 for ROCm 10.0

### Added
* Added Blocked ELL format support to the `hipsparseDenseToSparse` routine, along with the new `hipsparseBlockedEllSetPointers` function.
* Added the `HIPSPARSE_SPMV_CSR_ALG3` algorithm to `hipsparseSpMV`, which exposes the rocSPARSE CSR nnz split algorithm (`rocsparse_spmv_alg_csr_nnzsplit`).
* Added CSC format support to `hipsparseSpSV`.
* Added CSC format support to `hipsparseSpSM`.

### Resolved issues
* Fixed an issue with `hipsparseSpMM`, which produced incorrect results for the Blocked ELL sparse format.

## hipSPARSE 4.6.0 for ROCm 7.14

### Added
* Added `hipsparseCreateBsr` and `hipsparseCreateConstBsr` in order to enable BSR format support in generic routines.
* Added BSR format support to `hipsparseSpMV`.
* Added BSR format support to `hipsparseSpMM`.

### Resolved issues
* Fixed an issue where calling `hipsparseSpMV` multiple times with different `hipsparseOperation_t`, `hipsparseSpMVAlg_t`, or compute-datatypes using the same sparse matrix descriptor resulted in errors.

### Upcoming changes
* The routines `hipsparseXcsrgeamNnz`, `hipsparseScsrgeam`, `hipsparseDcsrgeam`, `hipsparseCcsrgeam`, and `hipsparseZcsrgeam` have been deprecated and will be removed in a future release. Use `hipsparseScsrgeam2_bufferSizeExt`, `hipsparseDcsrgeam2_bufferSizeExt`, `hipsparseCcsrgeam2_bufferSizeExt`, `hipsparseZcsrgeam2_bufferSizeExt`, `hipsparseXcsrgeam2Nnz`, `hipsparseScsrgeam2`, `hipsparseDcsrgeam2`, `hipsparseCcsrgeam2`, and `hipsparseZcsrgeam2` instead.

## hipSPARSE 4.5.0 for ROCm 7.12.0

### Added
* For sparse matrix vector product (`hipsparseSpMV`), when using `HIPSPARSE_SPMV_ALG_DEFAULT`, the routine now automatically falls back to a supported algorithm depending on the sparse matrix format and requested operation. For example, CSR format with transposed operations or CSC format with non-transposed operations will fall back to an appropriate algorithm.

### Resolved issues
* Fixed an issue where out-of-bounds memory reads can occur in the single precision bsrxmv kernels when `block_dim` equals `5` or `8`.

## hipSPARSE 4.4.0 for ROCm 7.11.0

### Added
* Added brain half float mixed precision to `hipsparseSpMV` where A, X, and Y use bfloat16 and the compute type uses float.
* Added half float mixed precision to `hipsparseSpMV` where A, X, and Y use float16 and the compute type uses float.
* Added brain half float mixed precision to `hipsparseSpMM` where A, B, and C use bfloat16 and the compute type use float.
* Added half float mixed precision to `hipsparseSpMM` where A, B, and C use float16 and the compute type use float.
* Added the `debian`, `almalinux`, `rockylinux`, and `oraclelinux` OS names to install script.
* Added sliced ELL format support to the `hipsparseSpMV` routine.

### Resolved issues
* In `hipsparseSpSM_solve()`, the external buffer is passed as a parameter, which does not match the NVIDIA CUDA cuSPARSE API. The `hipsparseSpSM_solve_ex()` routine has been added to properly match the
NVIDIA CUDA cuSPARSE `cusparseSpSM_solve()` API. The original `hipsparseSpSM_solve()` routine has been 
deprecated and will be removed in a future release.

### Upcoming changes
* The routine `hipsparseSpSM_solve()` has been deprecated and will be removed in a future release. 
Users should use `hipsparseSpSM_solve_ex()` instead.

## hipSPARSE 4.2.0 for ROCm 7.2.0

### Added

* Added `--clients-only` option to the `install.sh` and `rmake.py` scripts to allow building only the clients while using an already installed version of hipSPARSE.

### Optimized

* Improved the user documentation.

### Resolved issues

* Fixed a memory leak in `hipsparseCreate` functions.

## hipSPARSE 4.1.0 for ROCm 7.1.0

### Added

* Added brain half float mixed precision to `hipsparseAxpby` where X and Y use bfloat16 and result and the compute type use float.
* Added brain half float mixed precision to `hipsparseSpVV` where X and Y use bfloat16 and result and the compute type use float.
* Added brain half float mixed precision to `hipsparseSpMV` where A and X use bfloat16 and Y and the compute type use float.
* Added brain half float mixed precision to `hipsparseSpMM` where A and B use bfloat16 and C and the compute type use float.
* Added brain half float mixed precision to `hipsparseSDDMM` where A and B use bfloat16 and C and the compute type use float.
* Added brain half float mixed precision to `hipsparseSDDMM` where A and B and C use bfloat16 and the compute type use float.
* Added half float mixed precision to `hipsparseSDDMM` where A and B and C use float16 and the compute type use float.
* Added brain half float uniform precision to `hipsparseScatter` and `hipsparseGather` routines.
* Added documentation for installing and building hipSPARSE on Microsoft Windows.

## hipSPARSE 4.0.1 for ROCm 7.0.0

### Added

* Add the `int8`, `int32`, and `float16` data types to `hipDataTypeToHCCDataType` so that sparse matrix descriptors can be used with them.
* Added half float mixed precision to `hipsparseAxpby` where X and Y use float16 and result and the compute type use float.
* Added half float mixed precision to `hipsparseSpVV` where X and Y use float16 and result and the compute type use float.
* Added half float mixed precision to `hipsparseSpMM` where A and B use float16 and C and the compute type use float.
* Added half float mixed precision to `hipsparseSDDMM` where A and B use float16 and C and the compute type use float.
* Added half float uniform precision to `hipsparseScatter` and `hipsparseGather` routines.
* Added half float uniform precision to `hipsparseSDDMM` routine.
* Add `int8` precision to `hipsparseCsr2cscEx2` routine.
* Add the `almalinux` OS name to correct the gfortran dependency.

### Changed

* Switch to defaulting to C++17 when building hipSPARSE from source. Previously hipSPARSE was using C++14 by default.

### Resolved issues

* Fixed a compilation [issue](https://github.com/ROCm/hipSPARSE/issues/555) related to using `std::filesystem` and C++14.
* Fixed the empty clients-common package by moving the `hipsparse_clientmatrices.cmake` and `hipsparse_mtx2csr` files to it.

### Known issues

* In `hipsparseSpSM_solve()`, the external buffer is passed as a parameter. This does not match the NVIDIA CUDA cuSPARSE API. This extra external buffer parameter will be removed in a future release. For now, this extra parameter can be ignored and nullptr passed because it is unused internally by `hipsparseSpSM_solve()`.

## hipSPARSE 3.2.0 for ROCm 6.4.0

### Added

* Added build dependencies for CentOS/RHEL 9 in install script

### Changed

* Moved the `hipsparse_clientmatrices.cmake` and `hipsparse_mtx2csr` files from the `hipsparse-tests` package to the `hipsparse-clients-common` package

### Optimized

* Removed unused `GTest` dependency from `hipsparse-bench`

### Known issues

* In `hipsparseSpSM_solve()`, the external buffer is passed as a parameter. This does not match the NVIDIA CUDA cuSPARSE API. This extra external buffer parameter will be removed in a future release. For now this extra parameter can be ignored and nullptr passed as it is unused internally by `hipsparseSpSM_solve()`.

## hipSPARSE 3.1.2 for ROCm 6.3.0

### Added

* Added an alpha version of the hipsparse-bench executable to facilitate comparing NVIDIA CUDA cuSPARSE and rocSPARSE backends

### Changed

* Changed the default compiler from hipcc to amdclang in the install script and cmake files.

### Optimized

* Improved the user documentation

### Resolved issues

* Fixed the gfortran dependency for the `azurelinux` operating system.

### Known issues

* In `hipsparseSpSM_solve()`, the external buffer is passed as a parameter. This does not match the NVIDIA CUDA cuSPARSE API. This extra external buffer parameter will be removed in a future release. For now this extra parameter can be ignored and nullptr passed as it is unused internally by `hipsparseSpSM_solve()`.

## hipSPARSE 3.1.1 for ROCm 6.2.0

### Additions

* Added missing `hipsparseCscGet()` routine

### Changes

* All internal hipSPARSE functions now exist inside a namespace
* Match deprecations found in NVIDIA CUDA cuSPARSE 12.x.x when using NVIDIA CUDA cuSPARSE backend.

### Fixes

* Fixed SpGEMM and SpGEMM_reuse routines which were not matching NVIDIA CUDA cuSPARSE behaviour

### Optimizations

* Improved user manual
* Improved contribution guidelines

### Known issues

* In `hipsparseSpSM_solve()`, we currently pass the external buffer as a parameter. This does not match the NVIDIA CUDA cuSPARSE API and this extra external buffer parameter will be removed in a future release. For now this extra parameter can be ignored and nullptr passed as it is unused internally by `hipsparseSpSM_solve()`.

## hipSPARSE 3.0.1 for ROCm 6.1.0

### Fixes
* Fixes to the build chain

## hipSPARSE 3.0.0 for ROCm 6.0.0

### Additions

* Added `hipsparseGetErrorName` and `hipsparseGetErrorString`

### Changes

* Changed the `hipsparseSpSV_solve()` API function to match the NVIDIA CUDA cuSPARSE API
* Changed generic API functions to use const descriptors
* Improved documentation

## hipSPARSE 2.3.8 for ROCm 5.7.0

### Fixes

* Compilation failures when using the NVIDIA CUDA cuSPARSE 12.1.0 and 12.0.0 backends
* Compilation failures when using the NVIDIA CUDA cuSPARSE 10.1 (non-update version) backend

## hipSPARSE 2.3.7 for ROCm 5.6.1

### Fixes

* Reverted an undocumented API change in hipSPARSE 2.3.6 that affected the `hipsparseSpSV_solve`
  function

## hipSPARSE 2.3.6 for ROCm 5.6.0

### Additions

* Added SpGEMM algorithms

### Changes

* blockDim == 0 now returns `HIPSPARSE_STATUS_INVALID_SIZE` for `hipsparseXbsr2csr` and
  `hipsparseXcsr2bsr`

## hipSPARSE 2.3.5 for ROCm 5.5.0

### Fixes

* Fixed an issue where the `rocm` folder was not removed after upgrading meta packages
* Fixed a compilation issue with the NVIDIA CUDA cuSPARSE backend
* Added more detailed messages for unit test failures due related to missing input data
* Improved documentation
* Fixed a bug with deprecation messages when using gcc9

## hipSPARSE 2.3.3 for ROCm 5.4.0

### Additions

* Added `hipsparseCsr2cscEx2_bufferSize` and `hipsparseCsr2cscEx2` routines

### Changes

* `HIPSPARSE_ORDER_COLUMN` has been renamed to `HIPSPARSE_ORDER_COL` in order to match
    NVIDIA CUDA cuSPARSE

## hipSPARSE 2.3.1 for ROCm 5.3.0

### Additions

* Added SpMM and SpMM batched for CSC format

## hipSPARSE 2.2.0 for ROCm 5.2.0

### Additions

* New packages for test and benchmark executables on all supported operating systems using CPack

## hipSPARSE 2.1.0 for ROCm 5.1.0

### Additions

* Added `gtsv_interleaved_batch` and `gpsv_interleaved_batch` routines
* Added `SpGEMM_reuse`

### Changes

* Changed `BUILD_CUDA` with `USE_CUDA` in the install script and CMake files
* Updated GoogleTest to 11.1

### Fixes

* Fixed a bug in SpMM Alg versioning

## hipSPARSE 2.0.0 for ROCm 5.0.0

### Additions

* Added (conjugate) transpose support for `csrmv`, `hybmv`, and `spmv` routines

## hipSPARSE 1.11.2 for ROCm 4.5.0

### Additions

* Triangular solve for multiple right-hand sides using BSR format
* SpMV for BSRX format
* Enhanced SpMM in CSR format to work with transposed A
* Matrix coloring for CSR matrices
* Batched tridiagonal solve (`gtsv_strided_batch`)
* SpMM for BLOCKED ELL format
* Generic routines for SpSV and SpSM
* Beta support for Windows 10
* Additional atomic-based algorithms for SpMM in COO format
* Additional algorithm for SpMM in CSR format

### Changes

* Packaging has been split into a runtime package (`hipsparse`) and a development package
  (`hipsparse-devel`):
  The development package depends on the runtime package. When installing the runtime package,
  the package manager will suggest the installation of the development package to aid users
  transitioning from the previous version's combined package. This suggestion by package manager is
  for all supported operating systems (except CentOS 7) to aid in the transition. The `suggestion`
  feature in the runtime package is introduced as a deprecated feature and will be removed in a future
  ROCm release.

* GTest dependency has been updated to v1.10.0

### Fixes

* Fixed a bug with `gemvi` on Navi21

### Optimizations

* Optimization for pivot-based GTSV

## hipSPARSE 1.10.7 for ROCm 4.3.0

### Additions

* Tridiagonal solve with and without pivoting (batched)
* Dense matrix sparse vector multiplication (`gemvi`)
* Sampled dense-dense matrix multiplication (`sddmm`)

## hipSPARSE 1.10.6 for ROCm 4.2.0

### Additions

* Generic API support, including SpMM

## hipSPARSE 1.10.4 for ROCm 4.1.0

### Additions

* Generic API support, including Axpby, Gather, Scatter, Rot, SpVV, SpMV, SparseToDense,
  DenseToSparse, and SpGEMM

## hipSPARSE 1.9.6 for ROCm 4.0.0

### Additions

* Changelog file
* `csr2gebsr`
* `gebsr2csr`
* `gebsr2gebsc`
* `gebsr2gebsr`

### Changes

* Updates to Debian package name.

## hipSPARSE 1.9.4 for ROCm 3.9

### Additions

* `prune_csr2csr, prune_dense2csr_percentage` and `prune_csr2csr_percentage`
* `bsrilu0`

## hipSPARSE 1.8.1 for ROCm 3.8

### Additions

* `bsric0`

## hipSPARSE 1.7.1 for ROCm 3.7

### Additions

* Fortran bindings
* Triangular solve for BSR format (bsrsv)
* CentOS 6 support

## hipSPARSE 1.7.1 for ROCm 3.6

### Additions

* Fortran bindings
* Triangular solve for BSR format (bsrsv)
* CentOS 6 support

## hipSPARSE 1.6.5 for ROCm 3.5

### Additions

* Switched to HIP-Clang as default compiler
* `csr2dense`, `csc2dense`, `csr2csr_compress`, `nnz_compress`, `bsr2csr`, `csr2bsr`, `bsrmv`, and
  `csrgeam`
* static build
* New examples

### Optimizations

* `dense2csr`, `dense2csc`

### Fixes

* Installation process
