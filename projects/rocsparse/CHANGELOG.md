# Changelog for rocSPARSE

Documentation for rocSPARSE is available at
[https://rocm.docs.amd.com/projects/rocSPARSE/en/latest/](https://rocm.docs.amd.com/projects/rocSPARSE/en/latest/).

## (Unreleased) rocSPARSE 5.4.0

### Changed
* The `rocsparse_error* p_error` arguments are now documented as reserved for future use. No routine writes an error descriptor so far, but the previous documentation said that one was created when the returned status was not `rocsparse_status_success`, and that is now corrected.
* The generic routines now return `rocsparse_status_invalid_size` in every stage when the shapes of the descriptors do not fit the operation. Previously, most of them did not compare the shapes, took the missing size from another descriptor, and could read or write out of bounds, for example in `rocsparse_spmm` with a row-major `C` that has too few rows. The check covers `rocsparse_axpby`, `rocsparse_gather`, `rocsparse_scatter`, `rocsparse_rot`, `rocsparse_spvv`, `rocsparse_spmv`, `rocsparse_v2_spmv`, `rocsparse_spsv`, `rocsparse_spitsv`, `rocsparse_sptrsv`, `rocsparse_spmm`, `rocsparse_spsm`, `rocsparse_sptrsm`, `rocsparse_sddmm`, `rocsparse_spgemm`, `rocsparse_spgeam`, `rocsparse_dense_to_sparse`, `rocsparse_sparse_to_dense`, `rocsparse_sparse_to_sparse`, `rocsparse_extract`, `rocsparse_spic0`, `rocsparse_spilu0`, and `rocsparse_spildlt0`, and their buffer size and preprocess routines. Some calls that used to succeed are now rejected:
  * Dense matrices and vectors with placeholder sizes in the buffer size, analysis, or preprocess stages.
  * Operands whose declared dimensions are larger than required, even if only the leading entries are used. For example, `rocsparse_spvv` requires `y` to have exactly the same length as `x`, and `rocsparse_spmv` requires the length of `x` to equal the number of columns of `op(A)`.
  * A column-major dense matrix that declares too few rows, even if its leading dimension is large enough.
  * Dense operands of a BSR matrix that are not declared with the padded size, the number of blocks times the block dimension.
* `rocsparse_sptrsm_buffer_size` and `rocsparse_sptrsm` now return `rocsparse_status_invalid_value` if the operation on `X` is unset or invalid. Set `rocsparse_sptrsm_input_operation_X` to `rocsparse_operation_none` when `X` is not transposed.

### Resolved issues
* Fixed `rocsparse_spvv`, `rocsparse_spmv`, `rocsparse_v2_spmv`, `rocsparse_spmm`, `rocsparse_sddmm`, `rocsparse_dense_to_sparse`, and `rocsparse_sparse_to_dense` for combinations of data types and index types that are valid but not supported. The compute stage returned `rocsparse_status_invalid_value`, and the buffer size and preprocess stages could return `rocsparse_status_success`. The two conversions did not compare the data types of the dense and the sparse matrix. Every stage now returns `rocsparse_status_not_implemented`. `rocsparse_v2_spmv_buffer_size` now also returns `rocsparse_status_invalid_value` for an algorithm that does not apply to the matrix format, as `rocsparse_v2_spmv` already did.
* Fixed `rocsparse_Xgebsrmm`, `rocsparse_Xbsrmm`, `rocsparse_Xellmv`, `rocsparse_Xbsrmv`, `rocsparse_Xgebsrmv`, and `rocsparse_Xhybmv` crashing on a null `beta` when the product is empty (for example `kb = 0` or `ell_width = 0`) and the output is valid. The quick return that only scales the output by `beta` returned `rocsparse_status_invalid_pointer` only when the output and `beta` were both null, so a null `beta` was dereferenced in host pointer mode, and a null output was written. It now returns `rocsparse_status_invalid_pointer` when either one is null. The same check is fixed in the sliced-ELL `mv` and in the COO matrix-matrix quick return. In the same quick return, `rocsparse_Xgebsrmm` and `rocsparse_Xbsrmm` now return `rocsparse_status_invalid_size` when `ldc` is smaller than the number of rows of a non-empty `C`, instead of scaling `C` with that stride.
* Fixed `rocsparse_spmm` for BSR matrices with a transposed `A` and an empty product. The quick return sized `C` by the rows of `A` instead of the rows of `op(A)`, so with no block rows (`mb = 0`) it returned success without scaling `C` by `beta`.
* Fixed `rocsparse_Xcsrilu0`, `rocsparse_Xbsrilu0`, and `rocsparse_spilu0` not reporting a zero pivot when numeric boost is enabled and the diagonal entry is zero after the boost, for example with a boost value of zero. The zero-pivot check ran only when numeric boost was disabled, so the factorization returned a zero diagonal while `rocsparse_csrilu0_zero_pivot` and `rocsparse_bsrilu0_zero_pivot` returned `rocsparse_status_success` and position -1, `rocsparse_csrilu0_singular_pivot` returned position -1, and `rocsparse_spilu0_get_output` reported `rocsparse_singularity_none`. A diagonal entry that is exactly zero after the optional boost is now reported as a zero pivot, whatever its value before the boost. `rocsparse_csrilu0_singular_pivot` now returns its position as well, and `rocsparse_spilu0` reports it as `rocsparse_singularity_numeric_exact`.
* Fixed `rocsparse_Xcsric0`, `rocsparse_Xcsrilu0`, and `rocsparse_spildlt0` (CSR format) returning `rocsparse_status_success` without factoring the matrix when it has too many rows for one launch: 67,108,861 or more on devices with a wavefront size of 64 and 134,217,721 or more on devices with a wavefront size of 32. The kernels launched one wavefront per row with a grid larger than the 32-bit work-item limit of a dispatch, the runtime rejected the launch, and the error was only reported with `ROCSPARSE_DEBUG_KERNEL_LAUNCH` set. The kernels now clamp the grid and each block factors a contiguous chunk of rows.
* Fixed `rocsparse_Xgemmi` in its zero-product paths (`k == 0`, and `alpha == 0`). In host pointer mode, these paths scaled the first `m * n` contiguous entries of `C` when `ldc > m`, which overwrote the leading-dimension padding and left the later columns unchanged. They now scale only the logical entries `C[row + col * ldc]` and leave the padding untouched. With `alpha == 0` and device pointer mode, the kernel still computed `fma(beta, C, alpha * sum)`, so a NaN or Inf in `A` or in the values of `B` made `0 * sum` NaN and propagated it into `C`, unlike host mode. The kernel now does not read `A` or `B` and writes `beta * C` (zeros when `beta == 0`), matching host mode.
* Fixed `rocsparse_set_identity_permutation` not validating its arguments. It returned `rocsparse_status_success` for an empty call (`n = 0`) with a null handle, and it dereferenced a null handle, wrote through a null `p`, or launched a kernel with a negative size for a nonempty or negative `n`. It now returns `rocsparse_status_invalid_handle`, `rocsparse_status_invalid_size`, `rocsparse_status_invalid_pointer`, or `rocsparse_status_invalid_value` (for an invalid `indextype`) as documented, matching `rocsparse_create_identity_permutation`.
* Fixed `rocsparse_spsv`, `rocsparse_spsm`, and `rocsparse_spitsv` accepting a null `temp_buffer` in the preprocess and compute stages when the required buffer size is not zero. `rocsparse_spsm` then wrote to address zero for a column-major `C`, `rocsparse_spitsv` crashed or hung, and `rocsparse_spsv` returned `rocsparse_status_internal_error` and left a HIP error behind. These stages now return `rocsparse_status_invalid_pointer` before launching anything. A null `temp_buffer` is still accepted when the buffer size stage reports zero, for example with a 0 x 0 matrix. For a matrix without rows, the buffer size stage of `rocsparse_spsv` now reports 0 instead of 4, as `rocsparse_spsm` and `rocsparse_spitsv` already did. The buffer size stage of `rocsparse_spsv` now also rejects a null `buffer_size` when `temp_buffer` is not null.
* Fixed `rocsparse_spmm` for BSR matrices with `trans_B` set to `rocsparse_operation_conjugate_transpose` and a block dimension of 2 or more. The kernels computed `A * B^T` instead of `A * B^H` because they did not conjugate `B`. Block dimension 1 was not affected.
* Fixed `rocsparse_Xgebsr2gebsc` writing through a null `bsc_col_ptr` when the matrix has block rows and block columns but no stored blocks (`mb > 0`, `nb > 0`, `nnzb == 0`). The quick return for this case launched a kernel that filled `bsc_col_ptr` with `idx_base` without checking the pointer. It now skips the fill for a null `bsc_col_ptr` and returns `rocsparse_status_success`, as it already did for `mb == 0` or `nb == 0` and as cuSPARSE does. The documentation now states that the array arguments and `temp_buffer` may be null when `mb`, `nb`, or `nnzb` is zero.
* Fixed `rocsparse_spildlt0` returning an incorrect factor without an error for a CSR matrix with 32-bit row offsets and 64-bit column indices when a row has more than 512 non-zeros. The kernel for long rows read the 64-bit column indices as 32-bit.
* Fixed `rocsparse_spmm` with a blocked ELL matrix and a transposed A. The buffer-size and preprocess stages returned success for any transposed A, and an empty product scaled C with the wrong row count. Every stage now returns `rocsparse_status_not_implemented` for a transposed A, including an empty product. An empty blocked ELL product with `trans_A == none` and a batched A, B, or C now returns `rocsparse_status_invalid_value` from the compute stage and leaves C unchanged, as a non-empty product already did. Before, it scaled C and returned success, and a zero batch stride of C let every batch scale the same C.
* Fixed `rocsparse_spmm` with a blocked ELL matrix when the block dimension does not divide the row count. The rows of C in the last, partial block row were never written and kept their previous values, and C was left unchanged when the matrix had fewer rows than the block dimension. Blocked ELL SpMM now writes every row of C, with or without stored blocks.
* Fixed the COO, CSR, and CSC analysis of `rocsparse_dense_to_sparse` in device pointer mode. It passed the host-side non-zero count of the sparse matrix descriptor as a device pointer, so a dense matrix with no rows or no columns returned `rocsparse_status_internal_error`. A non-empty one got its count only because HIP accepted a device-to-device copy into host memory. With 32-bit offsets (CSR, CSC) or 32-bit indices (COO), the analysis also wrote only the lower half of the descriptor's 64-bit count, in either pointer mode, so a descriptor that already held a count of 2^32 or more kept a wrong upper half. The analysis now computes the count into host memory whatever the pointer mode of the handle, and leaves the pointer mode unchanged.
* Fixed a hang in `rocsparse_Xcsric0`, `rocsparse_spic0`, and `rocsparse_spildlt0` (CSR format) on devices with a wavefront size of 32 when the longest row of the matrix has exactly 32, 64, 128, 256, or 512 entries. The row then filled every slot of the hash table of the kernel, and looking up a column that the row does not have never ended. These rows now use a larger hash table, or the binary search kernel for 512 entries, and the lookup stops after visiting every slot once.
* Fixed `rocsparse_Xbsrsv_analysis` with `rocsparse_analysis_policy_reuse` borrowing a `bsric0`, `bsrilu0`, or `bsrsm` analysis: the following `rocsparse_Xbsrsv_solve` could write through a null zero-pivot pointer, and `rocsparse_bsrsv_zero_pivot` did not report a structural zero found by that analysis. Also fixed a `rocsparse_Xbsrsv_analysis` call with `rocsparse_analysis_policy_force` deleting the analysis it had borrowed from `bsric0`, `bsrilu0`, or `bsrsm`. A reuse of the analysis stored in the same `mat_info` also lost a structural zero when a `rocsparse_Xbsrsv_solve` with a unit diagonal ran in between. A reuse now resets the zero pivot to the structural zeros of the analysis under the current diagonal type, so `rocsparse_bsrsv_zero_pivot` no longer reports a numerical zero found by an earlier solve, and it now waits for its device work to finish, as documented. `rocsparse_Xbsrsv_solve` also starts from the structural zeros of its own analysis under the current diagonal type: an analysis, reuse, or unit-diagonal solve of another fill mode or operation on the same `mat_info` no longer hides them from a later non-unit solve, and a later solve on corrected values no longer reports a numerical zero found by an earlier solve. `rocsparse_bsrsv_zero_pivot` reports the result of the last analysis, reuse, or solve on the `mat_info`.
* Fixed `rocsparse_Xbsrsv_buffer_size` with `rocsparse_operation_transpose` returning more temporary storage than needed. The query now counts the transposed block values only in the solve and returns the larger of the analysis and solve requirements.
* Fixed the radix sort in the triangular-solve analysis with 64-bit indices for matrices with `2^32` or more rows. The analysis sorts the rows by dependency depth with a radix sort whose end bit was computed from the row count narrowed to 32 bits, so it could order a deep dependency chain wrongly, and the solve could then wait on a row scheduled after it. The end bit is now computed from the 64-bit row count. This affects `rocsparse_spsv` and `rocsparse_sptrsv` with 64-bit indices (CSR, CSC, COO, and ELL formats), `rocsparse_spilu0` and `rocsparse_spic0` (CSR and BSR formats), and `rocsparse_spildlt0` (CSR format). This fixes the sort only: at these sizes, some of these routines still launch kernels that exceed the 32-bit work-item limit of a dispatch, for example the analysis and solve for the ELL format, which launch one wavefront per row.
* Fixed the radix sort in `rocsparse_sparse_to_sparse` from CSR to CSC and from CSC to CSR, and in `rocsparse_check_spmat` for CSR, CSC, and BSR matrices with `rocsparse_storage_mode_unsorted`, with 64-bit indices whose range is `2^32` or more, such as a CSR matrix with `2^32` or more columns. Both sort the indices with a radix sort whose end bit was computed from the matrix dimension narrowed to 32 bits, so the indices could come out in the wrong order. The end bit is now computed from the 64-bit dimension. This fixes the sort only: the CSR to CSC conversion with `2^32` or more columns, and the CSC to CSR conversion with `2^32` or more rows, still exceed the 32-bit work-item limit of a dispatch.
* Fixed `rocsparse_spitsv`, `rocsparse_Xcsritsv_solve_ex`, and `rocsparse_Xcsritsv_solve` for a matrix with no non-zero entries and a unit diagonal. Without a tolerance, the call crashed when a history array was given and otherwise left `y` unsolved. It now computes `y = alpha * x` and, as for a non-empty matrix, leaves the iteration limit unchanged and records a zero residual after the first iteration. With or without a tolerance, a non-positive iteration limit now leaves `y`, the history, and the limit untouched; before, `history[0]` was written and `y` and the limit could be updated. The call also now waits for its device work to finish before returning, as documented.
* Fixed `rocsparse_sparse_to_sparse` from BSR to BSR when the source and target have different block dimensions, or different block directions with blocks larger than 1 x 1. When only the block direction differed, or the target kept the block row and block column counts of the source, the blocks were copied unchanged, which gave wrong results and could write past the end of the target arrays. Other targets were refused with `rocsparse_status_invalid_size`. The conversion now goes through an intermediate CSR matrix. A target whose block row or block column count is not the source block row or block column count times the source block dimension, divided by the target block dimension and rounded up, returns `rocsparse_status_invalid_size`. A source without blocks gives a target without blocks. Otherwise the conversion requires `rocsparse_sparse_to_sparse_permissive`, the same index and value types in the source and target, and sorted storage, and returns `rocsparse_status_not_implemented` without them. It also returns `rocsparse_status_not_implemented` for `i8`, `u8`, `u32`, `f16` and `bf16` values and for a source block dimension larger than 256. It returns `rocsparse_status_type_mismatch` when the intermediate CSR matrix does not fit the 32-bit index types of the source: more than 2^31 - 1 rows or columns with 32-bit column indices, or more than 2^31 - 1 stored entries with 32-bit row offsets.
* Fixed `rocsparse_sparse_to_sparse` returning success and leaving the target values unchanged when converting `rocsparse_datatype_f32_r` or `rocsparse_datatype_f64_r` values into a `rocsparse_datatype_f64_c` target. These values now convert with an imaginary part of zero. The same happened for `rocsparse_datatype_f16_r` and `rocsparse_datatype_bf16_r` values into `rocsparse_datatype_f32_r`, `rocsparse_datatype_f64_r`, `rocsparse_datatype_f32_c`, and `rocsparse_datatype_f64_c` targets, which now convert on the routes that convert the values directly. Those conversions are exact. CSC, ELL, and BSR to COO or COO AoS do not support an f16 or bf16 source. The intermediate CSR matrix keeps the source data type, and the conversion into it does not support these two types: `rocsparse_sparse_to_sparse_buffer_size` for the analysis stage returns `rocsparse_status_not_implemented`. A failure of that intermediate CSR conversion releases its temporary buffer and descriptor. An unsupported value type pair now returns `rocsparse_status_not_implemented` even when the matrix has zero nonzeros, if both value arrays are set. This includes the conversions that need permissive mode, which check the value types in the compute stage. Converting `rocsparse_datatype_f64_r` values into a `rocsparse_datatype_f32_c` target reports the real rounding error in the debug log.
* Fixed `rocsparse_sparse_to_sparse` conversions that go through an intermediate CSR matrix, which returned `rocsparse_status_type_mismatch` when the matrix type, fill mode or diagonal type was not the default.
* Fixed `rocsparse_spmm` silently computing only the first batch when a BSR matrix is used with batched matrix descriptors. Batched computation is not supported for the BSR format, and `rocsparse_spmm` now returns `rocsparse_status_not_implemented` at every stage in that case instead of `rocsparse_status_success`.
* Fixed `rocsparse_Xbsrpad_value` accepting invalid sizes and returning `rocsparse_status_success`. The check that `mb` is the number of block rows for `m` rows, `(mb - 1) * block_dim < m <= mb * block_dim`, computed both products in `rocsparse_int`, which overflowed. For example, `m = 1`, `mb = 3`, `block_dim = 1431655766` was accepted, and with `nnzb > 0` the kernel then wrote at wrapped offsets. The check is now done with integer division, so it can't overflow. Invalid sizes now return `rocsparse_status_invalid_size`, and valid sizes with `mb * block_dim` above `INT32_MAX` are accepted.
* Fixed `rocsparse_Xbsrpad_value` writing out of bounds when the padded diagonal entry lies past offset `INT32_MAX` of `bsr_val`, for example in a single block with `block_dim = 46341`. The kernel computed this offset in `rocsparse_int` and now uses 64-bit arithmetic.
* Fixed incorrect results from `rocsparse_spmv` and `rocsparse_v2_spmv` with the nnz-split algorithm (`rocsparse_spmv_alg_csr_nnzsplit`) for CSR and CSC matrices. Part of the sum of the first row, or of the first column for CSC, could be added to `y[0]` a second time. For non-symmetric matrices, this affected non-transposed CSR and transposed or conjugate-transposed CSC. Symmetric matrices could get the extra partial sum under every operation, because a symmetric product always runs the non-transposed CSR kernel. This also affected the default algorithm when it selects nnz-split. In addition, for non-symmetric matrices with transposed or conjugate-transposed CSR or with non-transposed CSC, a NaN or infinity in `x[0]` could incorrectly make `y[0]` NaN even without a `(0, 0)` entry.
* Fixed `rocsparse_Xbsrpad_value` reading past the end of `bsr_col_ind` with unsorted storage when `nnzb` is at least `INT32_MAX - 1022`. The search for the diagonal block of the last block row advanced a `rocsparse_int` index by 1024 per step, which wrapped negative and kept the loop running. The index is now 64-bit.
* Fixed `rocsparse_Xdoti`, `rocsparse_Xdotci`, and `rocsparse_spvv`, which hung or read out of bounds with 32-bit indices when `nnz` was close to `2^31`: above 2,147,352,576 for `rocsparse_Xdoti` and above 2,147,418,112 for `rocsparse_Xdotci`. `rocsparse_spvv` uses the same kernels. The grid-stride index is now computed in 64-bit arithmetic.
* Fixed `rocsparse_sddmm` reading the values of `C` when `beta == 0` with the default algorithm. The kernels computed `beta * C + alpha * (op(A) * op(B))` at the pattern of `C`, so a NaN or Inf already stored in `C`, for example in an uninitialized buffer, propagated into the result. `C` is now overwritten without being read when `beta == 0`, for the CSR, CSC, COO, COO AoS, and ELL formats, in host and device pointer mode. Likewise, when `alpha == 0` a NaN or an infinity in `A` or `B` no longer reaches `C`, which becomes `beta * C`, or zero when `beta == 0`, as with the dense algorithm.
* Fixed wrong results from `rocsparse_spmv` and `rocsparse_v2_spmv` (and from `rocsparse_csrmv` in an ILP64 build) with the CSR adaptive algorithm (`rocsparse_spmv_alg_csr_adaptive`) for a matrix with 64-bit row indices when one row block of the analysis spans more than 2^32 rows, for example after a very long run of empty rows. The analysis truncated the number of rows of the block to 32 bits when it chose how many threads cooperate on a row, so the block could get a thread count that is too large. The kernel then wrote only the first rows of that block and left the other rows of `y` unwritten. The number of rows is now used in full, and the thread count is zero for any block with more rows than the workgroup size.
* Fixed `rocsparse_Xcsrmv_analysis`, `rocsparse_spmv`, and `rocsparse_v2_spmv` with the default or adaptive algorithm, `rocsparse_Xbsrmv_analysis` for sorted matrices with a block dimension of 1, and `rocsparse_Xcsritsv_analysis` returning `rocsparse_status_internal_error` when the row pointers are in host memory that HIP did not allocate or register (such as a `malloc` allocation used through unified memory). The analysis copied the row pointers to the host with `hipMemcpyDeviceToHost`, which HIP rejects for unregistered host memory. It now copies them using `hipMemcpyDefault`.

## (Unreleased) rocSPARSE 5.3.0

### Added
* Added support for the generic `amdgcnspirv` (SPIR-V) offload target, and added it to the default `GPU_TARGETS` (used when `GPU_TARGETS` is not set or is `all`) when building with ROCm 10.2 or later. The runtime compiles the SPIR-V code object for devices that have no architecture-specific code object in the build. SPIR-V needs ROCm 10.2 or later: the SPIR-V translator of older versions, including ROCm 10.1, crashes the process while it compiles the SPIR-V code object of the triangular-solve and incomplete-factorization kernels. SPIR-V cannot be combined with `BUILD_ADDRESS_SANITIZER`.

### Changed
* `rocsparse_spmv` and `rocsparse_v2_spmv` with the default algorithm (`rocsparse_spmv_alg_default`) now select the nnz-split algorithm when the CSR-adaptive row-block partition is a poor fit. This applies to non-transposed CSR and to transposed and conjugate-transposed CSC, for general and symmetric matrices. The partition is a poor fit when row blocks spanning many mostly empty rows cover a substantial share of the matrix, or when many row blocks are runs of short rows between long rows that hold far fewer non-zeros than a full block. An empty prefix or suffix that the adaptive algorithm already skips does not cause the switch to the nnz-split algorithm. Half-precision (`f16` and `bf16`) matrices and the transposed CSR and non-transposed CSC defaults keep their previous algorithm, and explicit algorithm selections, including `rocsparse_spmv_alg_csr_adaptive`, still use the requested algorithm.
* The nnz-split SpMV compute stage, selected explicitly with `rocsparse_spmv_alg_csr_nnzsplit` or by the default algorithm, now checks that the matrix descriptor, sizes, and pointers match the preprocessing stage, as the adaptive algorithm does. Changing the matrix pointers between the two stages now returns `rocsparse_status_invalid_pointer` instead of reusing the analysis of the old arrays; preprocess a new matrix descriptor for the new arrays. An adaptive compute stage after a default preprocessing stage that selected nnz-split returns `rocsparse_status_invalid_value`.
* The incomplete factorization kernels used by `rocsparse_spic0`, `rocsparse_spilu0`, and `rocsparse_spildlt0` (`csric0`, `csrilu0`, `csrildlt0`, `bsric0`, and `bsrilu0`) now clamp the batch dimension of their launch grids to the device limit and cover the remaining batch instances with a grid-stride loop. The singularity-position initialization grid-strides as well, so these routines support batch counts above the grid limit.
* ROCmCMakeBuildTools 0.11.0 or later is now required. By default, CMake configuration fails when it isn't found instead of downloading rocm-cmake from GitHub. Configure with `-DALLOW_FETCH_DEPS=ON` to download rocm-cmake 0.14.0 from ROCm 7.2.4 instead. The deprecated `ROCM` package fallback was removed.
* GoogleTest 1.11.0 or later must be installed before building the client tests (`BUILD_CLIENTS_TESTS`). Alternatively, set `FETCHCONTENT_SOURCE_DIR_GOOGLETEST` to a googletest source tree, or configure with `-DALLOW_FETCH_DEPS=ON` to download GoogleTest 1.15.2. Both build GoogleTest statically and don't install it.
* `install.sh -d` no longer builds and installs GoogleTest from source.
* The 24 SuiteSparse test matrices are now stored with DVC in `clients/matrices`. Run `dvc pull -R projects/rocsparse/clients/matrices` before building the tests. In a sparse checkout, add the repository-root `.dvc` directory first with `git sparse-checkout add .dvc`. By default, CMake configuration fails when matrices are missing instead of downloading them from SuiteSparse. Configure with `-DALLOW_FETCH_DEPS=ON` to download them instead, which also applies to `ROCSPARSE_TEST_MIRROR`. The `--matrices-dir` and `--matrices-dir-install` options of `install.sh` and the `--matrices-dir` option of `rmake.py` still download missing matrices.

### Optimized
* Reduced the size of the rocSPARSE shared library. The host code of each kernel launch and HIP error check is now emitted once instead of at every call site. The exported API is unchanged.

### Resolved issues
* Fixed `rocsparse_cgpsv_interleaved_batch` and `rocsparse_zgpsv_interleaved_batch` writing before `x` for a system of order 3. The QR back-substitution always updated row `m - 4`. At `m = 3` that index is `-batch_stride + batch`, so each batch wrote one complex value before the caller's `x` and read the diagonals and workspace at the same negative index. The routine accepts `m >= 3`; the update now runs only when `m >= 4`. The three solution entries were already correct.
* Fixed `rocsparse_spvv` returning `rocsparse_status_invalid_pointer` when the sparse or dense vector is created with `rocsparse_create_const_spvec_descr` or `rocsparse_create_const_dnvec_descr`. It read the arrays of the mutable fields, which the const constructors leave null.
* Fixed `rocsparse_extract` for const CSR and CSC sources, and the BSR-to-CSR conversion of `rocsparse_sparse_to_sparse` for const BSR sources. Both read mutable array pointers that `rocsparse_create_const_*_descr` leaves null, so extraction passed null row/column pointers into its count kernel and BSR-to-CSR passed a null column pointer into the conversion kernel, faulting the GPU. They now read the const array pointers.
* Fixed `rocsparse_spgeam` analysis of empty operands (no rows, no columns, or no non-zeros). Without `mat_C`, it crashed in host pointer mode and returned an error in device pointer mode; with `mat_C` it returned an error in device pointer mode. `rocsparse_spgeam_get_output` now reports no non-zeros. Compute and symbolic compute return `rocsparse_status_invalid_pointer` for a `mat_C` with a null row pointer when `A` has rows.
* Fixed `rocsparse_Xgtsv_no_pivot` and `rocsparse_Xgtsv_no_pivot_strided_batch` failing for `m > 1024` with more than 524,280 right-hand sides or more than 65,535 batch entries, which exceeded the `grid.y` limit of the device.
* Fixed `rocsparse_Xcheck_matrix_csr` and CSR `rocsparse_check_spmat` raising SIGFPE on a matrix with no rows. The average row length divided the nonzero count by the row count. An empty matrix now returns success when `nnz` is 0, and `rocsparse_status_invalid_value` when it is not.
* Fixed `rocsparse_spilu0` reading a float numeric-boost tolerance as a double. A tolerance passed with `sizeof(float)` is now read as a float. The `rocsparse_spilu0_stage_compute` stage now returns `rocsparse_status_invalid_pointer` when the numeric boost is enabled and the tolerance or the value was not set, instead of faulting on a null pointer.
* Fixed `rocsparse_Xnnz` writing past the end of `nnz_per_row_columns` when the direction is row and the matrix has no rows, and the COO and CSR analysis of `rocsparse_dense_to_sparse` writing past the end of `temp_buffer` when the dense matrix has no rows. The empty-row quick return fell through into the column case and cleared one entry per column.
* Fixed integer overflows in `rocsparse_Xbsrsm_solve` for problems such as 50,000 block rows with 700,000 right-hand sides. The solve grid (one block per group of 16 right-hand sides and block row), the transposed-value gather grid for `trans_A = transpose` (from 33,554,432 non-zero blocks), and the scalar row count `mb * block_dim` used to set up the right-hand side and to check `ldb` and `ldx` were all computed in 32-bit arithmetic, and so were the offsets into `X` and the block value offsets `block_dim * block_dim * j`. They are now computed in 64-bit arithmetic. The launch grids are clamped to `(2^32 - 1) / blockDim.x`, and the kernels cover the remainder with a grid-stride loop, or with contiguous chunks when `mb` alone exceeds the limit.
* Fixed `rocsparse_sptrsv` in device pointer mode when the data type set with `rocsparse_sptrsv_input_scalar_datatype` differs from the one set with `rocsparse_sptrsv_input_compute_datatype`. `alpha` was not converted to the compute data type, so the solve used an uninitialized internal scalar instead and produced incorrect results. Scalar data types that cannot be converted to the compute data type now return `rocsparse_status_invalid_value` in device pointer mode, as in host pointer mode.
* Fixed `rocsparse_Xgtsv_no_pivot` and `rocsparse_Xgtsv_no_pivot_strided_batch` returning NaN for a diagonal system larger than 1024. 
* Fixed launch failures and incorrect results for very large inputs by clamping launch grids to device limits and updating the affected kernels to process the remaining work:
  * Fixed batched `rocsparse_sptrsv` with `batch_count` greater than 65535. The triangular solve kernel, as well as the value-gather kernel for transposed and conjugate-transposed solves, placed the batch index directly on `grid.y`, so the launch failed with `hipErrorInvalidConfiguration` once the batch count exceeded the `grid.y` limit. The solve now launches the batch in host-side chunks of at most the `grid.y` limit, and the value-gather kernel clamps `grid.y` and loops over the remaining batches.
  * Fixed `rocsparse_Xgthr` and the generic `rocsparse_gather` routine for 64-bit indices with more than `2^32 - 512` non-zeros. The launch grid exceeded the 32-bit work-item dispatch limit and was rejected. The grid is now clamped to `(2^32 - 1) / blockDim.x` and the kernel uses a grid-stride loop with 64-bit indices. The conjugation applied in the conjugate-transposed `rocsparse_sptrsv` solve now also grid-strides when its grid is clamped, instead of leaving the tail of very long value arrays unconjugated.
  * Fixed `rocsparse_Xbsrsv_solve` launch grids that overflowed 32-bit arithmetic. The solve grid was computed as `64 * mb` in 32 bits on wave64 devices, so solves with `2^25` or more block rows failed to launch. The transposed solve's value gather had the same overflow in `64 * nnzb`. Both grids are now computed in 64 bits and clamped to the dispatch limit, and the solve kernels compute their offsets into `x` and `y` in 64 bits. When the clamp binds, each block solves a contiguous range of block rows.
* Fixed `rocsparse_Xbsrxmv` when `mb` or `nb` is zero. The element count of `y` was computed in 32 bits, so the `beta` scaling was skipped or cut short once `block_dim * mb` exceeded `INT32_MAX`, and `beta` was read from device memory even in host pointer mode. The count is now in 64-bit, the launch grid is clamped with a grid-stride loop, and `beta` honors the pointer mode.
* Fixed `rocsparse_spilu0` with a zero batch stride (all batch instances sharing the same values) for CSR matrices with long rows, that is, at least 512 non-zeros in a row on wave32 devices and 1024 on wave64 devices. The kernel launched one grid row per batch instance although the workspace holds the completion flags of a single instance, so the instances after the first accessed memory outside the workspace. The kernel now runs a single instance, as the other CSR `rocsparse_spilu0` kernel already did.
* Fixed `rocsparse_spildlt0` ignoring the numeric boost set on its descriptor with `rocsparse_spildlt0_set_input` (`rocsparse_spildlt0_input_boost_enable`, `rocsparse_spildlt0_input_boost_tolerance`, and `rocsparse_spildlt0_input_boost_value`). The factorization kernels read the boost from the internal info of the matrix, which is never set, so no pivot was ever boosted. The boost of the descriptor is now passed to the kernels. A pivot `D_i` with `|D_i|` at most the boost tolerance is replaced by the modulus of the boost value with the sign of `D_i`, as `rocsparse_spilu0` does. Unlike `rocsparse_spilu0`, a boosted pivot at or below the singularity tolerance is still reported as `rocsparse_singularity_numeric_near`. A boost tolerance passed with `input_size_in_bytes` equal to `sizeof(float)` is now read as a `float`. The compute stage returns `rocsparse_status_invalid_pointer` if the boost is enabled without a boost tolerance or a boost value.
* Fixed incomplete factorizations with a zero batch stride for `rocsparse_spic0` (CSR and BSR), `rocsparse_spilu0` (BSR), and `rocsparse_spildlt0` (CSR). The kernels launched one grid row per batch instance while every instance wrote the same values, so concurrent instances raced on those values and reported singularity positions for an instance that never ran. A zero value stride now factorizes a single instance, and that instance's singularity positions are copied to the others. `rocsparse_spildlt0` still writes each instance's diagonal output.
* Fixed a memory access fault in `rocsparse_Xcsritilu0_compute` and `rocsparse_Xcsritilu0_compute_ex` with `rocsparse_itilu0_alg_async_split` when `rocsparse_itilu0_option_compute_nrm_residual` is not set. Each sweep launched the kernel that also reduced the residual norm, which wrote through null norm pointers. The sweeps now use the kernel without the norm when the option is not set, and the convergence history logs the residual only when it is computed.
* Fixed `rocsparse_csrgemm` and `rocsparse_spgemm` rejecting rows whose hash table exactly fills the device shared-memory limit. The 8192-entry bucket was not checked, so 64-bit column indices requested 64 KiB of dynamic LDS, and a hash equal to the opt-in limit was still launched. Both now fall back to the bitmap path. This showed up as `rocsparse_status_internal_error` in the `GemmCalcGrids` csrgemm tests.
* Fixed `rocsparse_Xcsr2hyb` leaving dangling ELL and COO pointers in a reused HYB matrix when the new conversion had no ELL or COO part (including `m == 0` or `n == 0`). A later `rocsparse_destroy_hyb_mat` or `rocsparse_Xcsr2hyb` freed them a second time.
* Fixed an integer overflow in `rocsparse_csr2hyb` when processing matrices whose padded ELL part exceeds `INT32_MAX` (~2.1 billion) elements. The overflow caused the ELL element count to wrap to an incorrect value, resulting in undersized ELL device allocations and out-of-bounds device writes during CSR-to-HYB conversion. The ELL element count is now stored as a 64-bit integer, and ELL element indices are computed with 64-bit integers in `rocsparse_csr2ell`, `rocsparse_csr2hyb`, `rocsparse_ell2csr`, and `rocsparse_hyb2csr`, and in the ELL part of `rocsparse_check_matrix_hyb` and `rocsparse_check_matrix_ell`, which read the ELL arrays out of bounds and skipped the check when `m * ell_width` exceeded `INT32_MAX`.
* Fixed an invalid kernel launch in `rocsparse_Xgebsrmv`, `rocsparse_Xgebsr2csr`, and `rocsparse_Xbsrgeam` for matrices with many block rows. Their block-row kernels sized the grid from the block-row count without a clamp, so the launch exceeded the 32-bit work-item grid limit, at about 4.2 million block rows for the 1024-thread kernels and about 67 million for the 64-thread `rocsparse_Xbsrgeam` kernel used for block sizes 5 to 8. The grids are now clamped and the kernels loop over the remaining block rows.
* Fixed `rocsparse_ell2csr_nnz` returning without writing its outputs when `m`, `n`, or `ell_width` is zero. `csr_nnz` was left uninitialized and `csr_row_ptr` unset. Now `csr_nnz` is set to zero and `csr_row_ptr` is filled with the index base in both pointer modes. The ELL-to-CSR conversion of an empty matrix in `rocsparse_sparse_to_sparse` had the same problem and is fixed too. Fixed the ELL-to-CSR, CSR-to-BSR, and CSR-to-ELL conversions of `rocsparse_sparse_to_sparse` in device pointer mode, including the conversions that go through them via an intermediate CSR matrix. In device pointer mode, the CSR-to-BSR conversion, and the ELL-to-CSR conversion with one-based indexing, aborted with a GPU memory access fault, and the CSR-to-BSR and CSR-to-ELL conversions of an empty matrix returned `rocsparse_status_internal_error`.
* Fixed an invalid kernel launch in `rocsparse_Xbsrxmv`, `rocsparse_Xbsrmv`, `rocsparse_Xgebsrmv` with square blocks, and BSR `rocsparse_spmv`. The kernels launched one workgroup per block row (or per group of block rows) without clamping the grid, so they exceeded the 32-bit work-item grid limit, at about 4.2 million block rows for the 1024-thread kernels. The grids are now clamped and the kernels loop over the remaining block rows. On wave64 devices, block dimensions 2, 3, and 4 use separate kernels that are not yet changed.
* Fixed a second integer overflow in `rocsparse_csr2hyb`, in the maximum ELL row width check. `2 * (csr_nnz - 1)` was evaluated in 32-bit arithmetic, so for matrices with more than 2^30 (~1.07 billion) nonzeros the allowed width became negative and the conversion rejected every ELL width with `rocsparse_status_invalid_value`. The check is now evaluated in 64-bit arithmetic.
* Fixed `rocsparse_sparse_to_sparse` between matrices with different data types, for the conversions that convert the values: to the same format, to the COO or COO AoS format (from the CSC, ELL, and BSR formats this needs permissive mode), and from the COO or COO AoS format to CSR. For data type pairs without a conversion kernel, for example integer values into a floating-point target, it returned success and left the target values unchanged. It now returns `rocsparse_status_not_implemented`. A CSC-to-CSR conversion between different data types wrote the source values into the target unconverted, and one between different index types wrote the source-typed indices into the target; both now also return `rocsparse_status_not_implemented`.
* Fixed `rocsparse_sparse_to_sparse` writing past the end of the user-allocated buffer when converting a COO AoS matrix with 64-bit indices to CSR with a 32-bit row pointer, and on the COO AoS to CSC and BSR conversions in permissive mode. The buffer holds the source row indices, but `gcoo_aos2csr_buffer_size` sized it from the target row pointer type. It is now sized from the source index type.
* Fixed `rocsparse_sparse_to_sparse` printing `rocsparse_convert_array numerical conversion error ... invalid data.` to standard output whenever it converted values between data types, for example `f32` values into an `f64` target. The conversion error is now written to the debug log.
* Fixed intermittently wrong results in `rocsparse_spmv`, `rocsparse_spmm`, and `rocsparse_spgemm` with `_Float16` or `rocsparse_bfloat16` output when the output has an odd number of elements or an odd batch stride. One concurrent update to the last element could occasionally be lost.
* Fixed `rocsparse_spgemm` (CSR and BSR formats), which ignored `trans_A` and `trans_B` and returned the untransposed product in the buffer size and nnz stages, and in the compute stage except for a CSR product with a non-empty `D`. As documented, an operation other than `rocsparse_operation_none` now returns `rocsparse_status_not_implemented` at every stage. This includes calls with `alpha` equal to `nullptr` or with an empty `A` or `B`, which previously succeeded with a correct result.
* Fixed `rocsparse_spgeam` when the data type set with `rocsparse_spgeam_input_scalar_datatype` differs from the one set with `rocsparse_spgeam_input_compute_datatype`. `alpha` and `beta` were converted to the compute data type, but the kernel was then selected from the scalar data type. This produced incorrect values, for example for a complex compute data type with real scalars, and for a `rocsparse_datatype_f32_r` compute data type with `rocsparse_datatype_f64_r` scalars it read past the end of the values of `A` and `B` and wrote past the end of the values of `C`. Integer scalar data types, previously rejected with `rocsparse_status_invalid_value`, are now accepted. The kernel is now selected from the compute data type.
* Fixed `rocsparse_spgeam`, which ignored the operations set with `rocsparse_spgeam_input_operation_A` and `rocsparse_spgeam_input_operation_B` and computed the untransposed sum `alpha * A + beta * B` for a transpose or conjugate transpose operation. Only `rocsparse_operation_none` is supported. `rocsparse_spgeam` and `rocsparse_spgeam_buffer_size` now return `rocsparse_status_not_implemented` for the other operations.
* Fixed a GPU memory access fault in `rocsparse_bsrilu0`, `rocsparse_bsric0`, and the BSR paths of `rocsparse_spilu0` and `rocsparse_spic0` when using 32-bit indices and the number of stored values `nnzb * block_dim * block_dim` exceeded `INT32_MAX` (~2.1 billion), even though `nnzb` itself fits in 32 bits. The block value offsets were computed in 32-bit arithmetic and overflowed. They are now computed in 64-bit arithmetic. The shared BSR/GEBSR indexing uses 64-bit offsets as well, which also applies to the non-transposed solves of `rocsparse_bsrsv` and `rocsparse_bsrsm`, and to `rocsparse_gebsrmv`.
* Fixed `rocsparse_sddmm` with the default and dense algorithms for CSR, CSC, COO, COO AoS, and ELL matrices with very many rows, columns, or non-zeros. The kernels sized the launch grid from these counts without a grid-stride loop, so `grid.x * blockDim.x` could exceed the 32-bit work-item dispatch limit at sizes reachable with 32-bit indices, and the call failed with `hipErrorInvalidConfiguration`. The launch grids are now clamped to `(2^32 - 1) / blockDim.x` and the kernels use grid-stride loops. The dense-sample offset into the dense `C` and the COO dense-matrix strides are also computed in 64-bit arithmetic, so they no longer overflow with 32-bit indices once `m * n` or `(k - 1) * ld` passes `2^31`.
* Fixed `rocsparse_Xcsric0` and CSR `rocsparse_spic0` returning an incorrect factor for complex types. The conjugate was taken on the wrong operand of the inner sum, so `L * L^H` did not reproduce `A`. Real types are not affected.
* Fixed a null pointer dereference in `rocsparse_csric0_set_tolerance` when `info` is a null pointer. The routine validated `handle` twice and never `info`. It now returns `rocsparse_status_invalid_pointer`, as documented.
* Fixed `rocsparse_Xcsrsm_solve`, `rocsparse_spsm`, and `rocsparse_sptrsm` (CSR, CSC, and COO formats) returning incorrect results for complex types when `trans_B` is `rocsparse_operation_conjugate_transpose` and there is a single right-hand side.
* Fixed an integer overflow in the SELL SpMV kernels used by `rocsparse_v2_spmv`. With 32-bit indices, the row index of each thread was computed in 32-bit arithmetic, so for matrices with close to `2^31` rows the threads past the last row wrapped to a negative row index that passed the `row < m` check. Those threads could read past the end of the slice offsets, and the non-transposed kernel could write `y` at a negative index. The row index is now computed in 64-bit arithmetic. The transposed kernel for slice sizes up to 128 also no longer reads `x` for threads past the last row.
* Fixed `install.sh --matrices-dir-install` and `--matrices-dir`, which reported success when a test matrix couldn't be extracted, downloaded or converted.
* Fixed the test matrix conversion with `ROCSPARSE_MTX_DIR`, which moved the `.mtx` files out of that directory and deleted them after conversion. They are now copied, and matrices missing from that directory are taken from the DVC archives.
* Fixed the test matrix conversion in address sanitizer builds, where the converter failed to load the shared address sanitizer runtime.
* Fixed the test matrix converter, which accepted a `.mtx` file with fewer entries than its header declares.
* Fixed `rocsparse_Xcheck_matrix_csc`, `rocsparse_Xcheck_matrix_gebsc`, and `rocsparse_check_spmat` (CSC format) checking the wrong triangle for symmetric, Hermitian, and triangular matrices. A CSC or BSC matrix that stores the triangle given by `uplo` was reported as `rocsparse_data_status_invalid_fill`, and one that stores the other triangle was accepted. The CSC and BSC arrays are now checked as the CSR and BSR arrays of the transpose with the opposite fill mode. Callers that passed the opposite fill mode to work around this now get `rocsparse_data_status_invalid_fill` and must pass the triangle the matrix actually stores. `rocsparse_Xcheck_matrix_csc` and `rocsparse_check_spmat` (CSC format) with `n = 0` no longer abort with an integer division by zero.
* Fixed `rocsparse_v2_spmv` ignoring the `rocsparse_spmv_input_nnz_use_starting_block_ids` input. The CSR nnz-split analysis never received the value set with `rocsparse_spmv_set_input`, so it always ran without starting block IDs. The analysis now uses the value from the SpMV descriptor.
* Fixed the default `GPU_TARGETS` when CMake is configured without `GPU_TARGETS`. The default list was read from a misspelled variable, so `GPU_TARGETS` was cached empty instead of holding the default list. Only `GPU_TARGETS=all`, which `install.sh` and `rmake.py` pass, used the default list. Build directories configured before this fix keep the empty cache entry until `GPU_TARGETS` is set or the cache is cleared.
* Fixed `rocsparse.h` not compiling as C99, C11, or C17 with `-pedantic-errors`, or with compilers that reject `[[...]]` attributes in C, such as GCC 9 and Clang 16 or older. Using a deprecated enumerator still warns, and `rocsparse_spmv_alg_csr_stream` and `rocsparse_itilu0_alg_sync_split_fusion` now have deprecation messages.
* Fixed invalid kernel launches in triangular-solve analysis and CSR triangular-solve kernels for matrices with more than about 67 million rows on wave64 devices and 134 million rows on wave32 devices. These kernels used one wavefront per row, causing their grids to exceed the 32-bit work-item grid limit. The grids are now clamped, and each workgroup processes a contiguous range of rows.

  The following routines now support matrices exceeding the row counts: `rocsparse_Xcsrsv`, `rocsparse_spsv`, and `rocsparse_sptrsv` (CSR, CSC, COO, and BSR formats); `rocsparse_Xbsrsv`, `rocsparse_Xbsrsm`, `rocsparse_Xbsrilu0`, and `rocsparse_Xbsric0`; and `rocsparse_spilu0` and `rocsparse_spic0` (BSR format).

  The following routines share the fixed analysis, but their numeric factorization or solve kernels are still subject to the 32-bit work-item grid limit: `rocsparse_Xcsrilu0` and `rocsparse_Xcsric0`; `rocsparse_spilu0` and `rocsparse_spic0` (CSR format); and `rocsparse_spildlt0`. `rocsparse_Xcsrsm`, `rocsparse_spsm`, and `rocsparse_sptrsm` (CSR, CSC, and COO formats) keep one workgroup per row in their solve and still return `rocsparse_status_invalid_size` above `(2^32 - 1) / blockDim.x` rows, where `blockDim.x` is between 64 and 1024 depending on the number of right-hand sides.

  For BSR routines, the row counts above refer to block rows.

### Upcoming changes
* Deprecated the `rocsparse_sddmm_alg_dense` enum value. It will be removed in a future release, along with its rocBLAS dependency. Use `rocsparse_sddmm_alg_default` instead.

### Removed
* Removed the GoogleTest superbuild in `deps/CMakeLists.txt`, together with `deps/external-gtest.cmake` and `cmake/get-cli-arguments.cmake`.

## rocSPARSE 5.1.0 for ROCm 10.2

### Added
* Added the `rocsparse_spsort` and `rocsparse_spsort_buffer_size` generic routines, which sort a sparse matrix in place or into a separate target matrix. COO matrices are sorted by row or by column, and CSR and CSC matrices have the indices within each row or column sorted. The values are reordered with the indices. Uniform strided batched matrices are supported, including broadcasting a single source matrix to every sample of the target matrix.
* Added the `rocsparse_spsort_descr_create`, `rocsparse_spsort_descr_destroy`, and `rocsparse_spsort_set_input` auxiliary routines, together with the `rocsparse_spsort_descr` type and the `rocsparse_spsort_alg`, `rocsparse_spsort_input`, and `rocsparse_spsort_stage` enums.
* Added support for the `gfx1250-strict` architecture.
* Added the batch support for `rocsparse_sptrsm`.
* Added the `rocsparse_dnmat_transpose` generic routine for dense matrix transposing.
* Added the `rocsparse_dnmat_copy_data` generic routine for dense matrix data copying.

### Optimized
* Improved `rocsparse_Xgemvi` performance, especially when `n` is greater than `m`.

### Changed
* Replaced the soon-to-be-deprecated `__hip_atomic_*` builtins with the equivalent `__scoped_atomic_*` builtins.

### Optimized
* Improved the performance of the sparse triangular solves and the incomplete factorizations on gfx942 and gfx950. The kernels no longer write back and invalidate the L2 cache for every solved or factorized row. The row results and their completion flags are now exchanged with device-scope atomic stores and loads instead. This affects `rocsparse_spsv` and `rocsparse_sptrsv` (CSR, CSC, COO, and ELL formats), `rocsparse_spsm` and `rocsparse_sptrsm` (CSR, CSC, and COO formats), `rocsparse_Xcsrsv_solve`, `rocsparse_Xcsrsm_solve`, `rocsparse_Xcsrilu0`, `rocsparse_Xcsric0`, `rocsparse_spilu0`, `rocsparse_spic0`, and `rocsparse_spildlt0`. It also affects `rocsparse_Xbsrsv_solve` with block sizes up to 32, `rocsparse_Xbsrilu0` with block sizes up to 8, and `rocsparse_Xbsric0` with block sizes up to 16 and at most 128 blocks per block row. Larger block sizes and `rocsparse_Xbsrsm_solve` keep the previous synchronization, because their kernels reread row results too often for device-scope atomics to pay off.
* Improved the performance of the analysis of the CSR, CSC, COO, and BSR triangular solves and incomplete factorizations on gfx942 and gfx950. This affects the analysis stage of `rocsparse_spsv`, `rocsparse_sptrsv`, `rocsparse_spsm`, and `rocsparse_sptrsm`, and `rocsparse_Xcsrsv_analysis`, `rocsparse_Xcsrsm_analysis`, `rocsparse_Xbsrsv_analysis`, `rocsparse_Xbsrsm_analysis`, `rocsparse_Xcsrilu0_analysis`, `rocsparse_Xcsric0_analysis`, `rocsparse_Xbsrilu0_analysis`, `rocsparse_Xbsric0_analysis`, and the analysis stage of `rocsparse_spilu0`, `rocsparse_spic0`, and `rocsparse_spildlt0`. Each row previously updated the maximum row length with its own device-scope atomic on a single address, which serializes on these architectures. On gfx942 and gfx950, each row now updates a per-workgroup maximum with a shared-memory atomic, and the last row of the workgroup to finish issues a single device-scope atomic.
* Optimized `rocsparse_spgemm` (CSR and BSR), `rocsparse_csrgemm_nnz`, `rocsparse_Xcsrgemm`, `rocsparse_csrgemm_symbolic`, `rocsparse_Xcsrgemm_numeric`, `rocsparse_bsrgemm_nnzb`, and `rocsparse_Xbsrgemm` for rows of `C` whose hash table does not fit in shared memory. For BSR matrices with a block dimension greater than 1, only `rocsparse_bsrgemm_nnzb` is affected.

### Resolved issues
* Fixed an out-of-bounds write in `rocsparse_coosort_by_row` and `rocsparse_coosort_by_column` when every row (or column) contains a single non-zero entry. The temporary workspace for the segment computation was one index too small, which could corrupt the segment offsets and produce incorrectly sorted results.
* Fixed `rocsparse_dense_to_sparse` (including the Blocked ELL format), `rocsparse_Xnnz`, `rocsparse_Xdense2csr`, `rocsparse_Xdense2csc`, `rocsparse_Xcsr2dense`, `rocsparse_Xcsc2dense`, `rocsparse_Xcoo2dense`, and `rocsparse_sparse_to_dense` for matrices with very many rows, columns, block rows, or non-zeros. The conversion kernels sized the launch grid from these counts without a grid-stride loop, so a large enough matrix exceeded the 32-bit kernel dispatch limit. The launch grids are now clamped to the device limit and the kernels use grid-stride loops. With 32-bit indices, `rocsparse_Xcsr2dense`, `rocsparse_Xcsc2dense`, and `rocsparse_Xcoo2dense` also computed the dense element count in 32 bits and skipped zero-filling a dense matrix with `2^31` or more elements. The count is now 64-bit, so dense matrices with fewer than `2^32` elements are zero-filled correctly.
* Fixed an overflow issue in `rocsparse_roti` and the generic `rocsparse_rot` routine. When using 64-bit indices and `nnz` >= `2^32`, a 32-bit element-index calculation could overflow, leaving some elements unrotated and causing low-index elements to be processed with incorrect data. The kernel now computes element indices in 64-bit arithmetic and uses a grid-stride loop with the launch grid clamped to the 32-bit work-item dispatch limit.
* Fixed an overflow issue in `rocsparse_Xsctr` and the generic `rocsparse_scatter` routine. When using 64-bit indices and `nnz` >= `2^32`, a 32-bit element-index calculation could overflow and prevent some elements from being scattered. The kernel now computes element indices in 64-bit arithmetic and uses a grid-stride loop with the launch grid clamped to the 32-bit work-item dispatch limit.
* Fixed an integer overflow in the ELL SpMV kernels used by `rocsparse_spmv` (ELL format) and the legacy `rocsparse_Xellmv` routines when operating on matrices with more than `2^32` rows and 64-bit index types. The overflow caused rows beyond the `2^32` boundary to be mapped to incorrect row indices, leaving some output values uncomputed. Row indices are now always computed using the matrix index type.
* Fixed an out-of-bounds read of the row map in the block-row incomplete factorization kernels used by `rocsparse_spic0` and `rocsparse_spilu0`. Eight of the nine BSR kernels indexed the map with the raw block index and never compared it against the block row count, so a launch grid rounded up past that count read outside the map allocation. All nine now bounds check, which is what the CSR kernels in the same family already did.
* Fixed `rocsparse_spic0` and `rocsparse_spilu0` silently truncating the launch grid for matrices with more block rows than the launch grid can hold. The block row count is taken from the sparse matrix descriptor as a 64-bit value and was narrowed into the 32-bit grid extent without a clamp. The binding grid.x limit is `(2^32 - 1) / blockDim.x` blocks, because `gridDim.x * blockDim.x` must stay below 2^32, rather than the 2147483647 that `maxGridSize[0]` reports. All BSR kernels now clamp the extent and recover the remaining block rows inside the kernel.
* Fixed an integer overflow in `rocsparse_Xgtsv_interleaved_batch`, which produced incorrect results when `batch_count * m` or `batch_stride * m` exceeded `INT32_MAX`. The interleaved layout makes every array `batch_stride * m` elements long, but the solver kernels computed the row offsets into those arrays in 32-bit arithmetic. The offsets are now computed in 64-bit arithmetic.
* Fixed kernel launches whose `grid.x * blockDim.x` exceeded the 32-bit work-item dispatch limit. CDNA rejects those launches (`hipErrorInvalidConfiguration` / `rocsparse_status_internal_error`). `rocsparse_axpby` (both the `beta` scaling of `y` and the `axpyi` update), `rocsparse_axpyi`, `rocsparse_roti` and `rocsparse_rot`, `rocsparse_scatter`, ELL SpMV (non-transposed and transposed), and COO AoS SpMV (atomic and transposed) now clamp `grid.x` to `(2^32 - 1) / blockDim.x` and cover the remainder with a grid-stride loop.
* Fixed an integer overflow in the binary search that maps nonzeros to rows in the nnz-split algorithms of `rocsparse_spmv` (CSR) and `rocsparse_spmm` (CSR and CSC). With 32-bit indices and matrices with more than `2^30` rows, the search midpoint `(left + right) / 2` could overflow, causing out-of-bounds reads or incorrect row assignments. The midpoint is now computed as `left + (right - left) / 2`.
* Fixed an invalid kernel launch in legacy `rocsparse_Xbsr2csr` and the 64-bit BSR-to-CSR conversion, where the 1024-thread kernels overflowed the 32-bit work-item grid limit at about 4.2 million block rows because the grid was not clamped.
* Fixed an overflow issue in the COO atomic SpMV kernels used by `rocsparse_spmv` and `rocsparse_v2_spmv` for COO and COO AoS matrices. When using 64-bit indices and `nnz` >= `2^32`, a 32-bit element-ID calculation could overflow and prevent some nonzeros from being accumulated. The kernels now compute element IDs in 64-bit arithmetic.

## rocSPARSE 5.1.0 for ROCm 10.1

### Added
* Added the `rocsparse_spmat_scale` generic routine for sparse matrix scaling (`C = alpha * A`). It writes to `C` `alpha` times the values of `A` and does not copy the sparsity pattern (`C` is assumed to already have the same sparsity pattern as `A`). `alpha` is passed as a self-describing scalar dense vector descriptor that can reside in host or device memory, so no temporary storage buffer is required.  In-place operation (`C == A`) is supported.  COO, COO AoS, CSR, CSC, BSR, ELL, Blocked ELL, and SELL formats are supported.
* Added the `rocsparse_dnvec_descr_create_scalar` auxiliary routine, which creates a size-one dense vector descriptor for a host or device scalar.
* Added batched support to the SpMM algorithm `rocsparse_spmm_alg_csr_nnz_split` and `rocsparse_spmm_alg_csr_merge_path`.
* Added `rocsparse_sddmm` batched support to CSR, CSC, COO, COO AoS, and ELL formats.
* Added ELL format support to `rocsparse_spsv` and `rocsparse_sptrsv`.
* Added the `rocsparse_solve_mode` enum (`triangular`, `diagonal`) and the `rocsparse_diagonal_modifier` enum (`none`, `absolute`) to enable diagonal-only solves in `rocsparse_sptrsv` and `rocsparse_sptrsm`, together with the `rocsparse_sptrsv_input_solve_mode` / `rocsparse_sptrsm_input_solve_mode` and `rocsparse_sptrsv_input_diagonal_modifier` / `rocsparse_sptrsm_input_diagonal_modifier` set-input values. The modifier selects the function applied to each diagonal value (`d` or `|d|`). CSR and CSC formats are supported.

### Optimized
* Optimized architecture-aware launch configurations for RDNA (wave32) and CDNA (wave64) GPUs, improving performance and performance portability for several sparse level 2 and level 3 routines without algorithmic or numerical changes. Affected routines include `rocsparse_spmv` for the CSR adaptive, nnz-split, and LRB algorithms, the COO (SoA and AoS) formats, and the ELL format (`rocsparse_Xellmv`); `rocsparse_Xbsrmv`; `rocsparse_Xbsrxmv`; `rocsparse_Xgemvi`; `rocsparse_Xgemmi`; and `rocsparse_spmm` with the blocked-ELL format.

### Resolved issues
* Fixed an integer overflow in `rocsparse_prune_dense2csr_by_percentage` and `rocsparse_prune_csr2csr_by_percentage`, which computed the matrix element count in 32-bit arithmetic. For matrices with more than `INT32_MAX` (~2.1 billion) elements the count overflowed to a negative value, resulting in out-of-bounds pointer construction and an invalid kernel launch grid. The element count is now computed in 64-bit arithmetic.
* Fixed `rocsparse_spmm` with the segmented COO, atomic COO, segmented-atomic COO, and row-split CSR algorithms, which failed with `hipErrorInvalidConfiguration` for batch counts exceeding 65535 because the batch dimension of the kernel launch grid exceeded the maximum supported grid dimension.
* Fixed an out-of-bounds write caused by an incorrectly sized temporary buffer in the CSR-to-CSC conversion performed by `rocsparse_sparse_to_sparse` when the row pointer and column index types differ (for example,  64-bit row pointers with 32-bit column indices).
* Fixed an issue with `rocsparse_spmm` when using the nnz-split algorithm with the CSR or CSC format. The operation produced incorrect results because the segmented-block-reduction helper had shared-memory pointer parameters marked `__restrict__`, while threads in the block must read values written by other threads. The `__restrict__` attribute has now been removed.

## rocSPARSE 5.0.0 for ROCm 10.0

### Added
* Added Blocked ELL format support to the `rocsparse_dense_to_sparse` routine, including the new `rocsparse_bell_set_pointers` function to set the Blocked ELL array pointers.
* Added CSC format support to `rocsparse_spsv` and `rocsparse_sptrsv`.
* Added CSC format support to `rocsparse_spsm` and `rocsparse_sptrsm`.
* Added `rocsparse_handle_create` to create a handle associated with a user-provided stream. All internal device memory allocation and initialization are stream-ordered on that stream, so handle creation never blocks the calling thread or other GPU streams.
* Added `rocsparse_handle_destroy` to destroy a handle created by `rocsparse_handle_create`, with an optional error descriptor argument.

### Changed
* `rocsparse_spmm` with CSR/CSC and the default algorithm (`rocsparse_spmm_alg_default` or `rocsparse_spmm_alg_csr`) now automatically selects a load-balanced (nnz-split) kernel for strongly skewed matrices (those containing a single very long row for CSR, or column for transposed CSC). Behavior is unchanged for non-skewed matrices and for explicit algorithm choices (`rocsparse_spmm_alg_csr_row_split`, `rocsparse_spmm_alg_csr_nnz_split`, `rocsparse_spmm_alg_csr_merge_path`).

### Resolved issues
* Fixed an issue with `rocsparse_spmm`, which produced incorrect results for the Blocked ELL sparse format.

### Removed
* The deprecated `rocsparse_indextype_u16` enum.

### Upcoming changes
* Deprecated the `rocsparse_spildlt0_input_diag` enum value. It was used to dump the diagonal `D` of the ILDLT(0) factorization, which is now stored in-place on the diagonal entries of the `L` factor. It will be removed in a future release.

## rocSPARSE 4.7.0 for ROCm 7.14

### Added
* Added the `rocsparse_spildlt0` routine for incomplete LDL' factorization with zero fill-in (ILDLT(0)) for symmetric (real) or hermitian (complex) sparse matrices in CSR format, with strided batched computations enabled.

### Known issues
* The HIP graph capture/launch path for the factorization routines `bsric0`, `bsrilu0`, `csric0` and `csrilu0` can fail with `hipErrorOutOfMemory` at `hipGraphLaunch` on memory-constrained GPUs such as the gfx110X family. The corresponding `graph_test` cases are marked `known_bug` and excluded from the standard test suites until the fix lands.

### Upcoming changes
* Deprecated the `rocsparse_indextype_u16` index type. It will be removed in a future release. Users should use `rocsparse_indextype_i32` or `rocsparse_indextype_i64` going forward.

## rocSPARSE 4.6.0 for ROCm 7.13.0

### Added
* Added the `rocsparse_create_const_bsr_descr` routine for creating a const sparse BSR matrix descriptor.
* Added the `rocsparse_spic0` and `rocsparse_spilu0` routines for incomplete factorizations, with strided batched computations enabled.
* Added the `rocsparse_sptrsv_descr_create` and the `rocsparse_sptrsv_descr_destroy` routines.
* Added the `rocsparse_singularity` enumeration.
* Added the `rocsparse_sptrsv_output_singularity` and the `rocsparse_sptrsv_output_singularity_position` in `rocsparse_sptrsv_output`.
* Added the strided batched computations for `rocsparse_sptrsv`.

### Optimized
* Significant performance improvement for `rocsparse_Xgtsv_no_pivot_strided_batch`.
* Significant performance improvement for `rocsparse_Xgtsv_no_pivot`.

### Resolved issues
* Fixed incorrect usage of `__syncthreads` in `bsrmm`, `csrmm` (row_split), and `csritilu0x`
* Fixed incorrect usage of `__syncthreads` in `csx2dense`, `dense2csx`, `prune_dense2csr`, `csrcolor`, and `csrmm` (nnz_split)
* Fixed `rocsparse_[s|d|c|z]csric0` where `rocsparse_status_invalid_value` was being returned when the maximum number of non-zeros in any row is between 513 and 1024.
* Fixed compilation when using `--rocsparse_ILP64`
* Fixed off-by-one heap-buffer-overflow in temporary buffer allocation for `rocsparse_csrsort`, `rocsparse_check_matrix_csr`, and `rocsparse_check_matrix_gebsr` (and their delegating routines `rocsparse_cscsort`, `rocsparse_coosort`, `rocsparse_check_matrix_csc`, and `rocsparse_check_matrix_gebsc`) where the `shift_offsets_kernel` temp buffer was sized for `m` elements instead of `m+1`.
* Fixed incorrect usage of `rocsparse_conj` in `bsric0` for complex matrices
* Fixed double-free and use-after-free in `rocsparse_copy_mat_info` for `csritsv` info, where the owned `ptr_end` device buffer was copied shallowly and the pivot/position metadata was copied using the destination's (invalid) index type instead of the source's.
* Fixed the `--memstat` build, where tracked allocation call sites passing typed `T**` pointers (for example `csrmv` `wg_flags` and the HYB index buffers) failed to compile against the `void**` allocation entry points.

### Removed
* The deprecated C++14 support, which is no longer supported by the rocPRIM dependency.

## rocSPARSE 4.5.0 for ROCm 7.12.0

### Added
* Added `--show-skipped` and `--hide-skipped` command-line options to `rocsparse-test` to control whether skipped test output is displayed.
* For sparse matrix vector product (`rocsparse_spmv`), when using `rocsparse_spmv_alg_default`, the routine now automatically falls back to a supported algorithm depending on the sparse matrix format and requested operation. For example, CSR format with transposed operations or CSC format with non-transposed operations will fall back to an appropriate algorithm.

### Changed
* Use `std::hypot` in `rocsparse_complex_num<T>::abs` function.
* Non-YAML tests (bfloat16, complex_types, atomic_add) are now automatically skipped when running `rocsparse-test` with the `--yaml` filter, and skipped test output is hidden by default in this mode.

### Resolved issues
* Fix issue in `rocsparse_[s|d|c|z]gebsrmv` routine where incorrect results could sometimes be returned.
* Fix issue in `rocsparse_[s|d|c|z]bsrxmv` routine where out-of-bounds memory reads can occur in the single precision bsrxmv kernels when `block_dim` equals `5` or `8`.

## rocSPARSE 4.4.0 for ROCm 7.11.0

### Added
* Added brain half float mixed precision to `rocsparse_spmv` where A, X, and Y use bfloat16 and the compute type use float.
* Added half float mixed precision to `rocsparse_spmv` where A, X, and Y use float16 and the compute type use float.
* Added float16 and bfloat16 output support for level 3 functions (`rocsparse_spmm`, `rocsparse_spgemm`). This enables mixed precision workflows where the output matrix C can use float16 or bfloat16 types.
* gfx1150, gfx1152 and gfx1153 enabled.
* Added the `debian`, `almalinux`, `rockylinux`, and `oraclelinux` OS names to install script.

## rocSPARSE 4.3.0 for ROCm 7.10.0

### Added
* Added `rocsparse_spmv_set_extra` and `rocsparse_spmv_clear_extra` functions to enable residual computation within SpMV operations. These functions allow setting additional gamma scalars and z vectors for fused computations of the form `y = alpha * op(A) * x + beta * y + sum(gamma_i * z_i)`, enabling efficient residual calculations like `r = b - A * x`.

## rocSPARSE 4.2.0 for ROCm 7.2.0

### Added
* Added sliced ELL format support to the `rocsparse_spmv` routine.
* Added the `rocsparse_sptrsv` and `rocsparse_sptrsm` routines for triangular solve.
* Added the `--clients-only` option to the `install.sh` and `rmake.py` scripts to only build the clients for a version of rocSPARSE that is already installed.
* Added nnz split algorithm `rocsparse_spmv_alg_csr_nnzsplit` to `rocsparse_spmv`. This algorithm might be superior to the existing adaptive algorithm `rocsparse_spmv_alg_csr_adaptive` when running the computation a small number of times because it avoids paying the analysis cost of the adaptive algorithm.

### Changed
* Make rocBLAS a requirement when it's requested when building from source. Previously, rocBLAS was not used if it could not be found. To opt out of using rocblas when building from source, use the `--no-rocblas` option with the `install.sh` or `rmake.py` build scripts.

### Optimized
* Significantly improved the `rocsparse_sddmm` routine when using CSR format, especially as the number of columns in the dense `A` matrix (or rows in the dense `B` matrix) increase.
* Improved the user documentation.

### Resolved issues
* Fix the `rmake.py` build script to properly handle `auto` and all options when selecting offload targets.
* Fix building rocSPARSE with the install script on centOS 9.
* Fix `std::fma` casting in host routines to properly deduce types. This could have previously caused compilation failures when building from source.

## rocSPARSE 4.1.0 for ROCm 7.1.0

### Added

* Added brain half float mixed precision to `rocsparse_axpby` where X and Y use bfloat16 and result and the compute type use float.
* Added brain half float mixed precision to `rocsparse_spvv` where X and Y use bfloat16 and result and the compute type use float.
* Added brain half float mixed precision to `rocsparse_spmv` where A and X use bfloat16 and Y and the compute type use float.
* Added brain half float mixed precision to `rocsparse_spmm` where A and B use bfloat16 and C and the compute type use float.
* Added brain half float mixed precision to `rocsparse_sddmm` where A and B use bfloat16 and C and the compute type use float.
* Added brain half float mixed precision to `rocsparse_sddmm` where A and B and C use bfloat16 and the compute type use float.
* Added half float mixed precision to `rocsparse_sddmm` where A and B and C use float16 and the compute type use float.
* Added brain half float uniform precision to `rocsparse_scatter` and `rocsparse_gather` routines.

### Optimized

* Improved the user documentation.

### Upcoming changes

* Deprecate trace, debug, and bench logging using environment variable `ROCSPARSE_LAYER`.

## rocSPARSE 4.0.2 for ROCm 7.0.0

### Added

* Adds `SpGEAM` generic routine for computing sparse matrix addition in CSR format
* Adds `v2_SpMV` generic routine for computing sparse matrix vector multiplication. As opposed to the deprecated `rocsparse_spmv` routine, this routine does not use a fallback algorithm if a non-implemented configuration is encountered and will return an error in such a case. For the deprecated routine `rocsparse_spmv`, the user can enable warning messages in situations where a fallback algorithm is used by either calling upfront the routine `rocsparse_enable_debug` or exporting the variable `ROCSPARSE_DEBUG` (with the shell command `export ROCSPARSE_DEBUG=1`).
* Adds half float mixed precision to `rocsparse_axpby` where X and Y use float16 and result and the compute type use float
* Adds half float mixed precision to `rocsparse_spvv` where X and Y use float16 and result and the compute type use float
* Adds half float mixed precision to `rocsparse_spmv` where A and X use float16 and Y and the compute type use float
* Adds half float mixed precision to `rocsparse_spmm` where A and B use float16 and C and the compute type use float
* Adds half float mixed precision to `rocsparse_sddmm` where A and B use float16 and C and the compute type use float
* Adds half float uniform precision to `rocsparse_scatter` and `rocsparse_gather` routines
* Adds half float uniform precision to `rocsparse_sddmm` routine
* Added `rocsparse_spmv_alg_csr_rowsplit` algorithm.
* Added support for gfx950
* Add ROC-TX instrumentation support in rocSPARSE (not available on Windows or in the static library version on Linux).
* Added the `almalinux` OS name to correct the gfortran dependency

### Changed

* Switch to defaulting to C++17 when building rocSPARSE from source. Previously rocSPARSE was using C++14 by default.

### Optimized

* Reduced the number of template instantiations in the library to further reduce the shared library binary size and improve compile times
* Allow SpGEMM routines to use more shared memory when available. This can speed up performance for matrices with a large number of intermediate products.
* Use of the `rocsparse_spmv_alg_csr_adaptive` or `rocsparse_spmv_alg_csr_default` algorithms in `rocsparse_spmv` to perform transposed sparse matrix multiplication (`C=alpha*A^T*x+beta*y`) resulted in unnecessary analysis on A and needless slowdown during the analysis phase. This has been fixed by skipping the analysis when performing the transposed sparse matrix multiplication.
* Improved the user documentation

### Resolved issues

* Fixed an issue in the public headers where `extern "C"` was not wrapped by `#ifdef __cplusplus`, which caused failures when building C programs with rocSPARSE.
* Fixed a memory access fault in the `rocsparse_Xbsrilu0` routines.
* Fixed failures that could occur in `rocsparse_Xbsrsm_solve` or `rocsparse_spsm` with BSR format when using host pointer mode.
* Fixed ASAN compilation failures
* Fixed failure that occurred when using const descriptor `rocsparse_create_const_csr_descr` with the generic routine `rocsparse_sparse_to_sparse`. Issue was not observed when using non-const descriptor `rocsparse_create_csr_descr` with `rocsparse_sparse_to_sparse`.
* Fixed a memory leak in the rocsparse handle

### Removed

* The deprecated `rocsparse_spmv_ex` routine
* The deprecated `rocsparse_sbsrmv_ex`, `rocsparse_dbsrmv_ex`, `rocsparse_cbsrmv_ex`, and `rocsparse_zbsrmv_ex`  routines
* The deprecated `rocsparse_sbsrmv_ex_analysis`, `rocsparse_dbsrmv_ex_analysis`, `rocsparse_cbsrmv_ex_analysis`, and `rocsparse_zbsrmv_ex_analysis`  routines

### Upcoming changes

* Deprecated the `rocsparse_spmv` routine. Users should use the `rocsparse_v2_spmv` routine going forward.
* Deprecated `rocsparse_spmv_alg_csr_stream` algorithm. Users should use the `rocsparse_spmv_alg_csr_rowsplit` algorithm going forward.
* Deprecated the `rocsparse_itilu0_alg_sync_split_fusion` algorithm. Users should use one of `rocsparse_itilu0_alg_async_inplace`, `rocsparse_itilu0_alg_async_split`, or `rocsparse_itilu0_alg_sync_split` going forward.

## rocSPARSE 3.4.0 for ROCm 6.4.0

### Added

* Added support for `rocsparse_matrix_type_triangular` in `rocsparse_spsv`
* Added test filters `smoke`, `regression`, and `extended` for emulation tests.
* Added `rocsparse_[s|d|c|z]csritilu0_compute_ex` routines for iterative ILU
* Added `rocsparse_[s|d|c|z]csritsv_solve_ex` routines for iterative triangular solve
* Added `GPU_TARGETS` to replace the now deprecated `AMDGPU_TARGETS` in cmake files
* Added BSR format to the SpMM generic routine `rocsparse_spmm`

### Changed

* By default, build rocsparse shared library using `--offload-compress` compiler option which compresses the fat binary. This significantly reduces the shared library binary size.

### Optimized

* Improved the performance of `rocsparse_spmm` when used with row order for `B` and `C` dense matrices and the row split algorithm, `rocsparse_spmm_alg_csr_row_split`.
* Improved the adaptive CSR sparse matrix-vector multiplication algorithm when the sparse matrix has many empty rows at the beginning or at the end of the matrix. This improves the routines `rocsparse_spmv` and `rocsparse_spmv_ex` when the adaptive algorithm `rocsparse_spmv_alg_csr_adaptive` is used.
* Improved stream CSR sparse matrix-vector multiplication algorithm when the sparse matrix size (number of rows) decreases. This improves the routines `rocsparse_spmv` and `rocsparse_spmv_ex` when the stream algorithm `rocsparse_spmv_alg_csr_stream` is used.
* Compared to `rocsparse_[s|d|c|z]csritilu0_compute`, the routines `rocsparse_[s|d|c|z]csritilu0_compute_ex` introduce a number of free iterations. A free iteration is an iteration that does not compute the evaluation of the stopping criteria, if enabled. This allows the user to tune the algorithm for performance improvements.
* Compared to `rocsparse_[s|d|c|z]csritsv_solve`, the routines `rocsparse_[s|d|c|z]csritsv_solve_ex` introduce a number of free iterations. A free iteration is an iteration that does not compute the evaluation of the stopping criteria. This allows the user to tune the algorithm for performance improvements.
* Improved user documentation

### Resolved issues
* Fixed an issue in `rocsparse_spgemm`, `rocsparse_[s|d|c|z]csrgemm`, and `rocsparse_[s|d|c|z]bsrgemm` where incorrect results could be produced when rocSPARSE was built with optimization level `O0`. This was caused by a bug in the hash tables that could allow keys to be inserted twice.
* Fixed an issue in the routine `rocsparse_spgemm` when using `rocsparse_spgemm_stage_symbolic` and `rocsparse_spgemm_stage_numeric`, where the routine would crash when `alpha` and `beta` were passed as host pointers and where `beta != 0`.
* Fixed compilation error resulting from incorrectly using `reinterpret_cast` to cast away a const qualifier in the `rocsparse_complex_num` constructor. See https://github.com/ROCm/rocSPARSE/issues/434 for more information.

### Upcoming changes

* Deprecated `rocsparse_[s|d|c|z]csritilu0_compute` routines. Users should use the newly added `rocsparse_[s|d|c|z]csritilu0_compute_ex` routines going forward.
* Deprecated `rocsparse_[s|d|c|z]csritsv_solve` routines. Users should use the newly added `rocsparse_[s|d|c|z]csritsv_solve_ex` routines going forward.
* Deprecated `AMDGPU_TARGETS` using in cmake files. Users should use `GPU_TARGETS` going forward.

### Known issues

* Under certain conditions, rocSPARSE might fail to compile with ASAN on Ubuntu 22.04.

## rocSPARSE 3.3.0 for ROCm 6.3.0

### Added

* Added the `azurelinux` OS name to correct the gfortran dependency
* Add `rocsparse_create_extract_descr`, `rocsparse_destroy_extract_descr`, `rocsparse_extract_buffer_size`, `rocsparse_extract_nnz`, and `rocsparse_extract` APIs to allow extraction of the upper or lower part of sparse CSR or CSC matrices.
* Support for the gfx1151, gfx1200, and gfx1201 architectures.

### Changed

* Change the default compiler from hipcc to amdclang in install script and cmake files.
* Change address sanitizer build targets so that only gfx908:xnack+, gfx90a:xnack+, gfx940:xnack+, gfx941:xnack+, and gfx942:xnack+ are built when `BUILD_ADDRESS_SANITIZER=ON` is configured.

### Optimized

* Improved user documentation

### Resolved issues

* Fixed the `csrmm` merge path algorithm so that diagonal is clamped to the correct range.
* Fixed a race condition in `bsrgemm` that could on rare occasions cause incorrect results.
* Fixed an issue in `hyb2csr` where the CSR row pointer array was not being properly filled when `n=0`, `coo_nnz=0`, or `ell_nnz=0`.
* Fixed scaling in `rocsparse_Xhybmv` when only performing `y=beta*y`, for example, where `alpha==0` in `y=alpha*Ax+beta*y`.
* Fixed `rocsparse_Xgemmi` failures when the y grid dimension is too large. This occurred when n >= 65536.

## rocSPARSE 3.2.0 for ROCm 6.2.0

### Additions

* New Merge-Path algorithm to SpMM, supporting CSR format
* SpSM now supports row order
* rocsparseio I/O functionality has been added to the library
* `rocsparse_set_identity_permutation` has been added

### Changes

* Adjusted rocSPARSE dependencies to related HIP packages
* Binary size has been reduced
* A namespace has been wrapped around internal rocSPARSE functions and kernels
* `rocsparse_csr_set_pointers`, `rocsparse_csc_set_pointers`, and `rocsparse_bsr_set_pointers` do now allow the column indices and values arrays to be nullptr if `nnz` is 0
* gfx803 target has been removed from address sanitizer builds

### Optimizations

* Improved user manual
* Improved contribution guidelines
* SpMV adaptive and LRB algorithms have been further optimized on CSR format
* Improved performance of SpMV adaptive with symmetrically stored matrices on CSR format

### Fixes

* Compilation errors with `BUILD_ROCSPARSE_ILP64=ON` have been resolved

## rocSPARSE 3.1.1 for ROCm 6.1.0

### Additions

* New LRB algorithm to SpMV, supporting CSR format
* rocBLAS as now an optional dependency for SDDMM algorithms
* Additional verbose output for `csrgemm` and `bsrgemm`
* CMake support for documentation

### Optimizations

* Triangular solve with multiple rhs (SpSM, csrsm, ...) now calls SpSV, csrsv, etcetera when nrhs equals 1
* Improved user manual section *Installation and Building for Linux and Windows*

## rocSPARSE 3.0.2 for ROCm 6.0.0

### Additions

* `rocsparse_inverse_permutation`
* Mixed-precisions for SpVV
* Uniform int8 precision for gather and scatter

### Changes

* Added new `rocsparse_spmv` routine
* Added new `rocsparse_xbsrmv` routines
* When using host pointer mode, you must now call `hipStreamSynchronize` following `doti`, `dotci`,
  `spvv`, and `csr2ell`

### Optimizations

* `doti` routine
* Improved spin-looping algorithms
* Improved documentation
* Improved verbose output during argument checking on API function calls

### Deprecations

* `rocsparse_spmv_ex`
* `rocsparse_xbsrmv_ex`

### Removals

* Auto stages from `spmv`, `spmm`, `spgemm`, `spsv`, `spsm`, and `spitsv`
* Formerly deprecated `rocsparse_spmv` routines
* Formerly deprecated `rocsparse_xbsrmv` routines
* Formerly deprecated `rocsparse_spmm_ex` routine

### Fixes

* Bug in `rocsparse-bench` where the SpMV algorithm was not taken into account in CSR format
* BSR and GEBSR routines (`bsrmv`, `bsrsv`, `bsrmm`, `bsrgeam`, `gebsrmv`, `gebsrmm`) didn't always
  show `block_dim==0` as an invalid size
* Passing `nnz = 0` to `doti` or `dotci` wasn't always returning a dot product of 0
* `gpsv` minimum size is now `m >= 3`

## rocSPARSE 2.5.4 for ROCm 5.7.0

### Additions

* More mixed-precisions for SpMV, (`matrix: float`, `vectors: double`, `calculation: double`) and
  (`matrix: rocsparse_float_complex`, `vectors: rocsparse_double_complex`,
  `calculation: rocsparse_double_complex`)
* Support for gfx940, gfx941, and gfx942

### Fixes

* Bug in `csrsm` and `bsrsm`

### Known issues

* In `csritlu0`, the algorithm `rocsparse_itilu0_alg_sync_split_fusion` has some accuracy issues when
  XNACK is enabled (you can use `rocsparse_itilu0_alg_sync_split` as an alternative)

## rocSPARSE 2.5.2 for ROCm 5.6.0

### Fixes

* Memory leak in `csritsv`
* Bug in `csrsm` and `bsrsm`

## rocSPARSE 2.5.1 for ROCm 5.5.0

### Additions

* `bsrgemm` and `spgemm` for BSR format
* `bsrgeam`
* Build support for Navi32
* Experimental hipGraph support for some rocSPARSE routines
* `csritsv`, `spitsv` csr iterative triangular solve
* Mixed-precisions for SpMV
* Batched SpMM for transpose A in COO format with atomic algorithm

### Optimizations

* `csr2bsr`
* `csr2csr_compress`
* `csr2coo`
* `gebsr2csr`
* `csr2gebsr`

### Fixes

* Documentation
* Bug in COO SpMV grid size
* Bug in SpMM grid size when using very large matrices

### Known issues

* In `csritlu0`, the algorithm `rocsparse_itilu0_alg_sync_split_fusion` has some accuracy issues when
  XNACK is enabled (you can use `rocsparse_itilu0_alg_sync_split` as an alternative)

## rocSPARSE 2.4.0 for ROCm 5.4.0

### Additions

* `rocsparse_spmv_ex` routine
* `rocsparse_bsrmv_ex_analysis` and `rocsparse_bsrmv_ex` routines
* `csritilu0` routine
* Build support for Navi31 and Navi 33

### Optimizations

* Segmented algorithm for COO SpMV by performing analysis
* Improved performance when generating random matrices
* `bsr2csr` routine

### Fixes

* Integer overflow bugs
* Bug in `ellmv`

## rocSPARSE 2.3.2 for ROCm 5.3.0

### Additions

* Transpose A for SpMM COO format
* Matrix checker routines for verifying matrix data
* Atomic algorithm for COO SpMV
* `bsrpad` routine

### Fixes

* Bug in `csrilu0` that could cause a deadlock
* Bug where asynchronous `memcpy` would use wrong stream
* Potential size overflows

## rocSPARSE 2.2.0 for ROCm 5.2.0

### Additions

* Batched SpMM for CSR, CSC, and COO formats
* Packages for test and benchmark executables on all supported operating systems using CPack
* Clients file importers and exporters

### Optimizations

* Clients code size reduction
* Clients error handling
* Clients benchmarking for performance tracking

### Changes

* Test adjustments due to round-off errors
* Fixing API call compatibility with rocPRIM

## rocSPARSE 2.1.0 for ROCm 5.1.0

### Additions

* `gtsv_interleaved_batch`
* `gpsv_interleaved_batch`
* `SpGEMM_reuse`
* Allow copying of mat info struct

### Optimizations

* Optimization for SDDMM
* Allow unsorted matrices in `csrgemm` multipass algorithm

## rocSPARSE 2.0.0 for ROCm 5.0.0

### Additions

* `csrmv`, `coomv`, `ellmv`, and `hybmv` for (conjugate) transposed matrices
* `csrmv` for symmetric matrices
* Packages for test and benchmark executables on all supported operating systems using CPack

### Changes

* `spmm_ex` has been deprecated and will be removed in the next major release

### Optimizations

* Optimization for `gtsv`

## rocSPARSE 1.22.2 for ROCm 4.5.0

### Additions

* Triangular solve for multiple right-hand sides using BSR format
* SpMV for BSRX format
* SpMM in CSR format enhanced to work with transposed A
* Matrix coloring for CSR matrices
* Added batched tridiagonal solve (`gtsv_strided_batch`)
* SpMM for BLOCKED ELL format
* Generic routines for SpSV and SpSM
* Beta support for Windows 10
* Additional atomic-based algorithms for SpMM in COO format
* Extended version of SpMM
* Additional algorithm for SpMM in CSR format
* Added (conjugate) transpose support for CsrMV and SpMV (CSR) routines

### Changes

* Packaging has been split into a runtime package (`rocsparse`) and a development package
  (`rocsparse-devel`):
  The development package depends on the runtime package. When installing the runtime package,
  the package manager will suggest the installation of the development package to aid users
  transitioning from the previous version's combined package. This suggestion by package manager is
  for all supported operating systems (except CentOS 7) to aid in the transition. The `suggestion`
  feature in the runtime package is introduced as a deprecated feature and will be removed in a future
  ROCm release.

### Fixes

* Bug with `gemvi` on Navi21
* Bug with adaptive CsrMV

### Optimizations

* Optimization for pivot-based `gtsv`

## rocSPARSE 1.20.2 for ROCm 4.3.0

### Additions

* (batched) Tridiagonal solver with and without pivoting
* Dense matrix sparse vector multiplication (gemvi)
* Support for gfx90a
* Sampled dense-dense matrix multiplication (SDDMM)

### Optimizations

* client matrix download mechanism
* removed boost dependency in clients

## rocSPARSE 1.19.5 for ROCm 4.2.0

### Additions

* SpMM (CSR, COO)
* Code coverage analysis

### Optimizations

* Install script
* Level 2/3 unit tests
* `rocsparse-bench` no longer depends on boost

## rocSPARSE 1.19.4 for ROCm 4.1.0

### Additions

* `gebsrmm`
* `gebsrmv`
* `gebsrsv`
* `coo2dense` and `dense2coo`
* Generic APIs, including `axpby`, `gather`, `scatter`, `rot`, `spvv`, `spmv`, `spgemm`, `sparsetodense`, `densetosparse`
* Support for mixed indexing types in matrix formats

## rocSPARSE 1.18.4 for ROCm 4.0.0

### Additions

* Changelog
* `csr2gebsr`
* `gebsr2gebsc`
* `gebsr2gebsr`
* Treating filename as regular expression for YAML-based testing generation
* Documentation for `gebsr2csr`

### Optimizations

* `bsric0`

### Changes

* gfx1030 has been adjusted to the latest compiler
* Replace old XNACK 'off' compiler flag with new version
* Updated Debian package name

## rocSPARSE 1.17.6 for ROCm 3.9

### Additions

* `prune_csr2csr`, `prune_dense2csr_percentage` and `prune_csr2csr_percentage` added
* `bsrilu0 added`
* `csrilu0_numeric_boost` functionality added

## rocSPARSE 1.16.1 for ROCm 3.8

### Additions

* `bsric0`

## rocSPARSE 1.14.3 for ROCm 3.7

* No changes for this ROCm release

## rocSPARSE 1.14.3 for ROCm 3.6

### Additions

* Fortran bindings
* CentOS 6 support

### Optimizations

* `bsrmv`

## rocSPARSE 1.12.10 for ROCm 3.5

### Additions

* Default compiler switched to HIP-Clang
* `csr2dense`, `csc2dense`, `csr2csr_compress`, `nnz_compress`, `bsr2csr`, `csr2bsr`, `bsrmv`, and
  `csrgeam`
* Triangular solve for BSR format (`bsrsv`)
* Options for static build
* Examples

### Optimizations

* `dense2csr` and `dense2csc`
* Installation process
