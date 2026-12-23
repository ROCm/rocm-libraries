/* ************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

/*! \file
 *  \brief rocblaslt-auxiliary.h provides auxilary functions in rocblaslt
 */

#pragma once

#include "rocblaslt-types.h"
#include <filesystem>
#include <optional>
#include <stdint.h>
#include <vector>

#include <hip/hip_runtime.h>

extern "C" {

/*! \ingroup aux_module
 *  \brief Create a rocblaslt handle
 *
 *  \details
 *  \p rocblaslt_create creates the rocBLASLt library context. It must be
 *  initialized before any other rocBLASLt API function is invoked and must be
 * passed to all subsequent library function calls. The handle should be
 * destroyed at the end using rocblaslt_destroy_handle().
 *
 *  @param[out]
 *  handle  the pointer to the handle to the rocBLASLt library context.
 *
 *  \retval rocblaslt_status_success the initialization succeeded.
 *  \retval rocblaslt_status_invalid_handle \p handle pointer is invalid.
 *  \retval rocblaslt_status_internal_error an internal error occurred.
 */
rocblaslt_status rocblaslt_create(rocblaslt_handle* handle);

/*! \ingroup aux_module
 *  \brief Destroy a rocblaslt handle
 *
 *  \details
 *  \p rocblaslt_destroy destroys the rocBLASLt library context and releases all
 *  resources used by the rocBLASLt library. A non-null \p handle is always
 *  deleted; if a free fails, the status is the first failure's.
 *
 *  @param[in]
 *  handle  the handle to the rocBLASLt library context.
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_value \p handle is NULL.
 *  \retval other the first free that failed, mapped from its HIP error.
 */
rocblaslt_status rocblaslt_destroy(const rocblaslt_handle handle);

/*! \ingroup aux_module
 *  \brief Set the handle-level SM-count-target override.
 *
 *  \details
 *  Mirrors the semantics of cuBLAS's \c cublasSetSmCountTarget on the
 *  hipBLASLt handle. ``0`` (the default) means "no override". Negative
 *  values are rejected with \c rocblaslt_status_invalid_value.
 *
 *  @param[in]
 *  handle           the handle to the rocBLASLt library context.
 *  @param[in]
 *  sm_count_target  target compute-unit count, ``0`` for "use all CUs".
 *
 *  \retval rocblaslt_status_success            value stored.
 *  \retval rocblaslt_status_invalid_handle     \p handle is invalid.
 *  \retval rocblaslt_status_invalid_value      \p sm_count_target is negative.
 */
rocblaslt_status rocblaslt_set_sm_count_target(rocblaslt_handle handle,
                                               int32_t          sm_count_target);

/*! \ingroup aux_module
 *  \brief Return the handle-level SM-count-target override.
 *
 *  @param[in]
 *  handle           the handle to the rocBLASLt library context.
 *  @param[out]
 *  sm_count_target  receives the previously stored value (``0`` if never set).
 *
 *  \retval rocblaslt_status_success            value returned.
 *  \retval rocblaslt_status_invalid_handle     \p handle is invalid.
 *  \retval rocblaslt_status_invalid_value      \p sm_count_target is null.
 */
rocblaslt_status rocblaslt_get_sm_count_target(rocblaslt_handle handle,
                                               int32_t*         sm_count_target);

/*! \ingroup aux_module
 *  \brief Bytes in one device communicator channel's flag region.
 *
 *  \details
 *  The kernel's arrival atomics and drain barrier index into this region, so the
 *  backend that supplies the kernel owns its layout and this only reports the
 *  total, which is all the host needs in order to allocate and zero it. Stating
 *  the geometry a second time on the host would be a second definition of an ABI
 *  the kernel already fixes, and a host region smaller than the block the kernel
 *  addresses corrupts memory rather than returning a wrong answer.
 */
size_t rocblaslt_device_comm_flag_block_bytes(void);

/*! \ingroup aux_module
 *  \brief Enqueue the pending deferred-completion wait of a communicator channel on a stream.
 *  See hipblasLtExperimentalDeviceCommWait.
 */
rocblaslt_status rocblaslt_device_comm_wait(rocblaslt_handle handle,
                                            uint32_t         channel,
                                            hipStream_t      stream);

/*! \ingroup aux_module
 *  \brief Set the handle-level uniform-summation-order request.
 *  See hipblasLtSetUniformSummationOrder.
 */
rocblaslt_status rocblaslt_set_uniform_summation_order(rocblaslt_handle handle,
                                                       int32_t          uniform_summation_order);

/*! \ingroup aux_module
 *  \brief Return the handle-level uniform-summation-order request.
 *  See hipblasLtGetUniformSummationOrder.
 */
rocblaslt_status rocblaslt_get_uniform_summation_order(rocblaslt_handle handle,
                                                       int32_t*         uniform_summation_order);

/*! \ingroup aux_module
 *  \brief Create a descriptor for matrix
 *  \details
 *  \p rocblaslt_matrix_layout_create creates a matrix descriptor It initializes
 *  It should be destroyed at the end using rocblaslt_matrix_layout_destroy().
 *
 *  @param[out]
 *  matDescr   the pointer to the matrix descriptor
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_pointer \p descr pointer is invalid.
 *  \retval rocblaslt_status_invalid_value
 */
rocblaslt_status rocblaslt_matrix_layout_create(rocblaslt_matrix_layout* matDescr,
                                                hipDataType              valueType,
                                                uint64_t                 rows,
                                                uint64_t                 cols,
                                                int64_t                  ld);

/*! \ingroup aux_module
 *  \brief Create a grouped matrix descriptor (HIPBLASLT_BATCH_MODE_GROUPED).
 *  The arrays are device pointers with groupCount elements, or null to use the
 *  ROWS, COLS, or LD attribute for every group.
 */
rocblaslt_status rocblaslt_grouped_matrix_layout_create(rocblaslt_matrix_layout* matDescr,
                                                        hipDataType              valueType,
                                                        int                      groupCount,
                                                        const void*              rowsArray,
                                                        const void*              colsArray,
                                                        const void*              ldArray);

/*! \ingroup aux_module
 *  \brief Destroy a matrix descriptor
 *
 *  \details
 *  \p rocblaslt_matrix_layout_destroy destroys a matrix descriptor and releases
 * all resources used by the descriptor
 *
 *  @param[in]
 *  descr   the matrix descriptor
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_pointer \p descr is invalid.
 */
rocblaslt_status rocblaslt_matrix_layout_destroy(const rocblaslt_matrix_layout descr);

rocblaslt_status rocblaslt_matrix_layout_set_attribute(rocblaslt_matrix_layout           matLayout,
                                                       rocblaslt_matrix_layout_attribute attr,
                                                       const void*                       buf,
                                                       size_t sizeInBytes);
rocblaslt_status rocblaslt_matrix_layout_get_attribute(rocblaslt_matrix_layout           matLayout,
                                                       rocblaslt_matrix_layout_attribute attr,
                                                       void*                             buf,
                                                       size_t  sizeInBytes,
                                                       size_t* sizeWritten);
/*! \ingroup aux_module
 *  \brief Specify the matrix attribute of a matrix descriptor
 *
 *  \details
 *  \p rocblaslt_matrix_layout_set_attribute sets the value of the specified
 * attribute belonging to matrix descr such as number of batches and their
 * stride.
 *
 *  @param[inout]
 *  matDescr        the matrix descriptor
 *  @param[in]
 *  handle          the rocblaslt handle
 *  matAttribute    \ref rocblaslt_mat_num_batches, \ref
 * rocblaslt_mat_batch_stride. data            pointer to the value to which the
 * specified attribute will be set. dataSize        size in bytes of the
 * attribute value used for verification.
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_handle \p handle or \p descr pointer is
 * invalid. \retval rocblaslt_status_invalid_pointer \p data pointer is invalid.
 *  \retval rocblaslt_status_invalid_value \p rocblaslt_matrix_layout_attribute
 * is invalid.
 */
rocblaslt_status rocblaslt_matmul_desc_create(rocblaslt_matmul_desc* matmulDesc,
                                              rocblaslt_compute_type computeType,
                                              hipDataType            scaleType);

/*! \ingroup aux_module
 *  \brief Destroy a matrix multiplication descriptor
 *
 *  \details
 *  \p rocblaslt_matrix_layout_destroy destroys a multiplication matrix descr.
 *
 *  @param[in]
 *  descr   the matrix multiplication descriptor
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_value \p descr is invalid.
 */
rocblaslt_status rocblaslt_matmul_desc_destroy(const rocblaslt_matmul_desc descr);

/*! \ingroup aux_module
 *  \brief Specify the attribute of a matrix multiplication descriptor
 *
 *  \details
 *  \p rocblaslt_matmul_desc_set_attribute sets the value of the specified
 * attribute belonging to matrix multiplication descriptor.
 *
 *  @param[inout]
 *  matmulDesc    the matrix multiplication descriptor
 *  @param[in]
 *  attribute
 *  buf            pointer to the value to which the specified attribute will
 * be set. dataSize        size in bytes of the attribute value used for
 * verification.
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_handle \p handle or \p pref pointer
 * is invalid. \retval rocblaslt_status_invalid_pointer \p data pointer is
 * invalid. \retval rocblaslt_status_invalid_value \p
 * rocblaslt_matmul_desc_attributes is invalid.
 */
rocblaslt_status rocblaslt_matmul_desc_set_attribute(rocblaslt_matmul_desc            matmulDesc,
                                                     rocblaslt_matmul_desc_attributes matmulAttr,
                                                     const void*                      buf,
                                                     size_t                           sizeInBytes);
/*! \ingroup aux_module
 *  \brief Get the specific attribute from matrix multiplication descriptor
 *
 *  \details
 *  \p rocblaslt_matmul_preference_get_attribute returns the value of the
 * queried attribute belonging to matrix multiplication descriptor.
 *
 *  @param[inout]
 *  buf            the memory address containing the attribute value retrieved
 * by this function
 *
 *  @param[in]
 *  matmulDesc     the matrix multiplication descriptor
 *  sizeInBytes    size in bytes of the attribute value used for verification.
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_handle \p handle or \p pref pointer
 * is invalid. \retval rocblaslt_status_invalid_pointer \p data pointer is
 * invalid. \retval rocblaslt_status_invalid_value \p
 * rocblaslt_matmul_desc_attributes is invalid.
 */
rocblaslt_status rocblaslt_matmul_desc_get_attribute(rocblaslt_matmul_desc            matmulDesc,
                                                     rocblaslt_matmul_desc_attributes matmulAttr,
                                                     void*                            buf,
                                                     size_t                           sizeInBytes,
                                                     size_t*                          sizeWritten);

/*! \ingroup aux_module
 *  \brief Initializes the algorithm selection descriptor
 *  \details
 *  \p rocblaslt_matmul_preference_create creates a algorithm selection
 * descriptor. It should be destroyed at the end using
 * rocblaslt_matmul_preference_destroy().
 *
 *  @param[out]
 *  pref the pointer to the algorithm selection descriptor
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_pointer \p pref pointer is invalid.
 *  \retval rocblaslt_status_invalid_value
 */
rocblaslt_status rocblaslt_matmul_preference_create(rocblaslt_matmul_preference* pref);
/*! \ingroup aux_module
 *  \brief Destroy a algorithm selection descriptor
 *
 *  \details
 *  \p rocblaslt_matmul_preference_destroy destroys a algorithm selection
 * descriptor and releases all resources used by the descriptor
 *
 *  @param[in]
 *  pref   the algorithm selection descriptor
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_pointer \p pref is invalid.
 */
rocblaslt_status rocblaslt_matmul_preference_destroy(const rocblaslt_matmul_preference pref);

/*! \ingroup aux_module
 *  \brief Specify the algorithm attribute of a algorithm selection descriptor
 *
 *  \details
 *  \p rocblaslt_matmul_preference_set_attribute sets the value of the specified
 * attribute belonging to algorithm selection descriptor.
 *
 *  @param[inout]
 *  pref    the algorithm selection descriptor
 *  @param[in]
 *  attribute
 *  data            pointer to the value to which the specified attribute will
 * be set. dataSize        size in bytes of the attribute value used for
 * verification.
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_handle \p handle or \p pref pointer
 * is invalid. \retval rocblaslt_status_invalid_pointer \p data pointer is
 * invalid. \retval rocblaslt_status_invalid_value \p
 * rocblaslt_matmul_preference_attributes is invalid.
 */
rocblaslt_status
    rocblaslt_matmul_preference_set_attribute(rocblaslt_matmul_preference            pref,
                                              rocblaslt_matmul_preference_attributes attribute,
                                              const void*                            data,
                                              size_t                                 dataSize);

/*! \ingroup aux_module
 *  \brief Get the specific algorithm attribute from algorithm selection
 * descriptor
 *
 *  \details
 *  \p rocblaslt_matmul_preference_get_attribute returns the value of the
 * queried attribute belonging to algorithm selection descriptor.
 *
 *  @param[inout]
 *  data            the memory address containing the attribute value retrieved
 * by this function
 *
 *  @param[in]
 *  pref    the algorithm selection descriptor
 *  dataSize        size in bytes of the attribute value used for verification.
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_handle \p handle or \p pref pointer
 * is invalid. \retval rocblaslt_status_invalid_pointer \p data pointer is
 * invalid. \retval rocblaslt_status_invalid_value \p
 * rocblaslt_matmul_preference_attributes is invalid.
 */
rocblaslt_status
    rocblaslt_matmul_preference_get_attribute(rocblaslt_matmul_preference            pref,
                                              rocblaslt_matmul_preference_attributes attribute,
                                              void*                                  data,
                                              size_t                                 sizeInBytes,
                                              size_t*                                sizeWritten);

rocblaslt_status rocblaslt_matmul_is_algo_supported(rocblaslt_handle        handle,
                                                    rocblaslt_matmul_desc   matmul_descr,
                                                    const void*             alpha,
                                                    rocblaslt_matrix_layout matA,
                                                    rocblaslt_matrix_layout matB,
                                                    const void*             beta,
                                                    rocblaslt_matrix_layout matC,
                                                    rocblaslt_matrix_layout matD,
                                                    rocblaslt_matmul_algo*  algo,
                                                    size_t*                 workspaceSizeInBytes);

/*! \ingroup aux_module
 *  \brief Get the specific algorithm attribute from algorithm selection
 * descriptor
 *
 *  \details
 *  \p rocblaslt_matmul_algo_get_heuristic returns the possible algorithms for
 * the matrix multiply operation rocblaslt_matmul() function with the given
 * input matrices A, B and C, and the output matrix D. The output is placed in
 * heuristicResultsArray[] in the order of increasing estimated compute time.
 *
 *  @param[out]
 *  heuristicResultsArray
 *  returnAlgoCount
 *
 *  @param[in]
 *  pref    the algorithm selection descriptor
 *
 *  \retval rocblaslt_status_success the operation completed successfully.
 *  \retval rocblaslt_status_invalid_handle \p handle or \p pref pointer
 * is invalid.
 */
rocblaslt_status
    rocblaslt_matmul_algo_get_heuristic(rocblaslt_handle                  handle,
                                        rocblaslt_matmul_desc             matmulDesc,
                                        rocblaslt_matrix_layout           Adesc,
                                        rocblaslt_matrix_layout           Bdesc,
                                        rocblaslt_matrix_layout           Cdesc,
                                        rocblaslt_matrix_layout           Ddesc,
                                        rocblaslt_matmul_preference       pref,
                                        int                               requestedAlgoCount,
                                        rocblaslt_matmul_heuristic_result heuristicResultsArray[],
                                        int*                              returnAlgoCount);
}

void rocblaslt_init_gemmData(rocblaslt_handle       handle,
                             rocblaslt::RocGemmType gemmType,
                             hipblasOperation_t     opA,
                             hipblasOperation_t     opB,
                             hipDataType            typeA,
                             hipDataType            typeB,
                             hipDataType            typeC,
                             hipDataType            typeD,
                             rocblaslt_compute_type typeCompute,
                             size_t                 maxWorkspaceBytes,
                             std::shared_ptr<void>& gemmData);

rocblaslt_status rocblaslt_matmul_get_all_algos_cpp(
    rocblaslt_handle                                handle,
    rocblaslt::RocGemmType                          typeGemm,
    hipblasOperation_t                              opA,
    hipblasOperation_t                              opB,
    hipDataType                                     typeA,
    hipDataType                                     typeB,
    hipDataType                                     typeC,
    hipDataType                                     typeD,
    rocblaslt_compute_type                          typeCompute,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults);

rocblaslt_status rocblaslt_matmul_get_algos_from_index_cpp(
    rocblaslt_handle                                handle,
    std::vector<int>&                               solutionIndex,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults);

rocblaslt_status rocblaslt_matmul_get_algos_from_uid_cpp(
    rocblaslt_handle                                handle,
    const std::vector<uint64_t>&                    solutionUid,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults);

rocblaslt_status rocblaslt_is_algo_supported_cpp(rocblaslt_handle              handle,
                                                 rocblaslt::RocGemmType        gemmType,
                                                 std::shared_ptr<void>         gemmData,
                                                 rocblaslt_matmul_algo&        algo,
                                                 const rocblaslt::RocTuningV2* tuning,
                                                 size_t& workspaceSizeInBytes);

void applyStreamKTileSchedulingMode(std::shared_ptr<void>  gemmData,
                                    rocblaslt::RocGemmType gemmType,
                                    int32_t                mode);

void applyUniformSummationOrder(std::shared_ptr<void>  gemmData,
                                rocblaslt::RocGemmType gemmType,
                                int32_t                value);

rocblaslt_status
    rocblaslt_algo_get_heuristic_cpp(rocblaslt_handle       handle,
                                     rocblaslt::RocGemmType gemmType,
                                     std::shared_ptr<void>  gemmData,
                                     const size_t           maxWorkspaceBytes,
                                     const int32_t          streamKTileSchedulingMode,
                                     const int32_t          uniformSummationOrder,
                                     const int              requestedAlgoCount,
                                     std::vector<rocblaslt_matmul_heuristic_result>& results);

rocblaslt_status rocblaslt_copy_matmul(rocblaslt_matmul_desc src, rocblaslt_matmul_desc dst);

// for internal use during testing, fetch arch name
// The name the runtime reports for the current device. This is also the compiler
// target its kernels were built for -- including a silicon-revision variant such
// as gfx1250-strict, which ROCr reports for gfx1250 A0 parts -- so it names both
// the device-library subtree and the files inside it.
std::string rocblaslt_internal_get_arch_name();

// The same name, for the device described by prop.
std::string rocblaslt_internal_get_arch_name(const hipDeviceProp_t& prop);

// The same name for an explicit device ID, queried once. Throws if the ID is
// not a visible device or its properties cannot be read.
const std::string& rocblaslt_internal_get_arch_name(int deviceId);

// for internal use of testing existence of path
bool rocblaslt_internal_test_path(const std::string&);

// Gets the absolute path of the so/dll/exe containing this function.
std::string rocblaslt_internal_get_so_path();

// Resolve a path inside the hipblaslt "library" directory.
//
// Semantics are strict:
//   - When `relpath` is supplied, the returned path is the absolute file path
//     (library_root / relpath) IF AND ONLY IF that file exists. The function
//     never returns a bare library_root when the requested file is missing —
//     that mode silently masked file-not-found and caused callers to append a
//     filename to the wrong root.
//   - When `relpath` is not supplied, the function returns the first library
//     root directory that exists (or nullopt if none do).
//
// Without `default_lib_dir` specified, the function locates the library
// directory relative to the hosting shared library. On Windows the containing
// "bin" directory and its sibling "lib" directory are searched; the "bin"
// search is retained for backwards compatibility with the original Windows
// build system and should be considered deprecated in favor of the standard
// Posix layout. If `default_lib_dir` is given, no shared-library-relative
// search heuristic is used and the given directory is taken verbatim.
std::optional<std::filesystem::path>
    rocblaslt_find_library_relative_path(const std::optional<std::filesystem::path>& relpath,
                                         const std::optional<std::filesystem::path>& default_lib_dir
                                         = std::nullopt);

void rocblaslt_log_error(const char* func, const char* var, const char* msg);
