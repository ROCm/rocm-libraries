# ########################################################################
# Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# ########################################################################

# Optional: CTest test categorization when building in rocm-libraries with shared/ctest.
# Skipped when shared/ is not present (e.g. standalone rocblas or sparse checkout in CI).
if(DEFINED ROCM_LIBRARIES_ROOT AND EXISTS "${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
  include("${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
  set(ROCSPARSE_HAS_CTEST_CATEGORIES ON)
endif()

# MEMSTAT ?
if(BUILD_MEMSTAT)
  add_compile_options(-DROCSPARSE_WITH_MEMSTAT)
endif()

# ROCSPARSE_DEBUGGING ?
if(BUILD_ROCSPARSE_DEBUGGING)
  add_compile_options(-DROCSPARSE_DEBUGGING)
endif()

if(BUILD_ROCSPARSE_ILP64)
  add_compile_options(-Drocsparse_ILP64)
endif()

#
# Client matrices; ClientMatrices.cmake converts only the .csr files that are missing.
#
set(CMAKE_MATRICES_DIR ${PROJECT_BINARY_DIR}/matrices CACHE STRING "Matrices directory.")

if(NOT TARGET rocsparse AND NOT BUILD_CLIENTS_ONLY)
  set(CONVERT_SOURCE ${CMAKE_SOURCE_DIR}/../deps/convert.cpp CACHE STRING "Convert tool mtx2csr.")
  include(${CMAKE_SOURCE_DIR}/../cmake/ClientMatrices.cmake)
else()
  set(CONVERT_SOURCE ${CMAKE_SOURCE_DIR}/deps/convert.cpp CACHE STRING "Convert tool mtx2csr.")
  include(${CMAKE_SOURCE_DIR}/cmake/ClientMatrices.cmake)
endif()

#
# Copy.
#
if(NOT CMAKE_MATRICES_DIR STREQUAL "${PROJECT_BINARY_DIR}/matrices")
  message("Copy matrix files from ${CMAKE_MATRICES_DIR} to ${PROJECT_BINARY_DIR}/matrices")

  file(COPY ${CMAKE_MATRICES_DIR}/ DESTINATION ${PROJECT_BINARY_DIR}/matrices)
endif()

set(ROCSPARSE_TEST_SOURCES
  test_axpby.cpp
  test_axpyi.cpp
  test_doti.cpp
  test_dotci.cpp
  test_gather.cpp
  test_scatter.cpp
  test_gthr.cpp
  test_gthrz.cpp
  test_rot.cpp
  test_roti.cpp
  test_sctr.cpp
  test_bsrmv.cpp
  test_bsrxmv.cpp
  test_bsrsv.cpp
  test_coomv.cpp
  test_csrmv.cpp
  test_csrmv_managed.cpp
  test_csrsv.cpp
  test_csritsv.cpp
  test_ellmv.cpp
  test_hybmv.cpp
  test_gebsrmv.cpp
  test_bsrmm.cpp
  test_gebsrmm.cpp
  test_csrmm.cpp
  test_csrsm.cpp
  test_bsrsm.cpp
  test_gemmi.cpp
  test_bsrgeam.cpp
  test_bsrgemm.cpp
  test_csrgeam.cpp
  test_csrgemm.cpp
  test_csrgemm_reuse.cpp
  test_bsric0.cpp
  test_bsrilu0.cpp
  test_csric0.cpp
  test_spic0.cpp
  test_spilu0.cpp
  test_sptrsv.cpp
  test_csrilu0.cpp
  test_csritilu0.cpp
  test_csritilu0_ex.cpp
  test_gtsv_no_pivot.cpp
  test_gtsv_no_pivot_strided_batch.cpp
  test_gtsv_interleaved_batch.cpp
  test_gpsv_interleaved_batch.cpp
  test_csr2coo.cpp
  test_csr2csc.cpp
  test_gebsr2gebsc.cpp
  test_csr2ell.cpp
  test_csr2hyb.cpp
  test_csr2bsr.cpp
  test_csr2gebsr.cpp
  test_coo2csr.cpp
  test_ell2csr.cpp
  test_hyb2csr.cpp
  test_bsr2csr.cpp
  test_gebsr2csr.cpp
  test_gebsr2gebsr.cpp
  test_csr2csr_compress.cpp
  test_prune_csr2csr.cpp
  test_prune_csr2csr_by_percentage.cpp
  test_identity.cpp
  test_inverse_permutation.cpp
  test_csrsort.cpp
  test_cscsort.cpp
  test_coosort.cpp
  test_csricsv.cpp
  test_csrilusv.cpp
  test_nnz.cpp
  test_dense2csr.cpp
  test_dense2coo.cpp
  test_prune_dense2csr.cpp
  test_prune_dense2csr_by_percentage.cpp
  test_dense2csc.cpp
  test_csr2dense.cpp
  test_csc2dense.cpp
  test_coo2dense.cpp
  test_const_spvec_descr.cpp
  test_const_spmat_descr.cpp
  test_const_dnvec_descr.cpp
  test_const_dnmat_descr.cpp
  test_spmv_bsr.cpp
  test_spmv_coo.cpp
  test_spmv_coo_aos.cpp
  test_spmv_csr.cpp
  test_spmv_csc.cpp
  test_spmv_ell.cpp
  test_v2_spmv_bsr.cpp
  test_v2_spmv_coo.cpp
  test_v2_spmv_coo_aos.cpp
  test_v2_spmv_csr.cpp
  test_v2_spmv_csc.cpp
  test_v2_spmv_ell.cpp
  test_v2_spmv_sell.cpp
  test_sptrsv_csr.cpp
  test_sptrsv_csc.cpp
  test_spitsv_csr.cpp
  test_spsv_csr.cpp
  test_spsv_csc.cpp
  test_spsv_coo.cpp
  test_sptrsv_coo.cpp
  test_spsm_csr.cpp
  test_spsm_csc.cpp
  test_spsm_coo.cpp
  test_sptrsm_csr.cpp
  test_sptrsm_csc.cpp
  test_sptrsm_coo.cpp
  test_spmm_bsr.cpp
  test_spmm_csr.cpp
  test_spmm_csc.cpp
  test_spmm_coo.cpp
  test_spmm_bell.cpp
  test_spmm_batched_csr.cpp
  test_spmm_batched_csc.cpp
  test_spmm_batched_coo.cpp
  test_spvv.cpp
  test_sparse_to_dense_coo.cpp
  test_sparse_to_dense_csr.cpp
  test_sparse_to_dense_csc.cpp
  test_dense_to_sparse_bell.cpp
  test_dense_to_sparse_coo.cpp
  test_dense_to_sparse_csr.cpp
  test_dense_to_sparse_csc.cpp
  test_sparse_to_sparse.cpp
  test_extract.cpp
  test_spgemm_bsr.cpp
  test_spgemm_csr.cpp
  test_spgemm_reuse_csr.cpp
  test_spgeam_csr.cpp
  test_spgeam_reuse_csr.cpp
  test_spgeam_csr_2.cpp
  test_spgeam_reuse_csr_2.cpp
  test_gtsv.cpp
  test_gemvi.cpp
  test_sddmm.cpp
  test_csrcolor.cpp
  test_copy_info.cpp
  test_check_matrix_csr.cpp
  test_check_matrix_coo.cpp
  test_check_matrix_gebsr.cpp
  test_check_matrix_gebsc.cpp
  test_check_matrix_csc.cpp
  test_check_matrix_ell.cpp
  test_check_matrix_hyb.cpp
  test_check_spmat.cpp
  test_bsrpad_value.cpp
  test_spildlt0.cpp
)

if(BUILD_ROCSPARSE_DEBUGGING)
  list(APPEND ROCSPARSE_TEST_SOURCES
    test_hip_debug.cpp
    )
endif()

list(APPEND ROCSPARSE_TEST_SOURCES
  test_spsv_ell.cpp
  test_sptrsv_ell.cpp)

if(BUILD_WITH_TRSM_REFACTORING)
  list(APPEND ROCSPARSE_TEST_SOURCES test_dnmat_copy_data.cpp)
  list(APPEND ROCSPARSE_TEST_SOURCES test_dnmat_transpose.cpp)
  list(APPEND ROCSPARSE_TEST_SOURCES test_sptrsm.cpp)
endif()

list(APPEND ROCSPARSE_TEST_SOURCES test_spmat_scale.cpp)

if(BUILD_WITH_SPSORT)
  list(APPEND ROCSPARSE_TEST_SOURCES
    test_spsort_coo.cpp
    test_spsort_csr.cpp
    test_spsort_csc.cpp)
endif()

list(APPEND ROCSPARSE_TEST_SOURCES
  test_sddmm_batched_ell.cpp
  test_sddmm_batched_coo.cpp
  test_sddmm_batched_coo_aos.cpp
  test_sddmm_batched_csr.cpp
  test_sddmm_batched_csc.cpp)

set(ROCSPARSE_CLIENTS_TESTINGS
../testings/testing_axpby.cpp
../testings/testing_axpyi.cpp
../testings/testing_doti.cpp
../testings/testing_dotci.cpp
../testings/testing_gather.cpp
../testings/testing_scatter.cpp
../testings/testing_gthr.cpp
../testings/testing_gthrz.cpp
../testings/testing_rot.cpp
../testings/testing_roti.cpp
../testings/testing_sctr.cpp
../testings/testing_bsrmv.cpp
../testings/testing_bsrxmv.cpp
../testings/testing_bsrsv.cpp
../testings/testing_coomv.cpp
../testings/testing_csrmv.cpp
../testings/testing_csrmv_managed.cpp
../testings/testing_csrsv.cpp
../testings/testing_csritsv.cpp
../testings/testing_ellmv.cpp
../testings/testing_hybmv.cpp
../testings/testing_gebsrmv.cpp
../testings/testing_bsrmm.cpp
../testings/testing_gebsrmm.cpp
../testings/testing_csrmm.cpp
../testings/testing_csrsm.cpp
../testings/testing_bsrsm.cpp
../testings/testing_gemmi.cpp
../testings/testing_bsrgeam.cpp
../testings/testing_bsrgemm.cpp
../testings/testing_csrgeam.cpp
../testings/testing_csrgemm.cpp
../testings/testing_csrgemm_reuse.cpp
../testings/testing_bsric0.cpp
../testings/testing_bsrilu0.cpp
../testings/testing_csric0.cpp
../testings/testing_spic0.cpp
../testings/testing_spilu0.cpp
../testings/testing_sptrsv.cpp
../testings/testing_csrilu0.cpp
../testings/testing_csritilu0.cpp
../testings/testing_csritilu0_ex.cpp
../testings/testing_gtsv_no_pivot.cpp
../testings/testing_gtsv_no_pivot_strided_batch.cpp
../testings/testing_gtsv_interleaved_batch.cpp
../testings/testing_gpsv_interleaved_batch.cpp
../testings/testing_csr2coo.cpp
../testings/testing_csr2csc.cpp
../testings/testing_gebsr2gebsc.cpp
../testings/testing_gebsr2gebsr.cpp
../testings/testing_csr2ell.cpp
../testings/testing_csr2hyb.cpp
../testings/testing_csr2bsr.cpp
../testings/testing_csr2gebsr.cpp
../testings/testing_coo2csr.cpp
../testings/testing_ell2csr.cpp
../testings/testing_hyb2csr.cpp
../testings/testing_bsr2csr.cpp
../testings/testing_gebsr2csr.cpp
../testings/testing_csr2csr_compress.cpp
../testings/testing_prune_csr2csr.cpp
../testings/testing_prune_csr2csr_by_percentage.cpp
../testings/testing_identity.cpp
../testings/testing_inverse_permutation.cpp
../testings/testing_csrsort.cpp
../testings/testing_cscsort.cpp
../testings/testing_coosort.cpp
../testings/testing_csricsv.cpp
../testings/testing_csrilusv.cpp
../testings/testing_nnz.cpp
../testings/testing_dense2csr.cpp
../testings/testing_dense2coo.cpp
../testings/testing_prune_dense2csr.cpp
../testings/testing_prune_dense2csr_by_percentage.cpp
../testings/testing_dense2csc.cpp
../testings/testing_csr2dense.cpp
../testings/testing_csc2dense.cpp
../testings/testing_coo2dense.cpp
../testings/testing_const_spvec_descr.cpp
../testings/testing_const_spmat_descr.cpp
../testings/testing_const_dnvec_descr.cpp
../testings/testing_const_dnmat_descr.cpp
../testings/testing_spmv_coo.cpp
../testings/testing_spmv_coo_aos.cpp
../testings/testing_spmv_bsr.cpp
../testings/testing_spmv_csr.cpp
../testings/testing_spmv_csc.cpp
../testings/testing_spmv_ell.cpp
../testings/testing_v2_spmv_coo.cpp
../testings/testing_v2_spmv_coo_aos.cpp
../testings/testing_v2_spmv_csr.cpp
../testings/testing_v2_spmv_bsr.cpp
../testings/testing_v2_spmv_csc.cpp
../testings/testing_v2_spmv_ell.cpp
../testings/testing_v2_spmv_sell.cpp
../testings/testing_sptrsv_csr.cpp
../testings/testing_sptrsv_csc.cpp
../testings/testing_spitsv_csr.cpp
../testings/testing_spsv_csr.cpp
../testings/testing_spsv_csc.cpp
../testings/testing_spsv_coo.cpp
../testings/testing_sptrsv_coo.cpp
../testings/testing_spsm_csr.cpp
../testings/testing_spsm_csc.cpp
../testings/testing_spsm_coo.cpp
../testings/testing_sptrsm_csr.cpp
../testings/testing_sptrsm_csc.cpp
../testings/testing_sptrsm_coo.cpp
../testings/testing_spmm_bsr.cpp
../testings/testing_spmm_csr.cpp
../testings/testing_spmm_csc.cpp
../testings/testing_spmm_coo.cpp
../testings/testing_spmm_bell.cpp
../testings/testing_spmm_batched_csr.cpp
../testings/testing_spmm_batched_csc.cpp
../testings/testing_spmm_batched_coo.cpp
../testings/testing_spmm_batched_bell.cpp
../testings/testing_spvv.cpp
../testings/testing_sparse_to_dense_coo.cpp
../testings/testing_sparse_to_dense_csr.cpp
../testings/testing_sparse_to_dense_csc.cpp
../testings/testing_dense_to_sparse_bell.cpp
../testings/testing_dense_to_sparse_coo.cpp
../testings/testing_dense_to_sparse_csr.cpp
../testings/testing_dense_to_sparse_csc.cpp
../testings/testing_sparse_to_sparse.cpp
../testings/testing_extract.cpp
../testings/testing_spgemm_bsr.cpp
../testings/testing_spgemm_csr.cpp
../testings/testing_spgemm_reuse_csr.cpp
../testings/testing_spgeam_csr.cpp
../testings/testing_spgeam_reuse_csr.cpp
../testings/testing_spgeam_csr_2.cpp
../testings/testing_spgeam_reuse_csr_2.cpp
../testings/testing_gtsv.cpp
../testings/testing_gemvi.cpp
../testings/testing_sddmm.cpp
../testings/testing_csrcolor.cpp
../testings/testing_copy_info.cpp
../testings/testing_check_matrix_csr.cpp
../testings/testing_check_matrix_coo.cpp
../testings/testing_check_matrix_gebsr.cpp
../testings/testing_check_matrix_gebsc.cpp
../testings/testing_check_matrix_csc.cpp
../testings/testing_check_matrix_ell.cpp
../testings/testing_check_matrix_hyb.cpp
../testings/testing_check_spmat.cpp
../testings/testing_bsrpad_value.cpp
../testings/testing_spildlt0.cpp
rocsparse_test_listeners.cpp
  )

if(BUILD_WITH_TRSM_REFACTORING)
  list(APPEND ROCSPARSE_CLIENTS_TESTINGS ../testings/testing_dnmat_copy_data.cpp)
  list(APPEND ROCSPARSE_CLIENTS_TESTINGS ../testings/testing_dnmat_transpose.cpp)
  list(APPEND ROCSPARSE_CLIENTS_TESTINGS ../testings/testing_sptrsm.cpp)
endif()

list(APPEND ROCSPARSE_CLIENTS_TESTINGS
  ../testings/testing_spsv_ell.cpp
  ../testings/testing_sptrsv_ell.cpp)

list(APPEND ROCSPARSE_CLIENTS_TESTINGS ../testings/testing_spmat_scale.cpp)

if(BUILD_WITH_SPSORT)
  list(APPEND ROCSPARSE_CLIENTS_TESTINGS
    ../testings/testing_spsort_coo.cpp
    ../testings/testing_spsort_csr.cpp
    ../testings/testing_spsort_csc.cpp)
endif()

list(APPEND ROCSPARSE_CLIENTS_TESTINGS
  ../testings/testing_sddmm_batched_ell.cpp
  ../testings/testing_sddmm_batched_coo.cpp
  ../testings/testing_sddmm_batched_coo_aos.cpp
  ../testings/testing_sddmm_batched_csr.cpp
  ../testings/testing_sddmm_batched_csc.cpp)



if(BUILD_ROCSPARSE_DEBUGGING)
  list(APPEND ROCSPARSE_CLIENTS_TESTINGS
../testings/testing_hip_debug.cpp
    )
endif()



set(ROCSPARSE_CLIENTS_COMMON
  ../common/utility.cpp
  ../common/rocsparse_random.cpp
  ../common/rocsparse_reproducibility.cpp
  ../common/rocsparse_reproducibility_test.cpp
  ../common/rocsparse_reproducibility_test_data.cpp
  ../common/rocsparse_reproducibility_results.cpp
  ../common/rocsparse_check.cpp
  ../common/rocsparse_parse_data.cpp
  ../common/rocsparse_enum.cpp
  ../common/rocsparse_enum_name.cpp
  ../common/rocsparse_enum_from_name.cpp
  ../common/rocsparse_init.cpp
  ../common/rocsparse_host.cpp
  ../common/rocsparse_vector_utils.cpp
  ../common/rocsparse_matrix_factory.cpp
  ../common/rocsparse_matrix_factory_laplace2d.cpp
  ../common/rocsparse_matrix_factory_laplace3d.cpp
  ../common/rocsparse_matrix_factory_zero.cpp
  ../common/rocsparse_matrix_factory_random.cpp
  ../common/rocsparse_matrix_factory_tridiagonal.cpp
  ../common/rocsparse_matrix_factory_pentadiagonal.cpp
  ../common/rocsparse_matrix_factory_file.cpp
  ../common/rocsparse_exporter_rocsparseio.cpp
  ../common/rocsparse_exporter_rocalution.cpp
  ../common/rocsparse_exporter_matrixmarket.cpp
  ../common/rocsparse_exporter_ascii.cpp
  ../common/rocsparse_exporter_format_t.cpp
  ../common/rocsparse_type_conversion.cpp
  ../common/rocsparse_importer_rocalution.cpp
  ../common/rocsparse_importer_rocsparseio.cpp
  ../common/rocsparse_importer_matrixmarket.cpp
  ../common/rocsparse_importer_mlbsr.cpp
  ../common/rocsparse_importer_mlcsr.cpp
  ../common/rocsparse_importer_format_t.cpp
  ../common/rocsparse_clients_envariables.cpp
  ../common/rocsparse_clients_matrices_dir.cpp
  ../common/rocsparse_clients_spmat_descr.cpp
  ../common/rocsparse_clients_dnvec_descr.cpp
  ../common/rocsparse_clients_dnmat_descr.cpp
  ../common/rocsparseio.cpp
  )


if(BUILD_ROCSPARSE_DEBUGGING)
  list(APPEND ROCSPARSE_CLIENTS_COMMON
    ../common/rocsparse_clients_test_hip_debug.cpp
    ../common/rocsparse_clients_test_hip_debug_api.cpp
    )
endif()

# Plain gtest sources (not yaml-driven) that run inside rocsparse-test.
set(ROCSPARSE_TEST_GTEST_SOURCES
  ../unittests/bad_args/unit_test_device_level2_csrmv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_bsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_batched_bell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_axpby_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_axpyi_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_doti_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_dotci_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_gather_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_gthr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_gthrz_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_rot_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_roti_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_scatter_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_sctr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level1_spvv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_copy_info_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_spvec_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_spmat_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_dnvec_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_dnmat_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_const_spvec_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_const_spmat_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_const_dnvec_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_const_dnmat_descr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_dnmat_transpose_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_auxiliary_dnmat_copy_data_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_spsort_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_spsort_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_spsort_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_spgemm_reuse_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_spgemm_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_spgemm_bsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sptrsm_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_spgeam_reuse_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_spgeam_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_spilu0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_spildlt0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_spic0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_spmat_scale_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_spmat_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_extract_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_sparse_to_sparse_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_sparse_to_dense_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_sparse_to_dense_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_sparse_to_dense_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_dense_to_sparse_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_dense_to_sparse_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_dense_to_sparse_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_dense_to_sparse_bell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_csrgemm_reuse_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_csrgemm_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_bsrgemm_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_csritilu0_ex_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_csritilu0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_identity_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_dense2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_dense2csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2dense_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csc2dense_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_matrix_hyb_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_matrix_gebsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_matrix_gebsc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_matrix_ell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_matrix_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_matrix_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_util_check_matrix_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_reordering_csrcolor_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_gtsv_no_pivot_strided_batch_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_gtsv_no_pivot_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_gtsv_interleaved_batch_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_gtsv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_gpsv_interleaved_batch_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_csrilu0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_csric0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_bsrilu0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_precond_bsric0_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_csrmv_managed_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_csrgeam_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_extra_bsrgeam_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_prune_dense2csr_by_percentage_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_prune_dense2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_prune_csr2csr_by_percentage_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_prune_csr2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_nnz_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_inverse_permutation_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_hyb2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_gebsr2gebsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_gebsr2gebsc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_gebsr2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_ell2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_dense2coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csrsort_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2hyb_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2gebsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2ell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2csr_compress_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_csr2bsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_cscsort_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_coosort_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_coo2dense_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_coo2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_bsrpad_value_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_conversion_bsr2csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sptrsm_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spsm_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spsm_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spsm_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_bell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_batched_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_batched_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_spmm_batched_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_ell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_coo_aos_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_batched_ell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_batched_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_batched_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_batched_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_sddmm_batched_coo_aos_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_gemmi_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_gebsrmm_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_csrsm_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_csrmm_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_bsrsm_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level3_bsrmm_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_v2_spmv_sell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_v2_spmv_ell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_v2_spmv_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_v2_spmv_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_v2_spmv_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_v2_spmv_coo_aos_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_v2_spmv_bsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_sptrsv_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spsv_ell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spsv_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spsv_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spsv_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spmv_ell_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spmv_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spmv_csc_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spmv_coo_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spmv_coo_aos_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spmv_bsr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_spitsv_csr_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_csrsv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_csritsv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_bsrsv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_hybmv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_gemvi_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_gebsrmv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_ellmv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_coomv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_bsrxmv_bad_arg.cpp
  ../unittests/bad_args/unit_test_device_level2_bsrmv_bad_arg.cpp
)

if (BUILD_CLIENTS_ONLY)
  add_executable(rocsparse-test rocsparse_test_main.cpp ${ROCSPARSE_TEST_GTEST_SOURCES} ${ROCSPARSE_TEST_SOURCES} ${ROCSPARSE_CLIENTS_COMMON} ${ROCSPARSE_CLIENTS_TESTINGS})
else()
  add_executable(rocsparse-test rocsparse_test_main.cpp test_atomic_add.cpp test_bfloat16.cpp test_complex_types.cpp test_auxiliary.cpp ${ROCSPARSE_TEST_GTEST_SOURCES} ${ROCSPARSE_TEST_SOURCES} ${ROCSPARSE_CLIENTS_COMMON} ${ROCSPARSE_CLIENTS_TESTINGS})
endif()

# Set GOOGLE_TEST definition
target_compile_definitions(rocsparse-test PRIVATE GOOGLE_TEST)

# Target compile options
target_compile_options(rocsparse-test PRIVATE -ffp-contract=on -Wno-deprecated -Wno-unused-command-line-argument -Wall)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
  target_compile_options(rocsparse-test PRIVATE -mfma)
endif()

# Internal common header
target_include_directories(rocsparse-test PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>)
if (BUILD_CLIENTS_ONLY)
  target_include_directories(rocsparse-test PRIVATE ${rocsparse_INCLUDE_DIRS}/rocsparse)
else()
  # Library internal headers for standalone tests (e.g., atomic_add)
  target_include_directories(rocsparse-test PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/src/include>)
endif()

# Add OpenMP if available
apply_omp_settings(rocsparse-test)

# Target link libraries
target_link_libraries(rocsparse-test PRIVATE GTest::gtest roc::rocsparse hip::host hip::device ${ROCSPARSE_CLIENT_LIBS})

if (NOT WIN32)
  if (BUILD_WITH_ROCTX)
    if(ROCTRACER_INCLUDE_DIR AND ROCTX_LIBRARY)
      # Add the include directory
      target_include_directories(rocsparse-test PRIVATE ${ROCTRACER_INCLUDE_DIR})

      # Link the rocTx lib
      target_link_libraries(rocsparse-test PRIVATE ${ROCTX_LIBRARY})
      target_compile_definitions( rocsparse-test PRIVATE ROCSPARSE_CLIENTS_WITH_ROCTX )
    endif()
  endif()
endif()

# Set test output directory
set_target_properties(rocsparse-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/staging")

rocm_install(TARGETS rocsparse-test COMPONENT tests)

string(REGEX REPLACE ".cpp" ".yaml" ROCSPARSE_TEST_YAMLS "${ROCSPARSE_TEST_SOURCES}")

# Prepare testing data
set(ROCSPARSE_TEST_DATA "${PROJECT_BINARY_DIR}/staging/rocsparse_test.data")
set(ROCSPARSE_GENTEST_FLAGS "")
if(BUILD_ROCSPARSE_ILP64)
  set(ROCSPARSE_GENTEST_FLAGS "--ilp64")
endif()
add_custom_command(OUTPUT "${ROCSPARSE_TEST_DATA}"
                   COMMAND ${Python3_EXECUTABLE} ../common/rocsparse_gentest.py -m ${PROJECT_BINARY_DIR}/matrices -I ../include rocsparse_test.yaml -o "${ROCSPARSE_TEST_DATA}" ${ROCSPARSE_GENTEST_FLAGS}
                   DEPENDS ../common/rocsparse_gentest.py rocsparse_test.yaml ../include/rocsparse_common.yaml ${ROCSPARSE_TEST_YAMLS}
                   WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
add_custom_target(rocsparse-test-data
  DEPENDS "${ROCSPARSE_TEST_DATA}" )

add_dependencies(rocsparse-test  rocsparse-test-data rocsparse-common)

rocm_install(FILES ${ROCSPARSE_TEST_DATA} DESTINATION "${CMAKE_INSTALL_DATADIR}/rocsparse/test" COMPONENT tests)

# Only when both test_categories.yaml and shared/ctest exist (full rocm-libraries tree).
set(ROCSPARSE_CTEST_INSTALL_FILE "")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml")
  if(ROCSPARSE_HAS_CTEST_CATEGORIES)
    enable_testing()
    message(STATUS "rocSPARSE: YAML-based test categorization")
    file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/staging")
    # Install-time CTestTestfile for TheRock: relative paths so ctest can run from installed location
    set(ROCSPARSE_CTEST_INSTALL_FILE "${CMAKE_CURRENT_BINARY_DIR}/install_CTestTestfile.cmake")
    file(WRITE "${ROCSPARSE_CTEST_INSTALL_FILE}"
[=[
# This is a test file generated by rocSPARSE for install time.
# Tests are defined with relative paths to work in the installed location.
]=]
    )
    apply_test_category_labels(
      rocsparse-test
      "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml"
      "${PROJECT_BINARY_DIR}/staging"
      "${ROCSPARSE_CTEST_INSTALL_FILE}"
    )
  else()
    message(STATUS "rocSPARSE: shared/ctest not found (e.g. standalone checkout), skipping CTest categories")
  endif()
else()
  message(STATUS "rocSPARSE: No test_categories.yaml (CTest categories not used)")
endif()

# clients/unittests appends the unit-test binaries to this file later in configure.
# install(FILES) reads it at install time, so those entries are included.
set(ROCSPARSE_CTEST_INSTALL_FILE "${ROCSPARSE_CTEST_INSTALL_FILE}" PARENT_SCOPE)

# Install CTestTestfile.cmake to bin/rocsparse/ for TheRock (relocatable tests; run ctest from that dir)
if(ROCSPARSE_CTEST_INSTALL_FILE)
  rocm_install(
      FILES "${ROCSPARSE_CTEST_INSTALL_FILE}"
      DESTINATION "${CMAKE_INSTALL_BINDIR}/rocsparse"
      COMPONENT tests
      RENAME "CTestTestfile.cmake"
  )
endif()

if (WIN32)
  # for now adding in all .dll as dependency chain is not cmake based on win32
  file( GLOB third_party_dlls
    LIST_DIRECTORIES OFF
    CONFIGURE_DEPENDS
    $ENV{HIP_DIR}/bin/*.dll
    $ENV{HIP_DIR}/bin/hipinfo.exe
    ${CMAKE_SOURCE_DIR}/rtest.*
    $ENV{rocblas_DIR}/bin/*.dll
    C:/Windows/System32/libomp140*.dll
  )
  foreach( file_i ${third_party_dlls})
    add_custom_command( TARGET rocsparse-test POST_BUILD COMMAND ${CMAKE_COMMAND} ARGS -E copy ${file_i} ${PROJECT_BINARY_DIR}/staging/ )
  endforeach( file_i )
endif()
