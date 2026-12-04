# ########################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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

# Sources of rocsparse-unit-test-bad-args: one bad-argument test file per routine or
# sparse format, grouped by category and sorted by name within a category.
# Included from clients/unittests/CMakeLists.txt.

set(ROCSPARSE_UNIT_TEST_BAD_ARGS_SOURCES
  rocsparse_unit_test_main.cpp

  # level1
  bad_args/unit_test_device_level1_axpby_bad_arg.cpp
  bad_args/unit_test_device_level1_axpyi_bad_arg.cpp
  bad_args/unit_test_device_level1_dotci_bad_arg.cpp
  bad_args/unit_test_device_level1_doti_bad_arg.cpp
  bad_args/unit_test_device_level1_gather_bad_arg.cpp
  bad_args/unit_test_device_level1_gthr_bad_arg.cpp
  bad_args/unit_test_device_level1_gthrz_bad_arg.cpp
  bad_args/unit_test_device_level1_rot_bad_arg.cpp
  bad_args/unit_test_device_level1_roti_bad_arg.cpp
  bad_args/unit_test_device_level1_scatter_bad_arg.cpp
  bad_args/unit_test_device_level1_sctr_bad_arg.cpp
  bad_args/unit_test_device_level1_spvv_bad_arg.cpp

  # level2
  bad_args/unit_test_device_level2_bsrmv_bad_arg.cpp
  bad_args/unit_test_device_level2_bsrsv_bad_arg.cpp
  bad_args/unit_test_device_level2_bsrxmv_bad_arg.cpp
  bad_args/unit_test_device_level2_coomv_bad_arg.cpp
  bad_args/unit_test_device_level2_csritsv_bad_arg.cpp
  bad_args/unit_test_device_level2_csrmv_bad_arg.cpp
  bad_args/unit_test_device_level2_csrmv_managed_bad_arg.cpp
  bad_args/unit_test_device_level2_csrsv_bad_arg.cpp
  bad_args/unit_test_device_level2_ellmv_bad_arg.cpp
  bad_args/unit_test_device_level2_gebsrmv_bad_arg.cpp
  bad_args/unit_test_device_level2_gemvi_bad_arg.cpp
  bad_args/unit_test_device_level2_hybmv_bad_arg.cpp
  bad_args/unit_test_device_level2_spitsv_csr_bad_arg.cpp
  bad_args/unit_test_device_level2_spmv_bsr_bad_arg.cpp
  bad_args/unit_test_device_level2_spmv_coo_aos_bad_arg.cpp
  bad_args/unit_test_device_level2_spmv_coo_bad_arg.cpp
  bad_args/unit_test_device_level2_spmv_csc_bad_arg.cpp
  bad_args/unit_test_device_level2_spmv_csr_bad_arg.cpp
  bad_args/unit_test_device_level2_spmv_ell_bad_arg.cpp
  bad_args/unit_test_device_level2_spsv_coo_bad_arg.cpp
  bad_args/unit_test_device_level2_spsv_csc_bad_arg.cpp
  bad_args/unit_test_device_level2_spsv_csr_bad_arg.cpp
  bad_args/unit_test_device_level2_spsv_ell_bad_arg.cpp
  bad_args/unit_test_device_level2_sptrsv_csr_bad_arg.cpp
  bad_args/unit_test_device_level2_v2_spmv_bsr_bad_arg.cpp
  bad_args/unit_test_device_level2_v2_spmv_coo_aos_bad_arg.cpp
  bad_args/unit_test_device_level2_v2_spmv_coo_bad_arg.cpp
  bad_args/unit_test_device_level2_v2_spmv_csc_bad_arg.cpp
  bad_args/unit_test_device_level2_v2_spmv_csr_bad_arg.cpp
  bad_args/unit_test_device_level2_v2_spmv_ell_bad_arg.cpp
  bad_args/unit_test_device_level2_v2_spmv_sell_bad_arg.cpp

  # level3
  bad_args/unit_test_device_level3_bsrmm_bad_arg.cpp
  bad_args/unit_test_device_level3_bsrsm_bad_arg.cpp
  bad_args/unit_test_device_level3_csrmm_bad_arg.cpp
  bad_args/unit_test_device_level3_csrsm_bad_arg.cpp
  bad_args/unit_test_device_level3_gebsrmm_bad_arg.cpp
  bad_args/unit_test_device_level3_gemmi_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_batched_coo_aos_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_batched_coo_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_batched_csc_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_batched_csr_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_batched_ell_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_coo_aos_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_coo_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_csc_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_csr_bad_arg.cpp
  bad_args/unit_test_device_level3_sddmm_ell_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_batched_bell_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_batched_coo_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_batched_csc_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_batched_csr_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_bell_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_bsr_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_coo_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_csc_bad_arg.cpp
  bad_args/unit_test_device_level3_spmm_csr_bad_arg.cpp
  bad_args/unit_test_device_level3_spsm_coo_bad_arg.cpp
  bad_args/unit_test_device_level3_spsm_csc_bad_arg.cpp
  bad_args/unit_test_device_level3_spsm_csr_bad_arg.cpp
  bad_args/unit_test_device_level3_sptrsm_csc_bad_arg.cpp
  bad_args/unit_test_device_level3_sptrsm_csr_bad_arg.cpp

  # auxiliary
  bad_args/unit_test_device_auxiliary_const_dnmat_descr_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_const_dnvec_descr_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_const_spmat_descr_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_const_spvec_descr_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_copy_info_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_dnmat_copy_data_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_dnmat_descr_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_dnmat_transpose_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_dnvec_descr_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_spmat_descr_bad_arg.cpp
  bad_args/unit_test_device_auxiliary_spvec_descr_bad_arg.cpp

  # conversion
  bad_args/unit_test_device_conversion_bsr2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_bsrpad_value_bad_arg.cpp
  bad_args/unit_test_device_conversion_coo2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_coo2dense_bad_arg.cpp
  bad_args/unit_test_device_conversion_coosort_bad_arg.cpp
  bad_args/unit_test_device_conversion_csc2dense_bad_arg.cpp
  bad_args/unit_test_device_conversion_cscsort_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2bsr_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2coo_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2csc_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2csr_compress_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2dense_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2ell_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2gebsr_bad_arg.cpp
  bad_args/unit_test_device_conversion_csr2hyb_bad_arg.cpp
  bad_args/unit_test_device_conversion_csrsort_bad_arg.cpp
  bad_args/unit_test_device_conversion_dense2coo_bad_arg.cpp
  bad_args/unit_test_device_conversion_dense2csc_bad_arg.cpp
  bad_args/unit_test_device_conversion_dense2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_dense_to_sparse_bell_bad_arg.cpp
  bad_args/unit_test_device_conversion_dense_to_sparse_coo_bad_arg.cpp
  bad_args/unit_test_device_conversion_dense_to_sparse_csc_bad_arg.cpp
  bad_args/unit_test_device_conversion_dense_to_sparse_csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_ell2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_gebsr2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_gebsr2gebsc_bad_arg.cpp
  bad_args/unit_test_device_conversion_gebsr2gebsr_bad_arg.cpp
  bad_args/unit_test_device_conversion_hyb2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_identity_bad_arg.cpp
  bad_args/unit_test_device_conversion_inverse_permutation_bad_arg.cpp
  bad_args/unit_test_device_conversion_nnz_bad_arg.cpp
  bad_args/unit_test_device_conversion_prune_csr2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_prune_csr2csr_by_percentage_bad_arg.cpp
  bad_args/unit_test_device_conversion_prune_dense2csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_prune_dense2csr_by_percentage_bad_arg.cpp
  bad_args/unit_test_device_conversion_sparse_to_dense_coo_bad_arg.cpp
  bad_args/unit_test_device_conversion_sparse_to_dense_csc_bad_arg.cpp
  bad_args/unit_test_device_conversion_sparse_to_dense_csr_bad_arg.cpp
  bad_args/unit_test_device_conversion_sparse_to_sparse_bad_arg.cpp
  bad_args/unit_test_device_conversion_spsort_coo_bad_arg.cpp
  bad_args/unit_test_device_conversion_spsort_csc_bad_arg.cpp
  bad_args/unit_test_device_conversion_spsort_csr_bad_arg.cpp

  # extra
  bad_args/unit_test_device_extra_bsrgeam_bad_arg.cpp
  bad_args/unit_test_device_extra_bsrgemm_bad_arg.cpp
  bad_args/unit_test_device_extra_csrgeam_bad_arg.cpp
  bad_args/unit_test_device_extra_csrgemm_bad_arg.cpp
  bad_args/unit_test_device_extra_csrgemm_reuse_bad_arg.cpp
  bad_args/unit_test_device_extra_extract_bad_arg.cpp
  bad_args/unit_test_device_extra_spgeam_csr_bad_arg.cpp
  bad_args/unit_test_device_extra_spgeam_reuse_csr_bad_arg.cpp
  bad_args/unit_test_device_extra_spgemm_bsr_bad_arg.cpp
  bad_args/unit_test_device_extra_spgemm_csr_bad_arg.cpp
  bad_args/unit_test_device_extra_spgemm_reuse_csr_bad_arg.cpp
  bad_args/unit_test_device_extra_spmat_scale_bad_arg.cpp

  # precond
  bad_args/unit_test_device_precond_bsric0_bad_arg.cpp
  bad_args/unit_test_device_precond_bsrilu0_bad_arg.cpp
  bad_args/unit_test_device_precond_csric0_bad_arg.cpp
  bad_args/unit_test_device_precond_csrilu0_bad_arg.cpp
  bad_args/unit_test_device_precond_csritilu0_bad_arg.cpp
  bad_args/unit_test_device_precond_csritilu0_ex_bad_arg.cpp
  bad_args/unit_test_device_precond_gpsv_interleaved_batch_bad_arg.cpp
  bad_args/unit_test_device_precond_gtsv_bad_arg.cpp
  bad_args/unit_test_device_precond_gtsv_interleaved_batch_bad_arg.cpp
  bad_args/unit_test_device_precond_gtsv_no_pivot_bad_arg.cpp
  bad_args/unit_test_device_precond_gtsv_no_pivot_strided_batch_bad_arg.cpp
  bad_args/unit_test_device_precond_spic0_bad_arg.cpp
  bad_args/unit_test_device_precond_spildlt0_bad_arg.cpp
  bad_args/unit_test_device_precond_spilu0_bad_arg.cpp

  # reordering
  bad_args/unit_test_device_reordering_csrcolor_bad_arg.cpp

  # util
  bad_args/unit_test_device_util_check_matrix_coo_bad_arg.cpp
  bad_args/unit_test_device_util_check_matrix_csc_bad_arg.cpp
  bad_args/unit_test_device_util_check_matrix_csr_bad_arg.cpp
  bad_args/unit_test_device_util_check_matrix_ell_bad_arg.cpp
  bad_args/unit_test_device_util_check_matrix_gebsc_bad_arg.cpp
  bad_args/unit_test_device_util_check_matrix_gebsr_bad_arg.cpp
  bad_args/unit_test_device_util_check_matrix_hyb_bad_arg.cpp
  bad_args/unit_test_device_util_check_spmat_bad_arg.cpp
)
