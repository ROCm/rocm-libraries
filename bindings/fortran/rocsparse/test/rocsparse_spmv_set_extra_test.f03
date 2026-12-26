!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
!
! SPDX-License-Identifier: MIT
!
! Permission is hereby granted, free of charge, to any person obtaining a copy
! of this software and associated documentation files (the "Software"), to deal
! in the Software without restriction, including without limitation the rights
! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
! copies of the Software, and to permit persons to whom the Software is
! furnished to do so, subject to the following conditions:
!
! The above copyright notice and this permission notice shall be included in
! all copies or substantial portions of the Software.
!
! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
! THE SOFTWARE.
!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!!!!!!!!!!!!!!
! rocSPARSE SpMV extra terms: rocsparse_spmv_set_extra / clear_extra (Fortran 2003)
!
! Computes the residual r = b - A * x in one rocsparse_v2_spmv call: the SpMV
! descriptor gets one extra term gamma * z with rocsparse_spmv_set_extra
! (gamma = 1 in a size-one dense vector, z = b), and alpha = -1, beta = 0, so
! r = alpha * A * x + beta * r + gamma * b. The extra term is removed with
! rocsparse_spmv_clear_extra before the descriptor is destroyed.
!
!   A = [ 1 0 2 ]   x = (1,2,3), A * x = (7,6), b = (8,10)
!       [ 0 3 0 ]
!
!   r = (8,10) - (7,6) = (1,4)
!!!!!!!!!!!!!!

program rocsparse_spmv_set_extra_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 2, n = 3, nnz = 3
  integer(c_int), target :: h_row_ptr(3) = (/0, 2, 3/)
  integer(c_int), target :: h_col_ind(3) = (/0, 2, 1/)
  real(c_double), target :: h_val(3) = (/1.0d0, 2.0d0, 3.0d0/)
  real(c_double), target :: h_x(3) = (/1.0d0, 2.0d0, 3.0d0/)
  real(c_double), target :: h_b(2) = (/8.0d0, 10.0d0/)
  real(c_double), target :: h_r(2) = (/0.0d0, 0.0d0/)
  real(c_double), parameter :: h_exp(2) = (/1.0d0, 4.0d0/)
  real(c_double), target :: alpha = -1.0d0, beta = 0.0d0, gamma = 1.0d0

  type(c_ptr) :: d_row_ptr = c_null_ptr, d_col_ind = c_null_ptr, d_val = c_null_ptr
  type(c_ptr) :: d_x = c_null_ptr, d_b = c_null_ptr, d_r = c_null_ptr, d_buf = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr
  type(c_ptr) :: vecX = c_null_ptr, vecB = c_null_ptr, vecR = c_null_ptr, gamma_vec = c_null_ptr
  type(c_ptr) :: descr = c_null_ptr

  integer(kind(rocsparse_spmv_alg_default)), target :: alg = rocsparse_spmv_alg_csr_adaptive
  integer(kind(rocsparse_operation_none)), target :: op = rocsparse_operation_none
  integer(kind(rocsparse_datatype_f64_r)), target :: dt = rocsparse_datatype_f64_r
  integer(c_size_t) :: buf_size
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_spmv_set_extra_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(d_row_ptr, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_ind, int(nnz, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val, int(nnz, c_size_t) * 8))
  call hipCheck(hipMalloc(d_x, int(n, c_size_t) * 8))
  call hipCheck(hipMalloc(d_b, int(m, c_size_t) * 8))
  call hipCheck(hipMalloc(d_r, int(m, c_size_t) * 8))
  call hipCheck(hipMemcpy(d_row_ptr, c_loc(h_row_ptr(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_ind, c_loc(h_col_ind(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), int(nnz, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_x, c_loc(h_x(1)), int(n, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_b, c_loc(h_b(1)), int(m, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_r, c_loc(h_r(1)), int(m, c_size_t) * 8, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_csr_descr(matA, int(m, c_int64_t), int(n, c_int64_t), int(nnz, c_int64_t), &
       d_row_ptr, d_col_ind, d_val, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecX, int(n, c_int64_t), d_x, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecB, int(m, c_int64_t), d_b, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecR, int(m, c_int64_t), d_r, rocsparse_datatype_f64_r))
  ! gamma lives on the host, as alpha and beta do in host pointer mode.
  call rocsparseCheck(rocsparse_create_dnvec_descr(gamma_vec, 1_c_int64_t, c_loc(gamma), rocsparse_datatype_f64_r))

  call rocsparseCheck(rocsparse_create_spmv_descr(descr))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_alg, &
       c_loc(alg), int(c_sizeof(alg), c_size_t)))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_operation, &
       c_loc(op), int(c_sizeof(op), c_size_t)))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_scalar_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_compute_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))

  ! One extra term: z_vecs is an array of one descriptor, vecB.
  call rocsparseCheck(rocsparse_spmv_set_extra(handle, descr, 1_c_int64_t, gamma_vec, vecB))

  call rocsparseCheck(rocsparse_v2_spmv_buffer_size(handle, descr, matA, vecX, vecR, &
       rocsparse_v2_spmv_stage_analysis, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_v2_spmv(handle, descr, c_loc(alpha), matA, vecX, c_loc(beta), vecR, &
       rocsparse_v2_spmv_stage_analysis, buf_size, d_buf))
  call free_buf()
  call rocsparseCheck(rocsparse_v2_spmv_buffer_size(handle, descr, matA, vecX, vecR, &
       rocsparse_v2_spmv_stage_compute, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_v2_spmv(handle, descr, c_loc(alpha), matA, vecX, c_loc(beta), vecR, &
       rocsparse_v2_spmv_stage_compute, buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()

  call hipCheck(hipMemcpy(c_loc(h_r(1)), d_r, int(m, c_size_t) * 8, hipMemcpyDeviceToHost))
  do i = 1, m
    if (abs(h_r(i) - h_exp(i)) > 1.0d-12) then
      write(*,*) "FAILED! rocsparse_spmv_set_extra r(", i, ") = ", h_r(i), " expected ", h_exp(i)
      call exit(1)
    end if
  end do

  call rocsparseCheck(rocsparse_spmv_clear_extra(handle, descr))
  call rocsparseCheck(rocsparse_destroy_spmv_descr(descr))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(gamma_vec))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecR))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecB))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecX))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(d_r))
  call hipCheck(hipFree(d_b))
  call hipCheck(hipFree(d_x))
  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_col_ind))
  call hipCheck(hipFree(d_row_ptr))

  write(*,*) "PASSED!"

contains

  ! A zero size query leaves the buffer null.
  subroutine alloc_buf(nbytes)
    integer(c_size_t), intent(in) :: nbytes

    d_buf = c_null_ptr
    if (nbytes > 0) call hipCheck(hipMalloc(d_buf, nbytes))
  end subroutine alloc_buf

  subroutine free_buf()
    if (c_associated(d_buf)) call hipCheck(hipFree(d_buf))
    d_buf = c_null_ptr
  end subroutine free_buf

end program rocsparse_spmv_set_extra_test
