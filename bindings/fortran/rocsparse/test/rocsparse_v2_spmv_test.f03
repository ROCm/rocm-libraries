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
! rocSPARSE descriptor-based sparse matrix-vector product v2 SpMV (Fortran 2003)
!
! Configures a SpMV descriptor with rocsparse_spmv_set_input (algorithm,
! operation, scalar and compute data types), then runs the analysis and compute
! stages of rocsparse_v2_spmv with the workspace size given by
! rocsparse_v2_spmv_buffer_size.
!
!   A = [ 1 0 2 ]   x = (1,2,3), y = (1,1), alpha = 2, beta = 1
!       [ 0 3 0 ]
!
!   y = alpha * A * x + beta * y = 2 * (7,6) + (1,1) = (15,13)
!!!!!!!!!!!!!!

program rocsparse_v2_spmv_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 2, n = 3, nnz = 3
  integer(c_int), target :: h_row_ptr(3) = (/0, 2, 3/)
  integer(c_int), target :: h_col_ind(3) = (/0, 2, 1/)
  real(c_double), target :: h_val(3) = (/1.0d0, 2.0d0, 3.0d0/)
  real(c_double), target :: h_x(3) = (/1.0d0, 2.0d0, 3.0d0/)
  real(c_double), target :: h_y(2) = (/1.0d0, 1.0d0/)
  real(c_double), parameter :: h_exp(2) = (/15.0d0, 13.0d0/)
  real(c_double), target :: alpha = 2.0d0, beta = 1.0d0

  type(c_ptr) :: d_row_ptr = c_null_ptr, d_col_ind = c_null_ptr, d_val = c_null_ptr
  type(c_ptr) :: d_x = c_null_ptr, d_y = c_null_ptr, d_buf = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr, vecX = c_null_ptr, vecY = c_null_ptr
  type(c_ptr) :: descr = c_null_ptr

  integer(kind(rocsparse_spmv_alg_default)), target :: alg = rocsparse_spmv_alg_csr_adaptive
  integer(kind(rocsparse_operation_none)), target :: op = rocsparse_operation_none
  integer(kind(rocsparse_datatype_f64_r)), target :: dt = rocsparse_datatype_f64_r
  integer(c_size_t) :: buf_size
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_v2_spmv_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(d_row_ptr, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_ind, int(nnz, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val, int(nnz, c_size_t) * 8))
  call hipCheck(hipMalloc(d_x, int(n, c_size_t) * 8))
  call hipCheck(hipMalloc(d_y, int(m, c_size_t) * 8))
  call hipCheck(hipMemcpy(d_row_ptr, c_loc(h_row_ptr(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_ind, c_loc(h_col_ind(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), int(nnz, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_x, c_loc(h_x(1)), int(n, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_y, c_loc(h_y(1)), int(m, c_size_t) * 8, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_csr_descr(matA, int(m, c_int64_t), int(n, c_int64_t), int(nnz, c_int64_t), &
       d_row_ptr, d_col_ind, d_val, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecX, int(n, c_int64_t), d_x, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecY, int(m, c_int64_t), d_y, rocsparse_datatype_f64_r))

  call rocsparseCheck(rocsparse_create_spmv_descr(descr))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_alg, &
       c_loc(alg), int(c_sizeof(alg), c_size_t)))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_operation, &
       c_loc(op), int(c_sizeof(op), c_size_t)))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_scalar_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_spmv_set_input(handle, descr, rocsparse_spmv_input_compute_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))

  call rocsparseCheck(rocsparse_v2_spmv_buffer_size(handle, descr, matA, vecX, vecY, &
       rocsparse_v2_spmv_stage_analysis, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_v2_spmv(handle, descr, c_loc(alpha), matA, vecX, c_loc(beta), vecY, &
       rocsparse_v2_spmv_stage_analysis, buf_size, d_buf))
  call free_buf()
  call rocsparseCheck(rocsparse_v2_spmv_buffer_size(handle, descr, matA, vecX, vecY, &
       rocsparse_v2_spmv_stage_compute, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_v2_spmv(handle, descr, c_loc(alpha), matA, vecX, c_loc(beta), vecY, &
       rocsparse_v2_spmv_stage_compute, buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()

  call hipCheck(hipMemcpy(c_loc(h_y(1)), d_y, int(m, c_size_t) * 8, hipMemcpyDeviceToHost))
  do i = 1, m
    if (abs(h_y(i) - h_exp(i)) > 1.0d-12) then
      write(*,*) "FAILED! rocsparse_v2_spmv y(", i, ") = ", h_y(i), " expected ", h_exp(i)
      call exit(1)
    end if
  end do

  call rocsparseCheck(rocsparse_destroy_spmv_descr(descr))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecY))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecX))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(d_y))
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

end program rocsparse_v2_spmv_test
