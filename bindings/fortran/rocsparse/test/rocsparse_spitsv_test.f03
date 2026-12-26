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
! rocSPARSE iterative sparse triangular solve SpITSV (Fortran 2003)
!
! Solves A * y = alpha * x with the Jacobi iteration of rocsparse_spitsv
! through its three stages (buffer size, preprocess, compute), with a maximum
! of 50 iterations and an absolute residual tolerance of 1e-10.
!
!       [ 1 0 0 0 ]
!   A = [ 0 2 0 0 ]   (lower triangular, double), alpha = 1, x = (1,1,1,1)
!       [ 5 0 3 0 ]
!       [ 0 0 9 4 ]
!
! The exact solution is y = (1, 1/2, -4/3, 13/4). The iteration matrix of a
! triangular system is nilpotent, so it converges in a few iterations: the
! returned iteration count must be below the maximum.
!!!!!!!!!!!!!!

program rocsparse_spitsv_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 4, nnz = 6, maxiter = 50
  integer(c_int), target :: h_row_ptr(5) = (/0, 1, 2, 4, 6/)
  integer(c_int), target :: h_col_ind(6) = (/0, 1, 0, 2, 2, 3/)
  real(c_double), target :: h_val(6) = (/1.0d0, 2.0d0, 5.0d0, 3.0d0, 9.0d0, 4.0d0/)
  real(c_double), target :: h_x(4) = (/1.0d0, 1.0d0, 1.0d0, 1.0d0/)
  real(c_double), target :: h_y(4) = (/0.0d0, 0.0d0, 0.0d0, 0.0d0/)
  real(c_double) :: h_exp(4)
  real(c_double), target :: alpha = 1.0d0, tol = 1.0d-10
  real(c_double), target :: history(maxiter)
  integer(c_int), target :: nmaxiter

  type(c_ptr) :: d_row_ptr = c_null_ptr, d_col_ind = c_null_ptr, d_val = c_null_ptr
  type(c_ptr) :: d_x = c_null_ptr, d_y = c_null_ptr, d_buf = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr, vecX = c_null_ptr, vecY = c_null_ptr
  integer(c_size_t), target :: buf_size
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_spitsv_test' (Fortran 2003 interfaces) - "

  h_exp = (/1.0d0, 0.5d0, -4.0d0/3.0d0, 13.0d0/4.0d0/)

  call hipCheck(hipMalloc(d_row_ptr, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_ind, int(nnz, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val, int(nnz, c_size_t) * 8))
  call hipCheck(hipMalloc(d_x, int(m, c_size_t) * 8))
  call hipCheck(hipMalloc(d_y, int(m, c_size_t) * 8))
  call hipCheck(hipMemcpy(d_row_ptr, c_loc(h_row_ptr(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_ind, c_loc(h_col_ind(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), int(nnz, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_x, c_loc(h_x(1)), int(m, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_y, c_loc(h_y(1)), int(m, c_size_t) * 8, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_csr_descr(matA, int(m, c_int64_t), int(m, c_int64_t), int(nnz, c_int64_t), &
       d_row_ptr, d_col_ind, d_val, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecX, int(m, c_int64_t), d_x, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecY, int(m, c_int64_t), d_y, rocsparse_datatype_f64_r))

  nmaxiter = maxiter
  buf_size = 0
  call rocsparseCheck(rocsparse_spitsv(handle, c_loc(nmaxiter), c_loc(tol), c_loc(history(1)), &
       rocsparse_operation_none, c_loc(alpha), matA, vecX, vecY, rocsparse_datatype_f64_r, &
       rocsparse_spitsv_alg_default, rocsparse_spitsv_stage_buffer_size, c_loc(buf_size), c_null_ptr))
  if (buf_size > 0) call hipCheck(hipMalloc(d_buf, buf_size))
  call rocsparseCheck(rocsparse_spitsv(handle, c_loc(nmaxiter), c_loc(tol), c_loc(history(1)), &
       rocsparse_operation_none, c_loc(alpha), matA, vecX, vecY, rocsparse_datatype_f64_r, &
       rocsparse_spitsv_alg_default, rocsparse_spitsv_stage_preprocess, c_null_ptr, d_buf))
  call rocsparseCheck(rocsparse_spitsv(handle, c_loc(nmaxiter), c_loc(tol), c_loc(history(1)), &
       rocsparse_operation_none, c_loc(alpha), matA, vecX, vecY, rocsparse_datatype_f64_r, &
       rocsparse_spitsv_alg_default, rocsparse_spitsv_stage_compute, c_loc(buf_size), d_buf))
  call hipCheck(hipDeviceSynchronize())

  if (nmaxiter >= maxiter) then
    write(*,*) "FAILED! rocsparse_spitsv did not converge, iterations = ", nmaxiter
    call exit(1)
  end if
  call hipCheck(hipMemcpy(c_loc(h_y(1)), d_y, int(m, c_size_t) * 8, hipMemcpyDeviceToHost))
  do i = 1, m
    if (abs(h_y(i) - h_exp(i)) > 1.0d-8) then
      write(*,*) "FAILED! rocsparse_spitsv y(", i, ") = ", h_y(i), " expected ", h_exp(i)
      call exit(1)
    end if
  end do

  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecY))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecX))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  if (c_associated(d_buf)) call hipCheck(hipFree(d_buf))
  call hipCheck(hipFree(d_y))
  call hipCheck(hipFree(d_x))
  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_col_ind))
  call hipCheck(hipFree(d_row_ptr))

  write(*,*) "PASSED!"

end program rocsparse_spitsv_test
