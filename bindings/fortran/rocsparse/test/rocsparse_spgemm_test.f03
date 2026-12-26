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
! rocSPARSE generic sparse matrix product SpGEMM (Fortran 2003)
!
! Computes C = alpha * A * B with rocsparse_spgemm and its stages: buffer size,
! number of nonzeros of C (read back with rocsparse_spmat_get_size), then the
! compute stage once the column and value arrays of C are attached with
! rocsparse_csr_set_pointers. D is an empty 0x0 matrix and beta = 0.
!
!   A = [ 1 2 ]   B = [ 1 0 ]   alpha = 1   C = [  9 2 ]
!       [ 0 3 ]       [ 4 1 ]                   [ 12 3 ]
!
! C has 4 nonzeros, checked entry by entry once expanded to a dense matrix.
!!!!!!!!!!!!!!

program rocsparse_spgemm_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 2, nnz_a = 3, nnz_b = 3
  integer(c_int), target :: h_row_a(3) = (/0, 2, 3/)
  integer(c_int), target :: h_col_a(3) = (/0, 1, 1/)
  real(c_double), target :: h_val_a(3) = (/1.0d0, 2.0d0, 3.0d0/)
  integer(c_int), target :: h_row_b(3) = (/0, 1, 3/)
  integer(c_int), target :: h_col_b(3) = (/0, 0, 1/)
  real(c_double), target :: h_val_b(3) = (/1.0d0, 4.0d0, 1.0d0/)
  real(c_double), parameter :: exp_c(2,2) = reshape((/9.0d0, 12.0d0, 2.0d0, 3.0d0/), (/2, 2/))
  real(c_double), target :: alpha = 1.0d0, beta = 0.0d0
  integer(c_int), target :: h_row_c(3)
  integer(c_int), allocatable, target :: h_col_c(:)
  real(c_double), allocatable, target :: h_val_c(:)
  real(c_double) :: dense(2,2)

  type(c_ptr) :: d_row_a = c_null_ptr, d_col_a = c_null_ptr, d_val_a = c_null_ptr
  type(c_ptr) :: d_row_b = c_null_ptr, d_col_b = c_null_ptr, d_val_b = c_null_ptr
  type(c_ptr) :: d_row_c = c_null_ptr, d_col_c = c_null_ptr, d_val_c = c_null_ptr
  type(c_ptr) :: d_buf = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr, matB = c_null_ptr, matC = c_null_ptr, matD = c_null_ptr
  integer(c_size_t), target :: buf_size
  integer(c_int64_t), target :: rows_c, cols_c, nnz_c
  integer :: i, k

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_spgemm_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(d_row_a, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_a, int(nnz_a, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val_a, int(nnz_a, c_size_t) * 8))
  call hipCheck(hipMalloc(d_row_b, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_b, int(nnz_b, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val_b, int(nnz_b, c_size_t) * 8))
  call hipCheck(hipMalloc(d_row_c, int(m+1, c_size_t) * 4))
  call hipCheck(hipMemcpy(d_row_a, c_loc(h_row_a(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_a, c_loc(h_col_a(1)), int(nnz_a, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val_a, c_loc(h_val_a(1)), int(nnz_a, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_row_b, c_loc(h_row_b(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_b, c_loc(h_col_b(1)), int(nnz_b, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val_b, c_loc(h_val_b(1)), int(nnz_b, c_size_t) * 8, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_csr_descr(matA, int(m, c_int64_t), int(m, c_int64_t), int(nnz_a, c_int64_t), &
       d_row_a, d_col_a, d_val_a, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_csr_descr(matB, int(m, c_int64_t), int(m, c_int64_t), int(nnz_b, c_int64_t), &
       d_row_b, d_col_b, d_val_b, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  ! C starts with its row pointer only, D is an empty matrix.
  call rocsparseCheck(rocsparse_create_csr_descr(matC, int(m, c_int64_t), int(m, c_int64_t), 0_c_int64_t, &
       d_row_c, c_null_ptr, c_null_ptr, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_csr_descr(matD, 0_c_int64_t, 0_c_int64_t, 0_c_int64_t, &
       c_null_ptr, c_null_ptr, c_null_ptr, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))

  buf_size = 0
  call rocsparseCheck(rocsparse_spgemm(handle, rocsparse_operation_none, rocsparse_operation_none, c_loc(alpha), &
       matA, matB, c_loc(beta), matD, matC, rocsparse_datatype_f64_r, rocsparse_spgemm_alg_default, &
       rocsparse_spgemm_stage_buffer_size, c_loc(buf_size), c_null_ptr))
  d_buf = c_null_ptr
  if (buf_size > 0) call hipCheck(hipMalloc(d_buf, buf_size))
  call rocsparseCheck(rocsparse_spgemm(handle, rocsparse_operation_none, rocsparse_operation_none, c_loc(alpha), &
       matA, matB, c_loc(beta), matD, matC, rocsparse_datatype_f64_r, rocsparse_spgemm_alg_default, &
       rocsparse_spgemm_stage_nnz, c_loc(buf_size), d_buf))

  rows_c = -1
  cols_c = -1
  nnz_c = -1
  call rocsparseCheck(rocsparse_spmat_get_size(matC, c_loc(rows_c), c_loc(cols_c), c_loc(nnz_c)))
  if (rows_c /= m .or. cols_c /= m .or. nnz_c /= 4) then
    write(*,*) "FAILED! rocsparse_spgemm nnz stage: C is ", rows_c, "x", cols_c, " with ", nnz_c, " nonzeros"
    call exit(1)
  end if

  call hipCheck(hipMalloc(d_col_c, int(nnz_c, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val_c, int(nnz_c, c_size_t) * 8))
  call rocsparseCheck(rocsparse_csr_set_pointers(matC, d_row_c, d_col_c, d_val_c))
  call rocsparseCheck(rocsparse_spgemm(handle, rocsparse_operation_none, rocsparse_operation_none, c_loc(alpha), &
       matA, matB, c_loc(beta), matD, matC, rocsparse_datatype_f64_r, rocsparse_spgemm_alg_default, &
       rocsparse_spgemm_stage_compute, c_loc(buf_size), d_buf))
  call hipCheck(hipDeviceSynchronize())

  allocate(h_col_c(nnz_c), h_val_c(nnz_c))
  call hipCheck(hipMemcpy(c_loc(h_row_c(1)), d_row_c, int(m+1, c_size_t) * 4, hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(h_col_c(1)), d_col_c, int(nnz_c, c_size_t) * 4, hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(h_val_c(1)), d_val_c, int(nnz_c, c_size_t) * 8, hipMemcpyDeviceToHost))
  if (h_row_c(1) /= 0 .or. h_row_c(2) /= 2 .or. h_row_c(3) /= 4) then
    write(*,*) "FAILED! rocsparse_spgemm row pointer of C = ", h_row_c
    call exit(1)
  end if
  dense = 0.0d0
  do i = 1, m
    do k = h_row_c(i) + 1, h_row_c(i+1)
      dense(i, h_col_c(k) + 1) = dense(i, h_col_c(k) + 1) + h_val_c(k)
    end do
  end do
  do k = 1, m
    do i = 1, m
      if (abs(dense(i,k) - exp_c(i,k)) > 1.0d-12) then
        write(*,*) "FAILED! rocsparse_spgemm C(", i, ",", k, ") = ", dense(i,k), " expected ", exp_c(i,k)
        call exit(1)
      end if
    end do
  end do
  deallocate(h_col_c, h_val_c)

  call rocsparseCheck(rocsparse_destroy_spmat_descr(matD))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matC))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matB))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  if (c_associated(d_buf)) call hipCheck(hipFree(d_buf))
  call hipCheck(hipFree(d_val_c))
  call hipCheck(hipFree(d_col_c))
  call hipCheck(hipFree(d_row_c))
  call hipCheck(hipFree(d_val_b))
  call hipCheck(hipFree(d_col_b))
  call hipCheck(hipFree(d_row_b))
  call hipCheck(hipFree(d_val_a))
  call hipCheck(hipFree(d_col_a))
  call hipCheck(hipFree(d_row_a))

  write(*,*) "PASSED!"

end program rocsparse_spgemm_test
