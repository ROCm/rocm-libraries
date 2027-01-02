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
! rocSPARSE staged sparse matrix addition SpGEAM (Fortran 2003)
!
! Computes C = alpha * A + beta * B for two 2x3 CSR matrices with the
! descriptor-based API: rocsparse_spgeam_set_input (algorithm, operations,
! data types, then alpha and beta), the analysis stage (C not yet created),
! rocsparse_spgeam_get_output for the number of nonzeros of C, then the compute
! stage into the allocated C. Each stage uses the workspace size given by
! rocsparse_spgeam_buffer_size.
!
!   A = [ 1 0 2 ]   B = [ 0 1 1 ]   alpha = 2, beta = 1
!       [ 0 3 0 ]       [ 4 0 0 ]
!
!   C = [ 2 1 5 ]   with 5 nonzeros, checked entry by entry once expanded
!       [ 4 6 0 ]   to a dense matrix on the host.
!!!!!!!!!!!!!!

program rocsparse_spgeam_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 2, n = 3, nnz_a = 3, nnz_b = 3
  integer(c_int), target :: h_row_a(3) = (/0, 2, 3/)
  integer(c_int), target :: h_col_a(3) = (/0, 2, 1/)
  real(c_double), target :: h_val_a(3) = (/1.0d0, 2.0d0, 3.0d0/)
  integer(c_int), target :: h_row_b(3) = (/0, 2, 3/)
  integer(c_int), target :: h_col_b(3) = (/1, 2, 0/)
  real(c_double), target :: h_val_b(3) = (/1.0d0, 1.0d0, 4.0d0/)
  real(c_double), parameter :: exp_c(2,3) = reshape((/2.0d0, 4.0d0, 1.0d0, 6.0d0, 5.0d0, 0.0d0/), (/2, 3/))
  real(c_double), target :: alpha = 2.0d0, beta = 1.0d0
  integer(c_int), target :: h_row_c(3)
  integer(c_int), allocatable, target :: h_col_c(:)
  real(c_double), allocatable, target :: h_val_c(:)
  real(c_double) :: dense(2,3)

  type(c_ptr) :: d_row_a = c_null_ptr, d_col_a = c_null_ptr, d_val_a = c_null_ptr
  type(c_ptr) :: d_row_b = c_null_ptr, d_col_b = c_null_ptr, d_val_b = c_null_ptr
  type(c_ptr) :: d_row_c = c_null_ptr, d_col_c = c_null_ptr, d_val_c = c_null_ptr
  type(c_ptr) :: d_buf = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr, matB = c_null_ptr, matC = c_null_ptr
  type(c_ptr) :: descr = c_null_ptr

  integer(kind(rocsparse_spgeam_alg_default)), target :: alg = rocsparse_spgeam_alg_default
  integer(kind(rocsparse_operation_none)), target :: op = rocsparse_operation_none
  integer(kind(rocsparse_datatype_f64_r)), target :: dt = rocsparse_datatype_f64_r
  integer(c_int64_t), target :: nnz_c
  integer(c_size_t) :: buf_size
  integer :: i, k

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_spgeam_test' (Fortran 2003 interfaces) - "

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
  call rocsparseCheck(rocsparse_create_csr_descr(matA, int(m, c_int64_t), int(n, c_int64_t), int(nnz_a, c_int64_t), &
       d_row_a, d_col_a, d_val_a, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_csr_descr(matB, int(m, c_int64_t), int(n, c_int64_t), int(nnz_b, c_int64_t), &
       d_row_b, d_col_b, d_val_b, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))

  call rocsparseCheck(rocsparse_create_spgeam_descr(descr))
  call rocsparseCheck(rocsparse_spgeam_set_input(handle, descr, rocsparse_spgeam_input_alg, &
       c_loc(alg), int(c_sizeof(alg), c_size_t)))
  call rocsparseCheck(rocsparse_spgeam_set_input(handle, descr, rocsparse_spgeam_input_operation_A, &
       c_loc(op), int(c_sizeof(op), c_size_t)))
  call rocsparseCheck(rocsparse_spgeam_set_input(handle, descr, rocsparse_spgeam_input_operation_B, &
       c_loc(op), int(c_sizeof(op), c_size_t)))
  call rocsparseCheck(rocsparse_spgeam_set_input(handle, descr, rocsparse_spgeam_input_scalar_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_spgeam_set_input(handle, descr, rocsparse_spgeam_input_compute_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))

  ! Analysis: C does not exist yet, it is passed as a null descriptor.
  call rocsparseCheck(rocsparse_spgeam_buffer_size(handle, descr, matA, matB, c_null_ptr, &
       rocsparse_spgeam_stage_analysis, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_spgeam(handle, descr, matA, matB, c_null_ptr, rocsparse_spgeam_stage_analysis, &
       buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()

  nnz_c = -1
  call rocsparseCheck(rocsparse_spgeam_get_output(handle, descr, rocsparse_spgeam_output_nnz, &
       c_loc(nnz_c), int(c_sizeof(nnz_c), c_size_t)))
  if (nnz_c /= 5) then
    write(*,*) "FAILED! rocsparse_spgeam_get_output nnz = ", nnz_c, " expected 5"
    call exit(1)
  end if

  call hipCheck(hipMalloc(d_col_c, int(nnz_c, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val_c, int(nnz_c, c_size_t) * 8))
  call rocsparseCheck(rocsparse_create_csr_descr(matC, int(m, c_int64_t), int(n, c_int64_t), nnz_c, &
       d_row_c, d_col_c, d_val_c, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))

  ! Compute: the descriptor stores the pointers to alpha and beta.
  call rocsparseCheck(rocsparse_spgeam_buffer_size(handle, descr, matA, matB, matC, &
       rocsparse_spgeam_stage_compute, buf_size))
  call rocsparseCheck(rocsparse_spgeam_set_input(handle, descr, rocsparse_spgeam_input_scalar_alpha, &
       c_loc(alpha), int(c_sizeof(c_null_ptr), c_size_t)))
  call rocsparseCheck(rocsparse_spgeam_set_input(handle, descr, rocsparse_spgeam_input_scalar_beta, &
       c_loc(beta), int(c_sizeof(c_null_ptr), c_size_t)))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_spgeam(handle, descr, matA, matB, matC, rocsparse_spgeam_stage_compute, &
       buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()

  allocate(h_col_c(nnz_c), h_val_c(nnz_c))
  call hipCheck(hipMemcpy(c_loc(h_row_c(1)), d_row_c, int(m+1, c_size_t) * 4, hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(h_col_c(1)), d_col_c, int(nnz_c, c_size_t) * 4, hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(h_val_c(1)), d_val_c, int(nnz_c, c_size_t) * 8, hipMemcpyDeviceToHost))
  if (h_row_c(1) /= 0 .or. h_row_c(2) /= 3 .or. h_row_c(3) /= 5) then
    write(*,*) "FAILED! rocsparse_spgeam row pointer of C = ", h_row_c
    call exit(1)
  end if
  dense = 0.0d0
  do i = 1, m
    do k = h_row_c(i) + 1, h_row_c(i+1)
      dense(i, h_col_c(k) + 1) = dense(i, h_col_c(k) + 1) + h_val_c(k)
    end do
  end do
  do k = 1, n
    do i = 1, m
      if (abs(dense(i,k) - exp_c(i,k)) > 1.0d-12) then
        write(*,*) "FAILED! rocsparse_spgeam C(", i, ",", k, ") = ", dense(i,k), " expected ", exp_c(i,k)
        call exit(1)
      end if
    end do
  end do
  deallocate(h_col_c, h_val_c)

  call rocsparseCheck(rocsparse_destroy_spgeam_descr(descr))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matC))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matB))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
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

end program rocsparse_spgeam_test
