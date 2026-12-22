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
! rocSPARSE staged triangular solves SpTRSV and SpTRSM (Fortran 2003)
!
! Configures a SpTRSV and a SpTRSM descriptor with *_set_input (algorithm,
! operations, data types, analysis policy, then alpha), runs the analysis and
! compute stages, each with the workspace size given by *_buffer_size, and reads
! the zero pivot position back with *_get_output (-1 means no zero pivot).
!
!       [ 1 0 0 0 ]
!   A = [ 4 2 0 0 ]   (lower triangular, double)
!       [ 0 3 7 0 ]
!       [ 0 0 0 1 ]
!
! With alpha = 1 and x = A * (1,1,1,1) = (1,6,10,1), SpTRSV must return
! y = (1,1,1,1). SpTRSM solves A * C = B for the 4x2 column-major B whose
! column j is j * x, so column j of C must be all j.
!!!!!!!!!!!!!!

program rocsparse_sptrsv_sptrsm_stage_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 4, nnz = 6, nrhs = 2
  integer(c_int), target :: h_row_ptr(5) = (/0, 1, 3, 5, 6/)
  integer(c_int), target :: h_col_ind(6) = (/0, 0, 1, 1, 2, 3/)
  real(c_double), target :: h_val(6) = (/1.0d0, 4.0d0, 2.0d0, 3.0d0, 7.0d0, 1.0d0/)
  real(c_double), target :: h_x(4) = (/1.0d0, 6.0d0, 10.0d0, 1.0d0/)
  real(c_double), target :: h_y(4)
  real(c_double), target :: h_b(8), h_c(8)
  real(c_double), target :: alpha = 1.0d0

  type(c_ptr) :: d_row_ptr = c_null_ptr, d_col_ind = c_null_ptr, d_val = c_null_ptr
  type(c_ptr) :: d_x = c_null_ptr, d_y = c_null_ptr, d_b = c_null_ptr, d_c = c_null_ptr
  type(c_ptr) :: d_buf = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr
  type(c_ptr) :: vecX = c_null_ptr, vecY = c_null_ptr, matB = c_null_ptr, matC = c_null_ptr
  type(c_ptr) :: trsv = c_null_ptr, trsm = c_null_ptr

  integer(kind(rocsparse_sptrsv_alg_default)), target :: trsv_alg = rocsparse_sptrsv_alg_default
  integer(kind(rocsparse_sptrsm_alg_default)), target :: trsm_alg = rocsparse_sptrsm_alg_default
  integer(kind(rocsparse_operation_none)), target :: op = rocsparse_operation_none
  integer(kind(rocsparse_datatype_f64_r)), target :: dt = rocsparse_datatype_f64_r
  integer(kind(rocsparse_analysis_policy_reuse)), target :: apol = rocsparse_analysis_policy_reuse
  integer(kind(rocsparse_analysis_policy_force)), target :: apol_force = rocsparse_analysis_policy_force
  integer(c_int64_t), target :: pivot
  integer(c_size_t) :: buf_size
  integer :: i, j

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_sptrsv_sptrsm_stage_test' (Fortran 2003 interfaces) - "

  do j = 1, nrhs
    do i = 1, m
      h_b((j-1)*m + i) = dble(j) * h_x(i)
    end do
  end do
  h_y = 0.0d0
  h_c = 0.0d0

  call hipCheck(hipMalloc(d_row_ptr, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_ind, int(nnz, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val, int(nnz, c_size_t) * 8))
  call hipCheck(hipMalloc(d_x, int(m, c_size_t) * 8))
  call hipCheck(hipMalloc(d_y, int(m, c_size_t) * 8))
  call hipCheck(hipMalloc(d_b, int(m*nrhs, c_size_t) * 8))
  call hipCheck(hipMalloc(d_c, int(m*nrhs, c_size_t) * 8))
  call hipCheck(hipMemcpy(d_row_ptr, c_loc(h_row_ptr(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_ind, c_loc(h_col_ind(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), int(nnz, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_x, c_loc(h_x(1)), int(m, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_y, c_loc(h_y(1)), int(m, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_b, c_loc(h_b(1)), int(m*nrhs, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_c, c_loc(h_c(1)), int(m*nrhs, c_size_t) * 8, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_csr_descr(matA, int(m, c_int64_t), int(m, c_int64_t), int(nnz, c_int64_t), &
       d_row_ptr, d_col_ind, d_val, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecX, int(m, c_int64_t), d_x, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(vecY, int(m, c_int64_t), d_y, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnmat_descr(matB, int(m, c_int64_t), int(nrhs, c_int64_t), int(m, c_int64_t), &
       d_b, rocsparse_datatype_f64_r, rocsparse_order_column))
  call rocsparseCheck(rocsparse_create_dnmat_descr(matC, int(m, c_int64_t), int(nrhs, c_int64_t), int(m, c_int64_t), &
       d_c, rocsparse_datatype_f64_r, rocsparse_order_column))

  ! SpTRSV: op(A) * y = alpha * x
  call rocsparseCheck(rocsparse_create_sptrsv_descr(trsv))
  call rocsparseCheck(rocsparse_sptrsv_set_input(handle, trsv, rocsparse_sptrsv_input_alg, &
       c_loc(trsv_alg), int(c_sizeof(trsv_alg), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsv_set_input(handle, trsv, rocsparse_sptrsv_input_operation, &
       c_loc(op), int(c_sizeof(op), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsv_set_input(handle, trsv, rocsparse_sptrsv_input_scalar_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsv_set_input(handle, trsv, rocsparse_sptrsv_input_compute_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsv_set_input(handle, trsv, rocsparse_sptrsv_input_analysis_policy, &
       c_loc(apol), int(c_sizeof(apol), c_size_t)))

  call rocsparseCheck(rocsparse_sptrsv_buffer_size(handle, trsv, matA, vecX, vecY, &
       rocsparse_sptrsv_stage_analysis, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_sptrsv(handle, trsv, matA, vecX, vecY, rocsparse_sptrsv_stage_analysis, &
       buf_size, d_buf))
  call free_buf()
  pivot = -2
  call rocsparseCheck(rocsparse_sptrsv_get_output(handle, trsv, rocsparse_sptrsv_output_zero_pivot_position, &
       c_loc(pivot), int(c_sizeof(pivot), c_size_t)))
  if (pivot /= -1) then
    write(*,*) "FAILED! rocsparse_sptrsv_get_output zero pivot after analysis = ", pivot
    call exit(1)
  end if

  ! The descriptor stores the pointer to alpha, hence the pointer size.
  call rocsparseCheck(rocsparse_sptrsv_set_input(handle, trsv, rocsparse_sptrsv_input_scalar_alpha, &
       c_loc(alpha), int(c_sizeof(c_null_ptr), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsv_buffer_size(handle, trsv, matA, vecX, vecY, &
       rocsparse_sptrsv_stage_compute, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_sptrsv(handle, trsv, matA, vecX, vecY, rocsparse_sptrsv_stage_compute, &
       buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()
  pivot = -2
  call rocsparseCheck(rocsparse_sptrsv_get_output(handle, trsv, rocsparse_sptrsv_output_zero_pivot_position, &
       c_loc(pivot), int(c_sizeof(pivot), c_size_t)))
  if (pivot /= -1) then
    write(*,*) "FAILED! rocsparse_sptrsv_get_output zero pivot after compute = ", pivot
    call exit(1)
  end if
  call hipCheck(hipMemcpy(c_loc(h_y(1)), d_y, int(m, c_size_t) * 8, hipMemcpyDeviceToHost))
  do i = 1, m
    if (abs(h_y(i) - 1.0d0) > 1.0d-12) then
      write(*,*) "FAILED! rocsparse_sptrsv y(", i, ") = ", h_y(i), " expected 1"
      call exit(1)
    end if
  end do

  ! SpTRSM: op(A) * C = alpha * op(B)
  call rocsparseCheck(rocsparse_create_sptrsm_descr(trsm))
  call rocsparseCheck(rocsparse_sptrsm_set_input(handle, trsm, rocsparse_sptrsm_input_alg, &
       c_loc(trsm_alg), int(c_sizeof(trsm_alg), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsm_set_input(handle, trsm, rocsparse_sptrsm_input_operation_A, &
       c_loc(op), int(c_sizeof(op), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsm_set_input(handle, trsm, rocsparse_sptrsm_input_operation_X, &
       c_loc(op), int(c_sizeof(op), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsm_set_input(handle, trsm, rocsparse_sptrsm_input_scalar_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsm_set_input(handle, trsm, rocsparse_sptrsm_input_compute_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  ! The SpTRSM analysis must be forced: with the reuse policy, rocSPARSE finds the
  ! SpTRSV analysis of matA, links it into the SpTRSM info and returns without
  ! allocating the SpTRSM zero pivot, which the compute stage then reads through a
  ! NULL device pointer (hipErrorIllegalAddress in assign_device_kernel).
  call rocsparseCheck(rocsparse_sptrsm_set_input(handle, trsm, rocsparse_sptrsm_input_analysis_policy, &
       c_loc(apol_force), int(c_sizeof(apol_force), c_size_t)))

  call rocsparseCheck(rocsparse_sptrsm_buffer_size(handle, trsm, matA, matB, matC, &
       rocsparse_sptrsm_stage_analysis, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_sptrsm(handle, trsm, matA, matB, matC, rocsparse_sptrsm_stage_analysis, &
       buf_size, d_buf))
  call free_buf()

  call rocsparseCheck(rocsparse_sptrsm_set_input(handle, trsm, rocsparse_sptrsm_input_scalar_alpha, &
       c_loc(alpha), int(c_sizeof(c_null_ptr), c_size_t)))
  call rocsparseCheck(rocsparse_sptrsm_buffer_size(handle, trsm, matA, matB, matC, &
       rocsparse_sptrsm_stage_compute, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_sptrsm(handle, trsm, matA, matB, matC, rocsparse_sptrsm_stage_compute, &
       buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()
  pivot = -2
  call rocsparseCheck(rocsparse_sptrsm_get_output(handle, trsm, rocsparse_sptrsm_output_zero_pivot_position, &
       c_loc(pivot), int(c_sizeof(pivot), c_size_t)))
  if (pivot /= -1) then
    write(*,*) "FAILED! rocsparse_sptrsm_get_output zero pivot = ", pivot
    call exit(1)
  end if
  call hipCheck(hipMemcpy(c_loc(h_c(1)), d_c, int(m*nrhs, c_size_t) * 8, hipMemcpyDeviceToHost))
  do j = 1, nrhs
    do i = 1, m
      if (abs(h_c((j-1)*m + i) - dble(j)) > 1.0d-12) then
        write(*,*) "FAILED! rocsparse_sptrsm C(", i, ",", j, ") = ", h_c((j-1)*m + i), " expected ", j
        call exit(1)
      end if
    end do
  end do

  call rocsparseCheck(rocsparse_destroy_sptrsm_descr(trsm))
  call rocsparseCheck(rocsparse_destroy_sptrsv_descr(trsv))
  call rocsparseCheck(rocsparse_destroy_dnmat_descr(matC))
  call rocsparseCheck(rocsparse_destroy_dnmat_descr(matB))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecY))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(vecX))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(d_c))
  call hipCheck(hipFree(d_b))
  call hipCheck(hipFree(d_y))
  call hipCheck(hipFree(d_x))
  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_col_ind))
  call hipCheck(hipFree(d_row_ptr))

  write(*,*) "PASSED!"

contains

  ! The stage routines reject a non-null buffer with a zero size, so a zero
  ! size query leaves the buffer null.
  subroutine alloc_buf(nbytes)
    integer(c_size_t), intent(in) :: nbytes

    d_buf = c_null_ptr
    if (nbytes > 0) call hipCheck(hipMalloc(d_buf, nbytes))
  end subroutine alloc_buf

  subroutine free_buf()
    if (c_associated(d_buf)) call hipCheck(hipFree(d_buf))
    d_buf = c_null_ptr
  end subroutine free_buf

end program rocsparse_sptrsv_sptrsm_stage_test
