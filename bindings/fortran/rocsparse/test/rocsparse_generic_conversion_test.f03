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
! rocSPARSE generic conversions: sparse_to_dense, sparse_to_sparse, extract
! (Fortran 2003)
!
! Source: the 3x3 double CSR matrix
!
!   A = [ 1 0 2 ]
!       [ 0 3 0 ]
!       [ 4 0 5 ]
!
! - rocsparse_sparse_to_dense (size query with a null buffer, then the
!   conversion) must rebuild A as a column-major dense matrix.
! - rocsparse_sparse_to_sparse to a CSC target, through a permissive
!   descriptor, buffer_size and run for the analysis and compute stages: the
!   target must hold col_ptr (0,2,3,5), row_ind (0,2,1,0,2), values 1,4,3,2,5.
! - rocsparse_extract of the lower part (non-unit diagonal) into a CSR target:
!   rocsparse_extract_nnz must give 4 after the analysis, and the target must
!   hold row_ptr (0,1,2,4), col_ind (0,1,0,2) and values 1,3,4,5.
!!!!!!!!!!!!!!

program rocsparse_generic_conversion_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int64_t), parameter :: m = 3, n = 3, nnz = 5
  integer(c_int), target :: hRow(4) = (/0, 2, 3, 5/), hCol(5) = (/0, 2, 1, 0, 2/)
  real(c_double), target :: hVal(5) = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
  real(c_double), parameter :: expDense(9) = (/1.0d0, 0.0d0, 4.0d0, 0.0d0, 3.0d0, 0.0d0, 2.0d0, 0.0d0, 5.0d0/)
  integer(c_int), parameter :: expCscPtr(4) = (/0, 2, 3, 5/), expCscInd(5) = (/0, 2, 1, 0, 2/)
  real(c_double), parameter :: expCscVal(5) = (/1.0d0, 4.0d0, 3.0d0, 2.0d0, 5.0d0/)
  integer(c_int), parameter :: expLowPtr(4) = (/0, 1, 2, 4/), expLowInd(4) = (/0, 1, 0, 2/)
  real(c_double), parameter :: expLowVal(4) = (/1.0d0, 3.0d0, 4.0d0, 5.0d0/)
  real(c_double), target :: hDense(9), hOutVal(5)
  integer(c_int), target :: hOutPtr(4), hOutInd(5)
  integer(c_int), target :: fillMode, diagType
  integer(c_int64_t), target :: nnzLow
  integer(c_size_t), target :: bufSize
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr, matB = c_null_ptr
  type(c_ptr) :: matCsc = c_null_ptr, matLow = c_null_ptr, s2s = c_null_ptr, ext = c_null_ptr
  type(c_ptr) :: dRow = c_null_ptr, dCol = c_null_ptr, dVal = c_null_ptr, dDense = c_null_ptr
  type(c_ptr) :: dCscPtr = c_null_ptr, dCscInd = c_null_ptr, dCscVal = c_null_ptr
  type(c_ptr) :: dLowPtr = c_null_ptr, dLowInd = c_null_ptr, dLowVal = c_null_ptr, dBuf = c_null_ptr
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_generic_conversion_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRow, int(4*4, c_size_t)))
  call hipCheck(hipMalloc(dCol, int(5*4, c_size_t)))
  call hipCheck(hipMalloc(dVal, int(5*8, c_size_t)))
  call hipCheck(hipMalloc(dDense, int(9*8, c_size_t)))
  call hipCheck(hipMemcpy(dRow, c_loc(hRow(1)), int(4*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dCol, c_loc(hCol(1)), int(5*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(5*8, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemset(dDense, 0, int(9*8, c_size_t)))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_csr_descr(matA, m, n, nnz, dRow, dCol, dVal, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))

  ! Sparse to dense.
  call rocsparseCheck(rocsparse_create_dnmat_descr(matB, m, n, m, dDense, rocsparse_datatype_f64_r, &
       rocsparse_order_column))
  bufSize = 0
  call rocsparseCheck(rocsparse_sparse_to_dense(handle, matA, matB, rocsparse_sparse_to_dense_alg_default, &
       c_loc(bufSize), c_null_ptr))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_sparse_to_dense(handle, matA, matB, rocsparse_sparse_to_dense_alg_default, &
       c_loc(bufSize), dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipFree(dBuf))
  call hipCheck(hipMemcpy(c_loc(hDense(1)), dDense, int(9*8, c_size_t), hipMemcpyDeviceToHost))
  do i = 1, 9
    if (abs(hDense(i) - expDense(i)) > 1.0d-12) call fail("sparse_to_dense", i)
  end do

  ! Sparse to sparse: CSR to CSC.
  call hipCheck(hipMalloc(dCscPtr, int(4*4, c_size_t)))
  call hipCheck(hipMalloc(dCscInd, int(5*4, c_size_t)))
  call hipCheck(hipMalloc(dCscVal, int(5*8, c_size_t)))
  call rocsparseCheck(rocsparse_create_csc_descr(matCsc, m, n, nnz, dCscPtr, dCscInd, dCscVal, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_sparse_to_sparse_descr(s2s, matA, matCsc, rocsparse_sparse_to_sparse_alg_default))
  call rocsparseCheck(rocsparse_sparse_to_sparse_permissive(s2s))
  bufSize = 0
  call rocsparseCheck(rocsparse_sparse_to_sparse_buffer_size(handle, s2s, matA, matCsc, &
       rocsparse_sparse_to_sparse_stage_analysis, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_sparse_to_sparse(handle, s2s, matA, matCsc, rocsparse_sparse_to_sparse_stage_analysis, &
       bufSize, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipFree(dBuf))
  bufSize = 0
  call rocsparseCheck(rocsparse_sparse_to_sparse_buffer_size(handle, s2s, matA, matCsc, &
       rocsparse_sparse_to_sparse_stage_compute, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_sparse_to_sparse(handle, s2s, matA, matCsc, rocsparse_sparse_to_sparse_stage_compute, &
       bufSize, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipFree(dBuf))
  call hipCheck(hipMemcpy(c_loc(hOutPtr(1)), dCscPtr, int(4*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hOutInd(1)), dCscInd, int(5*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hOutVal(1)), dCscVal, int(5*8, c_size_t), hipMemcpyDeviceToHost))
  do i = 1, 4
    if (hOutPtr(i) /= expCscPtr(i)) call fail("sparse_to_sparse col_ptr", i)
  end do
  do i = 1, 5
    if (hOutInd(i) /= expCscInd(i)) call fail("sparse_to_sparse row_ind", i)
    if (abs(hOutVal(i) - expCscVal(i)) > 1.0d-12) call fail("sparse_to_sparse values", i)
  end do

  ! Extract the lower part into a CSR target whose arrays are set after the analysis.
  call hipCheck(hipMalloc(dLowPtr, int(4*4, c_size_t)))
  call rocsparseCheck(rocsparse_create_csr_descr(matLow, m, n, 0_c_int64_t, dLowPtr, c_null_ptr, c_null_ptr, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  fillMode = rocsparse_fill_mode_lower
  diagType = rocsparse_diag_type_non_unit
  call rocsparseCheck(rocsparse_spmat_set_attribute(matLow, rocsparse_spmat_fill_mode, c_loc(fillMode), 4_c_size_t))
  call rocsparseCheck(rocsparse_spmat_set_attribute(matLow, rocsparse_spmat_diag_type, c_loc(diagType), 4_c_size_t))
  call rocsparseCheck(rocsparse_create_extract_descr(ext, matA, matLow, rocsparse_extract_alg_default))
  bufSize = 0
  call rocsparseCheck(rocsparse_extract_buffer_size(handle, ext, matA, matLow, rocsparse_extract_stage_analysis, &
       c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_extract(handle, ext, matA, matLow, rocsparse_extract_stage_analysis, bufSize, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipFree(dBuf))
  nnzLow = -1
  call rocsparseCheck(rocsparse_extract_nnz(handle, ext, c_loc(nnzLow)))
  call hipCheck(hipDeviceSynchronize())
  if (nnzLow /= 4) then
    write(*,*) "FAILED! extract_nnz = ", nnzLow, " expected 4"
    call exit(1)
  end if
  call hipCheck(hipMalloc(dLowInd, int(4*4, c_size_t)))
  call hipCheck(hipMalloc(dLowVal, int(4*8, c_size_t)))
  call rocsparseCheck(rocsparse_csr_set_pointers(matLow, dLowPtr, dLowInd, dLowVal))
  bufSize = 0
  call rocsparseCheck(rocsparse_extract_buffer_size(handle, ext, matA, matLow, rocsparse_extract_stage_compute, &
       c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_extract(handle, ext, matA, matLow, rocsparse_extract_stage_compute, bufSize, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipFree(dBuf))
  call hipCheck(hipMemcpy(c_loc(hOutPtr(1)), dLowPtr, int(4*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hOutInd(1)), dLowInd, int(4*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hOutVal(1)), dLowVal, int(4*8, c_size_t), hipMemcpyDeviceToHost))
  do i = 1, 4
    if (hOutPtr(i) /= expLowPtr(i)) call fail("extract row_ptr", i)
    if (hOutInd(i) /= expLowInd(i)) call fail("extract col_ind", i)
    if (abs(hOutVal(i) - expLowVal(i)) > 1.0d-12) call fail("extract values", i)
  end do

  call rocsparseCheck(rocsparse_destroy_extract_descr(ext))
  call rocsparseCheck(rocsparse_destroy_sparse_to_sparse_descr(s2s))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matLow))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matCsc))
  call rocsparseCheck(rocsparse_destroy_dnmat_descr(matB))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dLowVal))
  call hipCheck(hipFree(dLowInd))
  call hipCheck(hipFree(dLowPtr))
  call hipCheck(hipFree(dCscVal))
  call hipCheck(hipFree(dCscInd))
  call hipCheck(hipFree(dCscPtr))
  call hipCheck(hipFree(dDense))
  call hipCheck(hipFree(dVal))
  call hipCheck(hipFree(dCol))
  call hipCheck(hipFree(dRow))

  write(*,*) "PASSED!"

contains

  subroutine fail(what, i)
    character(*), intent(in) :: what
    integer, intent(in) :: i

    write(*,*) "FAILED! ", what, " wrong at ", i
    call exit(1)
  end subroutine fail

end program rocsparse_generic_conversion_test
