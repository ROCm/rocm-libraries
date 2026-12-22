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
! hipSPARSE generic sparse matrix descriptors: create and destroy
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! A is the 4x4 diagonal matrix diag(1, 2, 3, 4). It is described in every
! format below and each descriptor is created, checked and destroyed:
!   COO (const), CSR (const), CSC and CSC (const),
!   Blocked ELL and Blocked ELL (const) with 2x2 blocks,
!   Sliced ELL and Sliced ELL (const) with slices of 2 rows,
!   BSR and BSR (const) with 2x2 blocks.
! Every create must succeed, return a non null descriptor, and
! hipsparseSpMatGetFormat must report the format it was built with.
!
! The device arrays are shared: rowptr = (0,1,2,3,4) is the CSR row pointer and
! the CSC column pointer, its first 3 entries are the BSR row pointer.
! ind = (0,1,2,3) holds the COO, CSR, CSC and Sliced ELL indices, its first 2
! entries are the Blocked ELL and BSR block column indices. The value array is
! large enough for every format.
!!!!!!!!!!!!!!
!
program hipsparse_spmat_create
  use iso_c_binding
  use hip
  use hipsparse

  implicit none

  integer(c_int64_t), parameter :: n = 4, nnz = 4, bs = 2, nb = 2
  integer(c_int), target :: h_rowptr(5) = (/0, 1, 2, 3, 4/)
  integer(c_int), target :: h_ind(4) = (/0, 1, 2, 3/)
  integer(c_int), target :: h_slice_off(3) = (/0, 2, 4/)
  ! Blocked ELL and BSR: block (k,k) holds the diagonal entries of rows 2k-1, 2k
  real(c_double), target :: h_bval(8) = (/1, 0, 0, 2, 3, 0, 0, 4/)
  real(c_double), target :: h_val(4) = (/1, 2, 3, 4/)

  type(c_ptr) :: d_rowptr = c_null_ptr, d_ind = c_null_ptr, d_slice_off = c_null_ptr
  type(c_ptr) :: d_val = c_null_ptr, d_bval = c_null_ptr
  type(c_ptr) :: A = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_spmat_create' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(d_rowptr, 5_c_size_t * 4))
  call hipCheck(hipMalloc(d_ind, 4_c_size_t * 4))
  call hipCheck(hipMalloc(d_slice_off, 3_c_size_t * 4))
  call hipCheck(hipMalloc(d_val, 4_c_size_t * 8))
  call hipCheck(hipMalloc(d_bval, 8_c_size_t * 8))
  call hipCheck(hipMemcpy(d_rowptr, c_loc(h_rowptr(1)), 5_c_size_t * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_ind, c_loc(h_ind(1)), 4_c_size_t * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_slice_off, c_loc(h_slice_off(1)), 3_c_size_t * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), 4_c_size_t * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_bval, c_loc(h_bval(1)), 8_c_size_t * 8, hipMemcpyHostToDevice))

  ! COO (const)
  call hipsparseCheck(hipsparseCreateConstCoo(A, n, n, nnz, d_ind, d_ind, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_COO, "hipsparseCreateConstCoo")

  ! CSR (const)
  call hipsparseCheck(hipsparseCreateConstCsr(A, n, n, nnz, d_rowptr, d_ind, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_CSR, "hipsparseCreateConstCsr")

  ! CSC
  call hipsparseCheck(hipsparseCreateCsc(A, n, n, nnz, d_rowptr, d_ind, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_CSC, "hipsparseCreateCsc")

  ! CSC (const)
  call hipsparseCheck(hipsparseCreateConstCsc(A, n, n, nnz, d_rowptr, d_ind, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_CSC, "hipsparseCreateConstCsc")

  ! Blocked ELL: 2x2 blocks, one block per block row, so ellCols = 2
  call hipsparseCheck(hipsparseCreateBlockedEll(A, n, n, bs, bs, d_ind, d_bval, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_BLOCKED_ELL, "hipsparseCreateBlockedEll")

  ! Blocked ELL (const)
  call hipsparseCheck(hipsparseCreateConstBlockedEll(A, n, n, bs, bs, d_ind, d_bval, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_BLOCKED_ELL, "hipsparseCreateConstBlockedEll")

  ! Sliced ELL: 2 slices of 2 rows and width 1, so 4 stored values
  call hipsparseCheck(hipsparseCreateSlicedEll(A, n, n, nnz, nnz, bs, d_slice_off, d_ind, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_SLICED_ELL, "hipsparseCreateSlicedEll")

  ! Sliced ELL (const)
  call hipsparseCheck(hipsparseCreateConstSlicedEll(A, n, n, nnz, nnz, bs, d_slice_off, d_ind, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_and_destroy(A, HIPSPARSE_FORMAT_SLICED_ELL, "hipsparseCreateConstSlicedEll")

  ! BSR: 2x2 block rows and columns, 2 nonzero 2x2 blocks stored row major
  call hipsparseCheck(hipsparseCreateBsr(A, nb, nb, nb, bs, bs, d_rowptr, d_ind, d_bval, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F, HIPSPARSE_ORDER_ROW))
  call check_and_destroy(A, HIPSPARSE_FORMAT_BSR, "hipsparseCreateBsr")

  ! BSR (const)
  call hipsparseCheck(hipsparseCreateConstBsr(A, nb, nb, nb, bs, bs, d_rowptr, d_ind, d_bval, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F, HIPSPARSE_ORDER_ROW))
  call check_and_destroy(A, HIPSPARSE_FORMAT_BSR, "hipsparseCreateConstBsr")

  call hipCheck(hipFree(d_bval))
  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_slice_off))
  call hipCheck(hipFree(d_ind))
  call hipCheck(hipFree(d_rowptr))

  write(*,*) "PASSED!"

contains

  ! Check that the descriptor is not null and has the expected format, then destroy it.
  subroutine check_and_destroy(descr, expected, what)
    type(c_ptr), intent(inout) :: descr
    integer(kind(HIPSPARSE_FORMAT_CSR)), intent(in) :: expected
    character(len=*), intent(in) :: what
    integer(kind(HIPSPARSE_FORMAT_CSR)) :: fmt

    if (.not. c_associated(descr)) then
       write(*,*) "FAILED! ", what, " returned a null descriptor"
       stop 1
    end if
    fmt = -1
    call hipsparseCheck(hipsparseSpMatGetFormat(descr, fmt))
    if (fmt /= expected) then
       write(*,*) "FAILED! ", what, ": hipsparseSpMatGetFormat returned ", fmt, " expected ", expected
       stop 1
    end if
    call hipsparseCheck(hipsparseDestroySpMat(descr))
    descr = c_null_ptr
  end subroutine check_and_destroy

end program hipsparse_spmat_create
