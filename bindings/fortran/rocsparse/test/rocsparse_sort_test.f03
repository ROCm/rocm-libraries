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
! rocSPARSE CSR, CSC and COO sorting (Fortran 2003)
!
! csrsort: the 3x3 CSR matrix with row_ptr (0,2,3,5) and unsorted column
! indices (2,0 | 1 | 2,0) must come back with (0,2 | 1 | 0,2) and, starting
! from rocsparse_create_identity_permutation, the permutation (1,0,2,4,3).
! cscsort does the same on the arrays read as a CSC matrix (row indices sorted
! within each column). coosort_by_row sorts the COO entries
! (2,2) (0,2) (1,1) (2,0) (0,0) by row, coosort_by_column the result by
! column: the rows (or columns) must be nondecreasing, and the permutation must
! map every output entry back to the same input entry. Each sort first asks
! its buffer size.
!!!!!!!!!!!!!!

program rocsparse_sort_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, n = 3, nnz = 5
  integer(c_int), target :: hPtr(4) = (/0, 2, 3, 5/)
  integer(c_int), target :: hInd(5) = (/2, 0, 1, 2, 0/)
  integer(c_int), parameter :: expInd(5) = (/0, 2, 1, 0, 2/), expPerm(5) = (/1, 0, 2, 4, 3/)
  integer(c_int), target :: hCooRow(5) = (/2, 0, 1, 2, 0/), hCooCol(5) = (/2, 2, 1, 0, 0/)
  integer(c_int), target :: hOutA(5), hOutB(5), hPerm(5), hRow1(5), hCol1(5)
  integer(c_size_t), target :: bufSize
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dPtr = c_null_ptr, dInd = c_null_ptr, dPerm = c_null_ptr, dBuf = c_null_ptr
  type(c_ptr) :: dRow = c_null_ptr, dCol = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_sort_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dPtr, int(4*4, c_size_t)))
  call hipCheck(hipMalloc(dInd, int(nnz*4, c_size_t)))
  call hipCheck(hipMalloc(dPerm, int(nnz*4, c_size_t)))
  call hipCheck(hipMalloc(dRow, int(nnz*4, c_size_t)))
  call hipCheck(hipMalloc(dCol, int(nnz*4, c_size_t)))
  call hipCheck(hipMemcpy(dPtr, c_loc(hPtr(1)), int(4*4, c_size_t), hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  ! CSR sort.
  call hipCheck(hipMemcpy(dInd, c_loc(hInd(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  bufSize = 0
  call rocsparseCheck(rocsparse_csrsort_buffer_size(handle, m, n, nnz, dPtr, dInd, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_create_identity_permutation(handle, nnz, dPerm))
  call rocsparseCheck(rocsparse_csrsort(handle, m, n, nnz, descr, dPtr, dInd, dPerm, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(hOutA(1)), dInd, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hPerm(1)), dPerm, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call check_int("csrsort col_ind", hOutA, expInd)
  call check_int("csrsort perm", hPerm, expPerm)
  call hipCheck(hipFree(dBuf))

  ! CSC sort: the same arrays read as column pointers and row indices.
  call hipCheck(hipMemcpy(dInd, c_loc(hInd(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  bufSize = 0
  call rocsparseCheck(rocsparse_cscsort_buffer_size(handle, m, n, nnz, dPtr, dInd, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_create_identity_permutation(handle, nnz, dPerm))
  call rocsparseCheck(rocsparse_cscsort(handle, m, n, nnz, descr, dPtr, dInd, dPerm, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(hOutA(1)), dInd, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hPerm(1)), dPerm, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call check_int("cscsort row_ind", hOutA, expInd)
  call check_int("cscsort perm", hPerm, expPerm)
  call hipCheck(hipFree(dBuf))

  ! COO sort by row.
  call hipCheck(hipMemcpy(dRow, c_loc(hCooRow(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dCol, c_loc(hCooCol(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  bufSize = 0
  call rocsparseCheck(rocsparse_coosort_buffer_size(handle, m, n, nnz, dRow, dCol, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_create_identity_permutation(handle, nnz, dPerm))
  call rocsparseCheck(rocsparse_coosort_by_row(handle, m, n, nnz, dRow, dCol, dPerm, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(hOutA(1)), dRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hOutB(1)), dCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hPerm(1)), dPerm, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call check_coo("coosort_by_row", hOutA, hOutB, hCooRow, hCooCol)
  hRow1 = hOutA
  hCol1 = hOutB

  ! COO sort by column, starting from the row-sorted arrays.
  call rocsparseCheck(rocsparse_create_identity_permutation(handle, nnz, dPerm))
  call rocsparseCheck(rocsparse_coosort_by_column(handle, m, n, nnz, dRow, dCol, dPerm, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(hOutA(1)), dRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hOutB(1)), dCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(hPerm(1)), dPerm, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
  ! Sorted by column: swap the roles of rows and columns in the check.
  call check_coo("coosort_by_column", hOutB, hOutA, hCol1, hRow1)
  call hipCheck(hipFree(dBuf))

  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dCol))
  call hipCheck(hipFree(dRow))
  call hipCheck(hipFree(dPerm))
  call hipCheck(hipFree(dInd))
  call hipCheck(hipFree(dPtr))

  write(*,*) "PASSED!"

contains

  subroutine check_int(what, got, expected)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: got(5), expected(5)
    integer :: i

    do i = 1, 5
      if (got(i) /= expected(i)) then
        write(*,*) "FAILED! ", what, "(", i, ") = ", got(i), " expected ", expected(i)
        call exit(1)
      end if
    end do
  end subroutine check_int

  ! key: the sorted index array (nondecreasing), other: the companion array,
  ! keyIn/otherIn: the arrays before the sort. hPerm maps output to input.
  subroutine check_coo(what, key, other, keyIn, otherIn)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: key(5), other(5), keyIn(5), otherIn(5)
    logical :: seen(5)
    integer :: i, p

    seen = .false.
    do i = 1, 5
      if (i > 1) then
        if (key(i) < key(i-1)) then
          write(*,*) "FAILED! ", what, ": not sorted at ", i
          call exit(1)
        end if
      end if
      p = hPerm(i) + 1
      if (p < 1 .or. p > 5) then
        write(*,*) "FAILED! ", what, ": perm out of range at ", i
        call exit(1)
      end if
      if (seen(p) .or. key(i) /= keyIn(p) .or. other(i) /= otherIn(p)) then
        write(*,*) "FAILED! ", what, ": perm does not map entry ", i
        call exit(1)
      end if
      seen(p) = .true.
    end do
  end subroutine check_coo

end program rocsparse_sort_test
