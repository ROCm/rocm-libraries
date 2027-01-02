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
! hipsparse index sorting routines (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
!   Xcsrsort (and Xcsrsort_bufferSizeExt): the CSR column indices
!     (2, 0 / 1 / 2, 0) of a 3x3 matrix become (0, 2 / 1 / 0, 2) with the
!     permutation (1, 0, 2, 4, 3)
!   Xcscsort (and Xcscsort_bufferSizeExt): the same arrays read as CSC
!   XcoosortByRow (and Xcoosort_bufferSizeExt): the COO entries (row, col)
!     (2, 1), (0, 2), (1, 0) sorted by row: rows (0, 1, 2), columns
!     (2, 0, 1), permutation (1, 2, 0)
!   XcoosortByColumn: the original entries sorted by column: columns
!     (0, 1, 2), rows (1, 2, 0), permutation (2, 0, 1)
! Each permutation starts as the identity (CreateIdentityPermutation).
!!!!!!!!!!!!!!
!
program hipsparse_sort_test
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 5, ncoo = 3
  integer(c_int), parameter :: ptr(m+1) = (/0, 2, 3, 5/), ind(nnz) = (/2, 0, 1, 2, 0/)
  integer(c_int), parameter :: sorted(nnz) = (/0, 2, 1, 0, 2/), perm(nnz) = (/1, 0, 2, 4, 3/)
  integer(c_int), parameter :: crow(ncoo) = (/2, 0, 1/), ccol(ncoo) = (/1, 2, 0/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dPtr, dInd, dP, dRow, dCol, dBuf
  integer(c_size_t), target :: bufSize

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_sort_test' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call puti(ptr, dPtr)
  call puti(ind, dInd)
  call hipCheck(hipMalloc(dP, nnz * 4_c_size_t))

  ! csrsort
  bufSize = 0
  call hipsparseCheck(hipsparseXcsrsort_bufferSizeExt(handle, m, m, nnz, dPtr, dInd, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call hipsparseCheck(hipsparseCreateIdentityPermutation(handle, nnz, dP))
  call hipsparseCheck(hipsparseXcsrsort(handle, m, m, nnz, descr, dPtr, dInd, dP, dBuf))
  call checki("hipsparseXcsrsort column indices", geti(dInd, nnz), sorted)
  call checki("hipsparseXcsrsort permutation", geti(dP, nnz), perm)
  call hipCheck(hipFree(dBuf))

  ! cscsort on the same arrays, unsorted again
  call iupd(ind, dInd)
  bufSize = 0
  call hipsparseCheck(hipsparseXcscsort_bufferSizeExt(handle, m, m, nnz, dPtr, dInd, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call hipsparseCheck(hipsparseCreateIdentityPermutation(handle, nnz, dP))
  call hipsparseCheck(hipsparseXcscsort(handle, m, m, nnz, descr, dPtr, dInd, dP, dBuf))
  call checki("hipsparseXcscsort row indices", geti(dInd, nnz), sorted)
  call checki("hipsparseXcscsort permutation", geti(dP, nnz), perm)
  call hipCheck(hipFree(dBuf))

  ! coosort by row, then by column from the original entries
  call puti(crow, dRow)
  call puti(ccol, dCol)
  bufSize = 0
  call hipsparseCheck(hipsparseXcoosort_bufferSizeExt(handle, m, m, ncoo, dRow, dCol, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call hipsparseCheck(hipsparseCreateIdentityPermutation(handle, ncoo, dP))
  call hipsparseCheck(hipsparseXcoosortByRow(handle, m, m, ncoo, dRow, dCol, dP, dBuf))
  call checki("hipsparseXcoosortByRow rows", geti(dRow, ncoo), (/0, 1, 2/))
  call checki("hipsparseXcoosortByRow columns", geti(dCol, ncoo), (/2, 0, 1/))
  call checki("hipsparseXcoosortByRow permutation", geti(dP, ncoo), (/1, 2, 0/))
  call iupd(crow, dRow)
  call iupd(ccol, dCol)
  call hipsparseCheck(hipsparseCreateIdentityPermutation(handle, ncoo, dP))
  call hipsparseCheck(hipsparseXcoosortByColumn(handle, m, m, ncoo, dRow, dCol, dP, dBuf))
  call checki("hipsparseXcoosortByColumn columns", geti(dCol, ncoo), (/0, 1, 2/))
  call checki("hipsparseXcoosortByColumn rows", geti(dRow, ncoo), (/1, 2, 0/))
  call checki("hipsparseXcoosortByColumn permutation", geti(dP, ncoo), (/2, 0, 1/))
  call hipCheck(hipFree(dBuf))

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dInd))
  call hipCheck(hipFree(dP))
  call hipCheck(hipFree(dRow))
  call hipCheck(hipFree(dCol))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr))
  call hipsparseCheck(hipsparseDestroy(handle))
  write(*,*) "PASSED!"

contains

  ! Bytes of one value of precision p (1 = s, 2 = d, 3 = c, 4 = z).
  integer(c_size_t) function esz(p)
    integer, intent(in) :: p
    integer(c_size_t), parameter :: sizes(4) = (/4_c_size_t, 8_c_size_t, 8_c_size_t, 16_c_size_t/)
    esz = sizes(p)
  end function esz

  ! The precision letter, for the messages.
  character(len=1) function pname(p)
    integer, intent(in) :: p
    character(len=4), parameter :: letters = "SDCZ"
    pname = letters(p:p)
  end function pname

  ! v as seen in precision p: the imaginary parts are dropped for s and d.
  function cast(p, v) result(w)
    integer, intent(in) :: p
    complex(c_double), intent(in) :: v(:)
    complex(c_double) :: w(size(v))
    if (p <= 2) then
      w = cmplx(real(v, c_double), 0.0d0, c_double)
    else
      w = v
    end if
  end function cast

  ! Copy v, in precision p, to the device buffer d (already allocated).
  subroutine upd(p, v, d)
    integer, intent(in) :: p
    complex(c_double), intent(in) :: v(:)
    type(c_ptr), intent(in) :: d
    real(c_float), allocatable, target :: s(:)
    real(c_double), allocatable, target :: r(:)
    complex(c_float_complex), allocatable, target :: c(:)
    complex(c_double_complex), allocatable, target :: z(:)
    integer(c_size_t) :: nb
    nb = size(v) * esz(p)
    select case (p)
    case (1)
      allocate(s(size(v)))
      s = real(v, c_float)
      call hipCheck(hipMemcpy(d, c_loc(s(1)), nb, hipMemcpyHostToDevice))
    case (2)
      allocate(r(size(v)))
      r = real(v, c_double)
      call hipCheck(hipMemcpy(d, c_loc(r(1)), nb, hipMemcpyHostToDevice))
    case (3)
      allocate(c(size(v)))
      c = cmplx(v, kind=c_float_complex)
      call hipCheck(hipMemcpy(d, c_loc(c(1)), nb, hipMemcpyHostToDevice))
    case default
      allocate(z(size(v)))
      z = v
      call hipCheck(hipMemcpy(d, c_loc(z(1)), nb, hipMemcpyHostToDevice))
    end select
  end subroutine upd

  ! Allocate d for size(v) values of precision p and copy v to it.
  subroutine put(p, v, d)
    integer, intent(in) :: p
    complex(c_double), intent(in) :: v(:)
    type(c_ptr), intent(out) :: d
    call hipCheck(hipMalloc(d, size(v) * esz(p)))
    call upd(p, v, d)
  end subroutine put

  ! Allocate d for n values of precision p, all zero.
  subroutine zeros(p, n, d)
    integer, intent(in) :: p, n
    type(c_ptr), intent(out) :: d
    call hipCheck(hipMalloc(d, n * esz(p)))
    call hipCheck(hipMemset(d, 0, n * esz(p)))
  end subroutine zeros

  ! The n values of precision p in the device buffer d.
  function get(p, d, n) result(v)
    integer, intent(in) :: p, n
    type(c_ptr), intent(in) :: d
    complex(c_double) :: v(n)
    real(c_float), target :: s(n)
    real(c_double), target :: r(n)
    complex(c_float_complex), target :: c(n)
    complex(c_double_complex), target :: z(n)
    integer(c_size_t) :: nb
    nb = n * esz(p)
    call hipCheck(hipDeviceSynchronize())
    select case (p)
    case (1)
      call hipCheck(hipMemcpy(c_loc(s(1)), d, nb, hipMemcpyDeviceToHost))
      v = cmplx(s, 0.0, c_double)
    case (2)
      call hipCheck(hipMemcpy(c_loc(r(1)), d, nb, hipMemcpyDeviceToHost))
      v = cmplx(r, 0.0d0, c_double)
    case (3)
      call hipCheck(hipMemcpy(c_loc(c(1)), d, nb, hipMemcpyDeviceToHost))
      v = cmplx(c, kind=c_double)
    case default
      call hipCheck(hipMemcpy(c_loc(z(1)), d, nb, hipMemcpyDeviceToHost))
      v = z
    end select
  end function get

  ! Allocate d for the integers v and copy them to it.
  subroutine puti(v, d)
    integer(c_int), intent(in) :: v(:)
    type(c_ptr), intent(out) :: d
    integer(c_int), allocatable, target :: t(:)
    allocate(t(size(v)))
    t = v
    call hipCheck(hipMalloc(d, size(v) * 4_c_size_t))
    call hipCheck(hipMemcpy(d, c_loc(t(1)), size(v) * 4_c_size_t, hipMemcpyHostToDevice))
  end subroutine puti

  ! The n integers in the device buffer d.
  function geti(d, n) result(v)
    type(c_ptr), intent(in) :: d
    integer, intent(in) :: n
    integer(c_int) :: v(n)
    integer(c_int), target :: t(n)
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(t(1)), d, n * 4_c_size_t, hipMemcpyDeviceToHost))
    v = t
  end function geti

  ! A host scalar of precision p holding v, in slot k of the scalar store.
  type(c_ptr) function hs(p, v, k)
    integer, intent(in) :: p, k
    complex(c_double), intent(in) :: v
    select case (p)
    case (1)
      hs_s(k) = real(v, c_float)
      hs = c_loc(hs_s(k))
    case (2)
      hs_d(k) = real(v, c_double)
      hs = c_loc(hs_d(k))
    case (3)
      hs_c(k) = cmplx(v, kind=c_float_complex)
      hs = c_loc(hs_c(k))
    case default
      hs_z(k) = v
      hs = c_loc(hs_z(k))
    end select
  end function hs

  ! The host scalar of precision p in slot k of the scalar store.
  complex(c_double) function rs(p, k)
    integer, intent(in) :: p, k
    select case (p)
    case (1)
      rs = cmplx(hs_s(k), 0.0, c_double)
    case (2)
      rs = cmplx(hs_d(k), 0.0d0, c_double)
    case (3)
      rs = cmplx(hs_c(k), kind=c_double)
    case default
      rs = hs_z(k)
    end select
  end function rs

  ! Compare got with expect, with a tolerance fitting precision p.
  subroutine check(what, p, got, expect)
    character(len=*), intent(in) :: what
    integer, intent(in) :: p
    complex(c_double), intent(in) :: got(:), expect(:)
    integer :: i
    real(c_double) :: t
    t = 1.0d-10
    if (p == 1 .or. p == 3) t = 1.0d-4
    do i = 1, size(expect)
      if (abs(got(i) - expect(i)) > t * max(1.0d0, abs(expect(i)))) then
        write(*,*) "FAILED! hipsparse", pname(p), what, " entry ", i, " = ", got(i), " expected ", expect(i)
        call exit(1)
      end if
    end do
  end subroutine check

  ! Compare integer arrays.
  subroutine checki(what, got, expect)
    character(len=*), intent(in) :: what
    integer(c_int), intent(in) :: got(:), expect(:)
    if (any(got /= expect)) then
      write(*,*) "FAILED! ", what, " = ", got, " expected ", expect
      call exit(1)
    end if
  end subroutine checki

  ! Copy the integers v to the device buffer d (already allocated).
  subroutine iupd(v, d)
    integer(c_int), intent(in) :: v(:)
    type(c_ptr), intent(in) :: d
    integer(c_int), allocatable, target :: t(:)
    allocate(t(size(v)))
    t = v
    call hipCheck(hipMemcpy(d, c_loc(t(1)), size(v) * 4_c_size_t, hipMemcpyHostToDevice))
  end subroutine iupd
end program hipsparse_sort_test
