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
! hipsparse dense <-> CSR/CSC conversions in every precision
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! The 3x3 matrix
!   A = [ a1  a2 a3 ]
!       [ 0   0  a4 ]   a = (1+i, 2, 3-i, 4, 5+2i) (real part for s and d)
!       [ a5  0  0  ]
! is converted with csr2dense and csc2dense (to the column-major dense A) and
! back with dense2csr and dense2csc (from the nonzeros per row or column).
! The pattern is not symmetric: the counts per row (3,1,1) differ from those per
! column (2,1,2), and the CSC arrays from the CSR ones, so a swap is caught.
! The dense matrix, the counts and the CSC arrays are derived from the CSR arrays.
!!!!!!!!!!!!!!
!
program hipsparse_dense_conversion_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 5
  complex(c_double), parameter :: a(nnz) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, -1.0d0), &
                                            (4.0d0, 0.0d0), (5.0d0, 2.0d0)/)
  integer(c_int), parameter :: rowptr(m+1) = (/0, 3, 4, 5/), colind(nnz) = (/0, 1, 2, 2, 0/)
  ! Derived below: the CSC arrays, the CSR position of each CSC entry, the counts
  integer(c_int) :: colptr(m+1), rowind(nnz), cscorder(nnz), perrow(m), percol(m)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dDense, dRowCount, dColCount
  complex(c_double) :: av(nnz), dense(m*m)
  integer :: p, i, j, k, q

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_dense_conversion_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))

  ! Counts per row and per column, and the CSC arrays (columns in order, rows
  ! in order within a column)
  percol = 0
  do i = 1, m
    perrow(i) = rowptr(i+1) - rowptr(i)
    do q = rowptr(i) + 1, rowptr(i+1)
      percol(colind(q) + 1) = percol(colind(q) + 1) + 1
    end do
  end do
  k = 0
  colptr(1) = 0
  do j = 0, m - 1
    do i = 1, m
      do q = rowptr(i) + 1, rowptr(i+1)
        if (colind(q) == j) then
          k = k + 1
          rowind(k) = i - 1
          cscorder(k) = q
        end if
      end do
    end do
    colptr(j+2) = k
  end do

  call puti(perrow, dRowCount)
  call puti(percol, dColCount)
  call hipCheck(hipMalloc(dPtr, (m+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dIdx, nnz * 4_c_size_t))

  do p = 1, 4
    av = cast(p, a)
    dense = (0.0d0, 0.0d0)
    do i = 1, m
      do q = rowptr(i) + 1, rowptr(i+1)
        dense(colind(q) * m + i) = av(q)
      end do
    end do
    call zeros(p, m*m, dDense)

    ! csr2dense
    call put(p, av, dVal)
    call iupd(rowptr, dPtr)
    call iupd(colind, dIdx)
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsr2dense(handle, m, m, descr, dVal, dPtr, dIdx, dDense, m))
    case (2)
      call hipsparseCheck(hipsparseDcsr2dense(handle, m, m, descr, dVal, dPtr, dIdx, dDense, m))
    case (3)
      call hipsparseCheck(hipsparseCcsr2dense(handle, m, m, descr, dVal, dPtr, dIdx, dDense, m))
    case (4)
      call hipsparseCheck(hipsparseZcsr2dense(handle, m, m, descr, dVal, dPtr, dIdx, dDense, m))
    end select
    call check("csr2dense", p, get(p, dDense, m*m), dense)

    ! dense2csr
    call hipCheck(hipMemset(dVal, 0, nnz * esz(p)))
    call hipCheck(hipMemset(dPtr, 0, (m+1) * 4_c_size_t))
    call hipCheck(hipMemset(dIdx, 0, nnz * 4_c_size_t))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSdense2csr(handle, m, m, descr, dDense, m, dRowCount, dVal, dPtr, dIdx))
    case (2)
      call hipsparseCheck(hipsparseDdense2csr(handle, m, m, descr, dDense, m, dRowCount, dVal, dPtr, dIdx))
    case (3)
      call hipsparseCheck(hipsparseCdense2csr(handle, m, m, descr, dDense, m, dRowCount, dVal, dPtr, dIdx))
    case (4)
      call hipsparseCheck(hipsparseZdense2csr(handle, m, m, descr, dDense, m, dRowCount, dVal, dPtr, dIdx))
    end select
    call check("dense2csr values", p, get(p, dVal, nnz), av)
    call checki("dense2csr row pointer", geti(dPtr, m+1), rowptr)
    call checki("dense2csr column indices", geti(dIdx, nnz), colind)

    ! csc2dense
    call hipCheck(hipMemset(dDense, 0, m * m * esz(p)))
    call upd(p, av(cscorder), dVal)
    call iupd(colptr, dPtr)
    call iupd(rowind, dIdx)
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsc2dense(handle, m, m, descr, dVal, dIdx, dPtr, dDense, m))
    case (2)
      call hipsparseCheck(hipsparseDcsc2dense(handle, m, m, descr, dVal, dIdx, dPtr, dDense, m))
    case (3)
      call hipsparseCheck(hipsparseCcsc2dense(handle, m, m, descr, dVal, dIdx, dPtr, dDense, m))
    case (4)
      call hipsparseCheck(hipsparseZcsc2dense(handle, m, m, descr, dVal, dIdx, dPtr, dDense, m))
    end select
    call check("csc2dense", p, get(p, dDense, m*m), dense)

    ! dense2csc
    call hipCheck(hipMemset(dVal, 0, nnz * esz(p)))
    call hipCheck(hipMemset(dPtr, 0, (m+1) * 4_c_size_t))
    call hipCheck(hipMemset(dIdx, 0, nnz * 4_c_size_t))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSdense2csc(handle, m, m, descr, dDense, m, dColCount, dVal, dIdx, dPtr))
    case (2)
      call hipsparseCheck(hipsparseDdense2csc(handle, m, m, descr, dDense, m, dColCount, dVal, dIdx, dPtr))
    case (3)
      call hipsparseCheck(hipsparseCdense2csc(handle, m, m, descr, dDense, m, dColCount, dVal, dIdx, dPtr))
    case (4)
      call hipsparseCheck(hipsparseZdense2csc(handle, m, m, descr, dDense, m, dColCount, dVal, dIdx, dPtr))
    end select
    call check("dense2csc values", p, get(p, dVal, nnz), av(cscorder))
    call checki("dense2csc column pointer", geti(dPtr, m+1), colptr)
    call checki("dense2csc row indices", geti(dIdx, nnz), rowind)

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dDense))
  end do

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dIdx))
  call hipCheck(hipFree(dRowCount))
  call hipCheck(hipFree(dColCount))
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
end program hipsparse_dense_conversion_variants
