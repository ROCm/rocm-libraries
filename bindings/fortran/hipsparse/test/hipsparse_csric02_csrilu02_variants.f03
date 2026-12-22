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
! hipsparse csric02 and csrilu02_numericBoost in every precision
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! A is the 4x4 tridiagonal matrix tridiag(-1, 4, -1). It has no fill-in, so
! its incomplete factorizations are the exact ones, computed on the host:
!   csric02 (bufferSize, analysis, csric02) on the lower triangle of A gives
!     its Cholesky factor, and Xcsric02_zeroPivot then reports no zero pivot.
!   csrilu02 with numericBoost enabled (tol = 10, boost_val = 8): every
!     pivot (4, then 4 - 1/8) is below tol, so each is replaced by 8 before
!     the next row uses it, which gives multipliers -1/8 and pivots 8.
!!!!!!!!!!!!!!
!
program hipsparse_csric02_csrilu02_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 4, nnzL = 7, nnzA = 10
  integer(c_int), parameter :: lptr(m+1) = (/0, 1, 3, 5, 7/), lind(nnzL) = (/0, 0, 1, 1, 2, 2, 3/)
  complex(c_double), parameter :: lval(nnzL) = (/4, -1, 4, -1, 4, -1, 4/)
  integer(c_int), parameter :: aptr(m+1) = (/0, 2, 5, 8, 10/)
  integer(c_int), parameter :: aind(nnzA) = (/0, 1, 0, 1, 2, 1, 2, 3, 2, 3/)
  complex(c_double), parameter :: aval(nnzA) = (/4, -1, -1, 4, -1, -1, 4, -1, -1, 4/)
  complex(c_double), parameter :: luval(nnzA) = (/(8.0d0, 0.0d0), (-1.0d0, 0.0d0), (-0.125d0, 0.0d0), &
       (8.0d0, 0.0d0), (-1.0d0, 0.0d0), (-0.125d0, 0.0d0), (8.0d0, 0.0d0), (-1.0d0, 0.0d0), &
       (-0.125d0, 0.0d0), (8.0d0, 0.0d0)/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dBuf
  complex(c_double) :: chol(nnzL), dk, lk
  integer(c_int), target :: bufSize, pivot
  real(c_double), target :: tol = 10.0d0
  integer :: p, k

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_csric02_csrilu02_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))

  ! Host Cholesky factor of A, in the CSR order of its lower triangle
  dk = sqrt((4.0d0, 0.0d0))
  chol(1) = dk
  do k = 2, m
    lk = -1.0d0 / dk
    dk = sqrt(4.0d0 - lk * lk)
    chol(2*k-2) = lk
    chol(2*k-1) = dk
  end do

  do p = 1, 4
    ! csric02 on the lower triangle
    call puti(lptr, dPtr)
    call puti(lind, dIdx)
    call put(p, lval, dVal)
    call hipsparseCheck(hipsparseCreateCsric02Info(info))
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsric02_bufferSize(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsric02_bufferSize(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsric02_bufferSize(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsric02_bufferSize(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, int(max(bufSize, 1), c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsric02_analysis(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseScsric02(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDcsric02_analysis(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDcsric02(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCcsric02_analysis(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCcsric02(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZcsric02_analysis(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZcsric02(handle, m, nnzL, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    call check("csric02 L", p, get(p, dVal, nnzL), chol)
    pivot = -2
    call hipsparseCheck(hipsparseXcsric02_zeroPivot(handle, info, c_loc(pivot)))
    call checki("hipsparseXcsric02_zeroPivot", (/pivot/), (/-1/))
    call hipsparseCheck(hipsparseDestroyCsric02Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dPtr))
    call hipCheck(hipFree(dIdx))
    call hipCheck(hipFree(dVal))

    ! csrilu02 with numericBoost on the full A
    call puti(aptr, dPtr)
    call puti(aind, dIdx)
    call put(p, aval, dVal)
    call hipsparseCheck(hipsparseCreateCsrilu02Info(info))
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrilu02_bufferSize(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsrilu02_bufferSize(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsrilu02_bufferSize(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsrilu02_bufferSize(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, int(max(bufSize, 1), c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrilu02_analysis(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseScsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (8.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseScsrilu02(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDcsrilu02_analysis(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDcsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (8.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseDcsrilu02(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCcsrilu02_analysis(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCcsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (8.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseCcsrilu02(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZcsrilu02_analysis(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZcsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (8.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseZcsrilu02(handle, m, nnzA, descr, dVal, dPtr, dIdx, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    call check("csrilu02 boosted LU", p, get(p, dVal, nnzA), luval)
    call hipsparseCheck(hipsparseDestroyCsrilu02Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dPtr))
    call hipCheck(hipFree(dIdx))
    call hipCheck(hipFree(dVal))
  end do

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
end program hipsparse_csric02_csrilu02_variants
