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
! hipsparse BSR incomplete factorizations bsric02 and bsrilu02 in every
! precision (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Block diagonal 4x4 matrices with 2x2 row-major blocks have no fill-in, so
! their incomplete factorizations are the exact ones of each block:
!   bsric02 (bufferSize, analysis, bsric02) of
!     blockdiag([4 2 / 2 5], [9 3 / 3 5])  gives the Cholesky factors
!     [2 . / 1 2] and [3 . / 1 2] in the lower part of the blocks
!   bsrilu02 (bufferSize, analysis, numericBoost, bsrilu02) of
!     blockdiag([4 2 / 2 5], [4 2 / 4 5])  gives the LU factors [4 2 / 0.5 4] and
!     [4 2 / 1 3]. numericBoost is enabled with tol = 0.5 and boost_val = 1:
!     every pivot is above tol, so nothing is boosted.
! Xbsric02_zeroPivot and Xbsrilu02_zeroPivot must then report no zero pivot.
!!!!!!!!!!!!!!
!
program hipsparse_bsric02_bsrilu02_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: bd = 2, mb = 2, nnzb = 2
  integer(c_int), parameter :: browptr(mb+1) = (/0, 1, 2/), bcolind(nnzb) = (/0, 1/)
  complex(c_double), parameter :: aic(8) = (/4, 2, 2, 5,  9, 3, 3, 5/)
  complex(c_double), parameter :: lic(8) = (/2, 0, 1, 2,  3, 0, 1, 2/)
  integer, parameter :: lower(6) = (/1, 3, 4, 5, 7, 8/)
  complex(c_double), parameter :: ailu(8) = (/4, 2, 2, 5,  4, 2, 4, 5/)
  complex(c_double), parameter :: luilu(8) = (/(4.0d0, 0.0d0), (2.0d0, 0.0d0), (0.5d0, 0.0d0), (4.0d0, 0.0d0), &
                                              (4.0d0, 0.0d0), (2.0d0, 0.0d0), (1.0d0, 0.0d0), (3.0d0, 0.0d0)/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dBuf
  complex(c_double) :: got(8)
  integer(c_int), target :: bufSize, pivot
  real(c_double), target :: tol = 0.5d0
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_bsric02_bsrilu02_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call puti(browptr, dPtr)
  call puti(bcolind, dIdx)

  do p = 1, 4
    ! bsric02
    call put(p, aic, dVal)
    call hipsparseCheck(hipsparseCreateBsric02Info(info))
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsric02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDbsric02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCbsric02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZbsric02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, int(max(bufSize, 1), c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsric02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseSbsric02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDbsric02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDbsric02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCbsric02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCbsric02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZbsric02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZbsric02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    got = get(p, dVal, 8)
    call check("bsric02 L", p, got(lower), lic(lower))
    pivot = -2
    call hipsparseCheck(hipsparseXbsric02_zeroPivot(handle, info, c_loc(pivot)))
    call checki("hipsparseXbsric02_zeroPivot", (/pivot/), (/-1/))
    call hipsparseCheck(hipsparseDestroyBsric02Info(info))
    call hipCheck(hipFree(dBuf))

    ! bsrilu02
    call upd(p, ailu, dVal)
    call hipsparseCheck(hipsparseCreateBsrilu02Info(info))
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrilu02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDbsrilu02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCbsrilu02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZbsrilu02_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, int(max(bufSize, 1), c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrilu02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseSbsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (1.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseSbsrilu02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDbsrilu02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDbsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (1.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseDbsrilu02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCbsrilu02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCbsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (1.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseCbsrilu02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZbsrilu02_analysis(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZbsrilu02_numericBoost(handle, info, 1, c_loc(tol), hs(p, (1.0d0, 0.0d0), 1)))
      call hipsparseCheck(hipsparseZbsrilu02(handle, HIPSPARSE_DIRECTION_ROW, mb, nnzb, descr, dVal, &
           dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    call check("bsrilu02 LU", p, get(p, dVal, 8), luilu)
    pivot = -2
    call hipsparseCheck(hipsparseXbsrilu02_zeroPivot(handle, info, c_loc(pivot)))
    call checki("hipsparseXbsrilu02_zeroPivot", (/pivot/), (/-1/))
    call hipsparseCheck(hipsparseDestroyBsrilu02Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dVal))
  end do

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dIdx))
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
end program hipsparse_bsric02_bsrilu02_variants
